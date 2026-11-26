"""mission_node: the decision loop that ties everything together.

Owner: integration (Suleiman).

At each decision point (start, goal reached, goal failed/timed out):
  1. build core.types.Observation from /tdgh/battery, /tdgh/frontiers, /map, TF
  2. ask /tdgh/decide for an Action
  3. run it through the safety shield (core.shield, placeholder until implemented)
  4. execute it:
       FOLLOW_PLANNER  drive to the planner's frontier (nearest reachable one)
       ASK_WAIT        query /tdgh/rank_frontiers, wait, drive to its top frontier
       ASK_DRIVE       drive to the planner's frontier while the LLM thinks;
                       re-target if the LLM disagrees
       RETURN_DOCK     drive to the dock; the episode ends there
  5. publish tdgh_interfaces/Decision on /tdgh/decision
Once /tdgh/object_found is true the robot returns to the dock on its own
(matching core.types.Observation: the controller only decides during search).

Driving uses Nav2 NavigateToPose by default. With use_custom_planner:=true it
asks planner_node (A*) for the path and sends it to Nav2's FollowPath instead.
"""
from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import FollowPath, NavigateToPose
from nav_msgs.msg import OccupancyGrid
from nav_msgs.srv import GetPlan
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformListener

from core.grid import UNKNOWN
from core.reward import Outcome
from core.shield import SafetyShield
from core.types import Action, Observation
from tdgh_interfaces.action import RankFrontiers
from tdgh_interfaces.msg import BatteryStatus, Decision, FrontierArray
from tdgh_interfaces.srv import Decide
from tdgh_ros import common, fallbacks

WAIT_INPUTS, IDLE, DECIDING, ASKING, DRIVING, DONE = "wait_inputs", "idle", "deciding", "asking", "driving", "done"


class MissionNode(Node):
    def __init__(self):
        super().__init__("mission_node")
        dp = self.declare_parameter
        self.dock = (dp("dock_x", 0.0).value, dp("dock_y", 0.0).value)
        self.target_object = dp("target_object", "chair").value
        self.use_custom_planner = dp("use_custom_planner", False).value
        self.goal_timeout_s = dp("goal_timeout_s", 90.0).value
        self.dock_tolerance_m = dp("dock_tolerance_m", 0.4).value
        self.max_frontiers = dp("max_frontiers", 20).value
        self.max_llm_latency_s = dp("max_llm_latency_s", 30.0).value
        self.max_query_gap_s = dp("max_query_gap_s", 300.0).value
        self.map_area_m2 = dp("map_area_m2", 0.0).value  # 0: use current map extent
        self.blacklist_radius_m = dp("blacklist_radius_m", 0.5).value
        self.shield_margin_wh = dp("shield_margin_wh", 1.0).value
        self.shield_min_obstacle_m = dp("shield_min_obstacle_m", 0.12).value
        self.autostart = dp("autostart", True).value
        self.frontier_wait_timeout_s = float(
            dp("frontier_wait_timeout_s", 30.0).value
        )
        if (
            not math.isfinite(self.frontier_wait_timeout_s)
            or self.frontier_wait_timeout_s <= 0
        ):
            raise ValueError("frontier_wait_timeout_s must be positive and finite")
        self._frontier_wait_started = None

        self.shield = SafetyShield(self.shield_margin_wh, self.shield_min_obstacle_m)
        self.shield_impl = common.CoreOrFallback(
            self.get_logger(), "SafetyShield.filter", self.shield.filter,
            lambda a, rem, e_dock, _d: fallbacks.shield_filter(a, rem, e_dock, self.shield_margin_wh))

        # latest inputs
        self.frontiers: FrontierArray | None = None
        self.battery: BatteryStatus | None = None
        self.explored_frac = 0.0
        self.nearest_obstacle_m = math.inf
        self.object_found = False
        # episode state
        self.phase = WAIT_INPUTS
        self.step = 0
        self.outcome_on_arrival: Outcome | None = None
        self.last_query_t: float | None = None
        self.llm_latencies: list[float] = [dp("expected_llm_latency_s", 2.0).value]
        self.blacklist: list[tuple[float, float]] = []
        self.current_target: tuple[float, float] | None = None
        self.nav_token = 0
        self.nav_handle = None
        self.nav_started = 0.0
        self.pending_llm_frontiers = None

        self.tf_buffer = Buffer()
        TransformListener(self.tf_buffer, self)
        self.create_subscription(FrontierArray, common.FRONTIERS, self.on_frontiers, 10)
        self.create_subscription(BatteryStatus, common.BATTERY, self.on_battery, 10)
        self.create_subscription(OccupancyGrid, common.MAP, self.on_map, common.MAP_QOS)
        self.create_subscription(LaserScan, common.SCAN, self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Bool, common.OBJECT_FOUND, self.on_object_found, 10)
        self.decision_pub = self.create_publisher(Decision, common.DECISION, 10)
        self.outcome_pub = self.create_publisher(String, common.EPISODE_OUTCOME, 10)
        self.decide_client = self.create_client(Decide, common.DECIDE)
        self.path_client = self.create_client(GetPlan, common.COMPUTE_PATH)
        self.rank_client = ActionClient(self, RankFrontiers, common.RANK_FRONTIERS)
        self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.follow_client = ActionClient(self, FollowPath, "follow_path")
        self.create_timer(0.5, self.tick)

    # ------------------------------------------------------------ inputs
    def on_frontiers(self, msg):
        self.frontiers = msg

    def on_battery(self, msg):
        self.battery = msg

    def on_scan(self, msg):
        r = np.asarray(msg.ranges, dtype=np.float32)
        r = r[np.isfinite(r) & (r >= msg.range_min)]
        self.nearest_obstacle_m = float(r.min()) if r.size else math.inf

    def on_object_found(self, msg):
        if msg.data and not self.object_found:
            self.get_logger().info("object found: returning to dock")
            self.object_found = True
            if self.phase in (DRIVING, ASKING, IDLE):
                self.go_home(Outcome.SUCCESS)

    def on_map(self, msg):
        data, res, _ = common.grid_from_msg(msg)
        known = int(np.count_nonzero(data != UNKNOWN))
        total = self.map_area_m2 / (res * res) if self.map_area_m2 > 0 else data.size
        self.explored_frac = float(min(1.0, known / max(total, 1)))

    def robot_xy(self):
        p = common.lookup_robot_xy(self.tf_buffer)
        return None if p is None else p[:2]

    # ------------------------------------------------------------ main loop
    def tick(self):
        if self.phase == DONE:
            return
        if self.battery is not None and self.battery.depleted:
            return self.finish(Outcome.BATTERY_DEAD)

        if self.phase == WAIT_INPUTS:
            ready = (self.autostart and self.frontiers is not None and self.battery is not None
                     and self.robot_xy() is not None and self.decide_client.service_is_ready()
                     and self.nav_client.server_is_ready())
            if ready:
                self.get_logger().info("all inputs ready, starting episode")
                self.phase = IDLE
            return

        if self.phase == DRIVING and time.monotonic() - self.nav_started > self.goal_timeout_s:
            self.get_logger().warning("goal timed out")
            self.cancel_nav()
            self.on_goal_finished(succeeded=False)
            return

        if self.phase == IDLE:
            if self.object_found:
                return self.go_home(Outcome.SUCCESS)
            if not self.candidate_frontiers():
                return self.handle_no_frontier_candidates()
            self._frontier_wait_started = None
            self.start_decision()

    # ------------------------------------------------------------ observation
    def handle_no_frontier_candidates(self):
        detection = self.frontiers
        valid = (
            detection is not None
            and getattr(detection, "detection_valid", False)
        )

        if valid and detection.raw_frontier_count == 0:
            self._frontier_wait_started = None
            self.get_logger().info(
                "No frontier groups meet the detection threshold; "
                "returning to dock."
            )
            return self.go_home(Outcome.HOME_NO_OBJECT)

        now = time.monotonic()
        if self._frontier_wait_started is None:
            self._frontier_wait_started = now
            self.get_logger().warning(
                "No usable frontier target. Waiting for map/target updates; "
                "exploration is not marked complete."
            )
            return

        if now - self._frontier_wait_started >= self.frontier_wait_timeout_s:
            self.get_logger().warning(
                "Timed out waiting for a usable frontier target; "
                "attempting return to dock with TIMEOUT outcome."
            )
            return self.go_home(Outcome.TIMEOUT)

    def candidate_frontiers(self):
        """Frontiers not blacklisted, nearest first (= the planner's preference order)."""
        if self.frontiers is None:
            return []
        xy = self.robot_xy() or (0.0, 0.0)
        out = []
        for i, f in enumerate(self.frontiers.frontiers):
            c = (f.centroid.x, f.centroid.y)
            if any(math.dist(c, b) < self.blacklist_radius_m for b in self.blacklist):
                continue
            out.append((math.dist(xy, c), i, c))
        return [(i, c) for _, i, c in sorted(out)]

    def build_observation(self) -> Observation:
        b = self.battery
        cand = self.candidate_frontiers()
        xy = self.robot_xy() or (0.0, 0.0)
        e_dock = b.energy_to_dock_wh / b.capacity_wh if math.isfinite(b.energy_to_dock_wh) else 0.0
        spread = fallbacks.angle_spread(xy, cand[0][1], cand[1][1]) if len(cand) >= 2 else 0.0
        since = 1.0 if self.last_query_t is None else min(
            1.0, (time.monotonic() - self.last_query_t) / self.max_query_gap_s)
        return Observation(
            battery_frac=float(b.fraction),
            energy_to_dock=float(e_dock),
            explored_frac=self.explored_frac,
            frontier_count=min(1.0, len(cand) / self.max_frontiers),
            top_frontier_angle_spread=spread,
            # TODO(team): needs an LLM/heuristic score per frontier; 0.5 = "unknown" for now.
            llm_score_ambiguity=0.5,
            expected_llm_latency=min(1.0, float(np.mean(self.llm_latencies)) / self.max_llm_latency_s),
            time_since_last_query=since,
        )

    # ------------------------------------------------------------ decision
    def start_decision(self):
        self.phase = DECIDING
        obs = self.build_observation()
        req = Decide.Request(observation=obs.to_array().tolist())
        self.decide_client.call_async(req).add_done_callback(lambda f: self.on_decided(f, obs))

    def on_decided(self, fut, obs: Observation):
        if self.phase != DECIDING:
            return
        resp = fut.result()
        requested = Action(resp.action) if resp is not None else Action.FOLLOW_PLANNER
        b = self.battery
        e_dock_wh = b.energy_to_dock_wh if math.isfinite(b.energy_to_dock_wh) else 0.0
        action, intervened = self.shield_impl(requested, b.remaining_wh, e_dock_wh, self.nearest_obstacle_m)

        d = Decision(step=self.step, observation=obs.to_array().tolist(),
                     requested_action=int(requested), action=int(action if action is not None else 255),
                     shield_intervened=bool(intervened),
                     q_values=list(resp.q_values) if resp else [], policy=resp.policy if resp else "none")
        d.header.stamp = self.get_clock().now().to_msg()
        self.decision_pub.publish(d)
        self.step += 1
        self.get_logger().info(f"step {self.step}: policy={requested.name} executed="
                               f"{action.name if action is not None else 'STOP'} shield={intervened}")

        if intervened:
            # Training rule (core/reward.py): an intervention ends the episode as SHIELD.
            if action is None:
                self.cancel_nav()
                return self.finish(Outcome.SHIELD)
            return self.go_home(Outcome.SHIELD)
        if action == Action.RETURN_DOCK:
            return self.go_home(Outcome.SUCCESS if self.object_found else Outcome.HOME_NO_OBJECT)

        cand = self.candidate_frontiers()
        if not cand:
            self.phase = IDLE
            return
        if action == Action.FOLLOW_PLANNER:
            self.navigate(cand[0][1])
        elif action == Action.ASK_WAIT:
            self.phase = ASKING
            self.ask_llm(drive_meanwhile=False)
        elif action == Action.ASK_DRIVE:
            self.navigate(cand[0][1])
            self.ask_llm(drive_meanwhile=True)

    # ------------------------------------------------------------ LLM
    def ask_llm(self, drive_meanwhile: bool):
        if not self.rank_client.server_is_ready():
            self.get_logger().warning("llm_node not available, following the planner")
            if not drive_meanwhile:
                self.navigate(self.candidate_frontiers()[0][1])
            return
        frontiers = list(self.frontiers.frontiers)
        self.pending_llm_frontiers = frontiers
        self.last_query_t = time.monotonic()
        goal = RankFrontiers.Goal(frontiers=frontiers, target_object=self.target_object,
                                  map_key=f"{self.get_name()}-{self.step}")
        fut = self.rank_client.send_goal_async(goal)
        fut.add_done_callback(lambda f: self.on_llm_accepted(f, frontiers, drive_meanwhile))

    def on_llm_accepted(self, fut, frontiers, drive_meanwhile):
        handle = fut.result()
        if handle is None or not handle.accepted:
            return self.on_llm_answer(None, frontiers, drive_meanwhile)
        handle.get_result_async().add_done_callback(
            lambda f: self.on_llm_answer(f.result().result, frontiers, drive_meanwhile))

    def on_llm_answer(self, result, frontiers, drive_meanwhile):
        if self.phase in (DONE,) or self.outcome_on_arrival is not None:
            return  # already heading home; drop the answer
        if result is None or not result.success or not result.ranking:
            self.get_logger().warning("LLM gave no ranking, following the planner")
            if not drive_meanwhile:
                cand = self.candidate_frontiers()
                if cand:
                    self.navigate(cand[0][1])
                else:
                    self.phase = IDLE
            return
        self.llm_latencies.append(result.latency_s)
        best = frontiers[result.ranking[0]]
        target = (best.centroid.x, best.centroid.y)
        if drive_meanwhile:
            if self.current_target is not None and math.dist(target, self.current_target) < self.blacklist_radius_m:
                return  # LLM agrees with the planner
            self.get_logger().info("LLM disagrees with the planner: re-targeting")
        self.navigate(target)

    # ------------------------------------------------------------ navigation
    def pose_stamped(self, xy):
        p = PoseStamped()
        p.header.frame_id = common.MAP_FRAME
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(xy[0]), float(xy[1])
        p.pose.orientation.w = 1.0
        return p

    def navigate(self, xy):
        self.cancel_nav()
        self.nav_token += 1
        token = self.nav_token
        self.current_target = xy
        self.phase = DRIVING
        self.nav_started = time.monotonic()
        goal_pose = self.pose_stamped(xy)
        if self.use_custom_planner:
            req = GetPlan.Request(goal=goal_pose)  # empty start = current pose
            self.path_client.call_async(req).add_done_callback(lambda f: self.on_custom_path(f, token))
        else:
            fut = self.nav_client.send_goal_async(NavigateToPose.Goal(pose=goal_pose))
            fut.add_done_callback(lambda f: self.on_nav_accepted(f, token))

    def on_custom_path(self, fut, token):
        if token != self.nav_token:
            return
        resp = fut.result()
        if resp is None or not resp.plan.poses:
            self.get_logger().warning("A* found no path")
            return self.on_goal_finished(False, token)
        fut2 = self.follow_client.send_goal_async(FollowPath.Goal(path=resp.plan))
        fut2.add_done_callback(lambda f: self.on_nav_accepted(f, token))

    def on_nav_accepted(self, fut, token):
        handle = fut.result()
        if token != self.nav_token:
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
            return
        if handle is None or not handle.accepted:
            return self.on_goal_finished(False, token)
        self.nav_handle = handle
        handle.get_result_async().add_done_callback(
            lambda f: self.on_goal_finished(f.result().status == 4, token))  # 4 = SUCCEEDED

    def cancel_nav(self):
        if self.nav_handle is not None:
            self.nav_handle.cancel_goal_async()
            self.nav_handle = None
        self.nav_token += 1  # invalidate callbacks of the old goal

    def on_goal_finished(self, succeeded: bool, token: int | None = None):
        if token is not None and token != self.nav_token:
            return
        self.nav_handle = None
        if self.outcome_on_arrival is not None:
            xy = self.robot_xy()
            at_dock = xy is not None and math.dist(xy, self.dock) <= self.dock_tolerance_m
            if succeeded or at_dock:
                return self.finish(self.outcome_on_arrival)
            self.get_logger().warning("failed to reach the dock, retrying")
            return self.navigate(self.dock)
        if not succeeded and self.current_target is not None:
            self.blacklist.append(self.current_target)
        self.current_target = None
        self.phase = IDLE

    def go_home(self, outcome: Outcome):
        if self.outcome_on_arrival is None or outcome == Outcome.SHIELD:
            self.outcome_on_arrival = outcome
        self.navigate(self.dock)

    def finish(self, outcome: Outcome):
        if self.phase == DONE:
            return
        self.phase = DONE
        self.cancel_nav()
        self.get_logger().info(f"episode finished: {outcome.value} after {self.step} decisions")
        self.outcome_pub.publish(String(data=outcome.value))


def main():
    rclpy.init()
    rclpy.spin(MissionNode())
    rclpy.shutdown()
