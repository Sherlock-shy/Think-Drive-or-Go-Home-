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
                       re-target if the LLM disagrees; if the drive ends
                       first, wait for the answer where it stopped (as sim2d)
       RETURN_DOCK     drive to the dock; the episode ends there
  5. publish tdgh_interfaces/Decision on /tdgh/decision
Once /tdgh/object_found is true the robot returns to the dock on its own
(matching core.types.Observation: the controller only decides during search).
An ask with fewer than two frontiers sends no query (llm_node answers at once),
so as in sim2d it does not restart the time since the last query. The expected
LLM latency the policy sees is sim2d's: llm_latency_base_s +
llm_latency_per_frontier_s x the frontiers the LLM would be shown, at most
max_llm_latency_s, and 0 below two. An answer that has not come after twice
max_llm_latency_s (llm_node restarted mid-question, say) is given up on and
treated as unusable, so the robot never waits for ever.

Driving uses Nav2 NavigateToPose by default. With use_custom_planner:=true it
asks planner_node (A*) for the path and sends it to Nav2's FollowPath instead.
"""
from __future__ import annotations

import math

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

from core.features import expected_latency_s, frontier_scores, score_ambiguity, target_room_type
from core.grid import UNKNOWN
from core.reward import Outcome
from core.shield import SafetyShield
from core.types import Action, Frontier, Observation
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
        self.target_object = dp("target_object", "mug").value
        target_room_type(self.target_object)  # ValueError now, not mid-episode, for a name sim2d never uses
        self.use_custom_planner = dp("use_custom_planner", False).value
        self.goal_timeout_s = dp("goal_timeout_s", 90.0).value
        self.max_episode_s = dp("max_episode_s", 900.0).value  # ends as a timeout
        self.max_dock_tries = dp("max_dock_tries", 5).value
        self.dock_tolerance_m = dp("dock_tolerance_m", 0.4).value
        self.max_frontiers = dp("max_frontiers", 20).value
        self.max_llm_latency_s = dp("max_llm_latency_s", 30.0).value
        # expected LLM latency = base + per frontier shown (sim2d's defaults; tdgh.yaml says which to use)
        self.llm_latency_base_s = dp("llm_latency_base_s", 6.0).value
        self.llm_latency_per_frontier_s = dp("llm_latency_per_frontier_s", 1.0).value
        self.max_query_gap_s = dp("max_query_gap_s", 300.0).value
        self.map_area_m2 = dp("map_area_m2", 0.0).value  # building area; 0 = current map extent
        self.llm_top_k = dp("llm_top_k", 3).value  # frontiers shown to the LLM
        self.blacklist_radius_m = dp("blacklist_radius_m", 0.5).value
        self.shield_margin_wh = dp("shield_margin_wh", 1.0).value
        self.shield_min_obstacle_m = dp("shield_min_obstacle_m", 0.12).value
        self.autostart = dp("autostart", True).value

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
        self.episode_start_s = 0.0
        self.dock_failures = 0
        self.outcome_on_arrival: Outcome | None = None
        self.last_query_t: float | None = None
        self.blacklist: list[tuple[float, float]] = []
        self.current_target: tuple[float, float] | None = None
        self.nav_token = 0
        self.nav_handle = None
        self.nav_started = 0.0
        self.pending_llm_frontiers = None
        self.drive_ask_step: int | None = None  # the step whose ASK_DRIVE answer is still on its way
        self.ask_sent_s: float | None = None  # sim time the latest question went to llm_node
        self.given_up_step: int | None = None  # the step whose answer took too long and is ignored
        self.decision_e_dock_wh = 0.0  # what the DQN saw, reused for the shield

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
            if self.phase in (DRIVING, ASKING, IDLE, DECIDING):  # a decision still on its way is dropped
                self.go_home(Outcome.SUCCESS)

    def on_map(self, msg):
        data, res, _ = common.grid_from_msg(msg)
        known = int(np.count_nonzero(data != UNKNOWN))
        if self.map_area_m2 <= 0:
            self.get_logger().warning("map_area_m2 not set: explored_frac will not match training",
                                      throttle_duration_sec=60.0)
        total = self.map_area_m2 / (res * res) if self.map_area_m2 > 0 else data.size
        self.explored_frac = float(min(1.0, known / max(total, 1)))

    def robot_xy(self):
        p = common.lookup_robot_xy(self.tf_buffer)
        return None if p is None else p[:2]

    def now_s(self) -> float:
        """Sim time in seconds (wall time would run ~5x too fast at a 20% real-time factor)."""
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------ main loop
    def tick(self):
        if self.phase == DONE:
            return
        if self.battery is not None and self.battery.depleted:
            return self.finish(Outcome.BATTERY_DEAD)

        if self.phase == WAIT_INPUTS:
            drive = self.follow_client if self.use_custom_planner else self.nav_client
            checks = {"frontiers": self.frontiers is not None, "battery": self.battery is not None,
                      "robot pose": self.robot_xy() is not None,
                      "policy_node": self.decide_client.service_is_ready(),
                      "llm_node": self.rank_client.server_is_ready(),
                      "A* service": not self.use_custom_planner or self.path_client.service_is_ready(),
                      "Nav2": drive.server_is_ready()}
            missing = [name for name, ok in checks.items() if not ok]
            if self.autostart and not missing:
                self.get_logger().info("all inputs ready, starting episode")
                self.episode_start_s = self.now_s()
                self.phase = IDLE
            elif missing:
                self.get_logger().info(f"waiting for: {', '.join(missing)}", throttle_duration_sec=10.0)
            return
        
        if self.now_s() - self.episode_start_s > self.max_episode_s:
            self.get_logger().warning(f"episode time limit ({self.max_episode_s:.0f} s) reached")
            return self.finish(Outcome.TIMEOUT)

        if self.phase == DRIVING and self.now_s() - self.nav_started > self.goal_timeout_s:
            self.get_logger().warning("goal timed out")
            self.cancel_nav()
            self.on_goal_finished(succeeded=False)
            return

        if self.phase == ASKING and self.ask_sent_s is not None \
                and self.now_s() - self.ask_sent_s > 2 * self.max_llm_latency_s:
            return self.give_up_llm_answer()

        if self.phase == IDLE:
            if self.object_found:
                return self.go_home(Outcome.SUCCESS)
            if not self.candidate_frontiers():
                self.get_logger().info("no frontiers left: returning to dock")
                return self.go_home(Outcome.HOME_NO_OBJECT)
            if not math.isfinite(self.battery.energy_to_dock_wh):  # unknown must not be sent as 0
                self.get_logger().warning("energy to dock unknown, waiting", throttle_duration_sec=5.0)
                return
            self.start_decision()

    # ------------------------------------------------------------ observation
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
        e_dock = b.energy_to_dock_wh / b.capacity_wh  # finite: tick() checks before deciding
        spread = fallbacks.angle_spread(xy, cand[0][1], cand[1][1]) if len(cand) >= 2 else 0.0
        # The frontiers ask_llm would show the LLM, scored by their seen objects as sim2d scores them
        shown = [self.frontiers.frontiers[i] for i, _ in cand[: self.llm_top_k]]
        ambiguity = score_ambiguity(frontier_scores(
            [Frontier((f.row, f.col), f.size, list(f.nearby_objects)) for f in shown], self.target_object))
        since = 1.0 if self.last_query_t is None else min(
            1.0, (self.now_s() - self.last_query_t) / self.max_query_gap_s)
        return Observation(
            battery_frac=float(b.fraction),
            energy_to_dock=float(e_dock),
            explored_frac=self.explored_frac,
            frontier_count=min(1.0, len(cand) / self.max_frontiers),
            top_frontier_angle_spread=spread,
            llm_score_ambiguity=ambiguity,
            expected_llm_latency=expected_latency_s(len(shown), self.llm_latency_base_s,
                                                    self.llm_latency_per_frontier_s,
                                                    self.max_llm_latency_s) / self.max_llm_latency_s,
            time_since_last_query=since,
        )

    # ------------------------------------------------------------ decision
    def start_decision(self):
        self.phase = DECIDING
        self.decision_e_dock_wh = float(self.battery.energy_to_dock_wh)
        obs = self.build_observation()
        req = Decide.Request(observation=obs.to_array().tolist())
        self.decide_client.call_async(req).add_done_callback(lambda f: self.on_decided(f, obs))

    def on_decided(self, fut, obs: Observation):
        if self.phase != DECIDING:
            return
        resp = fut.result()
        requested = Action(resp.action) if resp is not None else Action.FOLLOW_PLANNER
        b = self.battery
        action, intervened = self.shield_impl(requested, b.remaining_wh, self.decision_e_dock_wh,
                                              self.nearest_obstacle_m)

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
    def follow_planner(self):
        cand = self.candidate_frontiers()
        if cand:
            self.navigate(cand[0][1])
        else:
            self.phase = IDLE

    def ask_llm(self, drive_meanwhile: bool):
        top = self.candidate_frontiers()[: self.llm_top_k]  # nearest first
        if not top or not self.rank_client.server_is_ready():
            self.get_logger().warning("llm_node not available, following the planner")
            if not drive_meanwhile:
                self.follow_planner()
            return
        frontiers = [self.frontiers.frontiers[i] for i, _ in top]
        self.pending_llm_frontiers = frontiers
        if len(frontiers) >= 2:  # with fewer, llm_node sends no query and answers at once (as sim2d)
            self.last_query_t = self.now_s()
        asked_at_step = self.step  # lets on_llm_answer spot answers to old questions
        self.ask_sent_s = self.now_s()
        if drive_meanwhile:
            self.drive_ask_step = asked_at_step
        goal = RankFrontiers.Goal(frontiers=frontiers, target_object=self.target_object,
                                  map_key=f"{self.get_name()}-{asked_at_step}")
        fut = self.rank_client.send_goal_async(goal)
        fut.add_done_callback(
            lambda f: self.on_llm_accepted(f, frontiers, drive_meanwhile, asked_at_step))

    def on_llm_accepted(self, fut, frontiers, drive_meanwhile, asked_at_step):
        handle = fut.result()
        if handle is None or not handle.accepted:
            return self.on_llm_answer(None, frontiers, drive_meanwhile, asked_at_step)
        handle.get_result_async().add_done_callback(
            lambda f: self.on_llm_answer(f.result().result, frontiers, drive_meanwhile, asked_at_step))

    def on_llm_answer(self, result, frontiers, drive_meanwhile, asked_at_step):
        ok = result is not None and result.success
        if drive_meanwhile and self.drive_ask_step == asked_at_step:
            self.drive_ask_step = None
        if asked_at_step == self.given_up_step:
            self.get_logger().info(f"dropping the LLM answer to step {asked_at_step}, which came too late")
            return
        if self.phase in (DONE,) or self.outcome_on_arrival is not None:
            return  # already heading home; drop the answer
        if asked_at_step != self.step or self.phase not in (ASKING, DRIVING):
            self.get_logger().info(f"dropping stale LLM answer from step {asked_at_step}")
            return
        # ASK_DRIVE whose drive ended first (reached, failed or timed out): the robot has waited for this answer
        waited = drive_meanwhile and self.phase == ASKING
        ranking = list(result.ranking) if ok else []
        if not ranking or not 0 <= ranking[0] < len(frontiers):
            self.get_logger().warning("LLM gave no usable ranking, following the planner")
            if waited:
                self.phase = IDLE  # the drive toward the planner's frontier is over: decide again
            elif not drive_meanwhile:
                self.follow_planner()
            return
        best = frontiers[ranking[0]]
        target = (best.centroid.x, best.centroid.y)
        if waited and any(math.dist(target, b) < self.blacklist_radius_m for b in self.blacklist):
            self.phase = IDLE  # the LLM agrees with the planner, whose frontier is reached: decide again
            return
        if drive_meanwhile and not waited:
            if self.current_target is not None and math.dist(target, self.current_target) < self.blacklist_radius_m:
                return  # LLM agrees with the planner
            self.get_logger().info("LLM disagrees with the planner: re-targeting")
        self.navigate(target)

    def give_up_llm_answer(self):
        """No answer after twice max_llm_latency_s: act as for an unusable one and ignore it if it comes."""
        self.get_logger().warning(f"no LLM answer after {2 * self.max_llm_latency_s:.0f} s, following the planner")
        self.given_up_step = self.step
        if self.drive_ask_step == self.step:  # ASK_DRIVE: the drive toward the planner's frontier is over
            self.drive_ask_step = None
            self.phase = IDLE
        else:
            self.follow_planner()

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
        self.nav_started = self.now_s()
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
            self.dock_failures += 1
            if self.dock_failures >= self.max_dock_tries:
                self.get_logger().error(f"failed to reach the dock {self.dock_failures} times: giving up")
                return self.finish(Outcome.TIMEOUT)
            self.get_logger().warning(f"failed to reach the dock, retrying ({self.dock_failures})")
            return self.navigate(self.dock)
        if self.current_target is not None:  # reached or failed: never pick it again
            self.blacklist.append(self.current_target)
        self.current_target = None
        if self.drive_ask_step == self.step:  # ASK_DRIVE got there before the answer: wait for it, as sim2d
            self.phase = ASKING
            return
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