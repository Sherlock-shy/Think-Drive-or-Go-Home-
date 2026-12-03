"""battery_node: the shared battery (core/battery.py) driven by the simulated robot.

Owner: Jiayi.

Drains on: distance driven (/odom), idle power (wall-clock in sim time), and
/tdgh/energy_events (LLM answers: the energy llm_node reports for each, or
llm_call_wh when it reports 0, as the stub does; 0 Wh in 0 s means no query was
sent and costs nothing). Every second it asks /tdgh/compute_path for
the path to the dock to fill energy_to_dock_wh. Publishes /tdgh/battery
(tdgh_interfaces/BatteryStatus) and /battery_state (sensor_msgs/BatteryState,
so standard tools can show it).
"""
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from nav_msgs.srv import GetPlan
from sensor_msgs.msg import BatteryState
from tf2_ros import Buffer, TransformListener

from core.battery import Battery, BatteryParams
from tdgh_interfaces.msg import BatteryStatus, EnergyEvent
from tdgh_ros import common, fallbacks


def make_battery(params: BatteryParams, logger):
    b = Battery(params)
    try:  # probe every method on a throwaway copy
        probe = Battery(params)
        _ = probe.fraction
        probe.drain_drive(0.0)
        probe.drain_idle(0.0)
        probe.energy_for_distance(0.0)
        return b
    except NotImplementedError:
        logger.warning("core Battery not implemented yet, using linear placeholder")
        return fallbacks.SimpleBattery(params.capacity_wh, params.drive_wh_per_m,
                                       params.idle_w, params.llm_call_wh)


class BatteryNode(Node):
    def __init__(self):
        super().__init__("battery_node")
        p = BatteryParams(
            capacity_wh=self.declare_parameter("capacity_wh", 20.0).value,
            drive_wh_per_m=self.declare_parameter("drive_wh_per_m", 0.5).value,
            idle_w=self.declare_parameter("idle_w", 5.0).value,
            llm_call_wh=self.declare_parameter("llm_call_wh", 0.0032).value,  # see tdgh.yaml
        )
        self.dock = (self.declare_parameter("dock_x", 0.0).value,
                     self.declare_parameter("dock_y", 0.0).value)
        # no A* path to the dock: assume the route is this many times the straight-line distance
        self.unreachable_dock_factor = self.declare_parameter("unreachable_dock_factor", 1.5).value
        self.moving_speed_mps = self.declare_parameter("moving_speed_mps", 0.02).value  # slower = idle
        self.battery = make_battery(p, self.get_logger())
        self.last_xy = None
        self.last_tick = None
        self.driven_since_tick = 0.0
        self.dist_to_dock = math.nan
        self.tf_buffer = Buffer()
        TransformListener(self.tf_buffer, self)
        self.path_client = self.create_client(GetPlan, common.COMPUTE_PATH)
        self.path_pending = False

        self.status_pub = self.create_publisher(BatteryStatus, common.BATTERY, 10)
        self.state_pub = self.create_publisher(BatteryState, common.BATTERY_STATE, 10)
        self.create_subscription(Odometry, common.ODOM, self.on_odom, 20)
        self.create_subscription(EnergyEvent, common.ENERGY_EVENTS, self.on_energy, 10)
        self.create_timer(0.5, self.tick)
        self.create_timer(1.0, self.request_dock_path)

    def on_odom(self, msg):
        xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        if self.last_xy is not None:
            step = math.hypot(xy[0] - self.last_xy[0], xy[1] - self.last_xy[1])
            self.battery.drain_drive(step)
            self.driven_since_tick += step
        self.last_xy = xy

    def on_energy(self, msg: EnergyEvent):
        if msg.source != EnergyEvent.SOURCE_LLM:
            self.get_logger().warning(f"ignoring energy event from unknown source '{msg.source}'")
            return
        try:  # the energy llm_node reported for the answer; 0 means llm_call_wh, 0 in 0 s no query
            fallbacks.charge_llm_answer(self.battery, msg.energy_wh, msg.duration_s)
        except ValueError as exc:
            self.get_logger().warning(f"{exc}: charging llm_call_wh instead")
            self.battery.drain_llm_call()

    def request_dock_path(self):
        if self.path_pending or not self.path_client.service_is_ready():
            return
        req = GetPlan.Request()  # empty start frame = from the robot's current pose
        req.goal = PoseStamped()
        req.goal.header.frame_id = common.MAP_FRAME
        req.goal.pose.position.x, req.goal.pose.position.y = self.dock
        req.goal.pose.orientation.w = 1.0
        self.path_pending = True
        self.path_client.call_async(req).add_done_callback(self.on_dock_path)

    def on_dock_path(self, fut):
        self.path_pending = False
        try:
            resp = fut.result()
        except Exception as exc:
            self.get_logger().warning(f"compute_path failed: {exc!r}", throttle_duration_sec=5.0)
            resp = None
        poses = resp.plan.poses if resp else []
        if poses:
            pts = [(q.pose.position.x, q.pose.position.y) for q in poses]
            self.dist_to_dock = fallbacks.polyline_length(pts)
        else:  # the old distance is out of date once the robot has moved
            self.dist_to_dock = self.fallback_dock_distance()

    def fallback_dock_distance(self) -> float:
        p = common.lookup_robot_xy(self.tf_buffer)
        if p is None:
            return math.nan
        return self.unreachable_dock_factor * math.hypot(p[0] - self.dock[0], p[1] - self.dock[1])

    def tick(self):
        now = self.get_clock().now()
        if self.last_tick is not None:
            dt = (now - self.last_tick).nanoseconds * 1e-9
            if self.driven_since_tick <= self.moving_speed_mps * dt:  # standing still
                self.battery.drain_idle(dt)
        self.driven_since_tick = 0.0
        self.last_tick = now

        b = self.battery
        e_dock = b.energy_for_distance(self.dist_to_dock) if not math.isnan(self.dist_to_dock) else math.nan
        s = BatteryStatus()
        s.header.stamp = now.to_msg()
        s.capacity_wh = float(b.p.capacity_wh if hasattr(b, "p") else b.capacity_wh)
        s.remaining_wh = float(max(0.0, b.remaining_wh))
        s.fraction = float(b.fraction)
        s.energy_to_dock_wh = float(e_dock)
        s.distance_to_dock_m = float(self.dist_to_dock)
        s.depleted = bool(b.depleted)
        self.status_pub.publish(s)

        bs = BatteryState(header=s.header, percentage=s.fraction, present=True,
                        power_supply_status=BatteryState.POWER_SUPPLY_STATUS_DISCHARGING)
        bs.charge = bs.capacity = math.nan
        self.state_pub.publish(bs)


def main():
    rclpy.init()
    rclpy.spin(BatteryNode())
    rclpy.shutdown()