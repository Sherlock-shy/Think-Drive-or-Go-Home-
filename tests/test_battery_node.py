"""Tests for battery_node: the LLM charge (each answer costs the energy llm_node reports), driving
and idle drain, the energy to drive to the dock and what it publishes.

No ROS install needed: the node is imported for real against the ROS stand-ins of
tests/test_semantic_ros.py, which build the tdgh_interfaces messages from the .msg files.
"""
import math
import re
from types import SimpleNamespace as NS

import pytest

import test_semantic_ros as stand_ins

ros = stand_ins.ros  # the fixture that imports tdgh_ros nodes against the ROS stand-ins
CAPACITY_WH, LLM_CALL_WH = 20.0, 0.0032


def battery_node(ros):
    """A battery_node and the callback it runs for each /tdgh/energy_events message."""
    ros.params.update(capacity_wh=CAPACITY_WH, drive_wh_per_m=0.5, idle_w=5.0, llm_call_wh=LLM_CALL_WH)
    energy_events = ros.load("common").ENERGY_EVENTS
    node = ros.load("battery_node").BatteryNode()
    _, on_energy = node.subscriptions[energy_events]
    return node, on_energy


def event(ros, energy_wh, source=None, duration_s=0.8):
    EnergyEvent = ros.msg.EnergyEvent
    return EnergyEvent(source=EnergyEvent.SOURCE_LLM if source is None else source,
                       energy_wh=energy_wh, duration_s=duration_s)


def test_each_llm_answer_costs_the_energy_llm_node_measured(ros):
    node, on_energy = battery_node(ros)
    on_energy(event(ros, 0.0125))
    on_energy(event(ros, 0.0031))
    assert node.battery.remaining_wh == pytest.approx(CAPACITY_WH - 0.0125 - 0.0031)


def test_an_answer_that_reports_no_energy_costs_llm_call_wh(ros):
    node, on_energy = battery_node(ros)  # the stub backend reports 0 (stub_energy_wh)
    on_energy(event(ros, 0.0))
    assert node.battery.remaining_wh == pytest.approx(CAPACITY_WH - LLM_CALL_WH)


def test_an_answer_that_sent_no_query_costs_nothing(ros):
    node, on_energy = battery_node(ros)  # fewer than two frontiers: 0 Wh in 0 s
    on_energy(event(ros, 0.0, duration_s=0.0))
    assert node.battery.remaining_wh == CAPACITY_WH


def test_an_impossible_energy_costs_llm_call_wh_and_is_logged(ros):
    node, on_energy = battery_node(ros)
    on_energy(event(ros, math.nan))
    assert node.battery.remaining_wh == pytest.approx(CAPACITY_WH - LLM_CALL_WH)
    assert "llm_call_wh" in str(node.get_logger().warning.call_args)


def test_without_tdgh_yaml_an_answer_that_reports_no_energy_costs_the_same(ros):
    config = (stand_ins.PKG / "config" / "tdgh.yaml").read_text()
    section = re.search(r"^battery_node:\n(.*?)(?=^[\w/]|\Z)", config, flags=re.M | re.S).group(1)
    in_yaml = float(re.search(r"^\s+llm_call_wh:\s*(\S+)", section, flags=re.M).group(1))
    node = ros.load("battery_node").BatteryNode()  # no parameters: the node's own defaults
    assert node.battery.p.llm_call_wh == in_yaml


def test_energy_from_another_source_is_ignored_and_logged(ros):
    node, on_energy = battery_node(ros)
    on_energy(event(ros, 0.5, source="motors"))
    assert node.battery.remaining_wh == CAPACITY_WH
    assert "motors" in str(node.get_logger().warning.call_args)


# ------------------------------------------------------------------ driving, idle, the dock and the topics

class Time:
    """rclpy.time.Time stand-in: the difference of two is a Duration with nanoseconds."""

    def __init__(self, seconds):
        self.nanoseconds = int(round(seconds * 1e9))

    def __sub__(self, other):
        return NS(nanoseconds=self.nanoseconds - other.nanoseconds)

    def to_msg(self):
        return NS(sec=self.nanoseconds // 10**9, nanosec=self.nanoseconds % 10**9)


class SimClock:
    """battery_node's clock (sim time): reads t, which the test moves on."""

    def __init__(self):
        self.t = 0.0

    def now(self):
        return Time(self.t)


class PathClient:
    """The /tdgh/compute_path client: planner_node is up or not; keeps each request and its future."""

    def __init__(self, ready=True):
        self.ready, self.calls = ready, []

    def service_is_ready(self):
        return self.ready

    def call_async(self, request):
        self.calls.append((request, stand_ins.Future()))
        return self.calls[-1][1]


def running_battery_node(ros, **params):
    """A battery_node on a sim clock; returns it, the clock and the callback it runs for /odom."""
    ros.params.update(params)
    node, _ = battery_node(ros)
    clock = SimClock()
    node.get_clock = lambda: clock
    _, on_odom = node.subscriptions[ros.load("common").ODOM]
    return node, clock, on_odom


def odom(x, y):
    return NS(pose=NS(pose=NS(position=NS(x=x, y=y))))


def robot_at(x, y):
    """A TF buffer that has the robot at (x, y) in the map."""
    pose = NS(transform=NS(translation=NS(x=x, y=y), rotation=NS(x=0.0, y=0.0, z=0.0, w=1.0)))
    return NS(lookup_transform=lambda *args: pose)


def no_tf(*args):
    raise RuntimeError("map -> base_footprint not available yet")


def plan(*points):
    """A compute_path reply with a path through the points."""
    return NS(plan=NS(poses=[NS(pose=NS(position=NS(x=x, y=y))) for x, y in points]))


def published(ros, node, topic):
    return node.publishers[getattr(ros.load("common"), topic)].sent


def test_driving_drains_the_distance_odometry_reports(ros):
    node, _, on_odom = running_battery_node(ros)
    on_odom(odom(0.0, 0.0))  # the first message only says where the robot is
    assert node.battery.remaining_wh == CAPACITY_WH
    on_odom(odom(3.0, 4.0))
    on_odom(odom(3.0, 4.0))
    assert node.battery.remaining_wh == pytest.approx(CAPACITY_WH - 0.5 * 5.0)  # 0.5 Wh/m


def test_standing_still_drains_idle_power_and_driving_does_not(ros):
    node, clock, on_odom = running_battery_node(ros)
    idle_wh = 5.0 * 36.0 / 3600.0  # 5 W for 36 s
    node.tick()  # the first tick only starts the clock
    clock.t = 36.0
    node.tick()
    assert node.battery.remaining_wh == pytest.approx(CAPACITY_WH - idle_wh)
    on_odom(odom(0.0, 0.0))
    on_odom(odom(1.0, 0.0))  # 1 m in 36 s: faster than moving_speed_mps, so driving
    clock.t = 72.0
    node.tick()
    assert node.battery.remaining_wh == pytest.approx(CAPACITY_WH - idle_wh - 0.5)
    clock.t = 108.0
    node.tick()  # standing still again
    assert node.battery.remaining_wh == pytest.approx(CAPACITY_WH - 2 * idle_wh - 0.5)


def test_each_tick_publishes_the_battery_and_the_energy_to_drive_to_the_dock(ros):
    node, clock, on_odom = running_battery_node(ros)
    on_odom(odom(0.0, 0.0))
    on_odom(odom(4.0, 0.0))  # 2 Wh
    node.dist_to_dock = 7.0
    clock.t = 12.5
    node.tick()
    [status] = published(ros, node, "BATTERY")
    assert (status.capacity_wh, status.remaining_wh, status.fraction) == pytest.approx((20.0, 18.0, 0.9))
    assert (status.distance_to_dock_m, status.energy_to_dock_wh) == pytest.approx((7.0, 3.5))
    assert status.depleted is False and status.header.stamp == clock.now().to_msg()
    [state] = published(ros, node, "BATTERY_STATE")  # sensor_msgs/BatteryState, for standard tools
    assert state.percentage == pytest.approx(0.9) and state.present and state.header == status.header
    assert state.power_supply_status == stand_ins.BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
    assert math.isnan(state.charge) and math.isnan(state.capacity)


def test_before_any_path_to_the_dock_the_energy_to_dock_is_unknown_never_zero(ros):
    node, _, _ = running_battery_node(ros)
    node.tick()
    [status] = published(ros, node, "BATTERY")
    assert math.isnan(status.energy_to_dock_wh) and math.isnan(status.distance_to_dock_m)


def test_an_empty_battery_is_published_as_depleted(ros):
    node, _, on_odom = running_battery_node(ros)
    on_odom(odom(0.0, 0.0))
    on_odom(odom(50.0, 0.0))  # 25 Wh of driving from 20 Wh
    node.tick()
    [status] = published(ros, node, "BATTERY")
    assert (status.remaining_wh, status.fraction, status.depleted) == (0.0, 0.0, True)


def test_the_path_to_the_dock_is_asked_for_from_the_robot_one_request_at_a_time(ros):
    node, _, _ = running_battery_node(ros, dock_x=1.0, dock_y=-0.5)
    node.path_client = PathClient(ready=False)
    node.request_dock_path()
    assert node.path_client.calls == []  # planner_node is not up yet
    node.path_client.ready = True
    node.request_dock_path()
    node.request_dock_path()  # the first request is still on its way
    [(request, reply)] = node.path_client.calls
    goal = request.goal
    assert goal.header.frame_id == ros.load("common").MAP_FRAME
    assert (goal.pose.position.x, goal.pose.position.y, goal.pose.orientation.w) == (1.0, -0.5, 1.0)
    assert request.start == stand_ins.PoseStamped()  # an empty start: from the robot's current pose
    reply.set_result(plan((1.0, 3.5), (1.0, -0.5)))
    node.request_dock_path()
    assert len(node.path_client.calls) == 2


def test_the_energy_to_dock_is_for_the_length_of_the_planned_path(ros):
    node, _, _ = running_battery_node(ros)
    node.path_client = PathClient()
    node.request_dock_path()
    [(_, reply)] = node.path_client.calls
    reply.set_result(plan((0.0, 0.0), (3.0, 0.0), (3.0, 4.0)))
    node.tick()
    [status] = published(ros, node, "BATTERY")
    assert (status.distance_to_dock_m, status.energy_to_dock_wh) == pytest.approx((7.0, 3.5))


NO_PATH = {"no_path": plan(), "no_reply": None, "call_failed": RuntimeError("planner_node died")}


@pytest.mark.parametrize("reply", NO_PATH.values(), ids=NO_PATH.keys())
def test_without_a_path_the_dock_is_the_straight_line_times_the_detour_factor_away(ros, reply):
    node, _, _ = running_battery_node(ros, dock_x=1.0, dock_y=0.0, unreachable_dock_factor=2.0)
    node.tf_buffer = robot_at(4.0, 4.0)  # 5 m from the dock in a straight line
    node.dist_to_dock = 3.0  # from an older path: out of date once the robot has moved
    node.path_client = PathClient()
    node.request_dock_path()
    [(_, future)] = node.path_client.calls
    if isinstance(reply, Exception):
        future.set_exception(reply)
    else:
        future.set_result(reply)
    node.tick()
    [status] = published(ros, node, "BATTERY")
    assert (status.distance_to_dock_m, status.energy_to_dock_wh) == pytest.approx((10.0, 5.0))
    logged = "compute_path failed" in str(node.get_logger().warning.call_args)
    assert logged == isinstance(reply, Exception)
    node.request_dock_path()
    assert len(node.path_client.calls) == 2  # it asks again


def test_without_a_path_or_the_robots_pose_the_energy_to_dock_is_unknown(ros):
    node, _, _ = running_battery_node(ros)
    node.tf_buffer = NS(lookup_transform=no_tf)
    node.dist_to_dock = 3.0
    node.path_client = PathClient()
    node.request_dock_path()
    [(_, future)] = node.path_client.calls
    future.set_result(plan())
    node.tick()
    [status] = published(ros, node, "BATTERY")
    assert math.isnan(status.energy_to_dock_wh) and math.isnan(status.distance_to_dock_m)
