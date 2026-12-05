"""Host-side tests for objects in the ROS layer: object_node, the frontier labels and the
mission's ambiguity feature. No ROS install needed.

The node modules are imported for real, with small stand-ins for the ROS packages they
import. The tdgh_interfaces messages are built from the .msg files, and every stand-in
message rejects fields it does not have, as a generated ROS message does, so a misspelt
field fails here too. Not a ROS middleware test: docs/ros_interfaces.md says how to check
the nodes in Gazebo.
"""
import copy
import importlib
import math
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from core.features import (ROOM_CUES, ROOM_TARGETS, TARGET_ROOM, expected_latency_s, frontier_scores,
                           relatedness, score_ambiguity, target_room_type)
from core.grid import FREE, OCCUPIED, UNKNOWN
from core.reward import Outcome
from core.semantic_map import SemanticMap, parse_objects, world_to_map
from core.types import Action, Frontier
from sim2d.config import Sim2DConfig

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "ros2_ws" / "src" / "tdgh_ros"
IFACE = ROOT / "ros2_ws" / "src" / "tdgh_interfaces"
RES = 0.05
SPAWN = (-2.0, -0.5, 0.0)


# ------------------------------------------------------------------ ROS stand-ins

class FakeMsg:
    """A message with fixed fields: unknown fields are refused, as by a generated ROS message."""
    FIELDS: dict = {}

    def __init__(self, **kwargs):
        unknown = sorted(set(kwargs) - set(self.FIELDS))
        if unknown:
            raise TypeError(f"{type(self).__name__} has no field {unknown}")
        for name, default in self.FIELDS.items():
            if name in kwargs:
                value = kwargs[name]
            elif isinstance(default, type) or callable(default):
                value = default()
            else:
                value = copy.copy(default)
            setattr(self, name, value)

    def __setattr__(self, name, value):
        if name not in self.FIELDS:
            raise AttributeError(f"{type(self).__name__} has no field {name!r}")
        object.__setattr__(self, name, value)

    def __eq__(self, other):  # field by field, as generated messages compare
        return type(other) is type(self) and all(getattr(self, f) == getattr(other, f) for f in self.FIELDS)


def msg(type_name, /, **fields):
    return type(type_name, (FakeMsg,), {"FIELDS": fields})


Header = msg("Header", stamp=None, frame_id="")
Point = msg("Point", x=0.0, y=0.0, z=0.0)
Quaternion = msg("Quaternion", x=0.0, y=0.0, z=0.0, w=1.0)
Pose = msg("Pose", position=Point, orientation=Quaternion)
Vector3 = msg("Vector3", x=0.0, y=0.0, z=0.0)
ColorRGBA = msg("ColorRGBA", r=0.0, g=0.0, b=0.0, a=0.0)
Bool = msg("Bool", data=False)
String = msg("String", data="")
Marker = msg("Marker", header=Header, ns="", id=0, type=0, action=0, pose=Pose, scale=Vector3,
             color=ColorRGBA, lifetime=None, frame_locked=False, points=list, colors=list, text="")
Marker.SPHERE, Marker.TEXT_VIEW_FACING, Marker.ADD, Marker.DELETEALL = 2, 9, 0, 3
MarkerArray = msg("MarkerArray", markers=list)
PoseStamped = msg("PoseStamped", header=Header, pose=Pose)
GetPlanRequest = msg("GetPlan_Request", start=PoseStamped, goal=PoseStamped, tolerance=0.0)
BatteryState = msg("BatteryState", header=Header, voltage=0.0, temperature=0.0, current=0.0, charge=0.0,
                   capacity=0.0, design_capacity=0.0, percentage=0.0, power_supply_status=0,
                   power_supply_health=0, power_supply_technology=0, present=False, cell_voltage=list,
                   cell_temperature=list, location="", serial_number="")
BatteryState.POWER_SUPPLY_STATUS_DISCHARGING = 2

PRIMITIVES = {"string": "", "bool": False, "float32": 0.0, "float64": 0.0}


def interface_msg(name, known):
    """A stand-in for tdgh_interfaces/msg/<name>, with the fields and constants of its .msg file."""
    fields, constants = {}, {}
    for line in (IFACE / "msg" / f"{name}.msg").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:  # blank or comment
            continue
        if "=" in line:  # a constant: string SOURCE_LLM="llm", uint8 ASK_WAIT=1
            kind, rest = line.split(None, 1)
            constant, value = (part.strip() for part in rest.split("=", 1))
            constants[constant] = value.strip('"') if kind == "string" else int(value)
            continue
        kind, field = line.split()[:2]
        if kind.endswith("[]"):
            fields[field] = list
        elif kind in PRIMITIVES:
            fields[field] = PRIMITIVES[kind]
        elif re.fullmatch(r"u?int\d+", kind):
            fields[field] = 0
        else:
            fields[field] = known[kind.split("/")[-1]]
    stand_in = msg(name, **fields)
    for constant, value in constants.items():
        setattr(stand_in, constant, value)
    return stand_in


class Recorder:
    """A publisher that keeps what is published and checks its type."""

    def __init__(self, msg_type):
        self.msg_type, self.sent = msg_type, []

    def publish(self, message):
        if isinstance(self.msg_type, type) and issubclass(self.msg_type, FakeMsg):
            assert isinstance(message, self.msg_type), f"published {type(message).__name__}"
        self.sent.append(message)


STRING_ARRAY = object()  # rclpy.parameter.Parameter.Type.STRING_ARRAY


class ExternalShutdownException(Exception):
    """rclpy.executors.ExternalShutdownException: spin() ends because the context was shut down."""


class FakeNode:
    """rclpy.node.Node stand-in: parameters from `params`, publishers that record."""
    params: dict = {}

    def __init__(self, name):
        self.node_name = name
        self.publishers, self.subscriptions = {}, {}
        self.logger = Mock()

    def declare_parameter(self, name, value=None):
        if name in self.params:
            value = self.params[name]
        elif value is STRING_ARRAY:  # declared without a default, as rclpy leaves it
            value = None
        return NS(value=value)

    def create_publisher(self, msg_type, topic, qos):
        self.publishers[topic] = Recorder(msg_type)
        return self.publishers[topic]

    def create_subscription(self, msg_type, topic, callback, qos):
        self.subscriptions[topic] = (msg_type, callback)
        return Mock()

    def get_logger(self):
        return self.logger

    def get_name(self):
        return self.node_name

    def create_client(self, *args, **kwargs):
        return Mock()

    def create_timer(self, *args, **kwargs):
        return Mock()

    def destroy_node(self):
        pass


def module(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


def anything(*args, **kwargs):
    return Mock()


@pytest.fixture
def ros(monkeypatch):
    """Imports tdgh_ros nodes against ROS stand-ins; ros.params are the nodes' parameters."""
    node_cls = type("Node", (FakeNode,), {"params": {}})
    known = {"Header": Header, "Point": Point}
    for name in ("Frontier", "FrontierArray", "SeenObject", "SeenObjectArray", "BatteryStatus",
                 "Decision", "EnergyEvent"):
        known[name] = interface_msg(name, known)
    action = NS(Goal=anything)
    fakes = {
        "rclpy": module("rclpy", init=anything, spin=anything, shutdown=anything, try_shutdown=anything),
        "rclpy.executors": module("rclpy.executors", ExternalShutdownException=ExternalShutdownException),
        "rclpy.node": module("rclpy.node", Node=node_cls),
        "rclpy.parameter": module("rclpy.parameter", Parameter=NS(Type=NS(STRING_ARRAY=STRING_ARRAY))),
        "rclpy.qos": module("rclpy.qos", QoSProfile=NS, DurabilityPolicy=NS(TRANSIENT_LOCAL=1),
                            ReliabilityPolicy=NS(RELIABLE=1), qos_profile_sensor_data=None),
        "rclpy.action": module("rclpy.action", ActionClient=anything),
        "rclpy.time": module("rclpy.time", Time=anything),
        "std_msgs": module("std_msgs"),
        "std_msgs.msg": module("std_msgs.msg", Bool=Bool, String=String, Header=Header),
        "geometry_msgs": module("geometry_msgs"),
        "geometry_msgs.msg": module("geometry_msgs.msg", Point=Point, Quaternion=Quaternion,
                                    PoseStamped=PoseStamped),
        "visualization_msgs": module("visualization_msgs"),
        "visualization_msgs.msg": module("visualization_msgs.msg", Marker=Marker, MarkerArray=MarkerArray),
        "nav_msgs": module("nav_msgs"),
        "nav_msgs.msg": module("nav_msgs.msg", OccupancyGrid=NS, Odometry=NS),
        "nav_msgs.srv": module("nav_msgs.srv", GetPlan=NS(Request=GetPlanRequest)),
        "nav2_msgs": module("nav2_msgs"),
        "nav2_msgs.action": module("nav2_msgs.action", FollowPath=action, NavigateToPose=action),
        "sensor_msgs": module("sensor_msgs"),
        "sensor_msgs.msg": module("sensor_msgs.msg", LaserScan=NS, BatteryState=BatteryState),
        "tf2_ros": module("tf2_ros", Buffer=anything, TransformListener=anything),
        "tdgh_interfaces": module("tdgh_interfaces"),
        "tdgh_interfaces.msg": module("tdgh_interfaces.msg", **{k: v for k, v in known.items()
                                                                if k not in ("Header", "Point")}),
        "tdgh_interfaces.action": module("tdgh_interfaces.action", RankFrontiers=action),
        "tdgh_interfaces.srv": module("tdgh_interfaces.srv", Decide=action),
    }
    for name, fake in fakes.items():
        monkeypatch.setitem(sys.modules, name, fake)
    for name in [m for m in sys.modules if m == "tdgh_ros" or m.startswith("tdgh_ros.")]:
        monkeypatch.delitem(sys.modules, name)  # import afresh, against the stand-ins
    monkeypatch.syspath_prepend(str(PKG))
    before = set(sys.modules)
    yield NS(params=node_cls.params, load=lambda name: importlib.import_module(f"tdgh_ros.{name}"),
             msg=NS(**known))
    for name in set(sys.modules) - before:  # leave no module bound to the stand-ins
        if name == "tdgh_ros" or name.startswith("tdgh_ros."):
            del sys.modules[name]


def map_msg(data, origin=(0.0, 0.0), frame="map"):
    data = np.asarray(data, dtype=np.int8)
    info = NS(resolution=RES, height=data.shape[0], width=data.shape[1],
              origin=NS(position=NS(x=origin[0], y=origin[1])))
    return NS(header=Header(frame_id=frame), info=info, data=data.ravel().tolist())


def world(x_map, y_map):
    """The world position whose map position is (x_map, y_map), for the default spawn."""
    return x_map + SPAWN[0], y_map + SPAWN[1]


def spec(name, x_map, y_map):
    return "{} {} {}".format(name, *world(x_map, y_map))


def free_at(data, *points):
    for x, y in points:
        data[int(y / RES), int(x / RES)] = FREE


# A 4 x 4 m map; positions in map metres. The laptop is another mission's target.
OBJECTS = [spec("fridge", 1.025, 0.525), spec("mug", 3.025, 1.525), spec("laptop", 0.525, 0.025),
           spec("sofa", 2.025, 3.025)]


def object_node(ros, **params):
    ros.params.update({"target_object": "mug", "world": "turtlebot3_house",
                       "objects_world": "turtlebot3_house", "spawn_x": SPAWN[0], "spawn_y": SPAWN[1],
                       "spawn_yaw": SPAWN[2], "seen_radius_m": 0.25, "objects": OBJECTS})
    ros.params.update(params)
    return ros.load("object_node").ObjectNode()


def topic(ros, name):
    return getattr(ros.load("common"), name)


# ------------------------------------------------------------------ object_node

def test_object_node_reports_what_the_slam_map_shows_and_never_the_unseen(ros):
    node = object_node(ros)
    found = node.publishers[topic(ros, "OBJECT_FOUND")].sent
    seen = node.publishers[topic(ros, "SEEN_OBJECTS")].sent
    on_map = node.subscriptions[topic(ros, "MAP")][1]

    data = np.full((80, 80), UNKNOWN)
    on_map(map_msg(data))
    assert [m.data for m in found] == [False]
    assert seen[-1].objects == []

    free_at(data, (1.025, 0.525), (0.525, 0.025))  # the fridge's spot and the laptop's
    on_map(map_msg(data))
    assert [m.data for m in found] == [False, False]
    assert [(o.name, o.position.x, o.position.y) for o in seen[-1].objects] == [
        ("fridge", pytest.approx(1.025), pytest.approx(0.525))]
    assert seen[-1].header.frame_id == "map"

    free_at(data, (3.025, 1.525))  # the target's spot
    on_map(map_msg(data))
    assert [m.data for m in found] == [False, False, True]
    assert [o.name for o in seen[-1].objects] == ["fridge"]  # the target is never a seen object
    assert any("found the target 'mug'" in c.args[0] for c in node.logger.info.call_args_list)


def test_object_node_keeps_reporting_found_once_the_map_forgets_it(ros):
    node = object_node(ros)
    on_map = node.subscriptions[topic(ros, "MAP")][1]
    data = np.full((80, 80), UNKNOWN)
    free_at(data, (3.025, 1.525))
    on_map(map_msg(data))
    on_map(map_msg(np.full((80, 80), UNKNOWN)))
    assert [m.data for m in node.publishers[topic(ros, "OBJECT_FOUND")].sent] == [True, True]


def test_object_node_warns_once_about_an_object_standing_on_an_obstacle(ros):
    node = object_node(ros)
    on_map = node.subscriptions[topic(ros, "MAP")][1]
    data = np.full((80, 80), FREE)
    data[int(3.025 / RES), int(2.025 / RES)] = OCCUPIED  # the sofa's cell
    on_map(map_msg(data))
    on_map(map_msg(data))
    warnings = [c.args[0] for c in node.logger.warning.call_args_list]
    assert len(warnings) == 1 and "'sofa'" in warnings[0] and "objects" in warnings[0]


def test_object_node_does_not_warn_when_slam_later_draws_over_a_seen_object(ros):
    node = object_node(ros)
    on_map = node.subscriptions[topic(ros, "MAP")][1]
    data = np.full((80, 80), FREE)
    on_map(map_msg(data))  # everything seen and the target found
    data[int(0.525 / RES), int(1.025 / RES)] = OCCUPIED  # the fridge's cell, redrawn as solid
    data[int(1.525 / RES), int(3.025 / RES)] = OCCUPIED  # the mug's cell
    on_map(map_msg(data))
    node.logger.warning.assert_not_called()


def test_object_node_markers_show_only_the_seen_cues_and_the_found_target(ros):
    node = object_node(ros)
    on_map = node.subscriptions[topic(ros, "MAP")][1]
    markers = node.publishers[topic(ros, "OBJECT_MARKERS")].sent
    data = np.full((80, 80), UNKNOWN)
    free_at(data, (1.025, 0.525))
    on_map(map_msg(data))
    shown = [m for m in markers[-1].markers if m.action != Marker.DELETEALL]
    assert markers[-1].markers[0].action == Marker.DELETEALL
    assert sorted(m.text for m in shown if m.type == Marker.TEXT_VIEW_FACING) == ["fridge"]
    free_at(data, (3.025, 1.525))
    on_map(map_msg(data))
    shown = [m for m in markers[-1].markers if m.action != Marker.DELETEALL]
    assert sorted(m.text for m in shown if m.type == Marker.TEXT_VIEW_FACING) == ["fridge", "mug (target)"]
    assert len({(m.ns, m.id) for m in shown}) == len(shown)  # RViz replaces markers with the same id


@pytest.mark.parametrize("params, match", [
    ({"target_object": "kettle"}, "'kettle' is not in the object list"),
    ({"target_object": "chair"}, "unknown target object"),
    ({"objects": None}, "'mug' is not in the object list"),  # no objects parameter at all
    ({"objects": ["fridge 1.0"]}, "name x y"),
    ({"world": "turtlebot3_world"}, "labels 'turtlebot3_house', not the world 'turtlebot3_world'")])
def test_object_node_refuses_to_start_with_a_bad_object_list(ros, params, match):
    with pytest.raises(ValueError, match=match):
        object_node(ros, **params)


def test_object_node_accepts_its_world_by_name_or_by_path(ros):
    # sim.launch.py takes a world name or the absolute path of a .world file
    assert object_node(ros, world="/opt/worlds/turtlebot3_house.world").semantic.target.name == "mug"


def test_object_node_puts_objects_in_the_map_frame_of_any_spawn_pose(ros):
    # spawned at (1, 2) facing world +y: the map position (x, y) is world (1 - y, 2 + x)
    def world_at(x, y):
        return 1.0 - y, 2.0 + x
    node = object_node(ros, spawn_x=1.0, spawn_y=2.0, spawn_yaw=math.pi / 2, objects=[
        "fridge {} {}".format(*world_at(1.025, 0.525)), "mug {} {}".format(*world_at(3.025, 1.525))])
    data = np.full((80, 80), UNKNOWN)
    free_at(data, (1.025, 0.525))
    node.subscriptions[topic(ros, "MAP")][1](map_msg(data))
    [fridge] = node.publishers[topic(ros, "SEEN_OBJECTS")].sent[-1].objects
    assert (fridge.position.x, fridge.position.y) == (pytest.approx(1.025), pytest.approx(0.525))
    free_at(data, (3.025, 1.525))
    node.subscriptions[topic(ros, "MAP")][1](map_msg(data))
    assert node.publishers[topic(ros, "OBJECT_FOUND")].sent[-1].data is True


# ------------------------------------------------------------------ frontier labels

def frontier_node(ros):
    ros.params.update({"min_size": 1})
    return ros.load("frontier_node").FrontierNode()


def test_frontier_node_names_the_objects_object_node_has_seen(ros):
    objects, frontiers = object_node(ros), frontier_node(ros)
    data = np.full((80, 80), UNKNOWN)
    data[:, :30] = FREE  # mapped up to x = 1.5 m: the frontier runs along x = 1.475
    message = map_msg(data, origin=(0.0, 0.0))
    objects.subscriptions[topic(ros, "MAP")][1](message)
    seen = objects.publishers[topic(ros, "SEEN_OBJECTS")].sent[-1]
    frontiers.subscriptions[topic(ros, "SEEN_OBJECTS")][1](seen)
    frontiers.subscriptions[topic(ros, "MAP")][1](message)
    out = frontiers.publishers[topic(ros, "FRONTIERS")].sent[-1]
    assert out.frontiers and all(f.nearby_objects == ["fridge"] for f in out.frontiers)


def test_frontier_node_relabels_its_latest_frontiers_as_soon_as_new_objects_are_seen(ros):
    # object_node and frontier_node both work on each new map, so a new seen list arrives after
    # the frontiers went out; relabelling at once spares the mission a whole map period
    objects, frontiers = object_node(ros), frontier_node(ros)
    sent = frontiers.publishers[topic(ros, "FRONTIERS")].sent
    on_seen = frontiers.subscriptions[topic(ros, "SEEN_OBJECTS")][1]
    on_seen(ros.msg.SeenObjectArray(objects=[]))  # before any map: nothing to label yet
    assert sent == []
    data = np.full((80, 80), UNKNOWN)
    data[:, :30] = FREE
    message = map_msg(data)
    frontiers.subscriptions[topic(ros, "MAP")][1](message)
    assert len(sent) == 1 and all(f.nearby_objects == [] for f in sent[0].frontiers)
    objects.subscriptions[topic(ros, "MAP")][1](message)
    seen = objects.publishers[topic(ros, "SEEN_OBJECTS")].sent[-1]
    on_seen(seen)
    assert len(sent) == 2 and sent[1].header is message.header
    assert [f.centroid for f in sent[1].frontiers] == [f.centroid for f in sent[0].frontiers]
    assert all(f.nearby_objects == ["fridge"] for f in sent[1].frontiers)
    on_seen(seen)  # nothing new seen: nothing to resend
    assert len(sent) == 2


def test_frontier_node_without_object_node_publishes_frontiers_without_names(ros):
    frontiers = frontier_node(ros)
    data = np.full((80, 80), UNKNOWN)
    data[:, :30] = FREE
    frontiers.subscriptions[topic(ros, "MAP")][1](map_msg(data))
    out = frontiers.publishers[topic(ros, "FRONTIERS")].sent[-1]
    assert out.frontiers and all(f.nearby_objects == [] for f in out.frontiers)


# ------------------------------------------------------------------ mission ambiguity

def mission_node(ros, target="mug", frontiers=(), blacklist=()):
    ros.params.update({"target_object": target})
    node = ros.load("mission_node").MissionNode()
    pose = NS(transform=NS(translation=NS(x=0.0, y=0.0), rotation=NS(x=0.0, y=0.0, z=0.0, w=1.0)))
    node.tf_buffer = NS(lookup_transform=lambda *args: pose)
    node.battery = NS(fraction=0.8, energy_to_dock_wh=1.0, capacity_wh=20.0)
    node.frontiers = ros.msg.FrontierArray(frontiers=[
        ros.msg.Frontier(centroid=Point(x=x, y=y), row=int(y / RES), col=int(x / RES), size=10,
                         nearby_objects=list(names)) for x, y, names in frontiers])
    node.blacklist = list(blacklist)
    return node


@pytest.mark.parametrize("names, expected", [((["fridge"], [], []), 0.0),
                                             ((["sink"], ["sofa"], []), 1.0 - 1.0 / 3.0),
                                             (([], ["sofa"], ["bed"]), 1.0)])
def test_mission_observation_scores_ambiguity_as_sim2d_does(ros, names, expected):
    spots = [(1.0, 0.0), (0.0, 2.0), (-3.0, 0.0)]  # nearest first
    node = mission_node(ros, frontiers=[(x, y, n) for (x, y), n in zip(spots, names)])
    obs = node.build_observation()
    shown = [Frontier((0, 0), 10, list(n)) for n in names]
    assert obs.llm_score_ambiguity == pytest.approx(score_ambiguity(frontier_scores(shown, "mug")))
    assert obs.llm_score_ambiguity == pytest.approx(expected)


def test_mission_ambiguity_uses_only_the_frontiers_the_llm_would_be_shown(ros):
    # the LLM is shown the llm_top_k = 3 nearest frontiers that are not blacklisted
    near = [(1.0, 0.0, ["fridge"]), (0.0, 2.0, []), (-3.0, 0.0, []), (0.0, -4.0, []), (5.0, 0.0, ["fridge"])]
    assert mission_node(ros, frontiers=near).build_observation().llm_score_ambiguity == 0.0
    blacklisted = mission_node(ros, frontiers=near, blacklist=[(1.0, 0.0)])
    assert blacklisted.build_observation().llm_score_ambiguity == 1.0  # the fridge at 5 m is 4th
    assert blacklisted.llm_top_k == Sim2DConfig().llm_max_frontiers == 3


MEASURED_LLM = Sim2DConfig(llm_latency_base_s=0.49, llm_latency_per_frontier_s=0.095)  # cfg_real_llm.json
CAPPED = Sim2DConfig(llm_latency_max_s=8.5)  # 3 frontiers would take 9 s


@pytest.mark.parametrize("n_frontiers", [1, 2, 3, 5])
@pytest.mark.parametrize("cfg", [Sim2DConfig(), MEASURED_LLM, CAPPED],
                         ids=["final_recipe", "measured_llm", "capped"])
def test_mission_observation_expects_the_llm_latency_sim2d_expects(ros, cfg, n_frontiers):
    # sim2d: expected_latency_s over the frontiers the LLM is shown (the 3 nearest), 0 below two
    ros.params.update(llm_latency_base_s=cfg.llm_latency_base_s,
                      llm_latency_per_frontier_s=cfg.llm_latency_per_frontier_s,
                      max_llm_latency_s=cfg.llm_latency_max_s)
    spots = [(1.0, 0.0), (0.0, 2.0), (-3.0, 0.0), (0.0, -4.0), (5.0, 0.0)][:n_frontiers]
    node = mission_node(ros, frontiers=[(x, y, []) for x, y in spots])
    shown = min(n_frontiers, cfg.llm_max_frontiers)
    in_sim2d = expected_latency_s(shown, cfg.llm_latency_base_s, cfg.llm_latency_per_frontier_s,
                                  cfg.llm_latency_max_s) / cfg.llm_latency_max_s
    assert node.build_observation().expected_llm_latency == pytest.approx(in_sim2d)
    assert (in_sim2d == 0.0) == (n_frontiers < 2)


def test_mission_expected_llm_latency_counts_only_the_frontiers_the_llm_would_be_shown(ros):
    node = mission_node(ros, frontiers=[(1.0, 0.0, []), (0.0, 2.0, [])], blacklist=[(1.0, 0.0)])
    assert node.build_observation().expected_llm_latency == 0.0  # one frontier left to show: no query


def test_mission_expected_llm_latency_does_not_follow_the_answers(ros):
    # sim2d expects the same latency for the same frontiers, whatever earlier answers took
    node, m, shown = asking_mission(ros)
    expected = node.build_observation().expected_llm_latency
    node.phase = m.ASKING
    node.ask_llm(drive_meanwhile=False)
    node.on_llm_answer(answer([2, 0, 1], latency_s=25.0), shown, False, node.step)
    assert node.build_observation().expected_llm_latency == expected


def test_mission_node_and_tdgh_yaml_expect_the_llm_latency_of_sim2ds_defaults(ros):
    # the final-recipe networks were trained with sim2d's defaults; tdgh.yaml says what a
    # measured-LLM network needs instead
    cfg = Sim2DConfig()
    defaults = (cfg.llm_latency_base_s, cfg.llm_latency_per_frontier_s, cfg.llm_latency_max_s)
    node = mission_node(ros)
    assert (node.llm_latency_base_s, node.llm_latency_per_frontier_s, node.max_llm_latency_s) == defaults
    section = re.search(r"^mission_node:\n(.*?)(?=^[\w/]|\Z)", read("config", "tdgh.yaml"),
                        flags=re.M | re.S).group(1)
    names = ("llm_latency_base_s", "llm_latency_per_frontier_s", "max_llm_latency_s")
    in_yaml = tuple(float(re.search(rf"^\s+{name}:\s*(\S+)", section, flags=re.M).group(1))
                    for name in names)
    assert in_yaml == defaults


def test_mission_goes_home_when_the_target_is_found_while_the_policy_decides(ros):
    node = mission_node(ros, frontiers=[(1.0, 0.0, []), (0.0, 2.0, [])])
    node.get_clock = lambda: NS(now=lambda: NS(to_msg=lambda: None, nanoseconds=0))
    node.phase = ros.load("mission_node").DECIDING  # the /tdgh/decide call is on its way
    node.on_object_found(Bool(data=True))  # object_node: the target is seen
    assert node.current_target == node.dock and node.outcome_on_arrival == Outcome.SUCCESS
    late = NS(result=lambda: NS(action=int(Action.FOLLOW_PLANNER), q_values=[], policy="dqn"))
    node.on_decided(late, None)  # the decision that comes back after it is dropped
    assert node.current_target == node.dock


def asking_mission(ros, spots=((1.0, 0.0), (0.0, 2.0), (-3.0, 0.0))):
    """A mission_node at its first decision, with sim time in node.sim_s; returns it, the mission_node
    module and the frontiers the LLM is shown."""
    node = mission_node(ros, frontiers=[(x, y, []) for x, y in spots])
    node.sim_s = 5.0
    node.get_clock = lambda: NS(now=lambda: NS(to_msg=lambda: None, nanoseconds=int(node.sim_s * 1e9)))
    node.battery.depleted = False
    node.step = 1
    shown = [node.frontiers.frontiers[i] for i, _ in node.candidate_frontiers()[: node.llm_top_k]]
    return node, ros.load("mission_node"), shown


def answer(ranking, latency_s=0.8):
    return NS(success=True, ranking=list(ranking), latency_s=latency_s)


def ask_as_decided(node, m, drive_meanwhile):
    """What on_decided does for ASK_DRIVE (drive to the planner's frontier meanwhile) or ASK_WAIT."""
    if drive_meanwhile:
        node.navigate((1.0, 0.0))
    else:
        node.phase = m.ASKING
    node.ask_llm(drive_meanwhile=drive_meanwhile)


class Future:
    """rclpy Future stand-in: the done callbacks run once the result or an exception is set (at once
    if it is already); result() raises the exception."""

    def __init__(self):
        self.done, self.value, self.exception, self.callbacks = False, None, None, []

    def result(self):
        if self.exception is not None:
            raise self.exception
        return self.value

    def add_done_callback(self, callback):
        if self.done:
            callback(self)
        else:
            self.callbacks.append(callback)

    def set_result(self, value):
        self.done, self.value = True, value
        for callback in self.callbacks:
            callback(self)

    def set_exception(self, exception):
        self.exception = exception
        self.set_result(None)


class RankClient:
    """The /tdgh/rank_frontiers action client: llm_node is up or not; keeps the future of each goal sent."""

    def __init__(self, ready=True):
        self.ready, self.sent = ready, []

    def server_is_ready(self):
        return self.ready

    def send_goal_async(self, goal):
        self.sent.append(Future())
        return self.sent[-1]


def test_ask_drive_waits_for_the_answer_when_it_reaches_the_planners_frontier_first(ros):
    # as sim2d: drive toward the planner's frontier, wait out the rest of the latency, then go
    # where the LLM says
    node, m, shown = asking_mission(ros)
    node.navigate((1.0, 0.0))
    node.ask_llm(drive_meanwhile=True)
    node.on_goal_finished(succeeded=True, token=node.nav_token)
    assert node.phase == m.ASKING
    node.on_llm_answer(answer([2, 0, 1]), shown, True, node.step)
    assert node.phase == m.DRIVING and node.current_target == (-3.0, 0.0)


@pytest.mark.parametrize("result", [answer([0, 2, 1]), None])
def test_ask_drive_answer_for_the_frontier_already_reached_lets_the_policy_decide_again(ros, result):
    node, m, shown = asking_mission(ros)
    node.navigate((1.0, 0.0))
    node.ask_llm(drive_meanwhile=True)
    node.on_goal_finished(succeeded=True, token=node.nav_token)
    node.on_llm_answer(result, shown, True, node.step)  # None: llm_node failed
    assert node.phase == m.IDLE and node.current_target is None


def test_ask_drive_answer_while_still_driving_retargets_only_when_the_llm_disagrees(ros):
    node, m, shown = asking_mission(ros)
    node.navigate((1.0, 0.0))
    node.ask_llm(drive_meanwhile=True)
    node.on_llm_answer(answer([0, 1, 2]), shown, True, node.step)
    assert node.current_target == (1.0, 0.0)
    node.on_llm_answer(answer([1, 0, 2]), shown, True, node.step)
    assert node.phase == m.DRIVING and node.current_target == (0.0, 2.0)


@pytest.mark.parametrize("ranking", [[0, 1, 2], [1, 0, 2]])
def test_ask_drive_whose_answer_came_while_driving_lets_the_policy_decide_when_the_drive_ends(ros, ranking):
    node, m, shown = asking_mission(ros)
    node.navigate((1.0, 0.0))
    node.ask_llm(drive_meanwhile=True)
    node.on_llm_answer(answer(ranking), shown, True, node.step)  # agrees, or re-targets
    node.on_goal_finished(succeeded=True, token=node.nav_token)
    assert node.phase == m.IDLE


def test_ask_wait_lets_the_policy_decide_once_it_reaches_the_llms_frontier(ros):
    node, m, shown = asking_mission(ros)
    node.phase = m.ASKING
    node.ask_llm(drive_meanwhile=False)
    node.on_llm_answer(answer([2, 0, 1]), shown, False, node.step)
    assert node.phase == m.DRIVING and node.current_target == (-3.0, 0.0)
    node.on_goal_finished(succeeded=True, token=node.nav_token)
    assert node.phase == m.IDLE


@pytest.mark.parametrize("drive_meanwhile", [False, True])
def test_a_lost_llm_answer_does_not_leave_the_robot_waiting(ros, drive_meanwhile):
    # e.g. llm_node restarted mid-question: after twice max_llm_latency_s the robot gives up on it
    # and acts as for an unusable answer; the answer is ignored if it still comes
    node, m, shown = asking_mission(ros)
    if drive_meanwhile:
        node.navigate((1.0, 0.0))
        node.ask_llm(drive_meanwhile=True)
        node.on_goal_finished(succeeded=True, token=node.nav_token)
    else:
        node.phase = m.ASKING
        node.ask_llm(drive_meanwhile=False)
    node.sim_s += 2 * node.max_llm_latency_s - 1.0
    node.tick()
    assert node.phase == m.ASKING
    node.sim_s += 2.0
    node.tick()
    if drive_meanwhile:  # the planner's frontier is reached already: decide again
        assert node.phase == m.IDLE and node.current_target is None
    else:  # follow the planner
        assert node.phase == m.DRIVING and node.current_target == (1.0, 0.0)
    node.on_llm_answer(answer([2, 0, 1]), shown, drive_meanwhile, node.step)
    assert node.current_target != (-3.0, 0.0)


def test_an_ask_with_one_frontier_leaves_the_query_time_alone(ros):
    # with fewer than two frontiers no query is sent (llm_node answers at once with 0 s), so sim2d
    # does not restart the time since the last query
    node, m, shown = asking_mission(ros, spots=[(1.0, 0.0)])
    node.phase = m.ASKING
    node.ask_llm(drive_meanwhile=False)
    node.on_llm_answer(answer([0], latency_s=0.0), shown, False, node.step)
    assert node.last_query_t is None
    assert node.current_target == (1.0, 0.0)


def test_an_llm_answer_comes_back_through_the_rank_frontiers_action(ros):
    node, m, _ = asking_mission(ros)
    node.rank_client = RankClient()
    ask_as_decided(node, m, drive_meanwhile=False)
    [accepted] = node.rank_client.sent
    result = Future()
    accepted.set_result(NS(accepted=True, get_result_async=lambda: result))
    assert node.phase == m.ASKING  # llm_node took the question; the answer is still on its way
    result.set_result(NS(status=4, result=answer([2, 0, 1])))
    assert node.phase == m.DRIVING and node.current_target == (-3.0, 0.0)


@pytest.mark.parametrize("drive_meanwhile", [False, True])
def test_without_llm_node_the_robot_follows_the_planner_and_asks_nothing(ros, drive_meanwhile):
    node, m, _ = asking_mission(ros)
    node.rank_client = RankClient(ready=False)
    ask_as_decided(node, m, drive_meanwhile)
    assert node.rank_client.sent == [] and node.last_query_t is None and node.ask_sent_s is None
    assert node.phase == m.DRIVING and node.current_target == (1.0, 0.0)  # the planner's frontier
    node.on_goal_finished(succeeded=True, token=node.nav_token)
    assert node.phase == m.IDLE  # no answer to wait for: the policy decides again


@pytest.mark.parametrize("handle", [NS(accepted=False), None], ids=["rejected", "no_goal_handle"])
@pytest.mark.parametrize("drive_meanwhile", [False, True])
def test_a_question_llm_node_does_not_take_counts_as_an_unusable_answer(ros, handle, drive_meanwhile):
    node, m, _ = asking_mission(ros)
    node.rank_client = RankClient()
    ask_as_decided(node, m, drive_meanwhile)
    [accepted] = node.rank_client.sent
    accepted.set_result(handle)
    assert node.phase == m.DRIVING and node.current_target == (1.0, 0.0)  # the planner's frontier
    node.on_goal_finished(succeeded=True, token=node.nav_token)
    assert node.phase == m.IDLE  # no answer to wait for: the policy decides again


@pytest.mark.parametrize("drive_meanwhile", [False, True])
def test_an_llm_answer_that_comes_once_the_robot_heads_home_is_dropped(ros, drive_meanwhile):
    node, m, shown = asking_mission(ros)
    ask_as_decided(node, m, drive_meanwhile)
    node.on_object_found(Bool(data=True))  # the target is seen while the LLM thinks
    node.on_llm_answer(answer([2, 0, 1]), shown, drive_meanwhile, node.step)
    assert node.phase == m.DRIVING and node.current_target == node.dock
    assert node.outcome_on_arrival == Outcome.SUCCESS


def test_an_llm_answer_to_an_older_question_is_dropped(ros):
    # two questions in a row go unanswered (llm_node restarted, say); then the first answer comes
    node, m, shown = asking_mission(ros)
    first = node.step
    ask_as_decided(node, m, drive_meanwhile=False)
    node.sim_s += 2 * node.max_llm_latency_s + 1.0
    node.tick()  # given up on: follow the planner
    node.on_goal_finished(succeeded=True, token=node.nav_token)
    node.step += 1  # the next decision asks again (on_decided counts the steps)
    ask_as_decided(node, m, drive_meanwhile=False)
    node.sim_s += 2 * node.max_llm_latency_s + 1.0
    node.tick()  # given up on as well
    assert node.phase == m.DRIVING and node.current_target == (0.0, 2.0)
    node.on_llm_answer(answer([2, 0, 1]), shown, False, first)
    assert node.phase == m.DRIVING and node.current_target == (0.0, 2.0)
    assert "stale" in str(node.get_logger().info.call_args)


UNUSABLE = {"llm_node_failed": None, "unsuccessful": NS(success=False, ranking=[2, 0, 1], latency_s=0.8),
            "empty_ranking": answer([]), "index_out_of_range": answer([3, 0, 1]),
            "negative_index": answer([-1, 0, 1])}


@pytest.mark.parametrize("result", UNUSABLE.values(), ids=UNUSABLE.keys())
@pytest.mark.parametrize("mode", ["ask_wait", "ask_drive", "ask_drive_arrived_first"])
def test_an_unusable_llm_answer_leaves_the_robot_with_the_planner(ros, mode, result):
    node, m, shown = asking_mission(ros)
    drive_meanwhile = mode != "ask_wait"
    ask_as_decided(node, m, drive_meanwhile)
    if mode == "ask_drive_arrived_first":  # the robot waits for the answer where the drive ended
        node.on_goal_finished(succeeded=True, token=node.nav_token)
    node.on_llm_answer(result, shown, drive_meanwhile, node.step)
    if mode == "ask_drive_arrived_first":  # the planner's frontier is reached already: decide again
        assert node.phase == m.IDLE and node.current_target is None
    else:  # drive to the planner's frontier (ASK_WAIT), or keep driving there (ASK_DRIVE)
        assert node.phase == m.DRIVING and node.current_target == (1.0, 0.0)
        node.on_goal_finished(succeeded=True, token=node.nav_token)
        assert node.phase == m.IDLE


def test_mission_node_refuses_a_target_sim2d_never_trains_on(ros):
    with pytest.raises(ValueError, match="unknown target object 'chair'"):
        mission_node(ros, target="chair")


# ------------------------------------------------------------------ the house's object list

def read(*parts):
    return PKG.joinpath(*parts).read_text(encoding="utf-8")


def launch_default(text, argument):
    match = re.search(rf'DeclareLaunchArgument\("{argument}", default_value="([^"]*)"', text)
    assert match, f"no {argument} launch argument"
    return match.group(1)


def house_objects():
    """The object list in tdgh.yaml, and the spawn pose the launch files give object_node."""
    section = re.search(r"^object_node:\n(.*?)(?=^[\w/]|\Z)", read("config", "tdgh.yaml"), flags=re.M | re.S)
    assert section, "object_node has no section in tdgh.yaml"
    specs = re.findall(r'^\s+- "([^"]+)"', section.group(1), flags=re.M)
    yaw = float(re.search(r"^\s+spawn_yaw:\s*(\S+)", section.group(1), flags=re.M).group(1))
    launch = read("launch", "tdgh_nodes.launch.py")
    return parse_objects(specs), (float(launch_default(launch, "x_pose")),
                                  float(launch_default(launch, "y_pose")), yaw)


def test_every_target_in_the_house_gives_a_mission_with_clear_evidence_for_its_room():
    objects, spawn = house_objects()
    targets = [name for name, _, _ in objects if name in TARGET_ROOM]
    # one target in every room type: six missions, each with its target in a room of its own type
    assert sorted(target_room_type(t) for t in targets) == sorted(ROOM_TARGETS)
    for target in targets:
        sm = SemanticMap.from_world(objects, target, spawn)
        # somewhere in the house a cue points to the target's room and to no other room
        assert max(relatedness(c.name, target) for c in sm.cues) == 1.0, target
    cue_names = {name for name, _, _ in objects} - set(targets)
    assert cue_names <= {c for cs in ROOM_CUES.values() for c in cs}


def test_the_house_objects_stand_apart_and_inside_the_house():
    objects, spawn = house_objects()
    points = [world_to_map(x, y, spawn) for _, x, y in objects]
    for i, a in enumerate(points):
        for b in points[i + 1:]:
            assert math.dist(a, b) >= 0.5  # one object per spot, as in sim2d's cells
    xs, ys = [x for _, x, _ in objects], [y for _, _, y in objects]
    assert -7.5 < min(xs) and max(xs) < 7.5 and -5.3 < min(ys) and max(ys) < 5.3  # turtlebot3_house walls


def test_the_spawn_pose_and_the_target_agree_across_launch_files_and_nodes():
    launch, sim = read("launch", "tdgh_nodes.launch.py"), read("launch", "sim.launch.py")
    objects_node, mission = read("tdgh_ros", "object_node.py"), read("tdgh_ros", "mission_node.py")
    for argument, parameter in (("x_pose", "spawn_x"), ("y_pose", "spawn_y")):
        assert launch_default(launch, argument) == launch_default(sim, argument)
        assert f'dp("{parameter}", {launch_default(launch, argument)})' in objects_node  # for ros2 run
    world = launch_default(launch, "world")
    assert world == launch_default(sim, "world")
    assert re.search(rf"^\s+objects_world:\s*{world}\b", read("config", "tdgh.yaml"), flags=re.M)
    target = launch_default(launch, "target_object")
    for node in (objects_node, mission):
        assert f'dp("target_object", "{target}")' in node
    objects, spawn = house_objects()
    SemanticMap.from_world(objects, target, spawn)  # the default mission can run


def test_object_node_is_installed_and_launched_with_the_missions_target():
    setup, launch = read("setup.py"), read("launch", "tdgh_nodes.launch.py")
    assert '"object_node"' in setup
    call = re.search(r'node\("object_node", \{(.*?)\}\)', launch, flags=re.S)
    assert call, "tdgh_nodes.launch.py does not start object_node"
    for param in ('"target_object": lc("target_object")', '"world": lc("world")', '"spawn_x"', '"spawn_y"'):
        assert param in call.group(1)
def test_split_frontiers_keep_nearest_object_label(ros):
    objects = object_node(ros)
    frontiers = frontier_node(ros)

    ros.params.update({
        "connectivity": 8,
        "max_span_m": 1.0,
    })
    frontiers = ros.load("frontier_node").FrontierNode()

    data = np.full((80, 80), UNKNOWN)
    data[:, :30] = FREE
    message = map_msg(data, origin=(0.0, 0.0))

    objects.subscriptions[topic(ros, "MAP")][1](message)
    seen = objects.publishers[
        topic(ros, "SEEN_OBJECTS")
    ].sent[-1]

    frontiers.subscriptions[
        topic(ros, "SEEN_OBJECTS")
    ][1](seen)
    frontiers.subscriptions[
        topic(ros, "MAP")
    ][1](message)

    out = frontiers.publishers[
        topic(ros, "FRONTIERS")
    ].sent[-1]

    assert len(out.frontiers) > 1
    labelled = [
        f for f in out.frontiers
        if "fridge" in f.nearby_objects
    ]
    assert len(labelled) == 1
    assert any(
        not f.nearby_objects
        for f in out.frontiers
    )


def test_split_frontiers_relabel_without_moving(ros):
    objects = object_node(ros)
    ros.params.update({
        "min_size": 1,
        "connectivity": 8,
        "max_span_m": 1.0,
    })
    frontiers = ros.load("frontier_node").FrontierNode()

    sent = frontiers.publishers[
        topic(ros, "FRONTIERS")
    ].sent

    data = np.full((80, 80), UNKNOWN)
    data[:, :30] = FREE
    message = map_msg(data, origin=(0.0, 0.0))

    frontiers.subscriptions[
        topic(ros, "MAP")
    ][1](message)

    assert len(sent) == 1
    assert len(sent[0].frontiers) > 1
    assert all(
        not f.nearby_objects
        for f in sent[0].frontiers
    )

    objects.subscriptions[topic(ros, "MAP")][1](message)
    seen = objects.publishers[
        topic(ros, "SEEN_OBJECTS")
    ].sent[-1]

    frontiers.subscriptions[
        topic(ros, "SEEN_OBJECTS")
    ][1](seen)

    assert len(sent) == 2
    assert [
        f.centroid for f in sent[1].frontiers
    ] == [
        f.centroid for f in sent[0].frontiers
    ]

    assert sum(
        "fridge" in f.nearby_objects
        for f in sent[1].frontiers
    ) == 1


def test_the_nodes_agree_on_a_map_that_is_not_square_and_does_not_start_at_zero(ros):
    # a SLAM map is never square and its origin is never (0, 0): 40 rows x 160 columns from (-1.3, 2.1)
    origin = (-1.3, 2.1)
    data = np.full((40, 160), UNKNOWN)
    data[:, 20:140] = FREE  # two frontiers: column 20 and column 139
    fridge = (origin[0] + 30.5 * RES, origin[1] + 10.5 * RES)  # the centre of cell (10, 30)
    objects = object_node(ros, objects=[spec("fridge", *fridge), spec("mug", 50.0, 50.0)])
    frontiers = frontier_node(ros)
    message = map_msg(data, origin=origin)
    objects.subscriptions[topic(ros, "MAP")][1](message)
    seen = objects.publishers[topic(ros, "SEEN_OBJECTS")].sent[-1]
    assert [(o.name, o.position.x, o.position.y) for o in seen.objects] == [
        ("fridge", pytest.approx(fridge[0]), pytest.approx(fridge[1]))]
    frontiers.subscriptions[topic(ros, "SEEN_OBJECTS")][1](seen)
    frontiers.subscriptions[topic(ros, "MAP")][1](message)
    out = sorted(frontiers.publishers[topic(ros, "FRONTIERS")].sent[-1].frontiers, key=lambda f: f.col)
    assert [(f.col, f.size) for f in out] == [(20, 40), (139, 40)]
    for f in out:
        assert data[f.row, f.col] == FREE
        assert (f.centroid.x, f.centroid.y) == (pytest.approx(origin[0] + (f.col + 0.5) * RES),
                                                pytest.approx(origin[1] + (f.row + 0.5) * RES))
    # the fridge is 0.5 m from the left frontier and 5.4 m from the right one
    assert [list(f.nearby_objects) for f in out] == [["fridge"], []]
