"""Host-side tests for the ROS layer: placeholder logic and the interface contract.

No ROS install needed: fallbacks.py imports only numpy and core/.
"""
import math
import pathlib
import re
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "tdgh_ros"))

from core.grid import FREE, OCCUPIED, UNKNOWN  # noqa: E402
from core.types import Action, Frontier, Observation  # noqa: E402
from tdgh_ros import fallbacks  # noqa: E402

IFACE = ROOT / "ros2_ws" / "src" / "tdgh_interfaces"


def test_cell_world_round_trip():
    res, origin = 0.05, (-3.0, -2.0)
    for cell in [(0, 0), (10, 37), (99, 1)]:
        x, y = fallbacks.cell_to_world(cell, res, origin)
        assert fallbacks.world_to_cell(x, y, res, origin) == cell


def test_detect_frontiers_finds_boundary_between_free_and_unknown():
    data = np.full((40, 40), UNKNOWN, dtype=np.int8)
    data[:, :20] = FREE
    data[:, 0] = OCCUPIED
    fs = fallbacks.detect_frontiers(data, min_size=3)
    assert fs
    for f in fs:
        r, c = f.centroid
        assert data[r, c] == FREE and c == 19  # frontier cells sit on the boundary column


def test_detect_frontiers_none_when_fully_known():
    assert fallbacks.detect_frontiers(np.zeros((20, 20), dtype=np.int8)) == []


def test_straight_path_and_length():
    pts = fallbacks.straight_path((0, 0), (3, 4))
    assert pts[0] == (0, 0) and pts[-1] == pytest.approx((3, 4))
    assert fallbacks.polyline_length(pts) == pytest.approx(5.0)


def test_simple_battery():
    b = fallbacks.SimpleBattery(capacity_wh=10, drive_wh_per_m=1, idle_w=3600, llm_call_wh=0.5)
    b.drain_drive(2)
    b.drain_idle(1)
    b.drain_llm_call()
    assert b.remaining_wh == pytest.approx(6.5)
    assert b.fraction == pytest.approx(0.65)
    assert b.energy_for_distance(3) == 3
    assert not b.depleted


def test_rank_by_size():
    fs = [Frontier((0, 0), 3), Frontier((0, 0), 10), Frontier((0, 0), 5)]
    assert fallbacks.rank_by_size(fs) == [1, 2, 0]


def _obs(battery, dock):
    return Observation(battery, dock, 0, 0, 0, 0, 0, 0)


def test_rule_policy_and_shield():
    assert fallbacks.rule_policy(_obs(0.9, 0.1)) == Action.FOLLOW_PLANNER
    assert fallbacks.rule_policy(_obs(0.2, 0.15)) == Action.RETURN_DOCK
    assert fallbacks.shield_filter(Action.ASK_WAIT, 2.0, 1.5, 1.0) == (Action.RETURN_DOCK, True)
    assert fallbacks.shield_filter(Action.ASK_WAIT, 5.0, 1.5, 1.0) == (Action.ASK_WAIT, False)
    assert fallbacks.shield_filter(Action.RETURN_DOCK, 0.1, 1.5, 1.0) == (Action.RETURN_DOCK, False)


def test_angle_spread():
    assert fallbacks.angle_spread((0, 0), (1, 0), (-1, 0)) == pytest.approx(1.0)
    assert fallbacks.angle_spread((0, 0), (1, 0), (0, 1)) == pytest.approx(0.5)
    assert fallbacks.angle_spread((0, 0), (1, 0.001), (1, -0.001)) == pytest.approx(0.0, abs=1e-3)
    assert not math.isnan(fallbacks.angle_spread((0, 0), (0, 0), (1, 1)))


def test_decision_msg_action_constants_match_core():
    text = (IFACE / "msg" / "Decision.msg").read_text()
    consts = dict(re.findall(r"^uint8 (\w+)=(\d+)", text, flags=re.M))
    assert {k: int(v) for k, v in consts.items()} == {a.name: a.value for a in Action}


def test_interface_files_listed_in_cmake():
    cmake = (IFACE / "CMakeLists.txt").read_text()
    files = [p.relative_to(IFACE).as_posix() for d in ("msg", "srv", "action") for p in (IFACE / d).iterdir()]
    assert files
    for f in files:
        assert f'"{f}"' in cmake, f"{f} missing from rosidl_generate_interfaces"


def test_launch_arguments_are_not_shadowed_by_tdgh_yaml():
    # tdgh_nodes.launch.py names its nodes but gives no namespace, so launch_ros passes a node's
    # launch-argument parameters under "/**", and a node's own section in tdgh.yaml beats "/**".
    # A parameter set in both places silently keeps the yaml value (policy:= and llm_backend:= did nothing).
    pkg = ROOT / "ros2_ws" / "src" / "tdgh_ros"
    launch = (pkg / "launch" / "tdgh_nodes.launch.py").read_text()
    config = (pkg / "config" / "tdgh.yaml").read_text()
    sim = re.search(r"^\s+sim = \{(.*?)\}", launch, flags=re.M | re.S)  # given to every node
    every_node = set(re.findall(r'"(\w+)":', sim.group(1)))
    own = {name: set(re.findall(r'"(\w+)":', body))
           for name, body in re.findall(r'node\("(\w+)", \{(.*?)\}\)', launch, flags=re.S)}
    assert every_node == {"use_sim_time"} and {"policy_node", "llm_node"} <= set(own)
    for name in re.findall(r'node\("(\w+)"', launch):
        params = every_node | own.get(name, set())
        section = re.search(rf"^{name}:\n(.*?)(?=^[\w/]|\Z)", config, flags=re.M | re.S)
        in_yaml = set(re.findall(r"^\s+(\w+):", section.group(1), flags=re.M)) if section else set()
        assert not params & in_yaml, f"{name}: {sorted(params & in_yaml)} also set in tdgh.yaml"
