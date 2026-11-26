"""Host-side checks for frontier status publication and mission waiting."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from core.frontier import detect_navigation_frontiers, frontier_groups
from core.grid import OccupancyGrid
from core.reward import Outcome


ROOT = Path(__file__).resolve().parents[1]
ROS_DIR = ROOT / "ros2_ws" / "src" / "tdgh_ros" / "tdgh_ros"


def load_class(filename, class_name, namespace):
    source = (ROS_DIR / filename).read_text(encoding="utf-8")
    tree = ast.parse(source)
    cls = next(
        item for item in tree.body
        if isinstance(item, ast.ClassDef) and item.name == class_name
    )
    future = ast.ImportFrom(
        module="__future__",
        names=[ast.alias(name="annotations")],
        level=0,
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, cls], type_ignores=[])
    )
    exec(compile(module, str(ROS_DIR / filename), "exec"), namespace)
    return namespace[class_name]


@pytest.mark.parametrize(
    "kind, expected_raw, expected_targets",
    [
        ("known", 0, 0),
        ("narrow", 2, 0),
        ("wide", 1, 1),
    ],
)
def test_frontier_callback_publishes_matching_status(
    kind, expected_raw, expected_targets
):
    if kind == "known":
        data = np.zeros((21, 21), dtype=int)
    elif kind == "narrow":
        data = np.full((21, 21), -1, dtype=int)
        data[:, 9:12] = 0
    else:
        data = np.zeros((21, 21), dtype=int)
        data[:, 15:] = -1

    namespace = {
        "Node": object,
        "CoreGrid": OccupancyGrid,
        "frontier_groups": frontier_groups,
        "FrontierArray": lambda: NS(
            header=None,
            frontiers=[],
            raw_frontier_count=0,
            detection_valid=False,
        ),
        "FrontierMsg": lambda **kwargs: NS(**kwargs),
        "Point": lambda **kwargs: NS(**kwargs),
        "common": NS(
            grid_from_msg=lambda msg: (data, 0.1, (0.0, 0.0))
        ),
        "fallbacks": NS(
            cell_to_world=lambda cell, res, origin: (
                origin[0] + (cell[1] + 0.5) * res,
                origin[1] + (cell[0] + 0.5) * res,
            )
        ),
    }
    cls = load_class("frontier_node.py", "FrontierNode", namespace)
    node = cls.__new__(cls)
    node.min_size = 3
    node.detect = lambda grid: detect_navigation_frontiers(grid)
    node.pub = Mock()
    node.publish_markers = Mock()

    node.on_map(NS(header=NS(frame_id="map", stamp=123)))

    node.pub.publish.assert_called_once()
    out = node.pub.publish.call_args.args[0]
    assert out.detection_valid
    assert out.raw_frontier_count == expected_raw
    assert len(out.frontiers) == expected_targets
    assert out.header.stamp == 123


@pytest.fixture
def mission():
    clock = NS(value=100.0)
    namespace = {
        "Node": object,
        "Outcome": Outcome,
        "time": NS(monotonic=lambda: clock.value),
        "WAIT_INPUTS": "wait_inputs",
        "IDLE": "idle",
        "DRIVING": "driving",
        "DONE": "done",
    }
    cls = load_class("mission_node.py", "MissionNode", namespace)
    node = cls.__new__(cls)
    node.frontiers = NS(
        detection_valid=True,
        raw_frontier_count=1,
    )
    node.frontier_wait_timeout_s = 30.0
    node._frontier_wait_started = None
    node.phase = "idle"
    node.battery = NS(depleted=False)
    node.object_found = False
    node.candidate_frontiers = Mock(return_value=[])
    node.start_decision = Mock()
    node.go_home = Mock()
    node.finish = Mock()
    logger = Mock()
    node.get_logger = lambda: logger
    return node, clock


def test_existing_frontiers_with_no_target_wait(mission):
    node, clock = mission

    node.tick()
    clock.value += 1.0
    node.tick()

    node.go_home.assert_not_called()
    node.start_decision.assert_not_called()
    node.get_logger().warning.assert_called_once()


def test_confirmed_no_frontiers_returns_home(mission):
    node, _ = mission
    node.frontiers.raw_frontier_count = 0

    node.tick()

    node.go_home.assert_called_once_with(Outcome.HOME_NO_OBJECT)


def test_unknown_detection_does_not_mean_exploration_finished(mission):
    node, _ = mission
    node.frontiers.detection_valid = False
    node.frontiers.raw_frontier_count = 0

    node.tick()

    node.go_home.assert_not_called()
    assert node._frontier_wait_started is not None


def test_wait_timeout_is_reported_as_timeout(mission):
    node, clock = mission
    node.tick()
    clock.value += 30.0

    node.tick()

    node.go_home.assert_called_once_with(Outcome.TIMEOUT)


def test_new_target_resumes_decision(mission):
    node, _ = mission
    node.tick()
    node.candidate_frontiers.return_value = [(0, (1.0, 2.0))]

    node.tick()

    node.start_decision.assert_called_once()
    node.go_home.assert_not_called()
    assert node._frontier_wait_started is None


def test_battery_depletion_still_takes_priority_while_waiting(mission):
    node, _ = mission
    node.tick()
    node.battery.depleted = True

    node.tick()

    node.finish.assert_called_once_with(Outcome.BATTERY_DEAD)
    node.go_home.assert_not_called()