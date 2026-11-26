"""Test actual planner callbacks without requiring a ROS installation."""

import ast
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from core.grid import OccupancyGrid
from core.planner import astar


ROOT = Path(__file__).resolve().parents[1]
ROS_DIR = ROOT / "ros2_ws" / "src" / "tdgh_ros" / "tdgh_ros"


def pose_stamped(header=None):
    return NS(
        header=header if header is not None else NS(frame_id="map"),
        pose=NS(
            position=NS(x=0.0, y=0.0, z=0.0),
            orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
    )


@pytest.fixture
def node():
    # Load the real coordinate conversion helpers.
    helpers = runpy.run_path(str(ROS_DIR / "fallbacks.py"))
    fallbacks = NS(
        world_to_cell=helpers["world_to_cell"],
        cell_to_world=helpers["cell_to_world"],
    )

    # Execute the actual class methods with lightweight message substitutes.
    source = (ROS_DIR / "planner_node.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    class_def = next(
        item
        for item in tree.body
        if isinstance(item, ast.ClassDef) and item.name == "PlannerNode"
    )
    module = ast.Module(body=[class_def], type_ignores=[])
    namespace = {
        "Node": object,
        "CoreGrid": OccupancyGrid,
        "astar": astar,
        "fallbacks": fallbacks,
        "common": NS(MAP_FRAME="map"),
        "PoseStamped": pose_stamped,
    }
    exec(compile(module, str(ROS_DIR / "planner_node.py"), "exec"), namespace)

    cls = namespace["PlannerNode"]
    obj = cls.__new__(cls)
    obj.clearance_m = 0.2
    obj.grid = None
    obj.path_pub = Mock()
    logger = Mock()
    obj.get_logger = lambda: logger
    obj.get_clock = lambda: NS(
        now=lambda: NS(to_msg=lambda: 123)
    )
    obj.plan = obj._core_plan
    return obj


def install_corridor(node, width):
    data = np.full((15, 15), 100, dtype=int)
    left = 7 - width // 2
    data[:, left:left + width] = 0
    node.grid = (data, 0.1, (10.0, -5.0))
    return data


def request():
    start = pose_stamped()
    goal = pose_stamped()
    start.pose.position.x = 10.75
    start.pose.position.y = -4.65
    goal.pose.position.x = 10.75
    goal.pose.position.y = -3.85
    return NS(start=start, goal=goal)


def response():
    return NS(
        plan=NS(
            header=NS(frame_id="", stamp=None),
            poses=[],
        )
    )


def test_core_plan_applies_configured_clearance(node):
    install_corridor(node, width=3)
    start = (10.75, -4.65)
    goal = (10.75, -3.85)

    assert node._core_plan(start, goal) is None

    # This corridor fits only when the clearance is reduced.
    node.clearance_m = 0.05
    assert node._core_plan(start, goal) is not None


def test_service_returns_empty_path_when_corridor_is_too_narrow(node):
    install_corridor(node, width=3)
    out = response()

    result = node.on_compute_path(request(), out)

    assert result is out
    assert out.plan.header.frame_id == "map"
    assert out.plan.poses == []
    node.path_pub.publish.assert_not_called()


def test_service_publishes_world_coordinates_without_changing_map(node):
    data = install_corridor(node, width=7)
    before = data.copy()
    req = request()
    req.goal.pose.orientation = NS(x=0.0, y=0.0, z=1.0, w=0.0)
    out = response()

    node.on_compute_path(req, out)

    assert out.plan.header.frame_id == "map"
    assert out.plan.header.stamp == 123
    assert len(out.plan.poses) == 9
    first = out.plan.poses[0].pose.position
    last = out.plan.poses[-1].pose.position
    assert (first.x, first.y) == pytest.approx((10.75, -4.65))
    assert (last.x, last.y) == pytest.approx((10.75, -3.85))
    assert out.plan.poses[-1].pose.orientation is req.goal.pose.orientation
    np.testing.assert_array_equal(data, before)
    node.path_pub.publish.assert_called_once_with(out.plan)


def test_failed_request_does_not_return_previous_successful_path(node):
    install_corridor(node, width=7)
    first = response()
    node.on_compute_path(request(), first)
    assert first.plan.poses

    node.path_pub.reset_mock()
    install_corridor(node, width=3)
    second = response()
    node.on_compute_path(request(), second)

    assert second.plan.poses == []
    node.path_pub.publish.assert_not_called()