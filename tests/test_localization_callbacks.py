"""Host-side callback tests; not a ROS middleware integration test."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from core.grid import OccupancyGrid
from core.particle_filter import ParticleFilter


ROOT = Path(__file__).resolve().parents[1]
NODE_FILE = (
    ROOT / "ros2_ws/src/tdgh_ros/tdgh_ros/localization_node.py"
)


def make_pose():
    return NS(position=NS(x=0.0, y=0.0), orientation=None)


def make_pose_message():
    return NS(
        header=NS(stamp=None, frame_id=""),
        pose=NS(pose=make_pose(), covariance=[0.0] * 36),
    )


@pytest.fixture
def node():
    # Execute the actual class definition without importing ROS libraries.
    tree = ast.parse(NODE_FILE.read_text(encoding="utf-8"))
    definition = next(
        item for item in tree.body
        if isinstance(item, ast.ClassDef)
        and item.name == "LocalizationNode"
    )
    module = ast.Module(body=[definition], type_ignores=[])
    common = NS(
        MAP_FRAME="map",
        grid_from_msg=lambda msg: (
            np.asarray(msg.data).reshape(msg.height, msg.width),
            msg.resolution,
            msg.origin,
        ),
        quat_from_yaw=lambda yaw: NS(
            x=0.0, y=0.0,
            z=math.sin(yaw / 2), w=math.cos(yaw / 2),
        ),
    )
    namespace = {
        "Node": object,
        "Odometry": NS,
        "LaserScan": NS,
        "np": np,
        "math": math,
        "CoreGrid": OccupancyGrid,
        "ParticleFilter": ParticleFilter,
        "common": common,
        "Pose": make_pose,
        "PoseWithCovarianceStamped": make_pose_message,
        "PoseArray": lambda header: NS(header=header, poses=[]),
    }
    exec(compile(module, str(NODE_FILE), "exec"), namespace)
    cls = namespace["LocalizationNode"]
    obj = cls.__new__(cls)
    obj.pf = None
    obj.pf_ready = True
    obj.n_particles = 20
    obj.random_injection = False
    obj.last_odom = (1.0, 2.0, 0.0)
    obj.pose_pub = Mock()
    obj.particles_pub = Mock()
    logger = Mock()
    obj.get_logger = lambda: logger

    obj.set_map_period_s = 5.0
    obj._last_set_map = None

    clock_ticks = iter(range(0, 6000, 6))
    obj.get_clock = lambda: NS(
        now=lambda: NS(
            nanoseconds=next(clock_ticks) * 10**9
        )
    )

    return obj


def map_message(origin=(10.0, -5.0), walls=True):
    data = np.zeros((8, 8), dtype=int)
    if walls:
        data[0, :] = data[-1, :] = 100
        data[:, 0] = data[:, -1] = 100
    return NS(
        data=data.ravel(), height=8, width=8,
        resolution=1.0, origin=origin,
    )


def scan_message(max_range=10.0):
    return NS(
        ranges=[], angle_min=0.0, angle_increment=0.1,
        range_max=max_range, header=NS(stamp=123),
    )


def initialize(node):
    node.on_map(map_message())
    node.pf.particles[:] = [2.5, 2.5, 0.0]
    return node.pf


def test_invalid_initial_map_can_be_followed_by_valid_map(node):
    node.on_map(map_message(walls=False))
    assert node.pf is None
    assert node.pf_ready
    node.get_logger().warning.assert_called()

    node.on_map(map_message())
    assert isinstance(node.pf, ParticleFilter)
    assert node.last_odom is None


def test_map_update_preserves_filter_and_world_positions(node):
    pf = initialize(node)
    before = pf.get_particles_world()
    node.on_map(map_message(origin=(9.0, -6.0)))

    assert node.pf is pf
    assert isinstance(pf.grid, np.ndarray)
    np.testing.assert_allclose(pf.origin, [9.0, -6.0])
    np.testing.assert_allclose(pf.get_particles_world(), before)


def test_rejected_map_update_keeps_previous_filter_usable(node):
    pf = initialize(node)
    before = pf.get_particles_world()
    node.on_map(map_message(origin=(100.0, 100.0)))

    assert node.pf is pf
    np.testing.assert_allclose(pf.origin, [10.0, -5.0])
    np.testing.assert_allclose(pf.get_particles_world(), before)
    node.get_logger().warning.assert_called()
    node.on_scan(scan_message())
    node.pose_pub.publish.assert_called_once()


def test_scan_sets_range_and_publishes_world_particles(node):
    pf = initialize(node)
    node.on_scan(scan_message(max_range=7.0))

    assert pf.max_range == 7.0
    node.pose_pub.publish.assert_called_once()
    node.particles_pub.publish.assert_called_once()
    output = node.pose_pub.publish.call_args.args[0]
    cloud = node.particles_pub.publish.call_args.args[0]

    assert output.header.frame_id == "map"
    assert output.header.stamp == 123
    assert output.pose.pose.position.x == pytest.approx(12.5)
    assert output.pose.pose.position.y == pytest.approx(-2.5)
    assert cloud.header.frame_id == "map"
    assert len(cloud.poses) == 20
    for pose in cloud.poses:
        assert pose.position.x == pytest.approx(12.5)
        assert pose.position.y == pytest.approx(-2.5)
    np.testing.assert_allclose(pf.particles[:, 0], 2.5)


def test_failed_scan_skips_publication_but_next_scan_can_work(node):
    pf = initialize(node)
    pf.particles[:, :2] = -100.0

    node.on_scan(scan_message())

    assert node.pf_ready
    node.pose_pub.publish.assert_not_called()
    node.particles_pub.publish.assert_not_called()
    node.get_logger().warning.assert_called()

    pf.particles[:] = [2.5, 2.5, 0.0]
    node.on_scan(scan_message())
    node.pose_pub.publish.assert_called_once()
    node.particles_pub.publish.assert_called_once()


@pytest.mark.parametrize("max_range", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_scan_range_is_rejected_before_update(node, max_range):
    pf = initialize(node)
    pf.update = Mock()

    node.on_scan(scan_message(max_range))

    pf.update.assert_not_called()
    node.pose_pub.publish.assert_not_called()
    node.particles_pub.publish.assert_not_called()
    assert node.pf_ready
def test_global_reset_rejects_uninitialized_filter(node):
    response = NS(success=True, message="")

    result = node.on_reset_global(NS(), response)

    assert result is response
    assert not response.success
    assert response.message
    assert node.pf is None


def test_global_reset_calls_filter_and_clears_odometry(node):
    pf = initialize(node)
    pf.reset_global = Mock(wraps=pf.reset_global)
    node.last_odom = (1.0, 2.0, 0.0)
    response = NS(success=False, message="")

    result = node.on_reset_global(NS(), response)

    assert result is response
    assert response.success
    pf.reset_global.assert_called_once_with()
    assert node.last_odom is None
    np.testing.assert_allclose(
        pf.weights, np.full(len(pf.weights), 1.0 / len(pf.weights))
    )


def test_failed_global_reset_preserves_odometry_baseline(node):
    pf = initialize(node)
    pf.reset_global = Mock(side_effect=ValueError("reset rejected"))
    node.last_odom = (1.0, 2.0, 0.0)
    response = NS(success=True, message="")

    node.on_reset_global(NS(), response)

    assert not response.success
    assert node.last_odom == (1.0, 2.0, 0.0)
    assert node.pf_ready
    node.get_logger().warning.assert_called_once()

def test_scan_publishes_planar_covariance_in_correct_ros_axes(node):
    pf = initialize(node)
    expected = np.array([
        [0.4, 0.1, 0.02],
        [0.1, 0.3, 0.01],
        [0.02, 0.01, 0.05],
    ])
    pf.get_pose_covariance = Mock(return_value=expected.copy())

    node.on_scan(scan_message())

    node.pose_pub.publish.assert_called_once()
    output = node.pose_pub.publish.call_args.args[0]
    actual = np.asarray(output.pose.covariance).reshape(6, 6)

    planar_axes = [0, 1, 5]
    np.testing.assert_allclose(
        actual[np.ix_(planar_axes, planar_axes)], expected
    )
    fixed_axes = [2, 3, 4]
    np.testing.assert_allclose(actual[fixed_axes, :], 0.0)
    np.testing.assert_allclose(actual[:, fixed_axes], 0.0)
    pf.get_pose_covariance.assert_called_once_with()