"""Shared helpers for the tdgh_ros nodes: topic names, QoS, core/fallback switching."""
from __future__ import annotations

import math

import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

# ---- agreed names (see docs/ros_interfaces.md). Change here, not in nodes.
MAP = "/map"
SCAN = "/scan"
ODOM = "/odom"
FRONTIERS = "/tdgh/frontiers"
FRONTIER_MARKERS = "/tdgh/frontier_markers"
COMPUTE_PATH = "/tdgh/compute_path"
PLANNED_PATH = "/tdgh/planned_path"
PF_POSE = "/tdgh/pf_pose"
PARTICLES = "/tdgh/particles"
RESET_GLOBAL = "/tdgh/reset_global"
BATTERY = "/tdgh/battery"
BATTERY_STATE = "/battery_state"
ENERGY_EVENTS = "/tdgh/energy_events"
RANK_FRONTIERS = "/tdgh/rank_frontiers"
DECIDE = "/tdgh/decide"
DECISION = "/tdgh/decision"
OBJECT_FOUND = "/tdgh/object_found"
SEEN_OBJECTS = "/tdgh/seen_objects"
OBJECT_MARKERS = "/tdgh/object_markers"
EPISODE_OUTCOME = "/tdgh/episode_outcome"

MAP_FRAME = "map"
BASE_FRAME = "base_footprint"

# /map from slam_toolbox is reliable + transient local; match it or miss the latched map.
MAP_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


class CoreOrFallback:
    """Call a core/ function; on NotImplementedError use the fallback and warn once."""

    def __init__(self, logger, name: str, core_fn, fallback_fn):
        self.logger, self.name = logger, name
        self.core_fn, self.fallback_fn = core_fn, fallback_fn
        self.using_fallback = False

    def __call__(self, *args, **kwargs):
        if not self.using_fallback:
            try:
                return self.core_fn(*args, **kwargs)
            except NotImplementedError:
                self.using_fallback = True
                self.logger.warning(f"{self.name}: core/ not implemented yet, using placeholder")
        return self.fallback_fn(*args, **kwargs)


def grid_from_msg(msg) -> tuple[np.ndarray, float, tuple[float, float]]:
    """nav_msgs/OccupancyGrid -> (data[h, w] int8, resolution, (origin_x, origin_y)).

    Row 0 is the bottom of the map (ROS convention), so cell (r, c) is at
    origin + ((c + 0.5) * res, (r + 0.5) * res). slam_toolbox origins are unrotated.
    """
    data = np.asarray(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
    o = msg.info.origin.position
    return data, float(msg.info.resolution), (float(o.x), float(o.y))


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quat_from_yaw(yaw: float):
    from geometry_msgs.msg import Quaternion
    return Quaternion(z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0))


def lookup_robot_xy(tf_buffer, frame: str = MAP_FRAME):
    """(x, y, yaw) of base_footprint in `frame`, or None if TF is not ready."""
    from rclpy.time import Time
    try:
        t = tf_buffer.lookup_transform(frame, BASE_FRAME, Time())
    except Exception:  # tf2 raises several exception types; all mean "not yet"
        return None
    tr = t.transform.translation
    return float(tr.x), float(tr.y), yaw_from_quat(t.transform.rotation)
