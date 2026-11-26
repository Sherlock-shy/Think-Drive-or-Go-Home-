"""planner_node: A* path service on the live SLAM map.

Owner: Kun (core/planner.py). This node only converts ROS <-> core.

Serves /tdgh/compute_path (nav_msgs/srv/GetPlan). An empty start.header.frame_id
means "from the robot's current pose". The returned nav_msgs/Path is in the
map frame; its length is what battery_node and mission_node use as the
travel distance. mission_node can also execute it via Nav2's FollowPath
(use_custom_planner:=true), so the A* path is what the robot drives.
"""
import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from nav_msgs.srv import GetPlan
from tf2_ros import Buffer, TransformListener

from core.grid import OccupancyGrid as CoreGrid
from core.planner import astar
from tdgh_ros import common, fallbacks


class PlannerNode(Node):
    def __init__(self):
        super().__init__("planner_node")
        self.clearance_m = float(
            self.declare_parameter("clearance_m", 0.20).value
        )
        if not math.isfinite(self.clearance_m) or self.clearance_m <= 0:
            raise ValueError("clearance_m must be positive and finite")
        self.grid = None  # (data, res, origin)
        self.tf_buffer = Buffer()
        TransformListener(self.tf_buffer, self)
        self.create_subscription(OccupancyGrid, common.MAP, self.on_map, common.MAP_QOS)
        self.path_pub = self.create_publisher(Path, common.PLANNED_PATH, 10)
        self.create_service(GetPlan, common.COMPUTE_PATH, self.on_compute_path)
        self.plan = common.CoreOrFallback(self.get_logger(), "astar", self._core_plan, self._fallback_plan)

    def on_map(self, msg):
        self.grid = common.grid_from_msg(msg)

    def _core_plan(self, start_xy, goal_xy):
        data, res, origin = self.grid
        s = fallbacks.world_to_cell(*start_xy, res, origin)
        g = fallbacks.world_to_cell(*goal_xy, res, origin)
        cells = astar(
            CoreGrid(data, res, origin),
            s,
            g,
            clearance_m=self.clearance_m,
        )
        return None if cells is None else [fallbacks.cell_to_world(c, res, origin) for c in cells]

    @staticmethod
    def _fallback_plan(start_xy, goal_xy):
        return fallbacks.straight_path(start_xy, goal_xy)

    def on_compute_path(self, req, resp):
        resp.plan.header.frame_id = common.MAP_FRAME
        resp.plan.header.stamp = self.get_clock().now().to_msg()
        if self.grid is None:
            self.get_logger().warning("compute_path: no /map yet")
            return resp
        if req.start.header.frame_id:
            start = (req.start.pose.position.x, req.start.pose.position.y)
        else:
            pose = common.lookup_robot_xy(self.tf_buffer)
            if pose is None:
                self.get_logger().warning("compute_path: no map->base_footprint TF yet")
                return resp
            start = pose[:2]
        goal = (req.goal.pose.position.x, req.goal.pose.position.y)
        points = self.plan(start, goal)
        if points is None:
            return resp  # unreachable: empty path
        for x, y in points:
            p = PoseStamped(header=resp.plan.header)
            p.pose.position.x, p.pose.position.y = float(x), float(y)
            p.pose.orientation.w = 1.0
            resp.plan.poses.append(p)
        if resp.plan.poses:  # keep the requested goal heading on the last pose
            resp.plan.poses[-1].pose.orientation = req.goal.pose.orientation
        self.path_pub.publish(resp.plan)
        return resp


def main():
    rclpy.init()
    rclpy.spin(PlannerNode())
    rclpy.shutdown()
