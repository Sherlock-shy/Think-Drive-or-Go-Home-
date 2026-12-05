"""planner_node: A* path service on the live SLAM map.

Owner: Kun (core/planner.py). This node only converts ROS <-> core.

Serves /tdgh/compute_path (nav_msgs/srv/GetPlan). An empty start.header.frame_id
means "from the robot's current pose". The returned nav_msgs/Path is in the
map frame; its length is what battery_node and mission_node use as the
travel distance. mission_node can also execute it via Nav2's FollowPath
(use_custom_planner:=true), so the A* path is what the robot drives.
"""
import numpy as np
from collections import deque
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from nav_msgs.srv import GetPlan
from tf2_ros import Buffer, TransformListener

from core.grid import FREE, OCCUPIED, UNKNOWN, OccupancyGrid as CoreGrid
from core.planner import astar
from tdgh_ros import common, fallbacks


def grow(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Grow every True cell into a disk."""
    h, w = mask.shape
    grown = mask.copy()
    for dr in range(-radius_cells, radius_cells + 1):
        for dc in range(-radius_cells, radius_cells + 1):
            if dr * dr + dc * dc > radius_cells ** 2 or abs(dr) >= h or abs(dc) >= w:
                continue  # outside the disk, or a shift bigger than a tiny first map
            dst = (slice(max(dr, 0), h + min(dr, 0)), slice(max(dc, 0), w + min(dc, 0)))
            src = (slice(max(-dr, 0), h + min(-dr, 0)), slice(max(-dc, 0), w + min(-dc, 0)))
            grown[dst] |= mask[src]
    return grown

def inflate_walls(data: np.ndarray, radius_cells: int) -> np.ndarray:
    "Copy of the map where free cells within radius_cells of a wall become occupied."
    out = data.copy()
    out[grow(data == OCCUPIED, radius_cells) & (data == FREE)] = OCCUPIED
    return out

def fill_gaps(data: np.ndarray, radius_cells: int) -> np.ndarray:
    """Unmapped cells close to mapped floor count as floor: the laser leaves thin gaps."""
    out = data.copy()
    out[grow(data == FREE, radius_cells) & (data == UNKNOWN)] = FREE
    return out

def free_start(inflated, raw, start, radius_cells):
    """Clear the cells around the robot, so that the path can start there. Real walls stay. """
    out = inflated.copy()
    rows, cols = np.ogrid[:out.shape[0], :out.shape[1]]
    dist2 = (rows - start[0]) ** 2 + (cols - start[1]) ** 2
    fits = dist2[inflated == FREE]
    limit = min(fits.min(), radius_cells ** 2) if fits.size else radius_cells ** 2
    out[(dist2 <= limit) & (raw != OCCUPIED)] = FREE
    return out
    
def reachable(plan, start):
    """Keep only the free cells that can be reached from start."""
    h, w = plan.shape
    out = np.full_like(plan, OCCUPIED)
    if not (0 <= start[0] < h and 0 <= start[1] < w):
        return out
    out[start] = FREE
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for nb in ((r + 1 , c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nb[0] < h and 0 <= nb[1] < w and plan[nb] == FREE and out[nb] != FREE:
                out[nb] = FREE
                queue.append(nb)
    
    return out
    
def nearest_free(plan, raw, goal, max_cells):
    """The nearest free cell to the goal, but never through a wall."""
    h, w = plan.shape
    if not (0 <= goal[0] < h and 0 <= goal[1] < w) or raw[goal] == OCCUPIED:
        return None
    seen, queue = {goal}, deque([(goal, 0)])
    while queue:
        (r, c), d = queue.popleft()
        if plan[r, c] == FREE:
            return (r, c)
        if d == max_cells:
            continue
        for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nb[0] < h and 0 <= nb[1] < w and nb not in seen and raw[nb] == FREE:
                seen.add(nb)
                queue.append((nb, d + 1))
    return None
    
class PlannerNode(Node):
    def __init__(self):
        super().__init__("planner_node")
        self.robot_radius_m = self.declare_parameter("robot_radius_m", 0.26).value
        self.gap_m = self.declare_parameter("gap_m", 0.15).value
        self.grid = None  # (data, res, origin)
        self.inflated = None  # same map with the walls grown by the robot radius
        self.tf_buffer = Buffer()
        TransformListener(self.tf_buffer, self)
        self.create_subscription(OccupancyGrid, common.MAP, self.on_map, common.MAP_QOS)
        self.path_pub = self.create_publisher(Path, common.PLANNED_PATH, 10)
        self.create_service(GetPlan, common.COMPUTE_PATH, self.on_compute_path)
        self.plan = common.CoreOrFallback(self.get_logger(), "astar", self._core_plan, self._fallback_plan)

    def on_map(self, msg):
        data, res, origin = common.grid_from_msg(msg)
        data = fill_gaps(data, int(round(self.gap_m / res)))
        self.grid = (data, res, origin)
        self.inflated = inflate_walls(data, int(np.ceil(self.robot_radius_m / res)))

    def _core_plan(self, start_xy, goal_xy):
        data, res, origin = self.grid
        s = fallbacks.world_to_cell(*start_xy, res, origin)
        goal = fallbacks.world_to_cell(*goal_xy, res, origin)
        full = int(np.ceil(self.robot_radius_m / res))
        for radius in (full, full - 1):  # 2nd try: one cell closer to the walls
            inflated = self.inflated if radius == full else inflate_walls(data, radius)
            plan = free_start(inflated, data, s, radius)
            g = nearest_free(reachable(plan, s), data, goal, 2 * radius)
            if g is not None:
                cells = astar(CoreGrid(plan, res, origin), s, g)
                return None if cells is None else [fallbacks.cell_to_world(c, res, origin) for c in cells]
        return None 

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