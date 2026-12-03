"""frontier_node: /map -> /tdgh/frontiers (+ RViz markers).

Owner: integration (Suleiman). Wraps core.frontier.detect_frontiers.
Each frontier carries the names of the objects seen near it, from object_node's
latest /tdgh/seen_objects, by sim2d's rule (core.semantic_map.label_frontiers).
Both nodes work on each new map, so when object_node reports new objects the
latest frontiers go out again at once with the new names. Without object_node
the names stay empty.
"""
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray

from core.frontier import detect_frontiers
from core.grid import OccupancyGrid as CoreGrid
from core.semantic_map import MapObject, label_frontiers
from tdgh_interfaces.msg import Frontier as FrontierMsg, FrontierArray, SeenObjectArray
from tdgh_ros import common, fallbacks


class FrontierNode(Node):
    def __init__(self):
        super().__init__("frontier_node")
        self.min_size = self.declare_parameter("min_size", 8).value  # cells: skips tiny noise frontiers
        self.connectivity = self.declare_parameter(
            "connectivity", 4
        ).value
        if self.connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        self.max_span_m = self.declare_parameter(
            "max_span_m", 0.0
        ).value
        if not 0.0 <= self.max_span_m < float("inf"):
            raise ValueError(
                "max_span_m must be finite and non-negative"
            )
        self.detect = common.CoreOrFallback(
            self.get_logger(), "detect_frontiers",
            lambda grid: detect_frontiers(
                grid, self.min_size,
                connectivity=self.connectivity,
                max_span_cells=(
                    max(1, int(round(
                        self.max_span_m / grid.resolution
                    )))
                    if self.max_span_m > 0.0 else None
                )
            ),
            lambda grid: fallbacks.detect_frontiers(grid.data, self.min_size))
        self.seen: list[MapObject] = []  # map frame, from object_node
        self.latest = None  # (header, grid, frontiers) of the last map, to relabel
        self.pub = self.create_publisher(FrontierArray, common.FRONTIERS, 10)
        self.markers = self.create_publisher(MarkerArray, common.FRONTIER_MARKERS, 10)
        self.create_subscription(OccupancyGrid, common.MAP, self.on_map, common.MAP_QOS)
        self.create_subscription(SeenObjectArray, common.SEEN_OBJECTS, self.on_seen_objects, 10)

    def on_seen_objects(self, msg: SeenObjectArray):
        seen = [MapObject(o.name, o.position.x, o.position.y) for o in msg.objects]
        if seen != self.seen:
            self.seen = seen
            if self.latest is not None:
                self.publish(*self.latest)

    def on_map(self, msg: OccupancyGrid):
        data, res, origin = common.grid_from_msg(msg)
        grid = CoreGrid(data, res, origin)
        self.latest = (msg.header, grid, self.detect(grid))
        self.publish(*self.latest)

    def publish(self, header, grid: CoreGrid, frontiers):
        res, origin = grid.resolution, grid.origin
        out = FrontierArray()
        out.header = header
        for f in label_frontiers(frontiers, grid, self.seen):
            x, y = fallbacks.cell_to_world(f.centroid, res, origin)
            out.frontiers.append(FrontierMsg(
                centroid=Point(x=x, y=y), row=int(f.centroid[0]), col=int(f.centroid[1]),
                size=int(f.size), nearby_objects=list(f.nearby_objects)))
        self.pub.publish(out)
        self.publish_markers(out)

    def publish_markers(self, arr: FrontierArray):
        ma = MarkerArray(markers=[Marker(header=arr.header, action=Marker.DELETEALL)])
        for i, f in enumerate(arr.frontiers):
            m = Marker(header=arr.header, ns="frontiers", id=i, type=Marker.SPHERE, action=Marker.ADD)
            m.pose.position = f.centroid
            m.pose.orientation.w = 1.0
            s = min(0.6, 0.1 + 0.01 * f.size)
            m.scale.x = m.scale.y = m.scale.z = s
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.5, 0.0, 0.9
            ma.markers.append(m)
        self.markers.publish(ma)


def main():
    rclpy.init()
    rclpy.spin(FrontierNode())
    rclpy.shutdown()