"""frontier_node: /map -> /tdgh/frontiers (+ RViz markers).

Owner: integration (Suleiman). Wraps core.frontier.detect_frontiers.
"""
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray

from core.frontier import detect_navigation_frontiers, frontier_groups
from core.grid import OccupancyGrid as CoreGrid
from tdgh_interfaces.msg import Frontier as FrontierMsg, FrontierArray
from tdgh_ros import common, fallbacks


class FrontierNode(Node):
    def __init__(self):
        super().__init__("frontier_node")
        self.min_size = self.declare_parameter("min_size", 3).value
        self.clearance_m = float(
            self.declare_parameter("clearance_m", 0.2).value
        )
        self.max_standoff_m = float(
            self.declare_parameter("max_standoff_m", 0.6).value
        )
        self.detect = lambda grid: detect_navigation_frontiers(
            grid,
            self.min_size,
            clearance_m=self.clearance_m,
            max_standoff_m=self.max_standoff_m,
        )
        self.pub = self.create_publisher(FrontierArray, common.FRONTIERS, 10)
        self.markers = self.create_publisher(MarkerArray, common.FRONTIER_MARKERS, 10)
        self.create_subscription(OccupancyGrid, common.MAP, self.on_map, common.MAP_QOS)

    def on_map(self, msg: OccupancyGrid):
        data, res, origin = common.grid_from_msg(msg)
        frontiers = self.detect(CoreGrid(data, res, origin))

        out = FrontierArray()
        out.header = msg.header
        out.raw_frontier_count = len(
            frontier_groups(data, self.min_size)
        )
        out.detection_valid = True
        for f in frontiers:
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
