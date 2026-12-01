"""object_node: /map -> /tdgh/object_found, /tdgh/seen_objects (+ RViz markers).

Owner: Abdulrahman. Wraps core.semantic_map.SemanticMap.

A stand-in for an object detector. The TurtleBot3 has a 2D laser and no object
recogniser, so the objects come from a hand-made list: the `objects` parameter
in config/tdgh.yaml, "name x y" in Gazebo world metres. An object counts as seen
by sim2d's rule, applied to the robot's own SLAM map: mapped free floor within
seen_radius_m of it, with no mapped obstacle in between (core/semantic_map.py).
So the robot learns about an object only once its laser has swept the floor
beside it, and never through a wall.

On every /map update it publishes:
  /tdgh/seen_objects    the cue objects seen so far, in the map frame;
                        frontier_node puts their names on the frontiers near them
  /tdgh/object_found    true once the target has been seen; mission_node then
                        drives home and ends the episode as a SUCCESS
  /tdgh/object_markers  RViz labels for the seen objects and the found target
None of these says anything about an unseen object or where the target is.
(The log warning about a misplaced object, a set-up check for people, gives
its position.)

target_object picks this mission's target from the list (tdgh_nodes.launch.py
gives mission_node the same value). spawn_x, spawn_y and spawn_yaw are where
Gazebo spawned the robot (sim.launch.py x_pose and y_pose): the SLAM map frame
starts there. The list labels one world, objects_world, which must be the world
Gazebo runs (sim.launch.py world). A bad list, or a list for another world,
stops the node at start-up with the reason.
"""
import os

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker, MarkerArray

from core.grid import OccupancyGrid as CoreGrid
from core.semantic_map import SemanticMap, parse_objects
from tdgh_interfaces.msg import SeenObject, SeenObjectArray
from tdgh_ros import common


class ObjectNode(Node):
    def __init__(self):
        super().__init__("object_node")
        dp = self.declare_parameter
        world, labelled = dp("world", "turtlebot3_house").value, dp("objects_world", "turtlebot3_house").value
        if os.path.splitext(os.path.basename(world))[0] != labelled:
            raise ValueError(f"the objects parameter labels {labelled!r}, not the world {world!r}: "
                             "give object_node an object list for this world")
        target = dp("target_object", "mug").value
        spawn = (dp("spawn_x", -2.0).value, dp("spawn_y", -0.5).value, dp("spawn_yaw", 0.0).value)
        objects = parse_objects(dp("objects", Parameter.Type.STRING_ARRAY).value or [])
        self.semantic = SemanticMap.from_world(objects, target, spawn, dp("seen_radius_m", 0.25).value)
        self.misplaced = set()  # objects already reported as standing on a mapped obstacle

        self.found_pub = self.create_publisher(Bool, common.OBJECT_FOUND, 10)
        self.seen_pub = self.create_publisher(SeenObjectArray, common.SEEN_OBJECTS, 10)
        self.markers = self.create_publisher(MarkerArray, common.OBJECT_MARKERS, 10)
        self.create_subscription(OccupancyGrid, common.MAP, self.on_map, common.MAP_QOS)
        self.get_logger().info(f"looking for '{self.semantic.target.name}' among "
                               f"{len(self.semantic.cues)} cue objects")

    def on_map(self, msg: OccupancyGrid):
        data, res, origin = common.grid_from_msg(msg)
        grid = CoreGrid(data, res, origin)
        sm = self.semantic
        was_found = sm.found
        for obj in sm.update(grid):
            self.get_logger().info(f"seen '{obj.name}' at ({obj.x:.2f}, {obj.y:.2f})")
        if sm.found and not was_found:
            self.get_logger().info(f"found the target '{sm.target.name}' at "
                                   f"({sm.target.x:.2f}, {sm.target.y:.2f}) in the map frame")
        self.warn_misplaced(grid)

        self.seen_pub.publish(SeenObjectArray(header=msg.header, objects=[
            SeenObject(name=obj.name, position=Point(x=obj.x, y=obj.y)) for obj in sm.seen]))
        self.found_pub.publish(Bool(data=sm.found))
        self.publish_markers(msg.header)

    def warn_misplaced(self, grid: CoreGrid):
        """Warn once per object still to be seen whose point the map shows as solid."""
        sm = self.semantic
        done = set(sm.seen) | ({sm.target} if sm.found else set())
        for obj in sm.on_obstacles(grid):
            if obj not in done and obj not in self.misplaced:
                self.misplaced.add(obj)
                self.get_logger().warning(
                    f"'{obj.name}' at ({obj.x:.2f}, {obj.y:.2f}) in the map frame stands on an obstacle "
                    "on the map, so it can never be seen: move it to free floor in the objects parameter")

    def publish_markers(self, header):
        sm = self.semantic
        shown = [(obj, obj.name, (0.2, 0.6, 1.0)) for obj in sm.seen]
        if sm.found:
            shown.append((sm.target, f"{sm.target.name} (target)", (0.1, 0.9, 0.1)))
        out = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
        for i, (obj, text, (r, g, b)) in enumerate(shown):
            dot = Marker(header=header, ns="objects", id=i, type=Marker.SPHERE, action=Marker.ADD)
            dot.pose.position = Point(x=obj.x, y=obj.y, z=0.1)
            dot.pose.orientation.w = 1.0
            dot.scale.x = dot.scale.y = dot.scale.z = 0.2
            dot.color.r, dot.color.g, dot.color.b, dot.color.a = r, g, b, 0.9
            name = Marker(header=header, ns="object_names", id=i, type=Marker.TEXT_VIEW_FACING,
                          action=Marker.ADD, text=text)
            name.pose.position = Point(x=obj.x, y=obj.y, z=0.45)
            name.pose.orientation.w = 1.0
            name.scale.z = 0.25  # text height, metres
            name.color.r = name.color.g = name.color.b = name.color.a = 1.0
            out.markers += [dot, name]
        self.markers.publish(out)


def main():
    rclpy.init()
    rclpy.spin(ObjectNode())
    rclpy.shutdown()
