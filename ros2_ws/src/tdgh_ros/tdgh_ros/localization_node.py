"""localization_node: MCL particle filter (core/particle_filter.py).

Owner: Kun.

Subscribes /odom, /scan, /map. Publishes /tdgh/pf_pose and /tdgh/particles.
During SLAM, slam_toolbox owns the map->odom transform, so this node does NOT
broadcast TF by default (publish_tf:=false): it runs alongside SLAM for
evaluation (compare pf_pose with SLAM's pose). Set publish_tf:=true only in a
localization-only launch where slam_toolbox is not running.

Placeholder until the PF exists: re-publishes the odom pose with a large covariance.
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Pose, PoseArray, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Trigger

from core.grid import OccupancyGrid as CoreGrid
from core.particle_filter import ParticleFilter
from tdgh_ros import common


class LocalizationNode(Node):
    def __init__(self):
        super().__init__("localization_node")
        self.n_particles = self.declare_parameter("n_particles", 500).value
        self.random_injection = self.declare_parameter("random_injection", True).value
        self.publish_tf = self.declare_parameter("publish_tf", False).value
        if self.publish_tf:
            self.get_logger().warning("publish_tf=true: do not run this together with slam_toolbox")
        self.set_map_period_s = self.declare_parameter("set_map_period_s", 5.0).value
        self._last_set_map = None
        self.pf = None
        self.pf_ready = True  # becomes False once core raises NotImplementedError
        self.last_odom = None
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, common.PF_POSE, 10)
        self.particles_pub = self.create_publisher(PoseArray, common.PARTICLES, 10)
        self.create_subscription(OccupancyGrid, common.MAP, self.on_map, common.MAP_QOS)
        self.create_subscription(Odometry, common.ODOM, self.on_odom, 20)
        self.create_subscription(LaserScan, common.SCAN, self.on_scan, qos_profile_sensor_data)
        self.reset_service = self.create_service(
            Trigger, common.RESET_GLOBAL, self.on_reset_global
        )

    def on_reset_global(self, request, response):
        if self.pf is None or not self.pf_ready:
            response.success = False
            response.message = "Particle filter is not ready."
            return response

        if self._try(self.pf.reset_global) is False:
            response.success = False
            response.message = "Global reset failed; see node logs."
            return response

        # Start a new odometry baseline after the reset.
        self.last_odom = None
        response.success = True
        response.message = "Particles reset across free space."
        return response


    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_map(self, msg):
        now = self._now_s()
        if self.pf is not None and now - self._last_set_map < self.set_map_period_s:
            return  # set_map() is slow, so skip most of the SLAM map updates
        data, res, origin = common.grid_from_msg(msg)
        grid = CoreGrid(data, res, origin)
        if self.pf is None:
            self._build_filter(grid)
        else:
            self._try(self.pf.set_map, grid)  # keeps the particles as the map grows
        self._last_set_map = now

    def _build_filter(self, grid):
        try:
            self.pf = ParticleFilter(grid, self.n_particles, self.random_injection)
            self.last_odom = None
        except Exception as exc:  # e.g. the first map has no free cells yet: retry on the next map
            self.get_logger().warning(f"cannot build the particle filter yet: {exc!r}",
                                      throttle_duration_sec=5.0)

    def on_odom(self, msg: Odometry):
        p = msg.pose.pose
        cur = (p.position.x, p.position.y, common.yaw_from_quat(p.orientation))
        if self.last_odom is not None and self.pf is not None and self.pf_ready:
            x0, y0, t0 = self.last_odom
            dx, dy = cur[0] - x0, cur[1] - y0
            # delta in the previous robot frame: (forward, left, dtheta)
            delta = (math.cos(t0) * dx + math.sin(t0) * dy,
                     -math.sin(t0) * dx + math.cos(t0) * dy,
                     math.atan2(math.sin(cur[2] - t0), math.cos(cur[2] - t0)))
            self._try(self.pf.predict, delta)
        self.last_odom = cur
        if not self.pf_ready:
            self.publish_placeholder(msg)

    def on_scan(self, msg: LaserScan):
        if self.pf is None or not self.pf_ready:
            return

        if not math.isfinite(msg.range_max) or msg.range_max <= 0:
            self.get_logger().warning("Scan skipped: invalid range_max")
            return

        self.pf.max_range = float(msg.range_max)

        ranges = np.asarray(msg.ranges, dtype=np.float32)
        angles = msg.angle_min + np.arange(ranges.size, dtype=np.float32) * msg.angle_increment
        if self._try(self.pf.update, ranges, angles) is False:
            return
        est = self._try(self.pf.estimate)
        if est is None or est is False:
            return
        covariance = self._try(self.pf.get_pose_covariance)
        if covariance is False or covariance is None:
            return
        out = PoseWithCovarianceStamped()
        out.header.stamp, out.header.frame_id = msg.header.stamp, common.MAP_FRAME
        out.pose.pose.position.x, out.pose.pose.position.y = float(est[0]), float(est[1])
        out.pose.pose.orientation = common.quat_from_yaw(float(est[2]))
        covariance_6d = np.zeros((6, 6), dtype=float)
        planar_axes = [0, 1, 5]
        covariance_6d[np.ix_(planar_axes, planar_axes)] = covariance
        out.pose.covariance = covariance_6d.ravel().tolist()
        self.pose_pub.publish(out)
        particles = self._try(self.pf.get_particles_world)  # (N, 3) in world coordinates
        if np.ndim(particles) == 2:  # False means the call failed
            pa = PoseArray(header=out.header)
            for x, y, t in np.asarray(particles)[:, :3]:
                pose = Pose()
                pose.position.x, pose.position.y = float(x), float(y)
                pose.orientation = common.quat_from_yaw(float(t))
                pa.poses.append(pose)
            self.particles_pub.publish(pa)

    def _try(self, fn, *args):
        try:
            r = fn(*args)
            return True if r is None else r
        except NotImplementedError:
            self.pf_ready = False
            self.get_logger().warning("particle filter not implemented yet, publishing odom pose instead")
            return False
        except Exception as exc:  # e.g. ValueError: skip this call, keep the node alive
            self.get_logger().warning(
                f"{getattr(fn, '__name__', type(fn).__name__)} failed: {exc!r}",
                throttle_duration_sec=5.0,
            )
            return False

    def publish_placeholder(self, odom: Odometry):
        out = PoseWithCovarianceStamped()
        out.header = odom.header  # frame "odom": honest about what it is
        out.pose.pose = odom.pose.pose
        out.pose.covariance[0] = out.pose.covariance[7] = 1.0
        out.pose.covariance[35] = 0.5
        self.pose_pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(LocalizationNode())
    rclpy.shutdown()