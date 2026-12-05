"""Point-LIO odometry -> Nav2 odometry.

Subscribes the LIO odometry (Point-LIO: /aft_mapped_to_init, pose of the IMU
frame in camera_init) and publishes
  /odom                           nav_msgs/Odometry, odom -> base_footprint
  TF odom -> base_footprint
This replaces wheel odometry for the first navigation demo: the swerve bus
gives no feedback with the current firmware.

The body->base extrinsic is looked up once from TF (base_footprint ->
body_frame, published by robot_state_publisher / static_transform_publisher),
or taken from the `T_base_body` parameter if TF has nothing.

Handheld mode (laptop + L2, no robot): `gravity_init: true` builds the extrinsic
from the IMU gravity of the first second (hold still) and `forward_axis`, with
base_footprint directly under the lidar (`hold_height` below it), and `publish_body_tf: true`
publishes base_footprint -> `body_tf_child` with the current hand tilt and
height, so the 2D scan slice stays level however the lidar is held.
"""

from __future__ import annotations

import math
import time

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from household_navigation.se3 import HandheldProjection, LioToBaseOdometry, Pose, base_from_gravity, q_from_rpy


class LioOdomBridge(Node):
    def __init__(self) -> None:
        super().__init__("lio_odom_bridge")
        p = self.declare_parameter
        p("input_topic", "/aft_mapped_to_init")
        p("output_topic", "/odom")
        p("odom_frame", "odom")
        p("base_frame", "base_footprint")
        p("body_frame", "unilidar_imu")  # Point-LIO body = IMU of the L2
        # Fallback extrinsic base_footprint -> body: x y z roll pitch yaw (m, rad)
        p("T_base_body", [0.25, 0.0, 0.20, 0.0, math.pi / 2, 0.0])  # dome (z) forward = pitch +90 deg
        p("planar", True)
        p("publish_tf", True)
        p("twist_filter_alpha", 0.5)
        p("pose_cov_xy", 0.001)
        p("pose_cov_yaw", 0.001)
        # handheld test
        p("gravity_init", False)
        p("imu_topic", "/unilidar/imu")
        p("gravity_init_s", 1.0)
        p("forward_axis", [0.0, 0.0, 1.0])
        p("hold_height", 0.20)
        p("publish_body_tf", False)
        p("body_tf_child", "")
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.odom_frame, self.base_frame, self.body_frame = g("odom_frame"), g("base_frame"), g("body_frame")
        self.planar = bool(g("planar"))
        height = self.declare_parameter("handheld_height", 0.0).value
        self.handheld = HandheldProjection(height) if height > 0.0 else None
        self.lidar_frame = "unilidar_lidar"
        self.body_to_lidar = None
        self.alpha = float(g("twist_filter_alpha"))
        self.cov_xy, self.cov_yaw = float(g("pose_cov_xy")), float(g("pose_cov_yaw"))
        self.fallback = g("T_base_body")
        self.publish_tf = bool(g("publish_tf"))
        self.gravity_init = bool(g("gravity_init"))
        self.gravity_s = float(g("gravity_init_s"))
        self.forward_axis = tuple(float(v) for v in g("forward_axis"))
        self.hold_height = float(g("hold_height"))
        self.publish_body_tf = bool(g("publish_body_tf"))
        self.body_tf_child = g("body_tf_child") or self.body_frame
        self._acc: list[tuple] = []
        self._acc_t0: float | None = None
        self._gravity_ext: Pose | None = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = TransformBroadcaster(self)
        self.conv: LioToBaseOdometry | None = None
        self._lookup_tries = 0
        self.pub = self.create_publisher(Odometry, g("output_topic"), 20)
        self.create_subscription(Odometry, g("input_topic"), self._on_lio, qos_profile_sensor_data)
        self.create_service(Trigger, "lio_odom_bridge/reset", self._on_reset)
        if self.gravity_init:
            self._imu_sub = self.create_subscription(Imu, g("imu_topic"), self._on_imu, qos_profile_sensor_data)
            self.get_logger().info(f"handheld: hold the lidar STILL for {self.gravity_s:.0f} s "
                                   f"(gravity from {g('imu_topic')}), dome pointing forward")
        self.get_logger().info(f"bridging {g('input_topic')} -> {g('output_topic')} ({self.odom_frame}->{self.base_frame})")

    def _on_imu(self, msg: Imu) -> None:
        if self._gravity_ext is not None:
            return
        a = msg.linear_acceleration
        t = time.monotonic()  # driver stamps are not always sane
        self._acc_t0 = t if self._acc_t0 is None else self._acc_t0
        self._acc.append((a.x, a.y, a.z))
        if t - self._acc_t0 < self.gravity_s or len(self._acc) < 10:
            return
        n = len(self._acc)
        mean = tuple(sum(v[i] for v in self._acc) / n for i in range(3))
        spread = max(math.dist(v, mean) for v in self._acc) / (math.sqrt(sum(c * c for c in mean)) or 1.0)
        if spread > 0.15:  # moved while sampling: start again
            self.get_logger().warn("lidar moved during the gravity estimate - hold it still")
            self._acc, self._acc_t0 = [], None
            return
        try:
            # base origin at the lidar itself (not a rigid point below it): tilting the lidar by hand
            # then does not swing the 2D pose sideways; the floor offset goes into the body TF instead
            self._gravity_ext = base_from_gravity(mean, self.forward_axis, 0.0)
        except ValueError:
            self.get_logger().error("forward_axis is vertical: point the dome forward, not up/down")
            self._acc, self._acc_t0 = [], None
            return
        self.get_logger().info(f"gravity up (body) = {tuple(round(c / (math.sqrt(sum(m * m for m in mean))), 3) for c in mean)}")
        self.destroy_subscription(self._imu_sub)

    def _extrinsic(self) -> Pose | None:
        if self.gravity_init:
            return self._gravity_ext  # None until the IMU has been averaged
        try:
            parent = self.lidar_frame if self.handheld else self.base_frame
            tf = self.tf_buffer.lookup_transform(parent, self.body_frame, rclpy.time.Time(),
                                                 timeout=Duration(seconds=0.0))
            t, r = tf.transform.translation, tf.transform.rotation
            return Pose((t.x, t.y, t.z), (r.x, r.y, r.z, r.w))
        except Exception:  # noqa: BLE001
            self._lookup_tries += 1
            if self.handheld or self._lookup_tries < 20:
                return None  # give static TF a moment
            x, y, z, ro, pi, ya = self.fallback
            self.get_logger().warn(f"no TF {self.base_frame}->{self.body_frame}; using T_base_body parameter")
            return Pose((x, y, z), q_from_rpy(ro, pi, ya))

    def _on_reset(self, _req, res):
        if self.conv:
            self.conv.reset()
        if self.handheld:
            self.handheld = HandheldProjection(self.handheld.start_height)
        res.success, res.message = True, "odom re-anchored at the current pose on the next LIO message"
        return res

    def _on_lio(self, msg: Odometry) -> None:
        if self.conv is None:
            ext = self._extrinsic()
            if ext is None:
                return
            if self.handheld:
                self.body_to_lidar = ext.inv()
                self.conv = LioToBaseOdometry(Pose())
            else:
                self.conv = LioToBaseOdometry(ext, planar=self.planar)
        pp, po = msg.pose.pose.position, msg.pose.pose.orientation
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        jumps = self.conv.jumps
        pose = Pose((pp.x, pp.y, pp.z), (po.x, po.y, po.z, po.w))
        if self.handheld:
            pose, mount = self.handheld.split(pose * self.body_to_lidar)
        T = self.conv.update(pose, stamp, self.alpha)
        if self.conv.jumps != jumps:
            self.get_logger().warn("LIO pose jumped > 0.5 m between messages (LIO reset or divergence?)")

        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.odom_frame
        out.child_frame_id = self.base_frame
        out.pose.pose.position.x, out.pose.pose.position.y, out.pose.pose.position.z = T.t
        o = out.pose.pose.orientation
        o.x, o.y, o.z, o.w = T.q
        vx, vy, wz = self.conv.twist
        out.twist.twist.linear.x, out.twist.twist.linear.y, out.twist.twist.angular.z = vx, vy, wz
        out.pose.covariance[0] = out.pose.covariance[7] = self.cov_xy
        out.pose.covariance[35] = self.cov_yaw
        out.twist.covariance[0] = out.twist.covariance[7] = 0.01
        out.twist.covariance[35] = 0.01
        if self.planar:
            for i in (14, 21, 28):
                out.pose.covariance[i] = 1e6
                out.twist.covariance[i] = 1e6
        self.pub.publish(out)
        if self.publish_tf:
            t = TransformStamped()
            t.header = out.header
            t.child_frame_id = self.base_frame
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = T.t
            t.transform.rotation = out.pose.pose.orientation
            if self.handheld:
                sensor = TransformStamped()
                sensor.header.stamp = msg.header.stamp
                sensor.header.frame_id = self.base_frame
                sensor.child_frame_id = self.lidar_frame
                tr = sensor.transform.translation
                tr.x, tr.y, tr.z = mount.t
                rot = sensor.transform.rotation
                rot.x, rot.y, rot.z, rot.w = mount.q
                self.tf_pub.sendTransform([t, sensor])
            else:
                self.tf_pub.sendTransform(t)
        if self.publish_body_tf:
            r = self.conv.body_in_base
            z_floor = self.hold_height if self.gravity_init else 0.0
            b = TransformStamped()
            b.header.stamp = msg.header.stamp
            b.header.frame_id = self.base_frame
            b.child_frame_id = self.body_tf_child
            b.transform.translation.x, b.transform.translation.y = r.t[0], r.t[1]
            b.transform.translation.z = r.t[2] + z_floor
            q = b.transform.rotation
            q.x, q.y, q.z, q.w = r.q
            self.tf_pub.sendTransform(b)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LioOdomBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
