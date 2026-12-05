"""ROS 2 node estimating robot planar yaw rate (wz) and velocity from RealSense RGB-D + YOLO mask.

Subscribes:
  - color_topic        (sensor_msgs/Image, default /camera/color/image_raw)
  - depth_topic        (sensor_msgs/Image, default /camera/aligned_depth_to_color/image_raw)
  - camera_info_topic  (sensor_msgs/CameraInfo, default /camera/color/camera_info)
  - detections_topic   (vision_msgs/Detection2DArray, default /yolo/detections, optional)

Publishes:
  - odom_topic         (nav_msgs/Odometry, default /visual_odom)
  - imu_topic          (sensor_msgs/Imu, default /visual_yaw/imu — angular_velocity.z only)
  - debug_image_topic  (sensor_msgs/Image, default /visual_yaw/debug_image, when subscribed)
"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray

from household_navigation.visual_yaw_core import (
    CameraIntrinsics,
    VisualYawEstimator,
    optical_to_base_rotation,
)


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _quat_to_rot_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _depth_msg_to_metres(bridge: CvBridge, msg: Image) -> np.ndarray:
    raw = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
    if raw.dtype == np.uint16:
        return raw.astype(np.float32) * 0.001
    return raw.astype(np.float32)


def _extract_dynamic_boxes(
    msg: Detection2DArray,
    dynamic_classes: set[str],
    min_score: float,
) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    for det in msg.detections:
        cls_match = False
        if not det.results:
            continue
        for res in det.results:
            cid = str(res.hypothesis.class_id).strip().lower()
            score = float(res.hypothesis.score)
            if score >= min_score and (not dynamic_classes or cid in dynamic_classes):
                cls_match = True
                break
        if not cls_match:
            continue
        cx = float(det.bbox.center.position.x)
        cy = float(det.bbox.center.position.y)
        sx = float(det.bbox.size_x)
        sy = float(det.bbox.size_y)
        boxes.append((cx - 0.5 * sx, cy - 0.5 * sy, cx + 0.5 * sx, cy + 0.5 * sy))
    return boxes


class VisualYawOdomNode(Node):
    def __init__(self) -> None:
        super().__init__("visual_yaw_odom")

        self.declare_parameter("color_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("detections_topic", "/yolo/detections")
        self.declare_parameter("odom_topic", "/visual_odom")
        self.declare_parameter("imu_topic", "/visual_yaw/imu")
        self.declare_parameter("debug_image_topic", "/visual_yaw/debug_image")

        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_footprint")
        self.declare_parameter("use_tf", True)
        self.declare_parameter("camera_roll_deg", 0.0)
        self.declare_parameter("camera_pitch_deg", 35.0)
        self.declare_parameter("camera_yaw_deg", 0.0)

        self.declare_parameter("scale", 0.5)
        self.declare_parameter("max_features", 160)
        self.declare_parameter("min_depth_m", 0.7)
        self.declare_parameter("max_depth_m", 6.0)
        self.declare_parameter("bottom_mask_ratio", 0.25)
        self.declare_parameter("top_mask_ratio", 0.0)
        self.declare_parameter("bbox_pad_px", 20)
        self.declare_parameter("inlier_thresh_m", 0.04)
        self.declare_parameter("max_dz_m", 0.08)
        self.declare_parameter("min_inliers", 15)
        self.declare_parameter("max_wz_rad_s", 3.0)
        self.declare_parameter("max_v_m_s", 2.0)
        self.declare_parameter("max_sync_slop_s", 0.06)

        self.declare_parameter("dynamic_classes", ["person", "dog", "cat", "bicycle", "motorcycle"])
        self.declare_parameter("min_detection_score", 0.30)
        self.declare_parameter("mask_ttl_s", 0.50)

        self.declare_parameter("base_wz_variance", 0.008)
        self.declare_parameter("base_vxy_variance", 0.04)
        self.declare_parameter("twist_alpha", 0.6)
        self.declare_parameter("publish_debug_image", True)

        self._odom_frame = str(self.get_parameter("odom_frame").value)
        self._base_frame = str(self.get_parameter("base_frame").value)
        self._use_tf = bool(self.get_parameter("use_tf").value)
        self._max_sync_slop_s = float(self.get_parameter("max_sync_slop_s").value)
        self._dynamic_classes = {str(c).strip().lower() for c in self.get_parameter("dynamic_classes").value}
        self._min_det_score = float(self.get_parameter("min_detection_score").value)
        self._mask_ttl_s = float(self.get_parameter("mask_ttl_s").value)
        self._base_wz_var = float(self.get_parameter("base_wz_variance").value)
        self._base_vxy_var = float(self.get_parameter("base_vxy_variance").value)
        self._twist_alpha = max(0.05, min(1.0, float(self.get_parameter("twist_alpha").value)))
        self._publish_debug = bool(self.get_parameter("publish_debug_image").value)

        r_fallback = optical_to_base_rotation(
            float(self.get_parameter("camera_roll_deg").value),
            float(self.get_parameter("camera_pitch_deg").value),
            float(self.get_parameter("camera_yaw_deg").value),
        )
        self._estimator = VisualYawEstimator(
            r_base_opt=r_fallback,
            scale=float(self.get_parameter("scale").value),
            max_features=int(self.get_parameter("max_features").value),
            min_depth_m=float(self.get_parameter("min_depth_m").value),
            max_depth_m=float(self.get_parameter("max_depth_m").value),
            bottom_mask_ratio=float(self.get_parameter("bottom_mask_ratio").value),
            top_mask_ratio=float(self.get_parameter("top_mask_ratio").value),
            bbox_pad_px=int(self.get_parameter("bbox_pad_px").value),
            inlier_thresh_m=float(self.get_parameter("inlier_thresh_m").value),
            max_dz_m=float(self.get_parameter("max_dz_m").value),
            min_inliers=int(self.get_parameter("min_inliers").value),
            max_wz_rad_s=float(self.get_parameter("max_wz_rad_s").value),
            max_v_m_s=float(self.get_parameter("max_v_m_s").value),
        )
        self._tf_resolved = False
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._bridge = CvBridge()
        self._intrinsics: CameraIntrinsics | None = None
        self._last_depth_msg: Image | None = None
        self._last_depth_t: float = -1.0
        self._dynamic_boxes: list[tuple[float, float, float, float]] = []
        self._dynamic_boxes_mono: float = 0.0

        # Integrated pose for visualization/odom convenience (EKF uses twist wz/vx/vy)
        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0
        self._filt_vx = 0.0
        self._filt_vy = 0.0
        self._filt_wz = 0.0
        self._warned_no_depth = False

        self._pub_odom = self.create_publisher(Odometry, str(self.get_parameter("odom_topic").value), 20)
        self._pub_imu = self.create_publisher(Imu, str(self.get_parameter("imu_topic").value), 20)
        self._pub_debug = self.create_publisher(Image, str(self.get_parameter("debug_image_topic").value), 5)

        self.create_subscription(
            CameraInfo,
            str(self.get_parameter("camera_info_topic").value),
            self._on_info,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            str(self.get_parameter("depth_topic").value),
            self._on_depth,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            str(self.get_parameter("color_topic").value),
            self._on_color,
            qos_profile_sensor_data,
        )
        det_topic = str(self.get_parameter("detections_topic").value)
        if det_topic:
            self.create_subscription(Detection2DArray, det_topic, self._on_detections, 10)

        self.get_logger().info(
            f"visual_yaw_odom ready: color={self.get_parameter('color_topic').value}, "
            f"depth={self.get_parameter('depth_topic').value}, "
            f"yolo_mask={det_topic or 'disabled'} (classes={sorted(self._dynamic_classes)})"
        )

    def _on_info(self, msg: CameraInfo) -> None:
        if msg.k[0] <= 0.0 or msg.k[4] <= 0.0:
            return
        self._intrinsics = CameraIntrinsics(
            fx=float(msg.k[0]),
            fy=float(msg.k[4]),
            cx=float(msg.k[2]),
            cy=float(msg.k[5]),
            width=int(msg.width),
            height=int(msg.height),
        )

    def _on_depth(self, msg: Image) -> None:
        self._last_depth_msg = msg
        self._last_depth_t = _stamp_to_sec(msg.header.stamp)

    def _on_detections(self, msg: Detection2DArray) -> None:
        self._dynamic_boxes = _extract_dynamic_boxes(msg, self._dynamic_classes, self._min_det_score)
        self._dynamic_boxes_mono = time.monotonic()

    def _maybe_update_tf(self, camera_frame: str) -> None:
        if not self._use_tf or self._tf_resolved or not camera_frame:
            return
        try:
            tf = self._tf_buffer.lookup_transform(self._base_frame, camera_frame, rclpy.time.Time())
            q = tf.transform.rotation
            self._estimator.r_base_opt = _quat_to_rot_matrix(q.x, q.y, q.z, q.w)
            self._tf_resolved = True
            self.get_logger().info(f"Resolved camera rotation from TF: {self._base_frame} <- {camera_frame}")
        except TransformException:
            pass

    def _active_boxes(self) -> list[tuple[float, float, float, float]]:
        if not self._dynamic_boxes:
            return []
        if time.monotonic() - self._dynamic_boxes_mono > self._mask_ttl_s:
            return []
        return self._dynamic_boxes

    def _on_color(self, msg: Image) -> None:
        if self._intrinsics is None:
            return
        if self._last_depth_msg is None:
            if not self._warned_no_depth:
                self.get_logger().warn("Waiting for aligned depth frames...")
                self._warned_no_depth = True
            return

        t_color = _stamp_to_sec(msg.header.stamp)
        if abs(t_color - self._last_depth_t) > self._max_sync_slop_s:
            return

        self._maybe_update_tf(msg.header.frame_id)

        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            depth_m = _depth_msg_to_metres(self._bridge, self._last_depth_msg)
        except Exception as exc:
            self.get_logger().warn(f"Image conversion failed: {exc}")
            return

        boxes = self._active_boxes()
        est = self._estimator.update(
            t_s=t_color,
            gray_or_bgr=bgr,
            depth_m=depth_m,
            intrinsics=self._intrinsics,
            dynamic_boxes_xyxy=boxes,
        )

        if est.valid:
            # Integrate planar pose in odom frame
            c, s = math.cos(self._yaw), math.sin(self._yaw)
            self._x += c * est.dx - s * est.dy
            self._y += s * est.dx + c * est.dy
            self._yaw = math.atan2(math.sin(self._yaw + est.d_yaw), math.cos(self._yaw + est.d_yaw))

            a = self._twist_alpha
            self._filt_vx = (1.0 - a) * self._filt_vx + a * est.vx
            self._filt_vy = (1.0 - a) * self._filt_vy + a * est.vy
            self._filt_wz = (1.0 - a) * self._filt_wz + a * est.wz

            # Scale variance gently upward when fewer inliers or higher residual
            quality_scale = max(1.0, (40.0 / max(1, est.inliers)) * max(1.0, est.rmse_m / 0.015))
            wz_var = self._base_wz_var * quality_scale
            vxy_var = self._base_vxy_var * quality_scale

            self._publish_outputs(msg.header.stamp, wz_var, vxy_var)

        if self._publish_debug and self._pub_debug.get_subscription_count() > 0:
            self._publish_debug_view(msg.header, bgr, est, boxes)

    def _publish_outputs(self, stamp, wz_var: float, vxy_var: float) -> None:
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self._odom_frame
        odom.child_frame_id = self._base_frame
        odom.pose.pose.position.x = self._x
        odom.pose.pose.position.y = self._y
        odom.pose.pose.orientation.z = math.sin(0.5 * self._yaw)
        odom.pose.pose.orientation.w = math.cos(0.5 * self._yaw)
        odom.pose.covariance[0] = 0.5
        odom.pose.covariance[7] = 0.5
        odom.pose.covariance[35] = 0.5
        odom.twist.twist.linear.x = self._filt_vx
        odom.twist.twist.linear.y = self._filt_vy
        odom.twist.twist.angular.z = self._filt_wz
        odom.twist.covariance[0] = vxy_var
        odom.twist.covariance[7] = vxy_var
        odom.twist.covariance[35] = wz_var
        self._pub_odom.publish(odom)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = self._base_frame
        imu.orientation_covariance[0] = -1.0  # orientation not provided
        imu.linear_acceleration_covariance[0] = -1.0  # accel not provided
        imu.angular_velocity.z = self._filt_wz
        imu.angular_velocity_covariance[0] = 1e3
        imu.angular_velocity_covariance[4] = 1e3
        imu.angular_velocity_covariance[8] = wz_var
        self._pub_imu.publish(imu)

    def _publish_debug_view(self, header, bgr: np.ndarray, est: Any, boxes) -> None:
        vis = bgr.copy()
        h, w = vis.shape[:2]
        inv_s = 1.0 / max(1e-6, self._estimator.scale)
        # Draw bottom arm exclusion band
        y_cut = int(round(h * (1.0 - self._estimator.bottom_mask_ratio)))
        cv2.line(vis, (0, y_cut), (w, y_cut), (0, 165, 255), 1)
        # Draw YOLO dynamic masks
        pad = self._estimator.bbox_pad_px
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(
                vis,
                (max(0, int(x1) - pad), max(0, int(y1) - pad)),
                (min(w - 1, int(x2) + pad), min(h - 1, int(y2) + pad)),
                (0, 220, 255),
                2,
            )
        # Draw optical flow tracks
        for i in range(len(est.pts_prev_px)):
            p0 = (int(round(est.pts_prev_px[i, 0] * inv_s)), int(round(est.pts_prev_px[i, 1] * inv_s)))
            p1 = (int(round(est.pts_curr_px[i, 0] * inv_s)), int(round(est.pts_curr_px[i, 1] * inv_s)))
            ok = i < len(est.inlier_mask) and bool(est.inlier_mask[i])
            col = (0, 230, 0) if ok else (0, 0, 220)
            cv2.line(vis, p0, p1, col, 1)
            cv2.circle(vis, p1, 2, col, -1)

        status = (
            f"OK wz={self._filt_wz:+.3f}rad/s yaw={math.degrees(self._yaw):+.1f}deg inl={est.inliers}/{est.total_tracks}"
            if est.valid
            else f"SKIP ({est.reason}) inl={est.inliers}/{est.total_tracks}"
        )
        cv2.rectangle(vis, (0, 0), (w, 28), (20, 20, 20), -1)
        cv2.putText(vis, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)
        out = self._bridge.cv2_to_imgmsg(vis, encoding="bgr8")
        out.header = header
        self._pub_debug.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VisualYawOdomNode()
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
