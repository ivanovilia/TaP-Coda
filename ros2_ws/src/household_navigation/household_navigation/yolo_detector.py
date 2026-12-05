"""ROS 2 Ultralytics YOLO detector node sharing the RealSense D435 RGB-D stream.

Publishes standard `vision_msgs/Detection2DArray` on `/yolo/detections`:
  - Used by `visual_yaw_odom` to mask dynamic objects (people, pets) out of optical flow.
  - Populates `results[0].pose.pose.position` with the object's 3D `(X, Y, Z)` in the camera
    optical frame whenever `aligned_depth_to_color` + `camera_info` are available (useful for
    dynamic obstacle awareness and approaching cans/cups/bowls for manipulation).
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


def _depth_msg_to_metres(bridge: CvBridge, msg: Image) -> np.ndarray:
    raw = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
    if raw.dtype == np.uint16:
        return raw.astype(np.float32) * 0.001
    return raw.astype(np.float32)


def _median_bbox_depth(depth_m: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> float | None:
    """Estimate object depth from the central 50% of a bounding box to avoid background edges."""
    h, w = depth_m.shape[:2]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    ix1 = max(0, int(round(x1 + 0.25 * bw)))
    iy1 = max(0, int(round(y1 + 0.25 * bh)))
    ix2 = min(w, max(ix1 + 1, int(round(x2 - 0.25 * bw))))
    iy2 = min(h, max(iy1 + 1, int(round(y2 - 0.25 * bh))))
    patch = depth_m[iy1:iy2, ix1:ix2]
    valid = patch[np.isfinite(patch) & (patch >= 0.20) & (patch <= 8.0)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


class YoloDetectorNode(Node):
    def __init__(self) -> None:
        super().__init__("yolo_detector")

        self.declare_parameter("color_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("detections_topic", "/yolo/detections")
        self.declare_parameter("debug_image_topic", "/yolo/debug_image")

        self.declare_parameter("model", "yolo11n.pt")
        self.declare_parameter("device", "auto")  # "auto" | "cuda" | "0" | "cpu"
        self.declare_parameter("conf", 0.35)
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("max_hz", 12.0)
        self.declare_parameter("classes_filter", [""])  # empty string = keep all classes
        self.declare_parameter("publish_debug_image", True)

        model_name = str(self.get_parameter("model").value)
        dev_param = str(self.get_parameter("device").value)
        self._conf = float(self.get_parameter("conf").value)
        self._imgsz = int(self.get_parameter("imgsz").value)
        max_hz = float(self.get_parameter("max_hz").value)
        self._min_period_s = (1.0 / max_hz) if max_hz > 0.0 else 0.0
        raw_filter = [str(c).strip().lower() for c in self.get_parameter("classes_filter").value]
        self._class_filter = {c for c in raw_filter if c}
        self._publish_debug = bool(self.get_parameter("publish_debug_image").value)

        import torch
        from ultralytics import YOLO

        if dev_param == "auto":
            self._device = "0" if torch.cuda.is_available() else "cpu"
        else:
            self._device = dev_param

        self.get_logger().info(f"Loading YOLO model '{model_name}' on device='{self._device}'...")
        self._model = YOLO(model_name)
        self._names = self._model.names  # dict[int, str]

        self._bridge = CvBridge()
        self._fx = 0.0
        self._fy = 0.0
        self._cx = 0.0
        self._cy = 0.0
        self._last_depth: np.ndarray | None = None
        self._last_infer_mono = 0.0

        self._pub_det = self.create_publisher(Detection2DArray, str(self.get_parameter("detections_topic").value), 10)
        self._pub_debug = self.create_publisher(Image, str(self.get_parameter("debug_image_topic").value), 5)

        self.create_subscription(
            CameraInfo,
            str(self.get_parameter("camera_info_topic").value),
            self._on_info,
            qos_profile_sensor_data,
        )
        depth_topic = str(self.get_parameter("depth_topic").value)
        if depth_topic:
            self.create_subscription(Image, depth_topic, self._on_depth, qos_profile_sensor_data)
        self.create_subscription(
            Image,
            str(self.get_parameter("color_topic").value),
            self._on_color,
            qos_profile_sensor_data,
        )
        self.get_logger().info(
            f"yolo_detector ready: model={model_name}, device={self._device}, max_hz={max_hz:g}, "
            f"filter={sorted(self._class_filter) or 'ALL'}"
        )

    def _on_info(self, msg: CameraInfo) -> None:
        if msg.k[0] > 0.0 and msg.k[4] > 0.0:
            self._fx = float(msg.k[0])
            self._fy = float(msg.k[4])
            self._cx = float(msg.k[2])
            self._cy = float(msg.k[5])

    def _on_depth(self, msg: Image) -> None:
        try:
            self._last_depth = _depth_msg_to_metres(self._bridge, msg)
        except Exception:
            pass

    def _on_color(self, msg: Image) -> None:
        now = time.monotonic()
        if self._min_period_s > 0.0 and (now - self._last_infer_mono) < self._min_period_s:
            return
        self._last_infer_mono = now

        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().warn(f"Color conversion failed: {exc}")
            return

        results = self._model.predict(
            bgr,
            conf=self._conf,
            imgsz=self._imgsz,
            device=self._device,
            verbose=False,
        )
        arr = Detection2DArray()
        arr.header = msg.header

        need_debug = self._publish_debug and self._pub_debug.get_subscription_count() > 0
        vis = bgr.copy() if need_debug else None

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            clss = boxes.cls.detach().cpu().numpy().astype(int)

            for (x1, y1, x2, y2), score, cid in zip(xyxy, confs, clss):
                label = str(self._names.get(int(cid), str(cid))).lower()
                if self._class_filter and label not in self._class_filter:
                    continue

                det = Detection2D()
                det.header = msg.header
                det.bbox.center.position.x = float(0.5 * (x1 + x2))
                det.bbox.center.position.y = float(0.5 * (y1 + y2))
                det.bbox.size_x = float(max(0.0, x2 - x1))
                det.bbox.size_y = float(max(0.0, y2 - y1))

                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = label
                hyp.hypothesis.score = float(score)

                z_m = None
                if self._last_depth is not None and self._fx > 0.0:
                    z_m = _median_bbox_depth(self._last_depth, float(x1), float(y1), float(x2), float(y2))
                    if z_m is not None:
                        cx_px = 0.5 * (float(x1) + float(x2))
                        cy_px = 0.5 * (float(y1) + float(y2))
                        hyp.pose.pose.position.x = (cx_px - self._cx) * z_m / self._fx
                        hyp.pose.pose.position.y = (cy_px - self._cy) * z_m / self._fy
                        hyp.pose.pose.position.z = z_m
                det.results.append(hyp)
                arr.detections.append(det)

                if vis is not None:
                    p1 = (int(x1), int(y1))
                    p2 = (int(x2), int(y2))
                    col = (0, 220, 255) if label == "person" else (80, 220, 80)
                    cv2.rectangle(vis, p1, p2, col, 2)
                    txt = f"{label} {score:.2f}" + (f" {z_m:.2f}m" if z_m is not None else "")
                    cv2.putText(vis, txt, (p1[0], max(15, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

        self._pub_det.publish(arr)

        if vis is not None:
            out = self._bridge.cv2_to_imgmsg(vis, encoding="bgr8")
            out.header = msg.header
            self._pub_debug.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = YoloDetectorNode()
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
