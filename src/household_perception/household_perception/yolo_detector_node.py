"""ROS 2 production detector node: YOLO26s on NVIDIA TensorRT (RTX / Jetson Orin).

Subscribes:
  image_topic        (sensor_msgs/Image)       default: /camera/camera/color/image_raw
  depth_topic        (sensor_msgs/Image)       optional aligned depth (when use_depth:=true)
  camera_info_topic  (sensor_msgs/CameraInfo)  optional intrinsics (when use_depth:=true)

Publishes:
  /perception/detections       (vision_msgs/Detection2DArray)  standard ROS 2 detections
  /perception/detections_json  (std_msgs/String)               JSON summary for BT / scripts
  /perception/target_pose      (geometry_msgs/PoseStamped)     top-scoring 3D target (use_depth)
  /perception/debug_image      (sensor_msgs/Image)             annotated BGR (only if subscribed)
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import replace

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from household_perception.postprocess import (
    Detection,
    bgr_to_image_msg,
    depth_msg_to_meters,
    draw_detections,
    image_msg_to_bgr,
    project_bbox_to_3d,
    project_receptacle_rim_to_3d,
)
from household_perception.trt_engine import YoloTensorRTDetector, default_weights_path


class YoloDetectorNode(Node):
    def __init__(self) -> None:
        super().__init__("yolo_detector")
        p = self.declare_parameter
        p("model_path", "")
        p("engine_path", "")
        p("cache_dir", "")
        p("backend", "tensorrt")  # tensorrt | onnxruntime | auto
        p("fp16", True)
        p("workspace_mb", 0)  # 0 = auto based on GPU VRAM (256 / 512 / 1024 MiB)
        p("device_id", 0)
        p("conf_threshold", 0.75)
        p("class_conf_thresholds", ["bowl:0.58"])  # per-class overrides as "class:conf"
        p("iou_threshold", 0.45)
        p("class_names", [""])  # empty -> read automatically from ONNX metadata
        p("ignore_classes", ["other_vessel", "other_vessels"])  # aux rejection class excluded from outputs/drawing
        p("image_topic", "/camera/camera/color/image_raw")
        p("depth_topic", "/camera/camera/aligned_depth_to_color/image_raw")
        p("camera_info_topic", "/camera/camera/color/camera_info")
        p("use_depth", False)
        p("target_frame", "base_footprint")  # optional TF target for /perception/target_pose
        p("min_depth_m", 0.15)
        p("max_depth_m", 6.0)
        p("max_fps", 20.0)
        p("publish_debug_image", True)
        p("image_reliability", "best_effort")  # best_effort | reliable

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        model_path = str(g("model_path") or default_weights_path())
        engine_path = str(g("engine_path") or "") or None
        cache_dir = str(g("cache_dir") or "") or None
        raw_names = [s for s in g("class_names") if s]
        class_names = raw_names if raw_names else None
        ignore_classes = [s for s in g("ignore_classes") if s]
        class_conf_thresholds: dict[str, float] = {}
        for entry in g("class_conf_thresholds") or []:
            if isinstance(entry, str) and ":" in entry:
                cname, cval = entry.split(":", 1)
                cname = cname.strip()
                if cname:
                    class_conf_thresholds[cname] = float(cval.strip())

        self.use_depth = bool(g("use_depth"))
        self.target_frame = str(g("target_frame") or "")
        self.min_depth_m = float(g("min_depth_m"))
        self.max_depth_m = float(g("max_depth_m"))
        self.max_fps = float(g("max_fps"))
        self.min_period = (1.0 / self.max_fps) if self.max_fps > 0.0 else 0.0
        self.publish_debug = bool(g("publish_debug_image"))

        self.get_logger().info(f"Loading model ({model_path}) on backend={g('backend')} ...")
        t0 = time.perf_counter()
        self.detector = YoloTensorRTDetector(
            onnx_path=model_path,
            engine_path=engine_path,
            cache_dir=cache_dir,
            fp16=bool(g("fp16")),
            workspace_mb=int(g("workspace_mb")),
            device_id=int(g("device_id")),
            conf_threshold=float(g("conf_threshold")),
            iou_threshold=float(g("iou_threshold")),
            class_names=class_names,
            ignore_classes=ignore_classes,
            class_conf_thresholds=class_conf_thresholds,
            backend=str(g("backend")),
        )
        self.detector.warmup(runs=3)
        dt_init = time.perf_counter() - t0
        dev = self.detector.device_info
        self.get_logger().info(
            f"{self.detector.model_label} ({self.detector.task}) ready in {dt_init:.1f}s | "
            f"{self.detector.backend_name} | GPU={dev.name} ({dev.total_mb} MiB, "
            f"ws={self.detector.workspace_mb} MiB) | classes={self.detector.active_class_names} "
            f"(ignored={list(self.detector.ignore_classes)}, class_confs={self.detector.class_conf_thresholds})"
        )

        self._lock = threading.Lock()
        self._latest_depth = None
        self._intrinsics: tuple[float, float, float, float] | None = None
        self._last_run = 0.0
        self._fps_ema = 0.0

        self.tf_buffer = None
        self.tf_listener = None
        if self.use_depth and self.target_frame:
            from tf2_ros import Buffer, TransformListener

            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)

        img_qos = (
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
            if str(g("image_reliability")).lower() == "reliable"
            else qos_profile_sensor_data
        )
        self.create_subscription(Image, str(g("image_topic")), self._on_image, img_qos)
        if self.use_depth:
            self.create_subscription(Image, str(g("depth_topic")), self._on_depth, qos_profile_sensor_data)
            self.create_subscription(CameraInfo, str(g("camera_info_topic")), self._on_info, qos_profile_sensor_data)

        self.pub_dets = self.create_publisher(Detection2DArray, "perception/detections", 10)
        self.pub_json = self.create_publisher(String, "perception/detections_json", 10)
        self.pub_pose = self.create_publisher(PoseStamped, "perception/target_pose", 10)
        self.pub_debug = self.create_publisher(Image, "perception/debug_image", qos_profile_sensor_data)

    def _on_depth(self, msg: Image) -> None:
        try:
            depth = depth_msg_to_meters(msg)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"depth decode error: {exc}", throttle_duration_sec=5.0)
            return
        with self._lock:
            self._latest_depth = depth

    def _on_info(self, msg: CameraInfo) -> None:
        k = msg.k
        if len(k) >= 9 and k[0] > 0.0 and k[4] > 0.0:
            with self._lock:
                self._intrinsics = (float(k[0]), float(k[4]), float(k[2]), float(k[5]))

    def _on_image(self, msg: Image) -> None:
        now = time.monotonic()
        if self.min_period > 0.0 and (now - self._last_run) < self.min_period:
            return
        self._last_run = now

        try:
            bgr = image_msg_to_bgr(msg)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"image decode error: {exc}", throttle_duration_sec=5.0)
            return

        t0 = time.perf_counter()
        dets = self.detector.predict(bgr)
        infer_s = max(1e-6, time.perf_counter() - t0)
        inst_fps = 1.0 / infer_s
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else 0.85 * self._fps_ema + 0.15 * inst_fps

        rim_cams: list[tuple[float, float, float] | None] = [None] * len(dets)
        if self.use_depth and dets:
            with self._lock:
                depth = self._latest_depth
                intr = self._intrinsics
            if depth is not None and intr is not None and depth.shape[:2] == bgr.shape[:2]:
                fx, fy, cx, cy = intr
                enriched: list[Detection] = []
                for i, d in enumerate(dets):
                    pos = project_bbox_to_3d(
                        d, depth, fx, fy, cx, cy, min_depth_m=self.min_depth_m, max_depth_m=self.max_depth_m
                    )
                    if d.class_name in ("trash_bin", "sink"):
                        rim_cams[i] = project_receptacle_rim_to_3d(
                            d, depth, fx, fy, cx, cy, min_depth_m=self.min_depth_m, max_depth_m=self.max_depth_m
                        )
                    enriched.append(replace(d, position_cam_m=pos) if pos is not None else d)
                dets = enriched

        self._publish_detections(msg.header, dets)
        base_positions = (
            self._transform_points_to_target(msg.header, [d.position_cam_m for d in dets])
            if self.use_depth
            else [None] * len(dets)
        )
        rim_base_positions = (
            self._transform_points_to_target(msg.header, rim_cams)
            if self.use_depth and any(p is not None for p in rim_cams)
            else [None] * len(dets)
        )
        self._publish_json(
            msg.header, dets, bgr.shape[1], bgr.shape[0], base_positions, rim_base_positions
        )
        if self.use_depth:
            self._publish_target_pose(msg.header, dets)
        if self.publish_debug and self.pub_debug.get_subscription_count() > 0:
            vis = draw_detections(
                bgr,
                dets,
                fps=self._fps_ema,
                backend_label=self.detector.backend_name,
                model_label=self.detector.model_label,
            )
            self.pub_debug.publish(bgr_to_image_msg(vis, msg.header, Image))

    def _publish_detections(self, header, dets: list[Detection]) -> None:
        arr = Detection2DArray()
        arr.header = header
        for d in dets:
            item = Detection2D()
            item.header = header
            item.bbox.center.position.x = d.cx
            item.bbox.center.position.y = d.cy
            item.bbox.size_x = d.width
            item.bbox.size_y = d.height
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = d.class_name
            hyp.hypothesis.score = float(d.score)
            if d.position_cam_m is not None:
                hyp.pose.pose.position.x = d.position_cam_m[0]
                hyp.pose.pose.position.y = d.position_cam_m[1]
                hyp.pose.pose.position.z = d.position_cam_m[2]
                hyp.pose.pose.orientation.w = 1.0
            item.results.append(hyp)
            arr.detections.append(item)
        self.pub_dets.publish(arr)

    def _transform_points_to_target(
        self, header, pts_cam: list[tuple[float, float, float] | None]
    ) -> list[tuple[float, float, float] | None]:
        out: list[tuple[float, float, float] | None] = [None] * len(pts_cam)
        if not pts_cam:
            return out
        if not self.target_frame or header.frame_id == self.target_frame:
            return list(pts_cam)
        if self.tf_buffer is None:
            return out
        try:
            from tf2_geometry_msgs import do_transform_pose_stamped

            tf = self.tf_buffer.lookup_transform(
                self.target_frame, header.frame_id, rclpy.time.Time(), timeout=Duration(seconds=0.05)
            )
        except Exception as exc:  # noqa: BLE001
            self.get_logger().debug(f"TF {header.frame_id}->{self.target_frame} unavailable: {exc}")
            return out
        for i, pt in enumerate(pts_cam):
            if pt is None:
                continue
            pose = PoseStamped()
            pose.header = header
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = pt
            pose.pose.orientation.w = 1.0
            try:
                tp = do_transform_pose_stamped(pose, tf)
                out[i] = (
                    float(tp.pose.position.x),
                    float(tp.pose.position.y),
                    float(tp.pose.position.z),
                )
            except Exception:  # noqa: BLE001
                continue
        return out

    def _publish_json(
        self,
        header,
        dets: list[Detection],
        image_w: int = 0,
        image_h: int = 0,
        base_positions: list[tuple[float, float, float] | None] | None = None,
        rim_base_positions: list[tuple[float, float, float] | None] | None = None,
    ) -> None:
        items = []
        for i, d in enumerate(dets):
            item = d.to_dict()
            if base_positions is not None and i < len(base_positions) and base_positions[i] is not None:
                bx, by, bz = base_positions[i]
                item["position_base_m"] = [round(bx, 4), round(by, 4), round(bz, 4)]
            if rim_base_positions is not None and i < len(rim_base_positions) and rim_base_positions[i] is not None:
                rx, ry, rz = rim_base_positions[i]
                item["rim_base_m"] = [round(rx, 4), round(ry, 4), round(rz, 4)]
            items.append(item)
        payload = {
            "stamp": round(header.stamp.sec + header.stamp.nanosec * 1e-9, 3),
            "frame_id": header.frame_id,
            "target_frame": self.target_frame,
            "image_size": [int(image_w), int(image_h)],
            "fps": round(self._fps_ema, 1),
            "detections": items,
        }
        self.pub_json.publish(String(data=json.dumps(payload)))

    def _publish_target_pose(self, header, dets: list[Detection]) -> None:
        with_3d = [d for d in dets if d.position_cam_m is not None]
        if not with_3d:
            return
        best = max(with_3d, key=lambda d: d.score)
        pose = PoseStamped()
        pose.header = header
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = best.position_cam_m
        pose.pose.orientation.w = 1.0

        if self.tf_buffer is not None and self.target_frame and header.frame_id != self.target_frame:
            try:
                from tf2_geometry_msgs import do_transform_pose_stamped

                tf = self.tf_buffer.lookup_transform(
                    self.target_frame, header.frame_id, rclpy.time.Time(), timeout=Duration(seconds=0.05)
                )
                pose = do_transform_pose_stamped(pose, tf)
            except Exception as exc:  # noqa: BLE001
                self.get_logger().debug(f"TF {header.frame_id}->{self.target_frame} unavailable: {exc}")
        self.pub_pose.publish(pose)

    def close(self) -> None:
        self.detector.close()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = YoloDetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
