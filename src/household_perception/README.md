# `household_perception` — YOLO11m-seg on NVIDIA TensorRT and ONNX Runtime

Instance segmentation and object detection package (**YOLO11m-seg**, bundled weights `weights/yolo11m_seg_6class_v5_aux_fp16.onnx`, FP16 `800×800`, 5 target classes `can`, `bowl`, `cup`, `trash_bin`, `sink` plus auxiliary rejection class `other_vessel` filtered out in post-processing; `conf=0.75`, `max_fps=20`) accelerated with **NVIDIA TensorRT** or **ONNX Runtime** (CUDA/CPU) for ROS 2 Humble on Jetson Orin and x86_64 GPUs.

## Key Features

- **Per-device `.engine` caching:** TensorRT engines are not portable across GPU architectures (`sm_75` vs Jetson Orin `sm_87`) or TensorRT versions. Only the ONNX model (`weights/yolo11m_seg_6class_v5_aux_fp16.onnx`) is committed; `.engine` files are built once per device under `~/.cache/household_perception/`.
- **Backend launch files:**
  - `live_onnx.launch.py` / `perception_onnx.launch.py` — ONNX Runtime (works without TensorRT).
  - `live_tensorrt.launch.py` / `perception_tensorrt.launch.py` — NVIDIA TensorRT (FP16).
  - `live_detection.launch.py` / `perception.launch.py` — `auto` mode (TensorRT if available, else ONNX Runtime).
- **Adaptive GPU workspace (`workspace_mb: 0`):** selects TensorRT workspace based on available GPU / unified memory (`≤4.5 GB → 256 MiB`, `≤9 GB → 512 MiB`, `>9 GB → 1024 MiB`).
- **TensorRT 8.x & 10.x compatibility (JetPack 5/6):** selects `execute_async_v3` or `execute_async_v2` automatically and uses PyTorch CUDA or `cuda-python` for device buffers.
- **No `cv_bridge` dependency:** converts `sensor_msgs/Image` directly via NumPy to avoid NumPy 1.x/2.x ABI conflicts in ROS 2 Humble.

## 1. Build

```bash
cd ~/TaP-Coda/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select household_perception household_bringup
source install/setup.bash
```

Install runtime dependencies on an NVIDIA device via `ros2_ws/src/household_perception/scripts/install_trt_deps.sh`.

## 2. Pre-Build TensorRT Engine (Optional)

Avoid the 30–90 s first-run ONNX → TensorRT compilation delay on the robot:

```bash
ros2 run household_perception build_trt_engine
# Or with an explicit workspace cap:
ros2 run household_perception build_trt_engine --workspace-mb 512
```

## 3. Standalone Inference & Benchmark (No ROS 2 Required)

```bash
# Latency benchmark (p50/p95 ms, FPS)
ros2 run household_perception test_yolo_trt --source benchmark --iters 100

# Single image or folder
ros2 run household_perception test_yolo_trt --source /path/to/photo.jpg --save-dir /tmp/yolo_out

# Live USB camera or video file
ros2 run household_perception test_yolo_trt --source 0 --show
```

## 4. ROS 2 Launch

### All-in-one (Camera + Detector + Optional Viewer)

```bash
ros2 launch household_perception live_detection.launch.py
ros2 launch household_perception live_detection.launch.py view:=false
ros2 launch household_perception live_detection.launch.py camera:=/dev/video6
ros2 launch household_perception live_detection.launch.py camera:=realsense use_depth:=true
```

### Detector Only (Camera Already Running)

```bash
ros2 launch household_perception perception.launch.py
ros2 launch household_perception perception.launch.py use_depth:=true
```

### Full Robot Bringup (`household_bringup`)

```bash
ros2 launch household_bringup robot.launch.py \
  base_profile:=f767 \
  perception:=true \
  perception_use_depth:=true
```

## ROS 2 Topics

| Direction | Topic | Type | Description |
| :--- | :--- | :--- | :--- |
| Input | `/camera/camera/color/image_raw` | `sensor_msgs/Image` | RGB/BGR camera stream (`image_topic`) |
| Input (opt.) | `/camera/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | Aligned RealSense D435 depth (`use_depth:=true`) |
| Input (opt.) | `/camera/camera/color/camera_info` | `sensor_msgs/CameraInfo` | Camera intrinsics (`use_depth:=true`) |
| Output | `/perception/detections` | `vision_msgs/Detection2DArray` | Standard ROS 2 detections |
| Output | `/perception/detections_json` | `std_msgs/String` | JSON for `household_bt` and bridges (`class_name`, `score`, `bbox`, `position_cam_m`) |
| Output (opt.) | `/perception/target_pose` | `geometry_msgs/PoseStamped` | 3D pose of top-scoring target (in `base_footprint` when TF is available) |
| Output | `/perception/debug_image` | `sensor_msgs/Image` | Annotated image (rendered only when subscribed) |
