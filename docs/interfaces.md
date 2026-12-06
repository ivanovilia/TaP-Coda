# Coda Interface Contracts

Specification of interfaces between subsystems of the **Coda** (`household_bot` / `VLA_Bot`) service robot (`400 × 420 mm` base, `0.5 m/s` max speed, `Unitree L2 4D LiDAR`, `NUCLEO-F767ZI` swerve controller, dual 6-DoF + gripper Extended SO-101 arms): STM32 microcontrollers (`firmware` branch), ROS 2 packages (`ros2_ws/`), and manipulation (`manipulation/`).

## 1. Low-Level Firmware (STM32) ↔ ROS 2

### 1.1. Mobile Base on NUCLEO-F767ZI (Protocol v2, Primary)

- **Link:** Jetson Orin (ROS 2 `household_base/swerve_driver`, `base_profile:=f767`) → ST-LINK USB VCP (`USART3`, 115200 8N1) → `swerve_base_f767` (STM32F767ZI, 216 MHz).
- **Actuator buses:** 4× Waveshare DDSM115 direct-drive hub motors (RS-485 `USART2`, 115200) and 4× Feetech ST3215 steering servos (half-duplex `USART6`, 1 Mbaud).
- **Module ID order in `swerve_base_f767`:** 1 = FR, 2 = FL, 3 = RL, 4 = RR. `swerve_driver` remaps commands and feedback to the ROS convention (FL, FR, RL, RR). Steering angle limit: `±100°` (`STEER_MAX_CDEG`).
- **Frame format:** `A5 5A type len payload... crc8` (CRC-8/MAXIM over `type + len + payload`, little-endian fields). Firmware header (`firmware` branch): `swerve_base_f767/Core/Inc/swerve_proto_v2.h`; Python implementation: `ros2_ws/src/household_base/household_base/wheel_proto.py`.

| `type` | Direction | Payload |
| :--- | :--- | :--- |
| `0x01 DRIVE` | Jetson → STM | `seq u8, flags u8, 4×{steer i16 (0.01°), speed i16 (0.1 rpm)}` |
| `0x02 STOP` | Jetson → STM | — |
| `0x03 CALIB` | Jetson → STM | `mask u8` (set current servo position as center) |
| `0x04 CONFIG` | Jetson → STM | `watchdog_ms u16, steer_speed u16, ddsm_accel u8` |
| `0x05 PING` | Jetson → STM | — (replies `0x82 PONG`) |
| `0x06 SET_DDSM_ID` / `0x07 SET_SERVO_ID` | Jetson → STM | `new_id u8` (single actuator connected on the bus) |
| `0x81 STATE` | STM → Jetson | 46 bytes: `seq u8, t_ms u32, status u8, 4×{steer_raw u16, wheel_pos u16, wheel_rpm i16, current i16, err u8, flags u8}`, 50 Hz |
| `0x83 TEXT` | STM → Jetson | Diagnostic text line |

- **Watchdog:** If no `DRIVE` frame arrives within `watchdog_ms` (default 250 ms), all hub motors are commanded to 0 rpm.

### 1.2. Legacy Mobile Base (Protocol v1: `swerve_master_f401` + 4× `swerve_wheel_f103`)

- **Link:** Jetson → USB-VCP (`USART2`) → `swerve_master_f401` → `USART1` (115200) → 4× `swerve_wheel_f103`.
- **Fixed 8-byte frame:** `[0]=0xAA`, `[1]=wheel_id (0..4)`, `[2]=cmd (0x01 SET / 0x02 CALIB)`, `[3..4]=angle i16 BE (-90..+90°)`, `[5..6]=speed i16 BE (-330..+330 rpm)`, `[7]=CRC8/MAXIM (poly 0x8C, init 0x00)`.
- **Watchdog:** 300 ms (`WHEEL_CMD_TIMEOUT_MS`), ROS driver rate 20 Hz.

### 1.3. Vertical Lift Column (`lift_stepper_f411`)

- **Link:** Jetson (`household_base/lift_driver`) → `USART2` (ASCII lines terminated by `\n` or `\r`) → STM32F411RE.
- **Mechanics:** `1000` steps/rev, software stroke `66,000` steps, speed `250..20,000` steps/s, acceleration `8,000` steps/s². NC limit switches to GND: `PB0` (top), `PB1` (bottom).
- **Commands:**
  - `<revs> <dir> <maxspeed>\n` — relative motion (`dir`: `+`/`1`/`cw` up, `-`/`-1`/`ccw` down).
  - `pos\n` → `POS: <pos> / travel <travel>\r\n`.
  - `lim\n` → `LIM: top=<0|1>  bot=<0|1>\r\n`.
  - `stop\n` → `OK: stop\r\n` (invoked on action cancellation and E-Stop).

## 2. Robot Description (URDF)

- **URDF:** `ros2_ws/src/household_bot_description/VLA_Bot_FOR_URDF_V2/VLA_Bot_FOR_URDF_V2.urdf`.
- **Meshes:** `ros2_ws/src/household_bot_description/VLA_Bot_FOR_URDF_V2/meshes/` (17 STL files).
- **Arm joints (14 in URDF):** `base_link` → `shoulder_l/r` → `column_arm_l/r` → `upper_arm_l/r` → `lower_arm_l/r` → `wrist_l/r` → `gripper_l/r` → `jaw_l/r`.
- **Head joints (2 DOF):** `head_yaw` (`±165°`), `head_pitch` (`-50°..+40°`). Cameras: `Camera_top`, `Camera_mid`.

## 3. ROS 2 Topics and Actions

### 3.1. Base, Navigation, and Missions

| Interface | Type | Producer → Consumer |
| :--- | :--- | :--- |
| `/cmd_vel` | `geometry_msgs/Twist` | Nav2 / teleop / fine_align → `swerve_driver` (0.5 s watchdog) |
| `/base/estop` | `std_msgs/Bool` | `stop_base.sh` / hardware button → `swerve_driver`, `lift_driver`, `mission_bt`, `clean_kitchen_table` |
| `/lio_odom` | `nav_msgs/Odometry` | `lio_odom_bridge` (from Point-LIO `/aft_mapped_to_init`) → `base_ekf` |
| `/wheel_odom` | `nav_msgs/Odometry` | `swerve_driver` (v2/F767) → `base_ekf` |
| `/odom` + TF `odom→base_footprint` | `nav_msgs/Odometry` | `base_ekf` (`robot_localization`) → Nav2 |
| `/swerve/state` | `household_interfaces/SwerveState` | `swerve_driver` → diagnostics |
| `/scan` | `sensor_msgs/LaserScan` | `pointcloud_to_laserscan` from `/unilidar/cloud` → AMCL / `slam_toolbox` |
| `lift/move` | `household_interfaces/action/MoveLift` | `lift_driver` ← `mission_bt` |
| `/lift/height` | `std_msgs/Float32` (m) | `lift_driver` |
| `navigate_to_pose`, `drive_on_heading`, `spin` | `nav2_msgs` actions | Nav2 ← `mission_bt` / `clean_kitchen_table` |
| `run_policy` | `vla_interfaces/action/RunPolicy` | `lerobot_ros2` ← `mission_bt` |
| `arm/move_to_named_pose` | `household_interfaces/action/MoveToNamedPose` | arm stack ← `mission_bt` |
| `/mission/command` | `std_msgs/String` | operator / voice → `mission_bt` / `clean_kitchen_table` |
| `/mission/status` | `household_interfaces/MissionStatus` | `mission_bt` → mission status |
| POIs | `~/household_maps/locations.yaml` | `save_location` / `poi_editor` → `mission_bt`, `clean_kitchen_table`, `visit_poi.py` |

### 3.2. Perception (`household_perception`)

| Interface | Type | Purpose |
| :--- | :--- | :--- |
| `/camera/color/image_raw` | `sensor_msgs/Image` | RealSense D435 RGB stream |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | Aligned D435 depth (`use_depth:=true`) |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | Camera intrinsics |
| `/perception/detections` | `vision_msgs/Detection2DArray` | YOLO11m-seg detections |
| `/perception/detections_json` | `std_msgs/String` | JSON detections (`class_name`, `score`, `bbox`, `position_cam_m`, `position_base_m`) for `grasp_bridge` and `clean_kitchen_table` |
| `/perception/target_pose` | `geometry_msgs/PoseStamped` | 3D pose of highest-confidence target |
| `/perception/debug_image` | `sensor_msgs/Image` | Annotated overlay (rendered only when subscribed) |

Detector classes: `can`, `cup`, `bowl`, `trash_bin`, `sink` (auxiliary 6th class `other_vessel` is filtered out in post-processing).

### 3.3. Wake-Word Detection, Voice Commands, and TTS (`koda_wakeword`)

The wake-word model for `"Coda"` is stored at `ros2_ws/src/koda_wakeword/models/koda.onnx` (synced from `my_custom_model/koda.onnx` on the `wakeword` branch); offline ASR is at `ros2_ws/src/koda_wakeword/models/vosk-model-small-en-us-0.15`; offline TTS (`tts_node` / `koda_tts.py`) runs quantized Kokoro-82M int8 ONNX with procedural audio cues over the Bluetooth speaker.

| Direction | Topic | Type | Purpose |
| :--- | :--- | :--- | :--- |
| Input (`use_microphone:=false`) | `/audio/raw` | `std_msgs/Int16MultiArray` | 16 kHz, 16-bit mono PCM (1280-sample / 80 ms chunks) |
| Input (`tts_node`) | `/koda/say` | `std_msgs/String` | Spoken response synthesized via Kokoro-82M + procedural audio cues |
| Output | `/koda/wakeword_detected` | `std_msgs/Bool` | Fires when `"Coda"` is detected |
| Output | `/koda/wakeword_score` | `std_msgs/Float32` | Model confidence `[0.0..1.0]` |
| Output | `/koda/wakeword_event` | `std_msgs/String` | JSON with `timestamp`, `score`, and model name |
| Output | `/koda/voice_command` | `std_msgs/String` | Recognized command text after wake-word |
| Output | `/koda/voice_intent` | `std_msgs/String` | JSON with `text`, `intent`, `reply`, `action`, `params`, and `timestamp` |

## 4. ROS 2 ↔ Manipulation (`manipulation/`)

- `clean_kitchen_table` spawns `manipulation/can_grasp_dataset/scripts/arm_worker.py` inside the `lerobot` conda environment (via `manipulation/can_grasp_dataset/run.sh`).
- `arm_worker.py` and `vla_can_grasp/hardware.py` import the `lerobot_robot_vla_arms` plugin (`manipulation/lerobot_robot_vla_arms/`), registering `extended_so101_follower` and `extended_so101_leader` (7 DOF: `base_pan` + 6 SO-101 joints).
- Before launching ACT grasping, `grasp_bridge` stops the ROS RealSense D435 node and `yolo_detector` so `pyrealsense2` and PyTorch have exclusive access to the USB camera and Jetson GPU.
- `can_grasp_dataset` directory lookup order: `CAN_GRASP_DIR` environment variable → `table_demo.yaml` path (`~/can_grasp_dataset`) → `<repo>/manipulation/can_grasp_dataset`.
