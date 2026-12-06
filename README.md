# TaP-Coda — `ros2` Branch

Standalone ROS 2 Humble workspace (Ubuntu 22.04 `aarch64` / `x86_64`) for the **Coda** (`household_bot` / `VLA_Bot`) domestic service robot. For the unified Jetson Orin workspace including manipulation packages, use the `main` branch.

## Packages in `src/`

| Package | Purpose |
| :--- | :--- |
| `household_interfaces` | Messages and actions for base (`SwerveState`), lift (`MoveLift`), arms (`MoveToNamedPose`), and missions (`MissionStatus`) |
| `household_bot_description` | URDF model `VLA_Bot_FOR_URDF_V2.urdf` (16 joints) and 17 STL meshes |
| `household_base` | 4WD swerve (`swerve_driver`, F767/v2/v1 protocols) and torso lift (`lift_driver`) drivers, `wheel_test` CLI |
| `household_navigation` | Point-LIO bridge (`lio_odom_bridge`), EKF configs, Nav2 (MPPI Omni & RPP), `fine_align`, `save_location`, `poi_editor`, `pcd_to_map` |
| `household_perception` | YOLO11m-seg segmentation on TensorRT and ONNX Runtime (`yolo_detector`, `yolo11m_seg_6class_v5_aux_fp16.onnx`), `clean_kitchen_table`, `grasp_bridge`, `dropoff_bridge`, 6-DoF + gripper Extended SO-101 kinematics |
| `household_bt` | Mission behavior tree (`mission_bt` via `py_trees`) and voice intent parser |
| `household_bringup` | Launch files (`robot.launch.py`, `description.launch.py`, `handheld.launch.py`), sample map `maps/flat.yaml`, service scripts |
| `koda_wakeword` | Offline `"Coda"` wake-word detector (`koda.onnx`, `openWakeWord`), offline Vosk ASR (`vosk-model-small-en-us-0.15`), and quantized Kokoro-82M TTS (`tts_node`) |
| `vla_interfaces` | `RunPolicy` action interface |
| `lerobot_ros2` | ROS 2 action server and client (`policy_action_server`, `policy_action_client`) for LeRobot policies |

## Build

```bash
source /opt/ros/humble/setup.bash
# Source external Unitree L2 and Point-LIO workspaces if installed separately:
[ -f ~/point_lio_ws/install/local_setup.bash ] && source ~/point_lio_ws/install/local_setup.bash
[ -f ~/unilidar_sdk2/unitree_lidar_ros2/install/local_setup.bash ] && source ~/unilidar_sdk2/unitree_lidar_ros2/install/local_setup.bash

rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

Verify TensorRT dependencies on Jetson Orin (JetPack 6, CUDA 12.6) with `src/household_perception/scripts/install_trt_deps.sh`.

## Common Launches

```bash
# F767 base only (test on lifted wheels)
ros2 launch household_bringup robot.launch.py mode:=base base_profile:=f767

# Saved-map navigation (MPPI Omni controller)
ros2 launch household_bringup robot.launch.py mode:=navigation base_profile:=f767 controller:=omni map:=$HOME/household_maps/test_map.yaml rviz:=false

# Emergency stop latch (base and lift)
src/household_bringup/scripts/stop_base.sh

# Live TensorRT YOLO11m-seg detection with RealSense D435
ros2 launch household_perception live_tensorrt.launch.py camera:=realsense use_depth:=true view:=false

# Offline "Coda" wake-word, speech recognition, and Kokoro-82M TTS
ros2 launch koda_wakeword wakeword.launch.py threshold:=0.5 enable_tts:=true
```

See `docs/` for detailed F767 navigation notes and troubleshooting.

## License

Licensed under the [Apache License 2.0](LICENSE).
