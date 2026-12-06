# Navigation on NUCLEO-F767ZI

The `f767` base profile targets the `swerve_base_f767` STM32 firmware (`firmware` branch) over the ST-LINK VCP port on CN1 (115200, 8N1). The firmware module ID order is FR, FL, RL, RR; `swerve_driver` remaps commands and `STATE` feedback to the ROS convention (FL, FR, RL, RR). Motor sign inversions for IDs 1 and 3 are handled in firmware.

## Build and Launch

Required dependencies on the robot: ROS 2 Humble, Nav2, `robot_localization`, Point-LIO for Unitree L2, `pointcloud_to_laserscan`, `python3-serial`, and the Unitree L2 ROS 2 driver. Verify the host Ethernet IP matches the L2 configuration (see `ros2_ws/src/household_bringup/scripts/setup_l2_network.sh` for factory defaults). If the L2 driver is already publishing `/unilidar/cloud` in frame `unilidar_lidar`, pass `start_lidar:=false`.

```bash
cd ~/TaP-Coda/ros2_ws
source /opt/ros/humble/setup.bash
# Source external lidar/odometry workspaces if built separately:
source ~/point_lio_ws/install/local_setup.bash
source ~/unilidar_sdk2/unitree_lidar_ros2/install/local_setup.bash
colcon build --symlink-install --packages-up-to household_bringup
source install/setup.bash
ls -l /dev/serial/by-id/
```

The default profile binds to `/dev/serial/by-id/usb-STMicroelectronics_STM32_STLink_066DFF3932504E3043102625-if02`. For a different board, override via `base_port:=...`.

```bash
ros2 launch household_bringup robot.launch.py base_profile:=f767 rviz:=true
```

On a headless robot, omit `rviz:=true` and run RViz2 from a laptop on the same `ROS_DOMAIN_ID`. `ros2_ws/src/household_bringup/scripts/run_nav_demo.sh` uses the same F767 defaults (override workspace path with `WS=...`).

By default the profile loads the bundled `maps/flat.yaml` map from `household_bringup` (239 × 110 cells at 0.05 m/cell, `free_thresh: 0.196`). Pass a custom map via `map:=/absolute/path/to/map.yaml`.

## Navigation Tuning Notes

A 0.12–0.60 m vertical height band reduced false obstacles from uneven floors and overhanging arms. In the F767 profile this band is applied to both the local obstacle voxel layer and `/scan` (used by AMCL, the global costmap, and SLAM Toolbox). Override via `min_height`, `max_height`, and `scan_band`. Note that obstacles below 0.12 m or above 0.60 m (such as tabletops) are excluded from `/scan`. On planning failure, Nav2 clears costmaps, waits, and retries without automatic in-place spins or long reverses.

```bash
ros2_ws/src/household_bringup/scripts/run_nav_demo.sh map:=/path/to/map.yaml odometry:=ekf
```

## On-Robot Bringup Checks

1. Start with `mode:=base` while the wheels are lifted off the floor. Confirm all four `ddsm_ok` and `servo_ok` flags are `true` in `/swerve/state`. Zero velocity commands must yield zero odometry drift; forward commands must produce positive `linear.x` and counter-clockwise turns positive `angular.z`. The F767 profile uses 0.05 m wheel radius and 0.26 m wheelbase/track. Override measured geometry via `base_params:=/path/to/base_measured.yaml` and LiDAR mount extrinsics via `robot_config:=/path/to/robot_measured.yaml`.
2. Stop `mode:=base` and launch navigation. Keep the robot stationary at startup so Point-LIO initializes cleanly. `swerve_driver` publishes `/wheel_odom` from measured wheel RPM and steering angles. `lio_odom_bridge` transforms Point-LIO poses into `/lio_odom`. A planar `robot_localization` EKF fuses `/lio_odom` with `/wheel_odom` twists and publishes `/odom` and `odom → base_footprint` (for comparison, `odometry:=wheel` and `odometry:=lio` are also supported). AMCL publishes `map → odom` once initialized via **2D Pose Estimate** in RViz; verify scan-to-wall alignment before sending a **2D Goal Pose**.

```bash
ros2 topic echo /swerve/state --once
ros2 topic echo /map --once --qos-durability transient_local --field info
ros2 topic hz /lio_odom
ros2 topic hz /wheel_odom
ros2 topic hz /scan
ros2 run tf2_ros tf2_echo map base_footprint
ros2 lifecycle get /bt_navigator
```

Current `swerve_base_f767` firmware polls all four DDSM115 motors within every 20 ms cycle. Wheel odometry uses least-squares chassis twist estimation across all valid modules. On transient ST3215 reply misses, the driver holds the last valid steering angle up to 0.5 s before inhibiting drive; on transient DDSM115 reply misses, it tolerates up to 0.1 s (`ddsm_feedback_tolerance_s`), while any DDSM error code stops drive immediately.

## Manual Room Mapping

Stop any running navigation session. In two terminals, run `source_robot` (or `source ~/TaP-Coda/ros2_ws/install/setup.bash`):

- **Terminal 1:** `ros2_ws/src/household_bringup/scripts/manual_mapping.sh start` — starts SLAM Toolbox using the L2 scan and EKF odometry. Wait until the map appears in RViz (no initial pose needed).
- **Terminal 2:** `ros2_ws/src/household_bringup/scripts/manual_mapping.sh drive` — keyboard teleop (`i` forward, `,` reverse, `j`/`l` rotate, `k` stop). Commands go directly to `/cmd_vel` without Nav2 obstacle checks.

Stop the robot, let the map settle, and press `Ctrl+C` in Terminal 2 to save `.pgm` and `.yaml` into a new directory under `~/household_maps`. Additional snapshots can be saved with `manual_mapping.sh save` while Terminal 1 is running. Pass the saved YAML path to navigation via `map:=/path/to/map.yaml`.
