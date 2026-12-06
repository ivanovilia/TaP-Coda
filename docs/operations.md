# Jetson Orin Operations & Calibration Cheat Sheet

Daily commands for running and calibrating **Coda** (`VLA_Bot`) on **NVIDIA Jetson Orin 16 GB**. In every new ROS 2 terminal, run `source_robot` first (installed in `~/.bashrc` by `scripts/setup_jetson_orin.sh`).

Enable maximum Jetson performance mode:

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
nvpmodel -q
```

**RealSense D435 exclusive-access rule:** do not run `live_detection.launch.py` concurrently with `clean_kitchen_table`, `grasp_bridge`, or `can_grasp_dataset/run.sh infer` — only one process can own the D435 USB interface at a time.

## 1. Emergency Stop and Arm Parking

| Action | Command |
| :--- | :--- |
| Engage base & lift E-Stop | `ros2_ws/src/household_bringup/scripts/stop_base.sh` |
| Release E-Stop | `ros2_ws/src/household_bringup/scripts/stop_base.sh release` |
| Stop mission or arms | `Ctrl+C` in terminal (disables servo torque) |
| Park arm at `HOME` and open gripper | `cd manipulation/can_grasp_dataset && ./run.sh scripts/park_arm.py --arm right --open` |
| Park arm at `HOME` keeping grip | `cd manipulation/can_grasp_dataset && ./run.sh scripts/park_arm.py --arm right` |
| Disable torque immediately (support arm!) | `cd manipulation/can_grasp_dataset && ./run.sh scripts/park_arm.py --arm right --torque-off` |
| Spread both arms to `SCAN_WIDE` and hold | `cd manipulation/can_grasp_dataset && ./run.sh scripts/spread_arms.py --hold` |

Pass `--arm left` for the left manipulator.

## 2. Mapping, Navigation, and POIs

### Recording a New Map

```bash
# Terminal 1 (Jetson) — F767 base + Unitree L2 + Point-LIO + SLAM Toolbox:
ros2_ws/src/household_bringup/scripts/manual_mapping.sh start rviz:=false

# Terminal 2 (Jetson) — keyboard teleop and auto-save on Ctrl+C:
ros2_ws/src/household_bringup/scripts/manual_mapping.sh drive

# Laptop (optional) — remote RViz2:
bash scripts/rviz_remote.sh
```

Save the map manually at any time:

```bash
ros2 run nav2_map_server map_saver_cli -f ~/household_maps/test_map --fmt pgm --free 0.196 --occ 0.65
```

### Saved-Map Navigation (MPPI Omni)

```bash
# Terminal 1 (Jetson):
ros2 launch household_bringup robot.launch.py \
  mode:=navigation base_profile:=f767 controller:=omni \
  map:=$HOME/household_maps/test_map.yaml rviz:=false

# Override footprint padding (default 0.05 m):
ros2 launch household_bringup robot.launch.py \
  mode:=navigation base_profile:=f767 controller:=omni \
  map:=$HOME/household_maps/test_map.yaml footprint_padding:=0.03 rviz:=false

# Fallback Regulated Pure Pursuit controller (forward-only):
ros2 launch household_bringup robot.launch.py \
  mode:=navigation base_profile:=f767 controller:=demo \
  map:=$HOME/household_maps/test_map.yaml rviz:=false
```

After launch, set the robot's initial pose in RViz using **2D Pose Estimate**.

### Points of Interest (`~/household_maps/locations.yaml`)

Drive the robot to each location, stop teleop, and record the POI:

```bash
ros2 run household_navigation save_location home
ros2 run household_navigation save_location kitchen_table --type table --xy-tol 0.025 --yaw-tol-deg 2.5
ros2 run household_navigation save_location sink          --xy-tol 0.04  --yaw-tol-deg 3.0
ros2 run household_navigation save_location trash_bin     --xy-tol 0.04  --yaw-tol-deg 3.0
```

Verify navigation and fine-docking (Stage-1 Nav2 + Stage-2 swerve fine alignment):

```bash
python3 scripts/visit_poi.py --list
python3 scripts/visit_poi.py kitchen_table
python3 scripts/visit_poi.py sink trash_bin home
```

Lateral strafe with `/scan` obstacle checking (`+` left, `-` right, meters):

```bash
ros2 run household_navigation fine_align --strafe 0.15
ros2 run household_navigation fine_align --strafe -0.15
```

## 3. YOLO11m-seg Detection (TensorRT / ONNX)

```bash
# One-time TensorRT FP16 .engine build in ~/.cache/household_perception/:
ros2 run household_perception build_trt_engine --workspace-mb 512

# Build .engine for a custom weights file (e.g. v6):
ros2 run household_perception build_trt_engine \
  --onnx ros2_ws/src/household_perception/weights/yolo11m_seg_6class_v6_aux_fp16.onnx \
  --workspace-mb 512

# Headless live detection on Jetson with RealSense D435:
ros2 launch household_perception live_tensorrt.launch.py camera:=realsense use_depth:=true view:=false

# View /perception/debug_image from a laptop:
bash scripts/view_yolo_remote.sh
```

## 4. Arm Calibration, Named Poses, and Drop-Off Trajectories

Run these commands from `manipulation/can_grasp_dataset/`:

```bash
cd manipulation/can_grasp_dataset
```

Seed joint safety limits from LeRobot calibration (`~/.cache/huggingface/lerobot/calibration/`) into `config/arm_*.yaml`:

```bash
./run.sh scripts/seed_safety_limits.py --arm right --write
./run.sh scripts/seed_safety_limits.py --arm left  --write
```

Calibrate gripper thresholds for `can`, `cup`, and `bowl`:

```bash
./run.sh scripts/calibrate_gripper.py --arm right --object can  --repeats 5
./run.sh scripts/calibrate_gripper.py --arm right --object cup  --repeats 5
./run.sh scripts/calibrate_gripper.py --arm right --object bowl --repeats 5
./run.sh scripts/calibrate_gripper.py --arm left  --object can  --repeats 5
```

Record named poses by hand with torque disabled (no leader arm required; hold the arm and press `Enter`, `s` skips):

```bash
./run.sh scripts/record_pose.py --arm right --teach --force HOME PICK_START SCAN_WIDE TRANSPORT_CAN TRANSPORT_CUP TRANSPORT_BOWL
./run.sh scripts/record_pose.py --arm left  --teach --force HOME PICK_START SCAN_WIDE TRANSPORT_CAN TRANSPORT_CUP TRANSPORT_BOWL
```

Record and verify drop-off trajectories in `config/trajectories/<name>.json` (keys: `Enter`/`c` carry waypoint, `v` vertical, `o` open gripper, `e` fast empty return, `h` append `HOME` and save, `u` undo waypoint, `q` quit):

```bash
./run.sh scripts/record_trajectory.py --arm right --name sink_right --force
./run.sh scripts/record_trajectory.py --arm left  --name sink_left  --force
./run.sh scripts/record_trajectory.py --arm right --name bin_right  --force
./run.sh scripts/record_trajectory.py --arm left  --name bin_left   --force

# Validate against joint limits without motion:
./run.sh scripts/exec_waypoints.py --arm right --name sink_right --dry-run

# Execute on the robot:
./run.sh scripts/exec_waypoints.py --arm right --name sink_right
```

## 5. Standalone ACT Policy & Bridge Tests

Stop live YOLO detection before running:

```bash
cd manipulation/can_grasp_dataset
./run.sh infer --no-hud --arm right --object can  --model ~/outputs/can_right_v2
./run.sh infer --no-hud --arm right --object cup  --model ~/outputs/cup_right_v1
./run.sh infer --no-hud --arm right --object bowl --model ~/outputs/bowl_right_v1
./run.sh infer --no-hud --arm left  --object cup  --model ~/outputs/cup_left_v1
./run.sh infer --no-hud --arm left  --object bowl --model ~/outputs/bowl_left_v1
```

Terminal keys in `infer --no-hud`: `Enter` start/retry, `o` open gripper, `s` move to `PICK_START`, `h` move to `HOME`, `q` quit and disable torque.

Standalone ROS 2 bridge checks:

```bash
ros2 run household_perception grasp_bridge --scan-only --frames 4
ros2 run household_perception grasp_bridge --no-strafe
ros2 run household_perception dropoff_bridge --arm right --object bowl --scan-only
ros2 run household_perception dropoff_bridge --arm right --object bowl --mode trajectory
```

## 6. Autonomous Table Cleanup (`clean_kitchen_table`)

1. Terminal 1 on Jetson: launch navigation (`robot.launch.py mode:=navigation base_profile:=f767 controller:=omni`) and set the initial pose in RViz.
2. Terminal 2 on Jetson: run preflight and mission:

```bash
# Dry-run preflight (no motion):
ros2 run household_perception clean_kitchen_table --dry-run

# Single-object single-arm test:
ros2 run household_perception clean_kitchen_table --single-hand --max-objects 1

# Full cleanup loop (dual-arm transport, up to 3 objects):
ros2 run household_perception clean_kitchen_table --max-objects 3

# Listen for trigger on /mission/command:
ros2 run household_perception clean_kitchen_table --listen
# Trigger from another terminal:
ros2 topic pub --once /mission/command std_msgs/msg/String "{data: 'clean_kitchen_table'}"
```

Key flags: `--single-hand`, `--max-objects N`, `--skip-initial-nav`, `--no-strafe`, `--search-strafes 4`, `--search-step-m 0.18`, `--table-backup-m 0.10`, `--verify-pick`, `--no-return-home`, `--dropoff-mode {trajectory,ik,auto}`.

## 7. Key Configuration Files

| File | Purpose |
| :--- | :--- |
| `ros2_ws/src/household_perception/config/table_demo.yaml` | ACT checkpoint paths, `num_steps`/`hz_rate`, strafe limits, `sink_conf_threshold: 0.47`, `yolo_model`, drop-off trajectories |
| `ros2_ws/src/household_base/config/base_f767.yaml` | F767 port, wheel ID order, chassis geometry, watchdog |
| `ros2_ws/src/household_base/config/base_slow.yaml` | Base velocity and acceleration limits (`0.16 m/s`, `0.45 rad/s`) |
| `ros2_ws/src/household_navigation/config/nav2_slow.yaml` | MPPI Omni speed limits (`vx_min: -0.08`, `vy_max: 0.14`) |
| `manipulation/can_grasp_dataset/config/arm_right.yaml`, `arm_left.yaml` | Arm ports, joint limits, gripper thresholds, named poses |
| `~/household_maps/locations.yaml` | POI coordinates (`home`, `kitchen_table`, `sink`, `trash_bin`) and docking tolerances |
