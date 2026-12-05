# Household-Bot (Jetson Orin NX) — Operations & Calibration Cheat Sheet

> **Jetson SSH:** `ssh orin@172.20.10.5` (password `orin`, passwordless key installed; hotspot LAN `172.20.10.5`)  
> **Jetson Power Mode:** `sudo nvpmodel -m 0 && sudo jetson_clocks` (`MAXN`, max clocks) · check with `nvpmodel -q`  
> **ROS 2 Discovery:** FastDDS server on `172.20.10.5:11811` + `~/.ros/fastdds_hotspot.xml`  
> **Rule:** Never run standalone `~/run_yolo_cam_live.sh` at the same time as `~/clean_table.sh`, `~/grasp_next.sh`, or `./run.sh infer` (exclusive D435 USB ownership).

---

## 1. Emergency Stop & Arm Safety
| Action | Command (on Jetson) |
| :--- | :--- |
| **Latch Base E-Stop** | `~/estop.sh` |
| **Clear Base E-Stop** | `~/estop_clear.sh` |
| **Stop mission / arms** | `Ctrl+C` in running terminal (disables torque on exit) |
| **Park arm safely to HOME + open + torque OFF** | `~/park_arm.sh right --open` · `~/park_arm.sh left --open` |
| **Park arm to HOME (keep grip) + torque OFF** | `~/park_arm.sh right` · `~/park_arm.sh left` |
| **Immediate torque OFF (support arm by hand!)** | `~/park_arm.sh right --torque-off` |
| **Spread both arms to `SCAN_WIDE` & hold** | `~/spread_arms.sh --hold` *(Enter folds back to `HOME`)* |

---

## 2. Mapping, Navigation & Remote RViz
### A. Mapping a New Room
```bash
# Jetson Terminal 1 — SLAM mapping + swerve base:
~/run_mapping.sh

# Jetson Terminal 2 — keyboard teleop (slow safe speeds):
~/run_teleop.sh

# Laptop Terminal — live RViz over hotspot:
/home/ilya/household_bot/robocup-ros2/scripts/rviz_remote.sh 172.20.10.5

# Jetson Terminal 3 — save map when done:
~/save_map.sh ~/household_maps/test_map
```

### B. Navigation on Recorded Map (MPPI Omni + Slow Reversing)
```bash
# Jetson Terminal 1 — default controller:=omni (0.16 m/s fwd, -0.08 m/s rev, 0.14 m/s lateral, footprint_padding 0.05 m):
~/run_nav.sh ~/household_maps/test_map.yaml

# Override footprint padding (e.g. 2 cm original, 5 cm default, 7 cm extra margin) or polygon:
~/run_nav.sh ~/household_maps/test_map.yaml footprint_padding:=0.03
~/run_nav.sh ~/household_maps/test_map.yaml footprint:='[[0.45, 0.24], [0.45, -0.24], [-0.23, -0.24], [-0.23, 0.24]]'

# Fallback to Regulated Pure Pursuit (forward-only) if ever needed:
~/run_nav.sh ~/household_maps/test_map.yaml controller:=demo

# Laptop Terminal — RViz (click "2D Pose Estimate" once after starting run_nav.sh):
/home/ilya/household_bot/robocup-ros2/scripts/rviz_remote.sh 172.20.10.5
```

### C. POI Calibration (`~/household_maps/locations.yaml`)
Drive the robot to the exact spot with `~/run_teleop.sh`, stop teleop, then save:
```bash
~/save_poi.sh home
~/save_poi.sh kitchen_table --type table --xy-tol 0.025 --yaw-tol-deg 2.5
~/save_poi.sh sink          --xy-tol 0.04 --yaw-tol-deg 3.0
~/save_poi.sh trash_bin     --xy-tol 0.04 --yaw-tol-deg 3.0

# List saved POIs:
~/visit_poi.sh --list

# Test Stage-1 Nav2 + Stage-2 swerve fine-dock to any POI:
~/visit_poi.sh kitchen_table
~/visit_poi.sh sink trash_bin home

# Test standalone fine-dock / lateral strafe (+left / -right metres, /scan-guarded):
~/strafe.sh 0.15
~/strafe.sh -0.15
```

---

## 3. YOLO11m-seg TensorRT Perception & Live Viewer
```bash
# Jetson Terminal — live D435 + TensorRT YOLO (safe alongside ~/run_nav.sh):
# Default (v5) or v6 weights:
~/run_yolo_cam_live.sh model:=/home/orin/household_bot/robocup-ros2/src/household_perception/weights/yolo11m_seg_6class_v6_aux_fp16.onnx

# Optional lower confidence test (e.g. sink threshold 0.47):
~/run_yolo_cam_live.sh model:=/home/orin/household_bot/robocup-ros2/src/household_perception/weights/yolo11m_seg_6class_v6_aux_fp16.onnx conf:=0.47

# Laptop Terminal — live annotated image view (/perception/debug_image):
/home/ilya/household_bot/robocup-ros2/scripts/view_yolo_remote.sh

# Pre-build & cache a new ONNX file to a 25W FP16 TensorRT .engine (one-time ~20 min):
source /opt/ros/humble/setup.bash && source ~/household_bot/robocup-ros2/install/setup.bash
ros2 run household_perception build_trt_engine --onnx /path/to/model.onnx --workspace-mb 512
```

---

## 4. Arm Calibration, Poses & Hand-Taught Trajectories (`~/can_grasp_dataset`)
### A. Servo Hardware & Safety Limits (rarely needed unless servo replaced)
```bash
cd ~/can_grasp_dataset
# Seed joint limits from ~/.cache/huggingface/lerobot/calibration/ into arm_*.yaml:
./run.sh scripts/seed_safety_limits.py --arm right --write
./run.sh scripts/seed_safety_limits.py --arm left  --write
```

### B. Gripper Threshold Calibration (can / cup / bowl)
```bash
cd ~/can_grasp_dataset
./run.sh scripts/calibrate_gripper.py --arm right --object can  --repeats 5
./run.sh scripts/calibrate_gripper.py --arm right --object cup  --repeats 5
./run.sh scripts/calibrate_gripper.py --arm right --object bowl --repeats 5
./run.sh scripts/calibrate_gripper.py --arm left  --object can  --repeats 5
```

### C. Record Named Poses by Hand (Torque OFF — No Leader Arm Needed!)
```bash
cd ~/can_grasp_dataset
# Add --force to overwrite an existing pose:
./run.sh scripts/record_pose.py --arm right --teach --force HOME PICK_START
./run.sh scripts/record_pose.py --arm right --teach --force SCAN_WIDE
./run.sh scripts/record_pose.py --arm right --teach --force TRANSPORT_CAN TRANSPORT_CUP TRANSPORT_BOWL
./run.sh scripts/record_pose.py --arm left  --teach --force HOME PICK_START SCAN_WIDE TRANSPORT_CAN TRANSPORT_CUP TRANSPORT_BOWL
```
*Controls:* hold arm in pose → **Enter** saves (`s` + Enter skips).

### D. Record & Test Drop-Off Trajectories by Hand (Torque OFF)
Saved in `~/can_grasp_dataset/config/trajectories/<name>.json`:
```bash
# Record (add --force to overwrite):
~/record_traj.sh --arm right --name sink_right --force
~/record_traj.sh --arm left  --name sink_left  --force
~/record_traj.sh --arm right --name bin_right  --force
~/record_traj.sh --arm left  --name bin_left   --force
```
*Controls:* **Enter / `c`** = carry waypoint (gentle) · **`v`** = carry upright · **`o`** = arrive holding + open gripper (`0.45 s` pause) · **`e`** = empty retract (fast) · **`h`** = append `HOME` & save · **`u`** = undo · **`q`** = abort.
```bash
# Dry-run validate against arm safety limits (no motion):
~/play_traj.sh --arm right --name sink_right --dry-run

# Live replay at sink / trash_bin:
~/play_traj.sh --arm right --name sink_right
~/play_traj.sh --arm right --name bin_right
```

---

## 5. Standalone ACT Policy Testing & Tuning (Headless)
*(Stop `~/run_yolo_cam_live.sh` first!)*
```bash
cd ~/can_grasp_dataset
# Right arm — can (default: 60 steps @ 30 Hz):
./run.sh infer --no-hud --arm right --object can  --model ~/outputs/can_right_v2

# Right arm — cup (default: 100 steps @ 30 Hz):
./run.sh infer --no-hud --arm right --object cup  --model ~/outputs/cup_right_v1

# Right arm — bowl (default: 100 steps @ 30 Hz):
./run.sh infer --no-hud --arm right --object bowl --model ~/outputs/bowl_right_v1

# Left arm — can (default: 50 steps @ 40 Hz):
./run.sh infer --no-hud --arm left  --object can  --model ~/outputs/can_left_v1

# Left arm — cup (default: 100 steps @ 30 Hz):
./run.sh infer --no-hud --arm left  --object cup  --model ~/outputs/cup_left_v1

# Left arm — bowl (default: 100 steps @ 30 Hz):
./run.sh infer --no-hud --arm left  --object bowl --model ~/outputs/bowl_left_v1
```
*Terminal keys:* `Enter` = start/retry · `o` = open gripper · `s` = `PICK_START` · `h` = `HOME` · `q` = quit (torque OFF).  
*Useful flags:* `--num-steps N`, `--hz-rate HZ`, `--temporal-ensemble-coeff 0.01` *(optional ACT temporal ensembling, OFF by default)*, `--verify-hold-s 0.45`, `--tail-s 0.10`, `--max-s 8`, `--max-retries 3`, `--no-keep-vertical`, `--dry-run`.

### Standalone Scan / Grasp / Drop-Off Bridges
```bash
~/scan_table.sh --frames 4                           # Scan table & print planned target/arm/strafe (no motion)
~/grasp_next.sh --no-strafe                          # Scan -> ACT+FSM one-shot grasp (arm only)
~/dropoff_scan.sh --arm right --object bowl          # Scan sink (uses conf=0.47) + solve 7-DOF IK (no motion)
~/dropoff_now.sh --arm right --object bowl --mode trajectory   # Run saved sink_right trajectory
~/dropoff_now.sh --arm right --object bowl --mode ik --no-strafe  # YOLO+depth rim + 7-DOF IK drop
```

---

## 6. Full Autonomous Demo (`clean_kitchen_table`)
1. **Jetson Terminal 1:** `~/run_nav.sh ~/household_maps/test_map.yaml` *(localize once in RViz via 2D Pose Estimate)*.
2. **Jetson Terminal 2:**
```bash
# Pre-flight check (POIs, ACT checkpoints, trajectories — no motion):
~/clean_table.sh --dry-run

# Single-hand, 1 object test:
~/clean_table.sh --single-hand --max-objects 1

# Full table clean (2-hand carry, up to N objects, 4 left-search strafes when empty):
~/clean_table.sh --max-objects 3

# Voice / ROS trigger listen mode:
~/clean_table.sh --listen
# Trigger: ros2 topic pub --once /mission/command std_msgs/msg/String "{data: 'clean_kitchen_table'}"
```
*Mission flags:* `--single-hand`, `--max-objects N`, `--skip-initial-nav`, `--no-strafe`, `--search-strafes 4`, `--search-step-m 0.18`, `--table-backup-m 0.10` *(backs up 10 cm from table before leaving; `0` disables)*, `--verify-pick` *(adds optional post-pick YOLO re-scan on top of built-in `0.45 s` gripper check)*, `--no-return-home`, `--dropoff-mode {trajectory,ik,auto}`. ACT CSV logging is disabled by default during mission (`act_runner.save_log: false`).

---

## 7. Key Configuration Files
| File | What it controls |
| :--- | :--- |
| `~/household_bot/robocup-ros2/src/household_perception/config/table_demo.yaml` | ACT policies & per-policy `num_steps`/`hz_rate`, asymmetric strafe caps (`left 0.45 / right 0.15`), `sink_conf_threshold: 0.47`, `yolo_model` (`v6`), drop-off trajectories, search strafes, mission defaults |
| `~/household_bot/robocup-ros2/src/household_base/config/base_slow.yaml` | Hard swerve speed/accel clamps (`0.16 m/s`, `0.45 rad/s`) |
| `~/household_bot/robocup-ros2/src/household_navigation/config/nav2_slow.yaml` | Nav2 MPPI Omni speeds & slow reverse (`vx_min: -0.08`, `vy_max: 0.14`) |
| `~/can_grasp_dataset/config/arm_right.yaml` & `arm_left.yaml` | Calibrated servo limits, gripper thresholds, `HOME` / `PICK_START` / `SCAN_WIDE` / `TRANSPORT_*` poses |
| `~/household_maps/locations.yaml` | Saved POIs (`home`, `kitchen_table`, `sink`, `trash_bin`) & fine-dock tolerances |
