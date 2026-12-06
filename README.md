# TaP-Coda — Coda Domestic Service Robot

Onboard software stack for the **Coda** (`household_bot` / `VLA_Bot`) dual-arm domestic service robot, targeting **NVIDIA Jetson Orin 16 GB** (JetPack 6.2, Ubuntu 22.04 `aarch64`, ROS 2 Humble). Developed by team **Teleoperated and Proud** (Moscow Institute of Physics and Technology, National Research University) for **RoboCup@Home 2027 Open Platform League (OPL)**.

**Qualification Materials:** [Project Website](https://ivanovilia.github.io/TaP-Coda/) · [Team Description Paper (PDF)](https://ivanovilia.github.io/TaP-Coda/assets/docs/Teleoperated_and_Proud_2027_OPL_TDP.pdf) · [Qualification Video (YouTube)](https://youtu.be/ssM8jPUcPZI)

This repository packages all runtime code needed on the robot without Git submodules or Git LFS. The largest checked-in model file is 45 MB (`yolo11m_seg_6class_v5_aux_fp16.onnx`). Offline simulation models (PyBullet / MATLAB Simscape) are maintained separately and not bundled here; only the unified 16-DoF URDF (`household_bot_description`) is published in this repository.

## Repository Branches

Each major subsystem is also available as a standalone branch. On Jetson Orin, clone `main` — it contains everything needed to build and run on the robot.

| Branch | Purpose | Required on Jetson |
| :--- | :--- | :--- |
| `main` | Unified Jetson Orin workspace (`ros2_ws`, `manipulation`, `scripts`, `docs`) | Yes (default) |
| `ros2` | Standalone 10-package ROS 2 Humble workspace | Included in `main` |
| `manipulation` | `can_grasp_dataset` inference/recording and `lerobot_robot_vla_arms` plugin | Included in `main` |
| `firmware` | STM32 firmware (`swerve_base_f767`, `lift_stepper_f411`, `swerve_base_f401`, legacy `f401`/`f103`) | No (flashed from PC) |
| `wakeword` | Training and evaluation for the `"Coda"` wake-word model (`openWakeWord`) | No (`koda.onnx` is in `main`) |
| `gh-pages` | Project website (`https://ivanovilia.github.io/TaP-Coda/`) | No (GitHub Pages) |

Clone `main` only on Jetson:

```bash
git clone --single-branch -b main https://github.com/ivanovilia/TaP-Coda.git ~/TaP-Coda
```

Switch to firmware or wake-word training on a development workstation:

```bash
git checkout firmware
git checkout wakeword
```

## Layout of `main`

```text
TaP-Coda/
├── docs/
│   ├── interfaces.md                    # STM32 protocols, URDF, ROS 2 topics & actions
│   ├── operations.md                    # Daily launch, calibration, and E-Stop commands
│   ├── navigation_f767.md               # Navigation on NUCLEO-F767ZI, Unitree L2 & Point-LIO
│   ├── navigation_plan.md               # Navigation architecture and mapping overview
│   ├── known_issues_f767_navigation.md  # Known F767 / Point-LIO limitations and fixes
│   └── handheld_test.md                 # Handheld navigation bench test (laptop + L2)
├── scripts/
│   ├── setup_jetson_orin.sh             # Full environment setup & build on Jetson Orin
│   ├── deploy_to_jetson.sh              # SSH sync from development laptop to Jetson
│   ├── rviz_remote.sh                   # Remote RViz2 helper from laptop
│   ├── view_yolo_remote.sh              # Remote viewer for /perception/debug_image
│   └── visit_poi.py                     # Navigate and verify saved POIs
├── ros2_ws/src/
│   ├── household_interfaces/            # Messages and actions for base, lift, and missions
│   ├── household_bot_description/       # URDF (VLA_Bot_FOR_URDF_V2) and 17 STL meshes
│   ├── household_base/                  # 4WD swerve (F767/v2/v1) and lift (F411) drivers
│   ├── household_navigation/            # Point-LIO bridge, EKF, Nav2 configs, fine_align, POI tools
│   ├── household_perception/            # YOLO11m-seg (TensorRT/ONNX), clean_kitchen_table, IK
│   ├── household_bt/                    # Mission behavior tree (py_trees) and voice intents
│   ├── household_bringup/               # Robot launch files and service scripts
│   ├── koda_wakeword/                   # Offline "Coda" wake-word (koda.onnx), Vosk ASR & Kokoro-82M TTS
│   ├── vla_interfaces/                  # RunPolicy action interface
│   └── lerobot_ros2/                    # ROS 2 action server and client for LeRobot policies
└── manipulation/
    ├── can_grasp_dataset/               # ACT inference (arm_worker, infer_can_grasp), configs & trajectories
    └── lerobot_robot_vla_arms/          # LeRobot plugin for dual 6-DoF + gripper Extended SO-101 arms
```

## Hardware Configuration

- **Platform:** **Coda** (`400 × 420 mm` base footprint, `1.02–1.42 m` height, `25 kg` mass, `0.5 m/s` max linear speed).
- **Onboard compute:** NVIDIA Jetson Orin 16 GB (JetPack 6.2, L4T R36.5, CUDA 12.6).
- **Mobile base:** 4WD swerve drive controlled by STM32 `NUCLEO-F767ZI` (protocol v2 over ST-LINK USB VCP, `50 Hz` telemetry, `250 ms` watchdog, `±100°` steering limit, 4× Waveshare DDSM115 direct-drive hub motors on RS-485, 4× Feetech ST3215 steering servos).
- **Vertical lift:** Stepper-driven telescoping torso column (`401 mm` stroke, `66,000` steps) controlled by `STM32F411RE` (`lift_stepper_f411`) with top/bottom NC limit switches.
- **LiDAR & odometry:** Front-mounted Unitree L2 4D LiDAR over Ethernet (`192.168.1.62`, host `192.168.1.2/24`), Point-LIO, `robot_localization` EKF fusing wheel odometry, `slam_toolbox` / AMCL, and Nav2 MPPI Omni.
- **Cameras:** Intel RealSense D435 on the 2-DoF pan-tilt head (`±165°` pan, `-50°..+40°` tilt), right-wrist ELP-USBGS1200P01 (2.3 MP AR0234 global shutter), and left-wrist Arducam OV2311 (2 MP global shutter).
- **Manipulators:** Dual 6-DoF + gripper Extended SO-101 arms (14 actuated joints total: 6 stock SO-101 joints + `base_pan` ID 7, custom geared shoulders, tuned Feetech STS3215 servos).
- **Tableware dataset & ACT policies:** 579 curated bilateral teleoperation episodes (54,533 frames, 61 held-out validation episodes: 215 cans, 200 cups, 164 bowls) trained with ACT (ResNet-18 dual-camera backbone, 4-encoder/1-decoder transformer, chunk size 100) on an RTX 3090 and executed onboard at 30 Hz under FSM supervision.
- **Voice HRI:** Bluetooth speaker (16 kHz mono PCM audio I/O), custom `koda.onnx` wake-word model (`openWakeWord` for `"Coda"`), offline Vosk ASR (`vosk-model-small-en-us-0.15`), and quantized Kokoro-82M TTS with procedural audio cues.

## Setup on Jetson Orin

1. Clone the repository on Jetson:

```bash
git clone --single-branch -b main https://github.com/ivanovilia/TaP-Coda.git ~/TaP-Coda
cd ~/TaP-Coda
```

2. Run the automated setup script. It installs udev rules, ROS 2 Humble dependencies, Nav2, RealSense, Unitree L2 SDK (`aarch64`), Point-LIO (with `imu_meas_omg_cov: 1000.0`), builds `ros2_ws`, provisions Miniforge3 with the `lerobot` environment (Python 3.10, PyTorch 2.8.0 `cu126`, LeRobot), installs `lerobot_robot_vla_arms` and `vla-can-grasp`, copies base calibrations, and adds `source_robot` / `source_lerobot` helpers to `~/.bashrc`:

```bash
bash scripts/setup_jetson_orin.sh
```

Partial installation modes:

```bash
bash scripts/setup_jetson_orin.sh --nav-only    # OS, ROS 2, Unitree L2, Point-LIO, ros2_ws only
bash scripts/setup_jetson_orin.sh --manip-only  # Miniforge3, CUDA PyTorch, LeRobot, arm plugin only
bash scripts/setup_jetson_orin.sh --skip-eth    # Skip unitree-l2 Ethernet profile setup
```

3. Re-login (or reboot Jetson) so `dialout`, `video`, `plugdev`, and `audio` groups take effect, then verify:

```bash
source_robot
ros2 pkg list | grep -E "household_|koda_wakeword|lerobot_ros2|vla_interfaces"
```

Switch Jetson Orin to maximum performance (`MAXN`) before running missions:

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
```

## Runtime Artifacts Stored Outside Git

Room-specific maps and large trained ACT policy checkpoints are kept outside Git on Jetson:

- **Maps & POIs:** `~/household_maps/<map>.yaml`, `~/household_maps/<map>.pgm`, and `~/household_maps/locations.yaml`. A sample map (`maps/flat.yaml`) is bundled in `household_bringup`.
- **Trained ACT checkpoints:** `~/outputs/can_right_v2`, `~/outputs/cup_right_v1`, `~/outputs/bowl_right_v1`, `~/outputs/cup_left_v1`, `~/outputs/bowl_left_v1` (configured in `ros2_ws/src/household_perception/config/table_demo.yaml`).
- **Object detector:** `yolo11m_seg_6class_v5_aux_fp16.onnx` is bundled in `ros2_ws/src/household_perception/weights/`. The TensorRT `.engine` is compiled once per target GPU in `~/.cache/household_perception/`.

## Quick Start on the Robot

Source the workspace in each new terminal with `source_robot`.

Emergency stop latch (base and lift):

```bash
ros2_ws/src/household_bringup/scripts/stop_base.sh
ros2_ws/src/household_bringup/scripts/stop_base.sh release
```

Verify base communication with wheels off the ground:

```bash
ros2 launch household_bringup robot.launch.py mode:=base base_profile:=f767
ros2 topic echo /swerve/state --once
```

Map a new room (Terminal 1 starts mapping, Terminal 2 runs keyboard teleop and saves the map on `Ctrl+C`):

```bash
ros2_ws/src/household_bringup/scripts/manual_mapping.sh start
ros2_ws/src/household_bringup/scripts/manual_mapping.sh drive
```

Autonomous navigation on a saved map (MPPI Omni controller):

```bash
ros2 launch household_bringup robot.launch.py \
  mode:=navigation base_profile:=f767 controller:=omni \
  map:=$HOME/household_maps/test_map.yaml rviz:=false
```

Pre-build the TensorRT FP16 engine for YOLO11m-seg (once on Jetson):

```bash
ros2 run household_perception build_trt_engine --workspace-mb 512
```

Run the autonomous tabletop cleanup scenario (`clean_kitchen_table`) alongside navigation:

```bash
# Dry-run preflight check (POIs, ACT checkpoints, trajectories; no motion)
ros2 run household_perception clean_kitchen_table --dry-run

# Live run (up to 3 objects, dual-arm transport)
ros2 run household_perception clean_kitchen_table --max-objects 3

# Wait for ROS 2 trigger on /mission/command
ros2 run household_perception clean_kitchen_table --listen
```

Do not run standalone `household_perception` live detection simultaneously with `clean_kitchen_table`, `grasp_bridge`, or `can_grasp_dataset/run.sh infer` — only one process may hold the RealSense D435 USB device.

Launch offline wake-word, speech recognition, and Kokoro-82M TTS (`"Coda"` + Vosk ASR + `tts_node`):

```bash
ros2 launch koda_wakeword wakeword.launch.py threshold:=0.5 enable_tts:=true
```

See [docs/operations.md](docs/operations.md) for detailed arm calibration, trajectory recording, POI checks, and remote RViz commands, and [docs/interfaces.md](docs/interfaces.md) for STM32 protocols and ROS 2 topic/action contracts.

## Offline Unit Tests (No Hardware Required)

```bash
# ROS 2 package unit tests
PYTHONPATH=ros2_ws/src/household_navigation:ros2_ws/src/household_bringup:ros2_ws/src/household_perception:ros2_ws/src/household_base:ros2_ws/src/household_bt \
  python3 -m pytest -p no:launch_testing \
    ros2_ws/src/household_base/test \
    ros2_ws/src/household_navigation/test \
    ros2_ws/src/household_bringup/test \
    ros2_ws/src/household_perception/test \
    ros2_ws/src/household_bt/test

# Manipulation tests (inside the lerobot conda environment)
cd manipulation/can_grasp_dataset && ./run.sh -m unittest discover -s tests -t . -v
cd ../lerobot_robot_vla_arms && ./run.sh test
```

## License

Licensed under the [Apache License 2.0](LICENSE).
