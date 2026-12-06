# `lerobot_robot_vla_arms` — Dual 6-DoF + Gripper Extended SO-101 Plugin for LeRobot

LeRobot plugin (`lerobot_robot_vla_arms`) and helper scripts for calibrating, generating `draccus` configs, running safe teleoperation, recording datasets, and training **ACT** policies for **Coda** (`VLA_Bot`, dual 6-DoF + gripper Extended SO-101 arms: 6 stock SO-101 joints + `base_pan` azimuthal joint on Feetech STS3215 `ID = 7`, totaling **7 actuated joints per arm / 14 joints bimanual**).

---

## Registered LeRobot Types (`0.6.2+`)

After `./install.sh`, the package is installed editable in the `lerobot` conda environment and auto-discovered via `register_third_party_plugins()` across all standard LeRobot CLIs (`lerobot-calibrate`, `lerobot-teleoperate`, `lerobot-record`, `lerobot-train`, `lerobot-rollout`, `lerobot-setup-motors`):

| Type (`--robot.type` / `--teleop.type`) | Role | Default Joints |
| :--- | :--- | :--- |
| `extended_so101_follower` | Single 7-DOF follower arm (12 V) | `base_pan` (7), `shoulder_pan` (1) .. `gripper` (6) |
| `extended_so101_leader` | Single 7-DOF leader arm (5 V) | `base_pan` (7), `shoulder_pan` (1) .. `gripper` (6) |
| `bi_extended_so101_follower` | Bimanual 14-DOF follower (`left_*` + `right_*`) | `left_base_pan` .. `right_gripper` (14 DOF) |
| `bi_extended_so101_leader` | Bimanual 14-DOF leader (`left_*` + `right_*`) | `left_base_pan` .. `right_gripper` (14 DOF) |

> `bi_extended_so101_follower` and single `extended_so101_follower` share the same calibration JSON files under `~/.cache/huggingface/lerobot/calibration/robots/extended_so101_follower/<id>.json` (and likewise for leaders), allowing single-arm calibration followed immediately by bimanual teleop, recording, and inference.

---

## Step-by-Step Workflow (`steps/`)

All scripts invoke `./run.sh <subcommand>` for the 4-arm (2× 5 V leaders + 2× 12 V followers) + 3-camera (Intel RealSense top + 2× global-shutter UVC wrist cameras) setup on Ubuntu 22.04:

| Script | Description |
| :--- | :--- |
| `./steps/00_install.sh` | Installs system packages (`v4l-utils`, `ffmpeg`, `rsync`, `zstd`), Miniforge + `lerobot` env, plugin, and tests |
| `./steps/01_scan.sh` | Scans serial buses, UVC cameras, and RealSense; interactively binds roles without unplugging cables; writes `config/robot.yaml` and `config/lerobot/*.yaml` |
| `./steps/02_permissions.sh` | Installs `/etc/udev/rules.d/99-vla-bot.rules` (`/dev/vla_bot/{left,right}_{follower,leader}`, `/dev/vla_bot/cam_{left,right}_wrist`, `0666`, `ID_MM_DEVICE_IGNORE`) |
| `./steps/03_calibrate.sh` | Calibrates arms one at a time (e.g. `./steps/03_calibrate.sh right-follower`) and verifies EEPROM read-back |
| `./steps/04_test_hardware.sh` | Pings all servos (`./run.sh check --ping`), opens live camera mosaic (`./run.sh cameras`), checks read-only joint angles |
| `./steps/05_teleop.sh` | Bimanual teleoperation with live multi-camera view and smooth initial leader sync (`--rate-limit` / `--speed 120` re-enables rate limiting) |
| `./steps/06_record.sh "task" [--episodes N] [--depth] [--resume]` | Records 14-DOF + multi-camera datasets via `lerobot-record` (optional `--depth` saves `top_depth` uint16 mm) |
| `./steps/07_export.sh DATASET... user@train-pc:~/datasets/` | Transfers datasets to a training workstation via `rsync` |
| `./steps/08_train.sh` | Trains ACT / SmolVLA on the training PC (`RUN=act-scratch DATASET=... REPO_ID=... ./steps/08_train.sh`) |
| `./steps/09_infer.sh MODEL [--task ...] [--dry-run]` | Runs policy inference through `SafetyClamp` with live camera preview |

**Smooth start (`connect_sync_speed`):** `extended_so101_follower` defaults to `connect_sync_speed = 60 deg/s` (`connect_sync_tolerance = 3°`) so the follower converges smoothly to the initial command without jerking.

**Cameras:** `cameras.feeds` in `config/robot.yaml` configures `top` (`backend: realsense` by serial number) and `left_wrist` / `right_wrist` (`backend: opencv`, MJPG 640×480@30). Identical UVC cameras are bound by physical USB port (`/dev/v4l/by-path`).

**Jetson Orin (JetPack 6, `aarch64`):** `install.sh --create-env` auto-detects Jetson and installs CUDA-enabled NVIDIA `torch`/`torchvision` wheels before LeRobot.

---

## Quick Start

> **Power rule:** **Follower = 12 V**, **Leader = 5 V**. Never swap 12 V and 5 V power supplies.

### 1. Bind USB Ports & Verify Servos

```bash
cd manipulation/lerobot_robot_vla_arms
./run.sh ports --interactive
./run.sh check --discover --ping
```

### 2. Assign `base_pan` Motor ID = 7 (Only for New Factory Motors)

Connect only the new `base_pan` motor on the bus and run:

```bash
./run.sh setup-motors left-follower --only-base-pan
./run.sh setup-motors left-follower --scan
```

### 3. Calibrate Arms (`lerobot-calibrate`)

```bash
./run.sh calibrate left-follower
./run.sh calibrate right-follower
./run.sh calibrate left-leader
./run.sh calibrate right-leader
```

Calibration locks STS3215 EEPROM (`Lock = 1`), verifies read-back, saves JSON to `~/.cache/huggingface/lerobot/calibration/` (with backup in `config/calibration/`), and updates safety `limits:` in `config/robot.yaml`.

### 4. Reconfigure Without Code Changes

```bash
./run.sh calibrate left-follower --calibrate-motors base_pan
./run.sh config --right-follower-inverted base_pan --save-yaml
./run.sh config --base-pan-p 12 --base-pan-d 32 --base-pan-accel 30 --save-yaml
./run.sh config --no-base-pan
```

### 5. Verify, Teleoperate, Record, Train, and Evaluate

```bash
./run.sh persist all --check
./run.sh teleop --read-only --arms both
./run.sh teleop --arms both

./run.sh record --repo-id local/vla_bimanual_pick --task "Pick up the object" --episodes 30
SMOKE=1 ./run.sh train
RUN=act-scratch DATASET=~/datasets/vla_bimanual_tasks REPO_ID=local/vla_bimanual_tasks ./run.sh train
./run.sh eval --model ~/outputs/act_vla_bimanual --dry-run
```
