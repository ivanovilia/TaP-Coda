# TaP-Coda — `manipulation` Branch

Manipulation and ACT imitation-learning subproject for the dual 6-DoF + gripper Extended SO-101 arms (14 actuated joints) of **Coda** (`household_bot` / `VLA_Bot`) using Feetech STS3215 servos (6 stock SO-101 joints + azimuthal `base_pan` ID 7). On the `main` branch these modules live under `manipulation/`.

## Contents

| Directory | Python Package | Purpose |
| :--- | :--- | :--- |
| `lerobot_robot_vla_arms/` | `lerobot_robot_vla_arms` | LeRobot plugin for single and bimanual 6-DoF + gripper arms (`extended_so101_follower`, `extended_so101_leader`, `bi_extended_so101_follower`, `bi_extended_so101_leader`), step-by-step setup (`steps/`), udev rules, and calibration |
| `can_grasp_dataset/` | `vla-can-grasp` | Grasping FSM and ACT inference (`arm_worker.py`, `infer_can_grasp.py`), calibrated arm configs (`arm_left.yaml` / `arm_right.yaml`), drop-off trajectories (`bin_*.json`, `sink_*.json`), dataset recording & assembly for `can`, `cup`, `bowl` (579 curated episodes / 54,533 frames) |

The ROS 2 `clean_kitchen_table` node (`main` / `ros2` branches) launches `can_grasp_dataset/scripts/arm_worker.py`, which imports `lerobot_robot_vla_arms`. Both packages must be installed in the same `lerobot` conda environment.

## Installation (inside `lerobot` conda environment)

```bash
conda activate lerobot
pip install --no-deps -e lerobot_robot_vla_arms
pip install --no-deps -e can_grasp_dataset

# Copy baseline calibrations without overwriting existing files
mkdir -p ~/.cache/huggingface/lerobot/calibration
cp -rn can_grasp_dataset/config/calibration/. ~/.cache/huggingface/lerobot/calibration/
```

On a fresh Jetson Orin, the `lerobot` environment with CUDA PyTorch and LeRobot is provisioned automatically via `bash scripts/setup_jetson_orin.sh --manip-only` on the `main` branch.

## Verification & Launch

Run all scripts inside `can_grasp_dataset/` through `./run.sh` (strips ROS paths from `PYTHONPATH` and invokes Python from `~/miniforge3/envs/lerobot`):

```bash
cd can_grasp_dataset

# Park right arm at HOME and open gripper
./run.sh scripts/park_arm.py --arm right --open

# Dry-run trajectory against joint limits (no motion)
./run.sh scripts/exec_waypoints.py --arm right --name sink_right --dry-run

# Headless ACT policy inference
./run.sh infer --no-hud --arm right --object can --model ~/outputs/can_right_v2
```

## Offline Unit Tests

```bash
cd can_grasp_dataset && ./run.sh -m unittest discover -s tests -t . -v
cd ../lerobot_robot_vla_arms && ./run.sh test
```

## License

Licensed under the [Apache License 2.0](LICENSE).
