# Single-Master Bench Utility: 1× 6-DOF Leader → 2× 7-DOF Followers

This helper folder (`tmp_single_master/`) maps a single stock **6-DOF SO-101 leader arm** (without `base_pan`) to test and calibrate either of the **7-DOF follower arms** one at a time:

- **Leader `shoulder_pan` (ID 1)** → drives **Follower `base_pan` (ID 7)**.
- **Follower `shoulder_pan` (ID 1)** → held locked at its starting angle (`hold`) or an explicit angle (`--lock-shoulder-pan 0`).
- **Remaining 5 joints (`shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`, IDs 2–6)** → mapped 1:1 through `LeaderSync` + `SafetyClamp`.

> Calibrations are written directly into the standard LeRobot cache (`~/.cache/huggingface/lerobot/calibration/robots/extended_so101_follower/vla_follower_{left,right}.json`) and backed up to `config/calibration/`.

## Usage

```bash
cd manipulation/lerobot_robot_vla_arms

# 1. Bind left_follower, right_follower, and master USB ports:
./run.sh tmp-ports --interactive

# 2. Calibrate followers (and optionally master):
./run.sh tmp-calibrate both
./run.sh tmp-calibrate left
./run.sh tmp-calibrate right
./run.sh tmp-calibrate master

# 3. Read-only encoder verification (torque off):
./run.sh tmp-test left --read-only
./run.sh tmp-test right --read-only

# 4. Mapped teleop test:
./run.sh tmp-test both
./run.sh tmp-test left
./run.sh tmp-test right
```

Useful flags: `--invert-base`, `--lock-shoulder-pan 0`, `--relative-base`, `--standard`.
