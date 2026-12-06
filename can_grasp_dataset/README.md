# Single-Arm Object Grasp Dataset & ACT Inference (`can_grasp_dataset`)

This module (`manipulation/can_grasp_dataset/`) provides dataset recording, session review, dataset assembly, and ACT policy inference for single-arm grasping of tabletop objects (**can**, **cup**, **bowl**) on the **Coda** (`VLA_Bot`) platform (curated dataset: **579 episodes / 54,533 frames**, 61 validation episodes — 215 cans, 200 cups, 164 bowls; ResNet-18 ACT trained on RTX 3090 and run onboard at 30 Hz):

- **Per-object presets (`--object can | cup | bowl`):** task prompts, gripper-opening checks, and session tags for an aluminum soda can (`can`), cup (`cup`), and bowl rim-grasp (`bowl`).
- **Independent arm configs (`--arm left` / `--arm right`):** `config/arm_left.yaml` and `config/arm_right.yaml` store serial/camera paths, joint safety limits, gripper thresholds, named poses (`HOME`, `PICK_START`, `SCAN_WIDE`, `TRANSPORT_*`), and lift sign (`lift_sign`).
- **Recording FSM:**
  `SYNC` → `WAIT` (`GO TO START` / `PUT IT AWAY` / `HOLD STILL` / `ARMED`) → `RECORDING` → auto-save (`SAVING`) or cancel with smooth parking to `HOME` (`PARKING` → `RETRY`) → `DONE`.
- **Automatic episode start (`StartGate`):** once the arm holds steady at `PICK_START`, the FSM arms automatically and begins recording on first operator motion (preserving a `0.2 s` pre-roll buffer).
- **Automatic grasp detection & episode end (`GripMonitor` + `EndRule`):** tracks gripper closure with hysteresis (`squeeze_margin`), detects `shoulder_lift` rise (`takeover_lift_deg`) or hold duration (`takeover_after_holding_s`), records `tail_s` (`0.7 s`), and saves episodes in **LeRobot** format.
- **Safety layer (`SafetyClamp` + `LeaderSync`):** enforces joint limits, velocity/acceleration bounds, and watchdog protection; binds `Goal_Position` to `Present_Position` before enabling torque.

---

## 1. Installation (inside the `lerobot` conda/venv environment)

```bash
cd manipulation/can_grasp_dataset
pip install -e ".[vision]" --no-deps
```

## 2. Initial Setup for an Arm (`left` or `right`)

1. Set the device paths (`/dev/serial/by-id/...` and `/dev/v4l/by-id/...`) in `config/arm_right.yaml` (or `config/arm_left.yaml`).
2. Verify `fsm.lift_sign`: `-1` if `shoulder_lift` decreases when raising the arm (standard SO-101), or `+1` if mirrored.
3. Seed joint safety limits from LeRobot calibration:
   ```bash
   ./run.sh scripts/seed_safety_limits.py --arm right --write
   ```
4. Calibrate gripper thresholds for target objects (`--single` measures `empty` and `one`; each subsequent object appends to the same config):
   ```bash
   ./run.sh scripts/calibrate_gripper.py --arm right --object can  --repeats 5
   ./run.sh scripts/calibrate_gripper.py --arm right --object cup  --repeats 5
   ./run.sh scripts/calibrate_gripper.py --arm right --object bowl --repeats 5
   ```
5. Record start and parking poses:
   ```bash
   ./run.sh scripts/record_pose.py --arm right HOME PICK_START
   ```

## 3. Recording Demonstrations

Select the target object via `--object` (`can` | `cup` | `bowl`, default `can`):

```bash
# Aluminum soda can (right arm, 20 episodes)
./run.sh scripts/record_can_grasp.py --arm right --object can  --name can-r-01  --scene table,upright,330ml --episodes 20

# Cup (right arm, 20 episodes)
./run.sh scripts/record_can_grasp.py --arm right --object cup  --name cup-r-01  --scene table,plastic --episodes 20

# Bowl rim-grasp (left arm, 20 episodes)
./run.sh scripts/record_can_grasp.py --arm left  --object bowl --name bowl-l-01 --scene table,rim-grasp --episodes 20

# Validation session (placed in eval_split during build)
./run.sh scripts/record_can_grasp.py --arm right --object cup  --name val-cup-01 --kind val --scene table,mixed --episodes 10

# Recovery demonstrations (manual start via Space)
./run.sh scripts/record_can_grasp.py --arm right --object bowl --name rec-bowl-01 --kind recovery --scene tilted --episodes 10
```

### Hotkeys During Recording (HUD window or terminal with `--no-hud`)

| Key | Action |
| :--- | :--- |
| `n` / `d` | Discard current episode, smoothly park arm to `HOME` (`PARKING` → `RETRY`), pause teleop |
| `g` | After parking: smoothly re-sync follower to leader and resume recording |
| `e` | Force-finish and save the current episode |
| `x` | Mark the last saved episode as rejected (`build_dataset.py` excludes it) |
| `Space` | Arm recording (`ARMED`) in `recovery` / `--start free` mode |
| `q` | Stop recording while keeping teleop active (to lower the arm safely) |
| `Esc` | End session and disable servo torque |

## 4. Session Review and Dataset Assembly

```bash
# Inspect all episodes + sped-up video + contact sheet + auto-flagging
./run.sh scripts/review_sessions.py --arm right ~/datasets/vla-bot-can-grasp-raw/can-r-* --flag

# Preview dataset build plan
./run.sh scripts/build_dataset.py --out ~/datasets/vla-bot-can-right-v1 \
  --sessions ~/datasets/vla-bot-can-grasp-raw/can-r-* \
  --val ~/datasets/vla-bot-can-grasp-raw/val-r-*

# Build final dataset (filter rejected episodes, merge, recompute stats)
./run.sh scripts/build_dataset.py --out ~/datasets/vla-bot-can-right-v1 \
  --sessions ~/datasets/vla-bot-can-grasp-raw/can-r-* \
  --val ~/datasets/vla-bot-can-grasp-raw/val-r-* --run
```

## 5. Offline Unit Tests

```bash
cd manipulation/can_grasp_dataset
./run.sh -m unittest discover -s tests -t . -v
```
