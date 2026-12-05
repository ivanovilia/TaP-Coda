# F767 base and navigation: problems found on 29–30 November 2026

This file is a working note from two days of robot testing on the navigation laptop and low-level SWD debugging on the firmware laptop.

| Item | Value |
|---|---|
| Robot | NUCLEO‑F767ZI swerve base, Unitree L2 lidar, SO‑101 arms |
| Firmware | `robocup-firmware` `072c69e` (`claude/f767-rs485-guard`, on top of `d21603e`), flashed and verified (0 warnings) |
| ROS | `robocup-ros2` `feat/ros2-household-bot-packages` at `d199c44` (+ this doc commit) |
| Speed | Tests ran in slow mode (0.10 m/s, 0.30 rad/s) with an operator at the e‑stop |
| Data | Bags are in `~/nav_bags/`; launch logs are in `~/nav_logs/` and `~/.ros/log/` |

## Summary

| # | Problem | Area | Status |
|---|---|---|---|
| 1 | Front‑right motor ID 1 dropped offline completely at negative steering angles (`-37°`) | Hardware (ID 1 cable) | **Fixed** (bad cable from hollow wheel axis to RS‑485 bus connector) |
| 2 | ~0.5% transient single‑packet `ddsm_rx_silent` across all 4 motors | Hardware / firmware | **Mitigated** in firmware (`072c69e`: 0.0% host‑visible faults); manual DE/RE on PD4 is the long‑term hardware fix |
| 3 | L2 gyro reads ~0 rad/s during slow turns, so Point‑LIO under‑reports turns | L2 sensor | Worked around in ROS (`8ad104d`); sensor cause open |
| 4 | Point‑LIO diverges or crashes when the robot is pushed or someone stands close at startup | Point‑LIO / procedure | Open |
| 5 | Short gaps in base telemetry (`no v2 feedback`) and 1.14 s bag gap | Host scheduling / USB | **Diagnosed as host‑side** (MCU + VCP confirmed clean at 50 Hz) |
| 6 | Runaway `/odom` and blown‑up SLAM map whenever a motor drops out or on e‑stop | ROS (`swerve_driver`) | **Fixed** (`d199c44`: 3‑wheel fallback + zero‑twist freeze) |
| 7 | Nav2 cannot plan to goals near walls or behind the robot | Nav2 / operator | Partly open |
| 8 | The operator in the lidar's view causes false obstacles | Procedure | Open (procedure) |
| 9 | Lidar mount position in `robot.yaml` is not settled | Configuration | Open, low priority |
| 10 | CPU load (MPPI not tested on the Jetson Orin NX) | Compute | Open |
| 11 | The rear is blind, and the back‑up recovery relies on remembered costmap cells | Sensor layout | Accepted risk |
| 12 | Brief steps not yet done: 15–25 cm obstacle box check, AMCL verification on a saved map | Testing | Open |
| 13 | Old EKF trusted lidar heading, so `/odom` was wrong after turns | ROS | **Fixed** (`8ad104d`) |
| 14 | Nav2 localization sometimes failed to start (4 s bond timeout) | ROS | **Fixed** (`31c8a1c`) |
| 15 | Costmap footprint was wrong (arms outside; width refined to 42 cm) | ROS | **Fixed** (`2e40e91`, `0deb8be`) |
| 16 | Pure Pursuit controller stalled in tight spaces | ROS | **Fixed** by switching to `controller:=omni` (`2e40e91`) |
| 17 | SLAM navigation could not plan from the start position | ROS | **Fixed** (`4810585`) |
| 18 | The back‑up recovery was blocked by the velocity smoother | ROS | **Fixed** (`4810585`) |
| 19 | A single missed motor reply stopped the base | ROS | **Fixed** (`dc73a6b`) |

---

## Low-level & hardware findings (30 November, SWD live debugging)

### 1 & 2. DDSM115 RS‑485 reply loss (resolved: bad ID 1 hollow-axis cable + firmware `072c69e`)

Two separate faults had overlapped:

1. **Permanent dropouts on front‑right motor ID 1 (hardware — fixed):**
   - In four navigation launches (`19:27`, `19:30`, `19:38`, `19:39`), steering right (negative angle on ID 1) caused ID 1 to go completely offline (`motor_ok=False` for 20+ s).
   - A passive `STATE` capture right after the `19:39` e‑stop caught ID 1 at `motor_ok = 0/103`, `servo_ok = 103/103`, steering `-37.4°`, stale RPM `19` while IDs 2–4 were `103/103`.
   - Root cause found by Ilia: a **bad cable running from ID 1's hollow wheel axis to the RS‑485 bus connector** that opened circuit at negative steering angles. Once fixed, SLAM worked cleanly.

2. **~0.5% transient single‑packet `ddsm_rx_silent` across all 4 motors (mitigated in firmware `072c69e`):**
   - Live SWD SRAM counter reads on `d21603e` during a 27.3 s floor load test (`±8 cm` fwd/back + `±25°` turns ×3 at 15 RPM, both 120 Ω bus terminators confirmed present, `USART2 BRR=469` → `115,139 baud`):
     - **100% of all failures were `ddsm_rx_silent`** (`short=0`, `invalid=0`, `line_err=0`, `servo_timeouts=0`, `reply_us_max = 2243–2254 µs`).
     - Before (`d21603e`): `ID 1..4` silent = `6, 16, 9, 4` (35 total, 0.63%, `max_run = [1, 2, 1, 1]`, `cyc_fb = 12.25 ms`).
     - After (`072c69e`, branch `claude/f767-rs485-guard`): added `DDSM_INTER_FRAME_US = 500 µs` turnaround guard, `PD6` (`USART2_RX`) `GPIO_PULLUP`, `DDSM_RX_TIMEOUT_US = 3200 µs`, and at most **1 immediate retry per 20 ms cycle** while elapsed `< 15.5 ms` (`ddsm_rx_retry_ok[4]` counter added).
     - Result on the same 27.3 s load test: **25/25** first‑attempt silent misses (`ID 1..4`: `2, 9, 8, 6`) succeeded 3.5 ms later on immediate retry → **`ddsm_timeouts = 0`, `0/5484` host‑visible invalid flags**, `reply_us_max = 2182–2229 µs`, `control_cycle_max = 17.32 ms` (< 20 ms), `servo_timeouts = 0`.
     - Post‑drive 15 s idle: `764/764` ok, `0` silent, `0` retries on all 4 motors.
   - **Hardware takeaway:** 25/25 retries answering in ≤2.2 ms just 3.5 ms later rules out motor brownouts and points to the **auto‑direction RS‑485 adapter** occasionally clipping TX start bits. Switching to a **manual DE/RE transceiver wired to PD4** (already driven by `rs485_tx()`) is the permanent hardware upgrade whenever convenient. First‑attempt misses still increment `ddsm_rx_silent` so hardware health stays visible, and real multi‑cycle dropouts still fail the retry and clear `SP_MOD_DDSM_OK`.

### 5. Short gaps in base telemetry (`no v2 feedback`) — diagnosed as host‑side

- In bag `~/nav_bags/20261129_1931_wheel` at `t = 57.28 s` (1.14 s host gap), `mcu_time_ms` and `last_cmd_seq` (`155 → 198`) kept advancing cleanly every 20 ms and all frames burst‑arrived in 4 ms — the MCU never froze or reset.
- A 30 s 50 Hz bidirectional test (`1500` TX `SP_DRIVE`, `1522` RX `STATE`) on the firmware laptop showed **0 host CRC errors, 0 MCU CRC errors**, `host_dt` max `24.0 ms`, `mcu_dt` `17–23 ms` (zero gaps).
- Earlier `no v2 feedback` warnings on the navigation laptop coincided with startup CPU spikes (software‑rendered RViz + Point‑LIO + Nav2).

---

## Remaining open problems

### 3. The L2 gyro reads ~0 rad/s during slow turns in place

**Symptom.** When the robot turns in place at 0.3 rad/s, the L2's built‑in gyro reports about zero for most of the turn. Its accelerometer keeps reporting at 250 Hz, and the gyro is correct in the short stretches when it does report. Point‑LIO depends on the gyro between scans, so:
- it under‑reports turns by 20–35%
- it adds about 10 cm of false sideways motion during each turn

**Evidence.** Bag `20261129_1915_turn`:

| | +90° turn | −90° turn |
|---|---|---|
| Wheels | +94° | −95° |
| Gyro integral | **+4.7°** | **−46°** |
| Point‑LIO | +79° | −79° |

The operator's measurements matched the wheels every time (for example +97° / 12 cm).

**Ruled out:**
- The mount extrinsic: gravity from the IMU agrees with `robot.yaml` within 2.2°, including the 22.5° roll.
- The lidar seeing the robot's own body: 0 of 37,624 points fell inside a body box.
- Our `lio_odom_bridge` code and the ROS driver (it copies gyro values unchanged from Unitree's SDK).

**Workaround (merged, `8ad104d`).** The EKF takes heading from wheel turn rate only. Point‑LIO contributes only as a weakly weighted body‑frame velocity (`pose_cov_xy: 0.05`). With this, `/odom` stays within ~1–2 cm and ~1° of wheel odometry on the test route.

**Still open (marked for next robot test):**
- Point‑LIO `mapping.imu_meas_omg_cov` in `~/point_lio_ws/src/point_lio_ros2/config/unilidar_l2.yaml` was raised from `0.1` to `1000.0` (symlinked into `install/`). Offline replay on `room2` with simulated 93% yaw‑lock cut yaw RMSE from `2.71°` to `1.05°` while keeping accelerometer Z stability.
- **Pending on‑robot test:** run navigation on the robot with `imu_meas_omg_cov: 1000.0` and record a short turn+drive bag including `/unilidar/cloud`, `/unilidar/imu`, `/wheel_odom`, `/lio_odom`, and `/odom` to verify real‑robot Point‑LIO behavior on the 180° forward mount (and check whether EKF can trust LIO more tightly or if an external IMU is still needed).

### 4. Point‑LIO diverges or crashes when the robot is pushed, or when someone is close at startup

**Evidence:**
- Pushing the robot back to its mark while Point‑LIO was running produced 919–1860 "LIO pose jumped > 0.5 m" warnings, and once a segfault (`pointlio_mapping`, exit −11).
- It does not recover by itself.

**Procedure.** Start the stack with the robot still and nobody in the lidar's view for ~20 s. Restart after moving the robot by hand. Possible future improvements: health topic / publish cutoff in `lio_odom_bridge`, launch respawn, RViz warning.

### 7. Nav2 cannot plan to goals near walls or behind the robot

**Evidence.** 30 Nov omni session: 38 "failed to create plan" messages for 4 goal spots close to walls or behind the robot. Some succeeded after the 7 cm back‑up recovery; 2 failed outright.

**Options:** place goals ≥0.3 m into open floor, turn toward unmapped areas first, or raise `GridBased` planner `tolerance` to 0.4–0.5 m.

### 8. The operator in the lidar's view causes false obstacles

Stay behind the robot while it drives; the L2 sees almost 180° forward.

### 9. Lidar mount position in `robot.yaml` is not settled

| | Forward (x) | Height (z) |
|---|---|---|
| `robot.yaml` | 0.27 m | 0.147 m |
| Tape measure (L2 origin = centre of mounting face, per Unitree) | **0.21 m** (front swerve axis 0.13 + 0.08) | **0.125 m** (dome centre) |
| Floor‑plane fit on the live cloud | — | 0.167 m |

Orientation agrees with IMU gravity within 2.2°. Decide whether to set `x` to `0.21 m` and check against a wall at a known distance.

### 10. CPU load (Jetson Orin NX untested)

On this laptop: software‑rendered RViz ~60% CPU, Point‑LIO ~33%, MPPI `controller_server` ~18% (7 missed 20 Hz loops in a 17‑goal session). On the Orin NX (Humble MPPI uses the older xtensor backend), test with RViz off‑board; if it misses rate, lower `controller_frequency` to 15 Hz or `batch_size` to 700.

### 11. The rear is blind

The 7 cm back‑up recovery checks the local costmap, which behind the robot only reflects remembered cells. Accepted with short distance (7 cm), 0.05 m/s speed, and operator supervision; a rear sensor would remove this limitation. Spin stays out of recovery because turning sweeps the 0.42–0.50 m front.

### 12. Brief steps still to run

- **Step 5:** 15–25 cm obstacle box 1 m ahead in `/local_costmap/costmap` (arms already visually confirmed clear).
- **Step 6:** saved‑map navigation with AMCL on a fresh map built with the 0.12–0.60 m band — check wall fit stationary, after a straight drive, and after a turn.
- **Point‑LIO gyro‑cov test:** run robot navigation with `mapping.imu_meas_omg_cov: 1000.0` (in `~/point_lio_ws/src/point_lio_ros2/config/unilidar_l2.yaml`) and record `/unilidar/cloud`, `/unilidar/imu`, `/wheel_odom`, `/lio_odom`, `/odom` during slow turns + straight drives.

---

## Fixed (merged into `feat/ros2-household-bot-packages` + pushed firmware branch)

| Repo / Commit | Fix | Result |
|---|---|---|
| `robocup-firmware` `072c69e` (`claude/f767-rs485-guard`) | 500 µs RS‑485 inter‑frame guard, `PD6` RX pull‑up, 3200 µs timeout, bounded 1× immediate DDSM retry (`ddsm_rx_retry_ok`) | 25/25 transient silent misses recovered in 3.5 ms; **0/5484** host‑visible invalid flags; `cyc_max = 17.32 ms` (< 20 ms); 0 servo timeouts |
| `robocup-ros2` `dc73a6b` | Driver rides through motor reply gaps up to 0.1 s (`ddsm_feedback_tolerance_s`). Motor error codes still stop at once. | 0 stop warnings on isolated 1–2 frame gaps |
| `robocup-ros2` `8ad104d` | EKF heading from wheel turn rate; Point‑LIO as weak differential `x/y` (`pose_cov_xy: 0.05`); wheel twist variance `0.01` | `/odom` after turns `+94.5° / −91.7°` vs wheels `+95.9° / −92.9°` (LIO was `+76° / −62°`) |
| `robocup-ros2` `31c8a1c` | Nav2 lifecycle bond timeout `4 → 10 s` | Localization starts reliably alongside Point‑LIO and RViz |
| `robocup-ros2` `2e40e91` | Measured footprint (front 0.42 m tucked / 0.50 m `footprint_arms_out.yaml`, rear 0.20 m), inflation scaling 8 / radius 0.55 m, MPPI 1000×40 no‑reverse 0.05 m margin, 7 cm `BackUp` recovery, slow mode (`base_slow.yaml`, `nav2_slow.yaml`) | Tight spot: 9/10 goals succeeded, 1 collision stop (vs 198 with RPP) |
| `robocup-ros2` `4810585` | Rolling 10×10 m global costmap in `slam_nav`; velocity smoother `min vx = -0.05` for `BackUp` | Fixed "start position is off the global costmap" and clipped back‑up recovery |
| `robocup-ros2` `0deb8be` | Footprint width increased from 0.40 m to 0.42 m (`±0.21 m`) in both costmaps and `footprint_arms_out.yaml` | Matches real chassis width |
| `robocup-ros2` `d199c44` | `SwerveKinematics.forward_subset()` + never go silent on `/wheel_odom` (3‑wheel fallback on 1‑motor fault; zero twist with `dt=0` on ≥2 offline or >0.5 s serial loss) | Prevents `base_ekf` from integrating stale velocity and blowing up the SLAM map on a motor dropout or e‑stop |

## How to run

```bash
bash ~/nav_logs/run_tight_nav.sh             # SLAM + Nav2, omni controller, slow mode, RViz
bash ~/nav_logs/run_tight_nav.sh arms_out    # arms-extended footprint (0.50 m front)
bash ~/nav_logs/run_tight_nav.sh controller:=demo
python3 ~/nav_logs/watch_motors.py           # passive 1 Hz motor/servo/angle monitor (no ROS)
```

Software e‑stop from another terminal:

```bash
ros2 topic pub --once --qos-durability transient_local /base/estop std_msgs/msg/Bool "{data: true}"
```
