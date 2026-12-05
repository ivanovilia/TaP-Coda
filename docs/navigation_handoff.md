# F767 wheel feedback and navigation handoff

29 November 2026. ROS 2 Humble checkout based on `95646ee` (`claude/nav-review-fixes`). Firmware checkout is `robocup-firmware` at `4f83df9`. Establish the exact flashed firmware revision before treating source timing as measured hardware behavior.

## Evidence from the robot

- Three five-second ROS samples contained 764 STATE frames. All four steering servos were valid in every frame. Rear-left drive motor ID 3 was valid in 713/764 frames (93.3%). IDs 1, 2, and 4 were valid throughout those samples.
- Separate rate samples showed about 50.7 Hz on `/swerve/state` and 49.6 Hz on `/wheel_odom`, with maximum receive gaps of 40 ms and 58 ms respectively. These samples establish publication cadence. The age of each RPM measurement and the number of failed motor polls remain unknown.
- The later warning excerpt is from the 16:12 **mapping** launch. A snapshot of `~/.ros/log/python3_7298_1795957931811.log` contained 99 rear-left (ID 3), 15 rear-right (ID 4), and 30 front-right (ID 1) stop warnings, all with `motor_ok=False, servo_ok=True, error=0x00`. The driver throttles this message to one every two seconds, so these are warning counts. The affected ID changed over the run. Point-LIO reached 100% IMU initialization.
- Scan alignment previously degraded after driving on `~/household_maps/robot_20261128_223841_ra0B/map.yaml` in both LIO and EKF navigation. An older LIO run accumulated tens of seconds of pose delay with the vendor output configuration. The F767 launch now emits one pose per scan and disables the extra visualization and recording outputs. Measure latency again before attributing a new alignment failure to that old backlog.

## What the low-level code does

- The checked-out firmware uses 16 MHz HSI and schedules one regular DDSM exchange every 100 ms, roughly 400 ms per motor. STOP and watchdog paths poll all four in one cycle. Between polls, STATE repeats the last result for each motor. The 216 MHz clock and faster polling proposed in the bench notes are absent from the checkout. Their status on the flashed board needs confirmation.
- In firmware `swerve_base_f767/Core/Src/main.c`, `ddsm_drive()` rejects a failed UART receive (3 ms timeout configured), a mismatched reply ID, or a bad CRC. It updates the motor error byte only after validating a reply. During a failed exchange, `error=0x00` can be the previous value. The shared `ddsm_timeouts` counter currently combines these failure modes.
- In ROS `src/household_base/household_base/swerve_driver_node.py`, `_on_state` requires valid feedback from all four modules in the F767 profile. A failed motor reply suppresses `/wheel_odom` and can force a zero drive command. The steering sample grace period applies only to servo feedback.
- `src/household_navigation/config/ekf_f767.yaml` sets a 30 Hz planar EKF. It fuses `x, y, yaw` from `/lio_odom` (pose variance 0.001) and `vx, vy, wz` from `/wheel_odom` (twist variance 0.04). The EKF owns `odom → base_footprint`. SLAM Toolbox during mapping, or AMCL during saved-map navigation, owns `map → odom`. F767 defaults to 0.12–0.60 m for both the local voxel layer and `/scan`, with `mark_threshold: 0`. Single-goal recovery clears, waits, and retries with no recovery spin or reverse.

## Investigation order

1. Capture the following topics together, starting stationary. During an operator-supervised run, also capture a short straight segment and a turn. Stop recording after the first fault or visible alignment drift. Check the first moving test on lifted wheels when changing low-level behavior.

   ```bash
   source ~/household_bot/robocup-ros2/install/setup.bash
   ros2 bag record /swerve/state /wheel_odom /lio_odom /odom /scan /tf /tf_static /cmd_vel /rosout
   ```

2. Align STATE timestamps and `mcu_time_ms` with motor flags, wheel odometry gaps, and stop warnings. Track each motor's invalid intervals and recovery. `last_cmd_seq` acknowledges a DRIVE command and cannot count lost STATE frames. To measure poll failure and RPM freshness directly, add per-ID counters and last-good sample timing on the bench. Distinguish UART timeout/error, wrong reply ID, and CRC rejection. Inspect the shared DDSM RS-485 wiring, termination, and power, as well as the affected motor connectors. Multiple affected IDs make a shared cause worth testing alongside individual connectors.
3. Preserve the driver stop behavior while diagnosing the bus. Keep wheel twist variance at 0.04 pending confirmed RPM freshness and repeatable feedback. If faster polling is on the flashed build, measure poll cadence, worst-case cycle time, and behavior when one motor fails to answer before trialing 0.01.
4. Diagnose localization separately. Confirm one publisher for `odom → base_footprint`. Compare header age for `/scan`, `/lio_odom`, and `/odom` against bag receive time. Compare `odom → base_footprint` with `map → odom` when the scan slips. Drift or jumps in the former point to local odometry. Corrections in the latter point to AMCL localization or map fit. Repeat the same route with `odometry:=lio` and `odometry:=ekf` after wheel feedback is stable.
5. Compare against a fresh map recorded with the current 0.12–0.60 m scan band. Validate wall alignment when stationary, during a straight drive, and after a turn. Tune AMCL motion noise only after confirming scan timing and map alignment and reproducing a localization error. Report the bag location, flashed firmware revision, per-ID feedback results, pose latency, and behavior in both odometry modes.

See [F767 operating notes](navigation_f767.md) for bringup and map-saving commands.
