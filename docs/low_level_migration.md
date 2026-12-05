# Low-level migration: 6 boards → 2 STM32 (do AFTER the minimal demo)

> **Status: to be done after the minimal navigation demo works on the current boards.**
> Architecture and the reasoning for two buses: robocup-firmware `docs/PLAN_low_level_2_stm32.md`.
> Until then keep `protocol: v1` and the current F401 master + 4 × F103. Nothing here is
> needed for the demo, and nothing here changes the current firmware.

## Goal

| | Now (demo) | After migration |
|---|---|---|
| Boards | `lift_stepper_f411` + `swerve_master_f401` + 4 × `swerve_wheel_f103` | `lift_stepper_f411` (unchanged) + `swerve_base_f401` |
| PC protocol | v1, 8-byte frame per wheel, no replies | v2, one DRIVE frame for all 4 modules, 50 Hz STATE feedback |
| Feedback | none | per module: steering angle (ST3215), wheel position 0..32767/rev, rpm, current, error (DDSM115) |
| Odometry | Point-LIO only | Point-LIO + wheel odometry (`/wheel_odom`), fused in an EKF |
| Safety | ROS-side timeout, F103 watchdog only if reflashed | firmware watchdog (250 ms), one STOP frame stops everything |

Why encoders matter: wheel odometry keeps the robot localised when the lidar sees a blank wall or
glass, gives real steering angles (no more open-loop guessing while the servos turn), shows
slip and stalls through motor current, and is the data you want to log next to the camera
for datasets.

Legend below: **[exists]** is on `claude_test` (built or unit tested, not yet run on hardware),
**[TODO]** still has to be written or done.

## Step 0: prerequisites

- Minimal demo runs with v1. Record its values in `household_base/config/base.yaml`
  (`drive_sign`, `steer_sign`, `wheel_ids`, wheel radius, wheelbase, track) using
  `./test_swerve_directions.sh` **[exists]**. The corner order and signs carry over to v2.
- Hardware to have at hand: one RS485 transceiver board (MAX485/MAX3485 type or auto-direction),
  120 Ω resistor, wire for one RS485 chain and one servo chain, 12 V feed for the servos, a spare
  Nucleo-F401RE is handy (keeps the old master intact for rollback).
- Tag the current firmware state so rollback is exact: `git tag demo-v1` in robocup-firmware **[TODO]**.

## Step 1: wiring (one bus per actuator type)

See `robocup-firmware/swerve_base_f401/README.md` **[exists]**.

| Bus | Nucleo pins | Devices | Speed |
|---|---|---|---|
| PC link | USART2 over ST-Link USB | laptop / Jetson | 115200 |
| Wheel motors | USART1 PA9 TX, PA10 RX + RS485 transceiver, DE/RE on **PA8** | 4 × DDSM115 daisy-chained, 120 Ω at the far end | 115200 |
| Steering servos | USART6 single-wire **PC6** (open drain, pull-up) | 4 × ST3215 daisy-chained | 1 Mbaud |

Module order everywhere (IDs, protocol, ROS): 1 = front-left, 2 = front-right, 3 = rear-left, 4 = rear-right.
Servo power comes from the base supply, never from the Nucleo; all grounds common.
The Blue Pills are disconnected (keep them, see rollback).

**[TODO]** wiring diagram / harness drawing in `robot/cad` or the firmware README once the
physical routing is decided (cable lengths from the electronics bay to the four corners).

## Step 2: build and flash `swerve_base_f401`

- **[exists]** CubeIDE project and Makefile: `make` → `build/swerve_base_f401.bin` (builds clean), `make flash` (st-flash).
- **[TODO]** open `swerve_base.ioc` once in CubeMX and confirm USART6 half-duplex 1 Mbaud and PA8 `DDSM_DE`
  (they were added by hand) before ever regenerating code.
- **[TODO]** first power-up with no actuators: `wheel_test --protocol v2 ping` must answer `PONG fw=2`,
  `wheel_test --protocol v2 monitor` must show STATE frames at ~50 Hz with all modules in error (nothing connected).

## Step 3: give every actuator its ID (once)

Connect **one** device at a time:
```
ros2 run household_base wheel_test --protocol v2 set-ddsm-id 1        # FL motor; repeat 2, 3, 4
ros2 run household_base wheel_test --protocol v2 set-servo-id 1 2     # servos ship as ID 1
```
- **[exists]** both commands (firmware + CLI).
- **[TODO]** check the DDSM115 ID-set byte sequence against the current Waveshare wiki before the first use
  (implemented from the wiki, not yet tried on a motor).
- Label each motor/servo with its ID.

## Step 4: bench checks (robot on blocks)

```
./test_swerve_directions.sh          # auto-detects v2 via PING
ros2 run household_base wheel_test --protocol v2 monitor
ros2 run household_base wheel_test --protocol v2 calib     # wheels aligned straight -> servo centre
```
- **[exists]** direction test, monitor, calib.
- Check in `monitor`: steering raw changes when a servo turns; wheel position increases for a positive
  rpm on every module (else flip that `drive_sign`); rpm matches the command; current rises when you brake a wheel by hand.
- Pull the USB cable while a wheel spins: all wheels must stop within ~250 ms (firmware watchdog).
- **[TODO]** `wheel_test encoder-check`: spin each wheel exactly N turns by position and ask the user
  to confirm (validates the 32767 counts/rev and the wrap handling on real motors).

## Step 5: switch ROS to v2

```
ros2 launch household_bringup robot.launch.py mode:=navigation protocol:=v2 ...
./run_nav_demo.sh protocol:=v2                      # same, via the helper
```
- In `base.yaml` set `protocol: v2`, `rate_hz: 50.0`. `wheel_ids` is ignored in v2 (IDs are fixed 1–4 by step 3).
- **[exists]** driver v2 path: DRIVE/CONFIG frames, STATE parsing, `/swerve/state`, `/swerve/joint_states`
  with real steering angles, `/wheel_odom` from wheel rpm + measured angles, zero speed on e-stop, STOP frame on shutdown.
- **[exists]** `setup_base_devices.sh` recognises the new board (PONG) and keeps the `/dev/swerve_base` symlink.
- Keep `publish_odom_tf: false`: Point-LIO still owns `odom → base_footprint` until step 6.

## Step 6: use the encoders

1. **Calibrate wheel odometry [TODO script `calibrate_wheel_odom`]**: drive 2 m straight, 2 m sideways and
   one full turn on the spot with Point-LIO running; fit wheel radius, wheelbase/track and steer offsets
   from `/wheel_odom` vs `/odom`. Until written: compare the two topics by hand in RViz/plotjuggler.
2. **Fuse [TODO config]**: `robot_localization` EKF (`ros-humble-robot-localization`) with `/odom` (LIO, pose + twist)
   and `/wheel_odom` (twist only) → publishes `odom → base_footprint`; the LIO bridge then stops publishing TF
   (parameter to add **[TODO]**). Add `ekf.yaml` + an `odometry:=lio|ekf` launch argument.
3. **Log for datasets [TODO script `record_base_bag.sh`]**: `ros2 bag record /swerve/state /wheel_odom /odom /cmd_vel /tf /tf_static`
   (+ camera topics) for long runs; this is the encoder data you asked for.
4. **Slip / stall detection [TODO]**: compare per-module rpm to command and current, publish a diagnostic, let the BT
   abort navigation on a stalled wheel.
5. **Switch the controller to omni MPPI** (`controller:=omni`) once odometry is fused.

## Step 7: lift STM (stays a separate board)

`lift_stepper_f411` keeps its own board and text protocol; the only change is the `stop` command **[exists]**.
The stepper has no encoder; its position is step counting from the bottom limit.
**[TODO, optional]** report position periodically (instead of polling `pos`) and home on boot; only if the lift
ever loses steps.

## Rollback

Everything is a protocol switch: set `protocol: v1`, reconnect the master's USART1 bus to the four Blue Pills and
flash `swerve_master_f401` back (or plug in the untouched spare Nucleo). The v1 path in the driver and the
direction test stay supported; the F103 firmware does not need changes for rollback.

## Checklist

- [ ] Demo done on v1, signs and dimensions recorded
- [ ] `demo-v1` tag in robocup-firmware
- [ ] RS485 transceiver + servo bus wired, harness documented
- [ ] `.ioc` checked in CubeMX, firmware flashed, PING/monitor OK with nothing connected
- [ ] DDSM ID sequence checked against the wiki, IDs 1–4 set and labelled
- [ ] Direction test, calib, watchdog pull-the-cable test pass
- [ ] `encoder-check` written and passing
- [ ] Driver on v2 at 50 Hz, `/wheel_odom` looks right in RViz
- [ ] `calibrate_wheel_odom`, EKF config, `record_base_bag.sh` written
- [ ] MPPI omni controller on fused odometry
