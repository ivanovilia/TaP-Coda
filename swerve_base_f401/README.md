# swerve_base_f401 — one STM32 for the whole swerve base (protocol v2)

**Reference F401 variant (superseded on the robot by `swerve_base_f767/`).** Architecture and reasoning: `../docs/PLAN_low_level_2_stm32.md`. Step-by-step migration plan (wiring, flashing, IDs, ROS switch-over, encoders, rollback): `docs/low_level_migration.md` (`ros2` branch).

Replaces `swerve_master_f401` + 4 × `swerve_wheel_f103`. A Nucleo-F401RE talks
directly to the actuators:

| Bus | MCU | Pins | Devices | Speed |
|---|---|---|---|---|
| PC link | USART2 (ST-Link VCP) | PA2/PA3 | Laptop / Jetson | 115200 |
| Wheel motors | USART1 + RS485 transceiver | PA9 TX, PA10 RX, **PA8 DE/RE** | 4 × DDSM115, IDs 1–4 daisy-chained | 115200 |
| Steering servos | USART6 single-wire half-duplex | **PC6** (open drain, pull-up) | 4 × ST3215, IDs 1–4 daisy-chained | 1 Mbaud |

Module order everywhere (IDs, protocol, ROS): **1 = front-left, 2 = front-right, 3 = rear-left, 4 = rear-right**.

## Why this is feasible
* Both actuator types are bus devices with IDs: DDSM115 is addressed per packet on RS485,
  ST3215 uses the Feetech protocol with SYNC WRITE / SYNC READ.
* 50 Hz budget: 4 × (10 B command + 10 B feedback) at 115200 ≈ 9 ms, servo sync write + sync
  read at 1 Mbaud ≈ 1 ms, one 51 B STATE frame to the PC ≈ 4.4 ms → ~15 ms of 20 ms.
* One command frame carries all 4 modules, so they always change together (the old bus
  applied wheels one after the other) and there is **feedback**: wheel position/velocity/current
  from the DDSM115 and steering angle from the ST3215 → real wheel odometry.
* **Watchdog**: no DRIVE frame for `watchdog_ms` (default 250, set by the PC) → all wheels 0 rpm.

## Wiring changes
1. One RS485 transceiver module (the same type as on the Blue Pills, e.g. MAX485 / auto-direction
   boards also work) on PA9/PA10, DE+RE tied to PA8. A/B to all four DDSM115 in a chain,
   120 Ω termination at the far end.
2. The four ST3215 on one servo bus: signal to PC6 (as on the F103: USART3 TX in half-duplex,
   open drain), 12 V servo power from the base supply (not from the Nucleo), common GND.
3. The Blue Pills are no longer needed.

## Giving the motors and servos IDs (once, with the ROS tool)
```
# only ONE DDSM115 connected at a time:
ros2 run household_base wheel_test --protocol v2 set-ddsm-id 1      # repeat for 2, 3, 4
# servos come with ID 1: connect one at a time
ros2 run household_base wheel_test --protocol v2 set-servo-id 1 2
ros2 run household_base wheel_test --protocol v2 ping               # PONG fw=2
ros2 run household_base wheel_test --protocol v2 monitor            # live feedback of all modules
ros2 run household_base wheel_test --protocol v2 calib              # wheels aligned straight -> centre
```
The DDSM115 ID-set sequence (`AA 55 53 <id> …`, sent 5 times) is from the Waveshare wiki:
check it against the current wiki before the first use.

## Build / flash
* STM32CubeIDE: import this folder (project `swerve_base`). `swerve_base.ioc` was edited by
  hand to add USART6 (half-duplex, 1 Mbaud) and PA8 (`DDSM_DE`); open it in CubeMX once and
  check those two before regenerating. All application code is inside `USER CODE` blocks.
* Command line: `make` (arm-none-eabi-gcc) → `build/swerve_base_f401.bin`, `make flash` (st-flash).

## ROS side
`household_base swerve_driver` with `protocol:=v2 rate_hz:=50` (see
`ros2_ws/src/household_base/config/base.yaml`). Python side of the protocol:
`household_base/wheel_proto.py`; this firmware's header: `Core/Inc/swerve_proto_v2.h`.
Both are tested to produce byte-identical STATE frames.
