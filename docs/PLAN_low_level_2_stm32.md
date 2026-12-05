# PLAN: low-level wheel control on 2 STM32 boards

> **Status: PLAN, not active.** To be done after the minimal navigation demo on the current
> boards (F401 master + 4 × F103, protocol v1). The firmware draft is `swerve_base_f401/`
> (builds, never flashed). Step-by-step migration, verification and rollback:
> robocup-ros2 `docs/low_level_migration.md` (branch `claude_test`).

## Target architecture

```
 Laptop / Jetson (ROS 2 swerve_driver, protocol v2)
        │ USB (ST-Link virtual COM, USART2 PA2/PA3, 115200)
        ▼
 NUCLEO-F401RE  (STM32F401RET6)  ── swerve_base_f401
   ├─ USART1 PA9/PA10 ── RS485-TTL adapter (DE/RE = PA8) ── RS485 chain ── 4 × DDSM115 (IDs 1–4), 115200
   └─ USART6 PC6 single-wire half-duplex, open drain + pull-up ── TTL chain ── 4 × ST3215 (IDs 1–4), 1 Mbaud

 NUCLEO-F411RE  (STM32F411RET6)  ── lift_stepper_f411 (unchanged, own USB link, text protocol)
```

Module order everywhere: 1 = front-left, 2 = front-right, 3 = rear-left, 4 = rear-right.

The STM32 sends commands down and returns raw feedback (steering angle, wheel position
0..32767 per revolution, rpm, current, error flags) at 50 Hz in a STATE frame. The ROS driver turns
that into `/wheel_odom`. Protocol v2 is documented in robocup `docs/interfaces.md` §1.1b and
`swerve_base_f401/Core/Inc/swerve_proto_v2.h`.

## Boards (from the CubeMX projects)

| Role | MCU | Board | Source |
|---|---|---|---|
| Swerve base (new) | STM32F401RET6 | NUCLEO-F401RE | `swerve_base_f401/swerve_base.ioc:8`, `:183` |
| Lift (unchanged) | STM32F411RET6 | NUCLEO-F411RE | `lift_stepper_f411/household_bot_ll.ioc:8`, `:203` |
| Removed: swerve master | STM32F401RET6 | NUCLEO-F401RE (reusable for the new firmware) | `swerve_master_f401/swerve_master.ioc:8` |
| Removed: 4 × wheel module | STM32F103C8T6 | Blue Pill | `swerve_wheel_f103/Wheel_module.ioc:8` |

## Why two buses on one STM32, not one shared RS485 bus

Today, in `swerve_wheel_f103`, the ST3215 is on **TTL single-wire half-duplex at 1 Mbaud**
(USART3 PB10, `Core/Src/usart.c:102`, `:109`). Only the DDSM115 is on **RS485 at 115200** with a
direction pin (USART2, DE on PA1, `Core/Src/main.c:168-223`). TTL servos cannot sit on an RS485 line.

Even with RS485 servos, one shared bus is a poor choice:

- **Bandwidth.** Everything would run at 115200 (DDSM115 speed). One cycle is about 150 bytes plus reply gaps,
  ~15–20 ms, so it is full at 30–50 Hz with no margin. With two buses the motor bus needs ~7 ms (4 × 10 B command
  + 10 B reply) and the servo bus ~1 ms (sync write + sync read at 1 Mbaud). They run in parallel, which makes 50 Hz easy.
- **Mixed protocols.** A DDSM115 frame is a bare 10 bytes (ID, command, …, CRC8) with no header. Feetech
  packets start with `FF FF ID`. Every motor would also receive every servo packet, and a misaligned chunk can
  occasionally pass the motor's CRC check by chance, which is a stray wheel command.
- **ID clash.** Both use IDs 1–4 by default.
- **Direction control.** The STM32 would have to flip the one adapter's DE/RE around every packet of two protocols
  with different reply timings. Auto-direction adapters are unreliable with that.

The F401 has exactly three USARTs (1, 2, 6): USART2 for USB, USART1 for the motors and USART6 for the servos.

## Hardware to add

- 1 × RS485-TTL adapter (MAX485 / MAX3485, 3.3 V logic) on PA9/PA10 with DE+RE tied to PA8; 120 Ω at the far end of the motor chain.
- Servo chain wiring to PC6, 12 V servo power from the base supply (not the Nucleo), common ground.
- Nothing else: the Blue Pills and the master↔wheel bus are removed.

## Done vs to do

| Item | State |
|---|---|
| `swerve_base_f401` firmware: v2 protocol, 50 Hz cycle, watchdog, sync write/read, DDSM feedback | done, builds, not flashed |
| `.ioc` USART6 + PA8 added by hand | to check once in CubeMX before regenerating |
| ROS driver `protocol:=v2`, `/wheel_odom`, `/swerve/state` | done (robocup-ros2 `household_base`) |
| `wheel_test` ping / monitor / calib / set-ddsm-id / set-servo-id / directions | done |
| DDSM115 ID-set byte sequence checked against the Waveshare wiki | to do, before first use |
| Wiring harness drawing | to do |
| Encoder check, wheel-odometry calibration, EKF fusion, bag recording | to do (see `low_level_migration.md`) |

## Rollback

Set `protocol: v1` in `household_base/config/base.yaml`, reflash `swerve_master_f401` (or plug in the old
master board) and reconnect the 4 × F103 modules. The F103 firmware needs no change.
