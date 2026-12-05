# Swerve base on NUCLEO-F767ZI (MB1137)

The STM32F767ZIT6 runs the F407 base application with the same v2 host protocol, watchdog and feedback packets. Connect the laptop or Raspberry Pi to the **ST-LINK USB connector CN1** for both programming and the host serial link. The factory virtual COM port routing uses USART3, PD8 TX and PD9 RX, at 115200 8N1.

## Harness

| Nucleo header | MCU signal | Connection |
|---|---|---|
| CN9 pin 6, D53 | PD5, USART2 TX | Logic input of the RS485 adapter, the lead previously on Discovery PD8 |
| CN9 pin 4, D52 | PD6, USART2 RX | Logic output of the RS485 adapter, the lead previously on Discovery PD9 |
| CN9 pin 8, D54 | PD4, direction output | Leave open on your auto-direction adapter. For manual direction, connect joined DE and active-low RE. |
| CN7 pin 1, D16 | PC6, USART6 half-duplex | Feetech ST3215 DATA, with the existing external pull-up to 3.3 V |
| CN9 pin 12 | GND | Common reference for RS485 adapter and servo supply |

USART2 runs at 115200 8N1. Keep A and B connected to the DDSM115 bus as on the working harness. Supply the transceiver according to its voltage rating and use 3.3 V-compatible logic on the MCU side. USART6 uses one open-drain wire at 1 Mbaud for both servo commands and replies. Use the existing actuator supplies for motor and servo power.

Both buses use the same physical order. ID 1 is front right, 2 front left, 3 back left and 4 back right. Host array index zero addresses ID 1. Check the host corner order if its configuration places front left first.

Positive drive RPM commands forward travel with the steering centered. The firmware reverses drive command polarity and wheel RPM and encoder feedback for IDs 1 and 3 to account for their mounting. The torque current field carries the original motor reading.

[ST Nucleo-144 MB1137 board manual, connector tables and ST-LINK VCP routing](https://www.st.com/resource/en/user_manual/um1974-stm32-nucleo144-boards-mb1137-stmicroelectronics.pdf)

## Build and first check

Import this directory as an existing STM32CubeIDE project and build Debug, or run `make` with Arm embedded GCC on PATH. Make produces `build/swerve_base_f767.elf` and `build/swerve_base_f767.bin`. The CubeMX configuration targets STM32CubeF7 v1.17.4.

For the first check, leave actuator power off, flash the board and send a v2 PING over the ST-LINK virtual COM port. Expect a PONG carrying the same token and firmware version 2. At startup the firmware enables steering torque and requests centered steering. With the chassis supported, power one corner and inspect its motor and servo feedback flags in STATE.

## Testing the installed base

All four drive motors and steering servos returned feedback on the robot. After the polarity correction for IDs 1 and 3, the operator confirmed forward rotation on each wheel individually.

Run these commands from the repository root with Python 3 and pyserial installed. The tools default to the commissioning board’s ST-LINK USB serial port. For another board, pass its device path with `--port`.

```bash
python3 swerve_base_f767/tools/check_feedback.py
python3 swerve_base_f767/tools/steer.py 0
python3 swerve_base_f767/tools/pulse_wheels.py
```

The first command listens for five seconds and reports both buses. The second centers steering with zero drive speed. For the pulse test, lift the wheels clear and pause other drive controllers. It runs each wheel at +5 RPM for one second, sends STOP, and prints the encoder change and final RPM. Use `--wheel 3` to test the back-left corner alone and `--reverse` to check the opposite direction.

## Drive motor feedback diagnostics

Each control cycle polls all four DDSM115 motors. The firmware leaves a 500 us inter-frame guard (`DDSM_INTER_FRAME_US`) between motors and waits up to 3.2 ms after its packet for each reply (`DDSM_RX_TIMEOUT_US`). If a poll fails while within the 15.5 ms cycle budget, it retries once immediately (at most one retry per cycle) so transient single-packet RS485 glitches do not drop STATE feedback. It skips stray bytes ahead of the reply and accepts the first 10-byte frame with the right ID and CRC. Add these arrays as Live Expressions in STM32CubeIDE. Index 0 is ID 1.

| Counter | Meaning |
|---|---|
| `ddsm_rx_ok` | Valid replies |
| `ddsm_rx_retry_ok` | Failed first polls that succeeded on the immediate retry |
| `ddsm_rx_silent` | No byte before the timeout. Look at power, the connector or the A/B wiring of that motor |
| `ddsm_rx_short` | 1 to 9 bytes. The reply started but was cut off: a late reply or an RS485 adapter that turned around too slowly |
| `ddsm_rx_invalid` | 10 or more bytes but no frame with this ID and a valid CRC. Look at noise, termination or a second motor answering |
| `ddsm_rx_line_err` | Overrun, framing or noise flags on USART2 |
| `ddsm_reply_us_max` | Worst time from the end of our packet to the end of a valid reply, in µs. Keep it well under 3200 |
| `control_cycle_max_cycles` | Worst control cycle in CPU cycles at 216 MHz. 20 ms is 4,320,000 |

STATE goes out by interrupt, so it no longer takes about 4.4 ms of each cycle.
