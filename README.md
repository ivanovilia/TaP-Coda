# TaP-Coda — `firmware` Branch

Low-level STM32 microcontroller firmware for the **Koda** (`household_bot` / `VLA_Bot`) service robot. Built and flashed from a development workstation using STM32CubeIDE or `arm-none-eabi-gcc` (`make`).

## Projects

| Directory | MCU | Purpose | Status |
| :--- | :--- | :--- | :--- |
| `swerve_base_f767/` | STM32F767ZI (NUCLEO-F767ZI, 216 MHz) | Primary 4WD swerve base controller: 4× DDSM115 on RS-485 (`USART2`), 4× ST3215 half-duplex (`USART6`), protocol v2 over ST-LINK VCP (`USART3`, 115200 8N1), `±100°` steering limit, 500 µs RS-485 inter-frame guard | Active |
| `lift_stepper_f411/` | STM32F411RE | Vertical torso lift stepper controller (`1000` steps/rev, `66,000`-step stroke, `PB0`/`PB1` NC limit switches, ASCII protocol on `USART2`, `stop` command) | Active |
| `swerve_base_f401/` | STM32F401RE | Single-MCU protocol v2 base controller variant on F401 | Backup |
| `swerve_master_f401/` | STM32F401RE | Legacy protocol v1 bus master (8-byte fixed frames) | Legacy |
| `swerve_wheel_f103/` | STM32F103C8 | Legacy protocol v1 single-wheel module controller | Legacy |

See `docs/PLAN_low_level_2_stm32.md` for the 2-MCU architecture notes.

## Building & Testing `swerve_base_f767`

Import `swerve_base_f767/` into STM32CubeIDE (STM32CubeF7 v1.17.4) or build from the command line:

```bash
cd swerve_base_f767
make
```

Connect the board via ST-LINK USB (`CN1`). With actuator power off, verify serial communication; then test wheel feedback and steering on lifted wheels (requires Python 3 and `pyserial`):

```bash
python3 swerve_base_f767/tools/check_feedback.py
python3 swerve_base_f767/tools/steer.py 0
python3 swerve_base_f767/tools/pulse_wheels.py
```

Pass `--port /dev/ttyACM0` for a non-default serial port. See `swerve_base_f767/README.md` for wiring pinouts, RS-485 diagnostic counters (`ddsm_rx_*`), and 20 ms control-loop details.

## License

Licensed under the [Apache License 2.0](LICENSE).
