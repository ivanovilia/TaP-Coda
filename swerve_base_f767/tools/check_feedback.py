"""Read five seconds of swerve v2 STATE telemetry over the ST-LINK VCP."""
import argparse
import sys
import time

import serial

PORT = "/dev/serial/by-id/usb-STMicroelectronics_STM32_STLink_066DFF3932504E3043102625-if02"
HEADER = bytes.fromhex("a5 5a 81 2e")
CORNERS = ("front right", "front left", "back left", "back right")


def crc8(data):
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x8C if crc & 1 else 0)
    return crc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=PORT)
    args = parser.parse_args()
    frames = 0
    motor_ok = [0] * 4
    servo_ok = [0] * 4
    rpm = ["-"] * 4
    position = ["-"] * 4
    buf = bytearray()
    try:
        with serial.Serial(args.port, 115200, timeout=0.1, exclusive=True) as uart:
            uart.reset_input_buffer()
            end = time.monotonic() + 5
            while time.monotonic() < end:
                buf.extend(uart.read(512))
                while len(buf) >= 51:
                    if not buf.startswith(HEADER) or crc8(buf[2:50]) != buf[50]:
                        del buf[0]
                        continue
                    frames += 1
                    for i in range(4):
                        start = 10 + 10 * i
                        flags = buf[start + 9]
                        if flags & 1:
                            motor_ok[i] += 1
                            rpm[i] = int.from_bytes(buf[start+4:start+6], "little", signed=True)
                        if flags & 2:
                            servo_ok[i] += 1
                            position[i] = int.from_bytes(buf[start:start+2], "little")
                    del buf[:51]
    except serial.SerialException as exc:
        sys.exit(str(exc))

    if not frames:
        sys.exit("No valid Nucleo STATE frames. Check the ST-LINK USB serial connection.")
    print(f"{frames} valid STATE frames. Counts show frames with valid feedback.")
    print("ID  Corner       Motor OK    Last RPM    Servo OK    Last position (ticks)")
    for i, corner in enumerate(CORNERS):
        print(f"{i+1:<3} {corner:<12} {motor_ok[i]:<11} {rpm[i]:<11} "
              f"{servo_ok[i]:<11} {position[i]}")


if __name__ == "__main__":
    main()
