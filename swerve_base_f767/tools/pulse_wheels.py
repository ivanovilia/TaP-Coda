"""Pulse each selected DDSM115 at 5 RPM for one second, steering straight."""
import argparse
import struct
import sys
import time

import serial

from check_feedback import CORNERS, PORT, crc8
from steer import states


def send(uart, kind, payload=b""):
    body = bytes([kind, len(payload)]) + payload
    uart.write(b"\xa5\x5a" + body + bytes([crc8(body)]))


def pulse(uart, wheel, rpm):
    uart.reset_input_buffer()
    initial = next(states(uart, 1), None)
    offset = 6 + (wheel - 1) * 10
    if initial is None or not initial[offset + 9] & 1:
        sys.exit(f"No motor feedback for ID {wheel}. Test stopped.")
    before = struct.unpack_from("<H", initial, offset + 2)[0]
    seq = (initial[0] + 1) % 256
    payload = bytes([seq, 0]) + b"".join(
        struct.pack("<hh", 0, rpm * 10 if i == wheel else 0) for i in range(1, 5)
    )
    print(f"Testing ID {wheel} ({CORNERS[wheel-1]}) at {rpm:+d} RPM ...", flush=True)
    try:
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            send(uart, 0x01, payload)
            time.sleep(0.05)
    finally:
        send(uart, 0x02)

    # Allow a complete round of motor polls after braking.
    time.sleep(0.65)
    uart.reset_input_buffer()
    last = None
    for state in states(uart, 0.6):
        if state[0] == seq and state[offset + 9] & 1:
            last = struct.unpack_from("<Hh", state, offset + 2)
    if last is None:
        sys.exit("No matching motor feedback after STOP. Test stopped.")
    after, final_rpm = last
    delta = (after - before + 16384) % 32768 - 16384
    print(f"  Encoder change {delta * 360 / 32768:+.1f} degrees; final {final_rpm} RPM.")
    if final_rpm:
        sys.exit("Wheel still reports motion. Test stopped.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=int, choices=range(1, 5), help="test only this ID")
    parser.add_argument("--reverse", action="store_true", help="command -5 RPM")
    parser.add_argument("--port", default=PORT)
    args = parser.parse_args()
    try:
        with serial.Serial(args.port, 115200, timeout=0.1, write_timeout=0.2, exclusive=True) as uart:
            for wheel in ([args.wheel] if args.wheel else range(1, 5)):
                pulse(uart, wheel, -5 if args.reverse else 5)
    except serial.SerialException as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
