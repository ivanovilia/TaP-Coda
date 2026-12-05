"""Set all four steering targets in degrees from center, with zero drive RPM."""
import argparse
import struct
import sys
import time

import serial

from check_feedback import CORNERS, HEADER, PORT, crc8


def states(uart, seconds):
    buf = bytearray()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        buf.extend(uart.read(256))
        while len(buf) >= 51:
            if not buf.startswith(HEADER) or crc8(buf[2:50]) != buf[50]:
                del buf[0]
                continue
            yield bytes(buf[4:50])
            del buf[:51]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degrees", type=float, help="absolute target from -90 to +90")
    parser.add_argument("--port", default=PORT, help="Nucleo ST-LINK serial port")
    args = parser.parse_args()
    if not -90 <= args.degrees <= 90:
        parser.error("degrees must be between -90 and +90")

    cdeg = round(args.degrees * 100)
    positions = [None] * len(CORNERS)
    confirmed = False
    try:
        with serial.Serial(args.port, 115200, timeout=0.1, write_timeout=1, exclusive=True) as uart:
            uart.reset_input_buffer()
            initial = next(states(uart, 2), None)
            if initial is None:
                sys.exit("No valid Nucleo telemetry. No command sent.")
            seq = (initial[0] + 1) % 256
            payload = bytes([seq, 0]) + struct.pack("<hh", cdeg, 0) * len(CORNERS)
            body = bytes([0x01, len(payload)]) + payload
            uart.write(b"\xa5\x5a" + body + bytes([crc8(body)]))
            for state in states(uart, 3):
                if state[0] != seq:
                    continue
                confirmed = True
                for i in range(len(CORNERS)):
                    start = 6 + 10 * i
                    if state[start + 9] & 0x02:
                        positions[i] = struct.unpack_from("<H", state, start)[0]
    except serial.SerialException as exc:
        sys.exit(str(exc))

    if not confirmed:
        sys.exit("Command sent. No matching Nucleo acknowledgement observed.")
    print(f"Nucleo accepted {cdeg / 100:+.2f} degrees for all four corners, 0 drive RPM.")
    for i, (corner, ticks) in enumerate(zip(CORNERS, positions), 1):
        feedback = "no valid reply"
        if ticks is not None:
            degrees = (ticks - 2048) * 360 / 4096
            feedback = f"last position {degrees:+.1f} degrees ({ticks} ticks)"
        print(f"ID {i} {corner}: {feedback}")


if __name__ == "__main__":
    main()
