"""Bench tool for the swerve modules, no ROS needed.

  ros2 run household_base wheel_test --port /dev/swerve_base ping
  ros2 run household_base wheel_test jog --wheel 1 --angle 0 --rpm 20 --time 2
  ros2 run household_base wheel_test steer --wheel 1 --angle 45
  ros2 run household_base wheel_test identify          # spins 1..4 in turn: note which module moves
  ros2 run household_base wheel_test directions        # guided check: corner, steer and drive sign per module
  ros2 run household_base wheel_test calib --wheel 0   # all wheels: store "straight" (align them first!)
  add --protocol v2 for the single-STM firmware (wheel = module index 1..4)
"""

from __future__ import annotations

import argparse
import sys
import time

from household_base import wheel_proto as wp


def _open(port: str, baud: int):
    import serial

    return serial.Serial(port, baud, timeout=0.05)


def _drive(ser, protocol: str, wheel: int, angle: float, rpm: float, seconds: float, rate: float = 20.0):
    """Hold one module (or all with wheel 0) at angle/rpm for `seconds`, then stop it."""
    end = time.monotonic() + seconds
    seq = 0
    while time.monotonic() < end:
        _send(ser, protocol, wheel, angle, rpm, seq)
        seq += 1
        _dump_feedback(ser, protocol)
        time.sleep(1.0 / rate)
    for _ in range(3):
        _send(ser, protocol, wheel, angle, 0.0, seq)
        time.sleep(0.05)


def _send(ser, protocol, wheel, angle, rpm, seq):
    if protocol == "v1":
        ser.write(wp.v1_set(wheel, angle, rpm))  # wheel 0 = broadcast
    else:
        angles = [angle if wheel in (0, i + 1) else 0.0 for i in range(4)]
        rpms = [rpm if wheel in (0, i + 1) else 0.0 for i in range(4)]
        ser.write(wp.v2_drive(seq, angles, rpms))


_parser = wp.V2Parser()


def _dump_feedback(ser, protocol):
    if protocol != "v2":
        return
    for ftype, payload in _parser.feed(ser.read(ser.in_waiting or 0)):
        if ftype == wp.V2_STATE:
            st = wp.v2_parse_state(payload)
            mods = " | ".join(
                f"steer {m.steer_raw:4d} pos {m.wheel_pos:5d} rpm {m.wheel_rpm:4d} err {m.ddsm_err} f{m.flags}"
                for m in st.modules
            )
            print(f"seq {st.seq:3d} status {st.status:#04x} :: {mods}")
        elif ftype == wp.V2_TEXT:
            print("[mcu]", payload.decode(errors="replace"))
        elif ftype == wp.V2_PONG:
            print(f"PONG token={payload[0]} fw={payload[1] if len(payload) > 1 else '?'}")


CORNERS = ("FL", "FR", "RL", "RR")


def _ask(prompt: str, choices: str) -> str:
    """Ask until one of the single-letter choices is typed. 'q' always aborts."""
    while True:
        ans = input(f"{prompt} [{'/'.join(choices)}/q] ").strip().lower()[:1]
        if ans == "q":
            raise KeyboardInterrupt
        if ans and ans in choices:
            return ans


def detect_protocol(ser) -> str:
    """v2 firmware answers PING with PONG; the v1 master never replies."""
    ser.reset_input_buffer()
    ser.write(wp.v2_ping(7))
    deadline = time.monotonic() + 0.5
    parser = wp.V2Parser()
    while time.monotonic() < deadline:
        for ftype, _ in parser.feed(ser.read(64)):
            if ftype in (wp.V2_PONG, wp.V2_STATE):
                return "v2"
    return "v1"


def directions(ser, protocol: str, angle: float, rpm: float) -> int:
    """Walk through the four modules one by one and work out the driver parameters.

    Raw commands are sent (no signs from base.yaml applied), so the answers give the signs
    directly: drive_sign = +1 if a positive rpm rolls the wheel towards the robot's front,
    steer_sign = +1 if a positive angle turns the module counter-clockwise seen from above
    (front of the wheel swings to the robot's left).
    """
    print("Robot ON BLOCKS, wheels off the floor. Steering is tested at %+.0f deg, drive at %+.0f rpm." % (angle, rpm))
    if _ask("Wheels are free to spin and nobody's fingers are near them?", "yn") != "y":
        return 1
    unit = "id" if protocol == "v1" else "channel"
    corner_of: dict[int, str] = {}
    drive_sign: dict[str, int] = {}
    steer_sign: dict[str, int] = {}
    straight: dict[str, bool] = {}
    try:
        for w in (1, 2, 3, 4):
            print(f"\n=== {unit} {w}: steering to 0 deg")
            _drive(ser, protocol, w, 0.0, 0.0, 2.0)
            c = _ask("Which module moved? 1=front-left 2=front-right 3=rear-left 4=rear-right n=none", "1234n")
            if c == "n":
                print("  nothing moved: check power, wiring or the ID on this module")
                continue
            corner = CORNERS[int(c) - 1]
            corner_of[w] = corner
            straight[corner] = _ask(f"  {corner}: is the wheel pointing straight forward now?", "yn") == "y"
            print(f"  steering {corner} to {angle:+.0f} deg")
            _drive(ser, protocol, w, angle, 0.0, 2.5)
            t = _ask("  Seen from above, did the front of the wheel swing LEFT (l) or RIGHT (r)?", "lr")
            steer_sign[corner] = 1 if t == "l" else -1
            _drive(ser, protocol, w, 0.0, 0.0, 2.0)
            print(f"  spinning {corner} at {rpm:+.0f} rpm for 2 s (steering straight)")
            _drive(ser, protocol, w, 0.0, rpm, 2.0)
            d = _ask("  Did the bottom of the wheel move so the robot would go FORWARD (f) or BACKWARD (b)?", "fb")
            drive_sign[corner] = 1 if d == "f" else -1
    except KeyboardInterrupt:
        print("\naborted")
    finally:
        _drive(ser, protocol, 0, 0.0, 0.0, 0.3)

    print("\n=== Result")
    for w, corner in corner_of.items():
        print(f"  {unit} {w} -> {corner}: steer_sign {steer_sign.get(corner, '?')}, "
              f"drive_sign {drive_sign.get(corner, '?')}, straight at 0: {straight.get(corner, '?')}")
    if len(corner_of) == 4 and len(set(corner_of.values())) == 4:
        by_corner = {c: w for w, c in corner_of.items()}
        print("\nPut this into household_base/config/base.yaml (order FL, FR, RL, RR):")
        if protocol == "v1":
            print(f"    wheel_ids: {[by_corner[c] for c in CORNERS]}")
        elif [by_corner[c] for c in CORNERS] != [1, 2, 3, 4]:
            print("    # v2: modules are wired to the wrong channels; swap the DDSM/servo IDs with set-ddsm-id/set-servo-id")
        print(f"    drive_sign: {[drive_sign.get(c, 1) for c in CORNERS]}")
        print(f"    steer_sign: {[steer_sign.get(c, 1) for c in CORNERS]}")
        if not all(straight.values()):
            crooked = [c for c, ok in straight.items() if not ok]
            print(f"\nNot straight at 0 deg: {', '.join(crooked)}. Align them by hand, then run 'calib'.")
    else:
        print("\nNot every corner was found exactly once; fix wiring/IDs and run again.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/swerve_base")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--protocol", choices=("v1", "v2", "auto"), default="auto",
                    help="auto: send PING, v2 firmware answers, v1 stays silent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jog")
    j.add_argument("--wheel", type=int, default=1)
    j.add_argument("--angle", type=float, default=0.0)
    j.add_argument("--rpm", type=float, default=20.0)
    j.add_argument("--time", type=float, default=2.0)
    s = sub.add_parser("steer")
    s.add_argument("--wheel", type=int, default=1)
    s.add_argument("--angle", type=float, required=True)
    sub.add_parser("identify")
    dr = sub.add_parser("directions", help="guided per-module steer/drive direction check")
    dr.add_argument("--angle", type=float, default=30.0, help="test steering angle, deg (max 45)")
    dr.add_argument("--rpm", type=float, default=15.0, help="test wheel speed, rpm (max 40)")
    c = sub.add_parser("calib")
    c.add_argument("--wheel", type=int, default=0)
    sub.add_parser("ping")
    sub.add_parser("monitor")
    d = sub.add_parser("set-ddsm-id", help="v2 only, ONE DDSM115 connected")
    d.add_argument("new_id", type=int)
    v = sub.add_parser("set-servo-id", help="v2 only")
    v.add_argument("old_id", type=int)
    v.add_argument("new_id", type=int)
    a = ap.parse_args(argv)

    ser = _open(a.port, a.baud)
    if a.protocol == "auto":
        a.protocol = detect_protocol(ser)
        print(f"protocol: {a.protocol} ({'PONG received' if a.protocol == 'v2' else 'no reply, assuming v1 master'})")
    if a.cmd == "directions":
        return directions(ser, a.protocol, max(-45.0, min(45.0, a.angle)), max(-40.0, min(40.0, a.rpm)))
    if a.cmd == "jog":
        _drive(ser, a.protocol, a.wheel, a.angle, a.rpm, a.time)
    elif a.cmd == "steer":
        _drive(ser, a.protocol, a.wheel, a.angle, 0.0, 1.5)
    elif a.cmd == "identify":
        for w in (1, 2, 3, 4):
            print(f"module {w}: steering to +30 deg, then spinning forward at 15 rpm - note which one moves")
            _drive(ser, a.protocol, w, 30.0, 0.0, 2.0)
            _drive(ser, a.protocol, w, 30.0, 15.0, 2.0)
            _drive(ser, a.protocol, w, 0.0, 0.0, 2.0)
    elif a.cmd == "calib":
        if input("Wheels aligned straight with the marks? [y/N] ").lower() != "y":
            return 1
        if a.protocol == "v1":
            ids = (1, 2, 3, 4) if a.wheel == 0 else (a.wheel,)
            for w in ids:
                ser.write(wp.v1_calib(w))
                time.sleep(0.05)
        else:
            ser.write(wp.v2_calib_steer(0x0F if a.wheel == 0 else 1 << (a.wheel - 1)))
        print("stored")
    elif a.cmd == "ping":
        if a.protocol == "v1":
            print("v1 has no replies; use jog/identify and watch the wheels")
            return 0
        ser.write(wp.v2_ping(42))
        time.sleep(0.2)
        _dump_feedback(ser, a.protocol)
    elif a.cmd == "monitor":
        while True:
            _dump_feedback(ser, a.protocol)
            time.sleep(0.05)
    elif a.cmd == "set-ddsm-id":
        ser.write(wp.v2_set_ddsm_id(a.new_id))
        time.sleep(0.5)
        _dump_feedback(ser, "v2")
    elif a.cmd == "set-servo-id":
        ser.write(wp.v2_set_servo_id(a.old_id, a.new_id))
        time.sleep(0.5)
        _dump_feedback(ser, "v2")
    return 0


if __name__ == "__main__":
    sys.exit(main())
