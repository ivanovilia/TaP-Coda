"""PC side of the swerve wheel bus protocols (pure, no ROS, no serial).

v1  - the protocol of robocup-firmware main: 8-byte frames, one per wheel,
      forwarded by swerve_master_f401 to four swerve_wheel_f103 boards.
      Command only, no feedback. Must stay byte-identical to
      swerve_*/Core/Src/wheel_proto.h.
v2  - swerve_base_f401 (claude_test): one STM32F401 drives all four DDSM115
      motors and ST3215 servos directly, applies all four modules from one
      frame, runs a command watchdog and streams feedback. Must stay
      byte-identical to swerve_base_f401/Core/Inc/swerve_proto_v2.h.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Iterable, Sequence


def crc8_maxim(data: Iterable[int]) -> int:
    """CRC-8/MAXIM (reflected, poly 0x8C, init 0x00) - WP_CRC8 in wheel_proto.h."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8C if crc & 1 else crc >> 1
    return crc


# =============================================================== v1 (8 bytes)
V1_SOF = 0xAA
V1_FRAME_LEN = 8
V1_ID_BROADCAST = 0
V1_CMD_SET = 0x01
V1_CMD_CALIB = 0x02
V1_ANGLE_MIN, V1_ANGLE_MAX = -90, 90
V1_SPEED_MIN, V1_SPEED_MAX = -330, 330


def _clamp(v: float, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, round(v))))


def v1_pack(wheel_id: int, cmd: int, angle_deg: float = 0.0, speed_rpm: float = 0.0) -> bytes:
    angle = _clamp(angle_deg, V1_ANGLE_MIN, V1_ANGLE_MAX)
    speed = _clamp(speed_rpm, V1_SPEED_MIN, V1_SPEED_MAX)
    body = struct.pack(">BBBhh", V1_SOF, wheel_id, cmd, angle, speed)
    return body + bytes([crc8_maxim(body)])


def v1_set(wheel_id: int, angle_deg: float, speed_rpm: float) -> bytes:
    return v1_pack(wheel_id, V1_CMD_SET, angle_deg, speed_rpm)


def v1_calib(wheel_id: int) -> bytes:
    return v1_pack(wheel_id, V1_CMD_CALIB)


def v1_parse(frame: bytes) -> tuple[int, int, int, int]:
    """(wheel_id, cmd, angle, speed); raises ValueError on a bad frame."""
    if len(frame) != V1_FRAME_LEN or frame[0] != V1_SOF:
        raise ValueError("not a v1 frame")
    if crc8_maxim(frame[:7]) != frame[7]:
        raise ValueError("bad crc")
    _, wid, cmd, angle, speed = struct.unpack(">BBBhh", frame[:7])
    return wid, cmd, angle, speed


# =============================================================== v2 (framed)
# [0]=0xA5 [1]=0x5A [2]=type [3]=len N [4..4+N-1]=payload [4+N]=crc8(type,len,payload)
# Multi-byte fields are little-endian.
V2_SOF0, V2_SOF1 = 0xA5, 0x5A
V2_MAX_PAYLOAD = 64

# PC -> MCU
V2_DRIVE = 0x01  # seq u8, flags u8, 4 x {steer i16 [0.01 deg], speed i16 [0.1 rpm]}
V2_STOP = 0x02  # (empty) speeds 0 + brake
V2_CALIB_STEER = 0x03  # mask u8: ST3215 "current position = centre" for masked modules
V2_CONFIG = 0x04  # watchdog_ms u16, steer_speed u16 [servo units, 0 = max], ddsm_accel u8
V2_PING = 0x05  # token u8
V2_SET_DDSM_ID = 0x06  # new_id u8 (exactly one DDSM115 on the bus!)
V2_SET_SERVO_ID = 0x07  # old_id u8, new_id u8
# MCU -> PC
V2_STATE = 0x81
V2_PONG = 0x82
V2_TEXT = 0x83

V2_FLAG_BRAKE = 0x01

V2_STATUS_WATCHDOG = 0x01
V2_STATUS_BRAKE = 0x02
V2_STATUS_DDSM_TIMEOUT = 0x04
V2_STATUS_SERVO_TIMEOUT = 0x08

V2_MOD_DDSM_OK = 0x01
V2_MOD_SERVO_OK = 0x02

N_MODULES = 4
DDSM_POS_COUNTS = 32768  # DDSM115 position field: 0..32767 = one revolution
SERVO_COUNTS = 4096  # ST3215: 4096 counts per revolution, centre 2048


def v2_frame(ftype: int, payload: bytes = b"") -> bytes:
    if len(payload) > V2_MAX_PAYLOAD:
        raise ValueError("payload too long")
    head = bytes([ftype, len(payload)])
    return bytes([V2_SOF0, V2_SOF1]) + head + payload + bytes([crc8_maxim(head + payload)])


def v2_drive(
    seq: int,
    steer_deg: Sequence[float],
    speed_rpm: Sequence[float],
    brake: bool = False,
    steer_limit_deg: float = 90.0,
) -> bytes:
    if len(steer_deg) != N_MODULES or len(speed_rpm) != N_MODULES:
        raise ValueError("need 4 modules")
    lim = int(round(abs(steer_limit_deg) * 100.0))
    payload = struct.pack("<BB", seq & 0xFF, V2_FLAG_BRAKE if brake else 0)
    for a, s in zip(steer_deg, speed_rpm):
        payload += struct.pack("<hh", _clamp(a * 100.0, -lim, lim), _clamp(s * 10.0, -3300, 3300))
    return v2_frame(V2_DRIVE, payload)


def v2_stop() -> bytes:
    return v2_frame(V2_STOP)


def v2_calib_steer(mask: int) -> bytes:
    return v2_frame(V2_CALIB_STEER, bytes([mask & 0x0F]))


def v2_config(watchdog_ms: int, steer_speed: int, ddsm_accel: int) -> bytes:
    return v2_frame(V2_CONFIG, struct.pack("<HHB", watchdog_ms, steer_speed, ddsm_accel))


def v2_ping(token: int) -> bytes:
    return v2_frame(V2_PING, bytes([token & 0xFF]))


def v2_set_ddsm_id(new_id: int) -> bytes:
    return v2_frame(V2_SET_DDSM_ID, bytes([new_id]))


def v2_set_servo_id(old_id: int, new_id: int) -> bytes:
    return v2_frame(V2_SET_SERVO_ID, bytes([old_id, new_id]))


@dataclass
class ModuleFeedback:
    steer_raw: int  # 0..4095, 0xFFFF = servo did not answer
    wheel_pos: int  # 0..32767
    wheel_rpm: int
    current_raw: int
    ddsm_err: int
    flags: int

    @property
    def ddsm_ok(self) -> bool:
        return bool(self.flags & V2_MOD_DDSM_OK)

    @property
    def servo_ok(self) -> bool:
        return bool(self.flags & V2_MOD_SERVO_OK) and self.steer_raw != 0xFFFF


@dataclass
class StateFrame:
    seq: int
    t_ms: int
    status: int
    modules: list[ModuleFeedback]


V2_STATE_HEAD = struct.Struct("<BIB")  # seq, t_ms, status
V2_STATE_MOD = struct.Struct("<HHhhBB")
V2_STATE_LEN = V2_STATE_HEAD.size + N_MODULES * V2_STATE_MOD.size  # 46


def v2_parse_state(payload: bytes) -> StateFrame:
    if len(payload) != V2_STATE_LEN:
        raise ValueError(f"STATE payload {len(payload)} != {V2_STATE_LEN}")
    seq, t_ms, status = V2_STATE_HEAD.unpack_from(payload, 0)
    mods = [
        ModuleFeedback(*V2_STATE_MOD.unpack_from(payload, V2_STATE_HEAD.size + i * V2_STATE_MOD.size))
        for i in range(N_MODULES)
    ]
    return StateFrame(seq, t_ms, status, mods)


def v2_pack_state(frame: StateFrame) -> bytes:
    """Encoder for tests and the firmware simulator."""
    payload = V2_STATE_HEAD.pack(frame.seq, frame.t_ms, frame.status)
    for m in frame.modules:
        payload += V2_STATE_MOD.pack(m.steer_raw, m.wheel_pos, m.wheel_rpm, m.current_raw, m.ddsm_err, m.flags)
    return v2_frame(V2_STATE, payload)


class V2Parser:
    """Byte-stream -> (type, payload) frames, resynchronising on garbage."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.crc_errors = 0
        self.frames = 0

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self._buf.extend(data)
        out: list[tuple[int, bytes]] = []
        buf = self._buf
        while True:
            i = buf.find(bytes([V2_SOF0, V2_SOF1]))
            if i < 0:
                # keep a trailing SOF0 that may start the next frame
                del buf[: max(0, len(buf) - 1)]
                break
            if i:
                del buf[:i]
            if len(buf) < 4:
                break
            n = buf[3]
            if n > V2_MAX_PAYLOAD:
                del buf[:2]
                continue
            if len(buf) < 5 + n:
                break
            ftype, payload, crc = buf[2], bytes(buf[4 : 4 + n]), buf[4 + n]
            if crc8_maxim(buf[2 : 4 + n]) == crc:
                out.append((ftype, payload))
                self.frames += 1
                del buf[: 5 + n]
            else:
                self.crc_errors += 1
                del buf[:2]
        return out
