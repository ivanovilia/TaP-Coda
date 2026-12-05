import pytest

from household_base import lift_proto as lp
from household_base import wheel_proto as wp


def test_crc_matches_firmware_example():
    # WP_Pack(out, 1, WP_CMD_SET, 0, 0) computed with the C implementation's algorithm
    f = wp.v1_set(1, 0, 0)
    assert f[:7] == bytes([0xAA, 1, 1, 0, 0, 0, 0])
    assert wp.crc8_maxim(f[:7]) == f[7]
    # DDSM115 ID query packet from the wheel firmware: C8 64 00.. -> CRC 0xDE (Waveshare wiki)
    assert wp.crc8_maxim(bytes([0xC8, 0x64, 0, 0, 0, 0, 0, 0, 0])) == 0xDE


def test_v1_roundtrip_and_clamp():
    assert wp.v1_parse(wp.v1_set(3, -45.4, 120.6)) == (3, wp.V1_CMD_SET, -45, 121)
    assert wp.v1_parse(wp.v1_set(2, 200, -1000)) == (2, wp.V1_CMD_SET, 90, -330)
    with pytest.raises(ValueError):
        bad = bytearray(wp.v1_set(1, 0, 0))
        bad[4] ^= 1
        wp.v1_parse(bytes(bad))


def test_v2_parser_resync_and_state_roundtrip():
    st = wp.StateFrame(7, 123456, wp.V2_STATUS_WATCHDOG,
                       [wp.ModuleFeedback(2048 + i, 1000 * i, -5 * i, 10, 0, 3) for i in range(4)])
    raw = wp.v2_pack_state(st)
    p = wp.V2Parser()
    frames = p.feed(b"\x00\xA5garbage" + raw[:10])
    assert frames == []
    frames = p.feed(raw[10:] + wp.v2_ping(1))
    assert [f[0] for f in frames] == [wp.V2_STATE, wp.V2_PING]
    back = wp.v2_parse_state(frames[0][1])
    assert back == st
    corrupted = bytearray(raw)
    corrupted[10] ^= 0xFF
    assert p.feed(bytes(corrupted)) == [] and p.crc_errors == 1


def test_v2_drive_layout():
    f = wp.v2_drive(5, [10.0, -10.0, 90.0, -95.0], [1.5, -2.0, 330.0, 400.0])
    assert f[:4] == bytes([0xA5, 0x5A, wp.V2_DRIVE, 18])
    assert len(f) == 4 + 18 + 1
    import struct
    vals = struct.unpack("<BB8h", f[4:22])
    assert vals == (5, 0, 1000, 15, -1000, -20, 9000, 3300, -9000, 3300)
    f100 = wp.v2_drive(6, [95.0, -98.5, 105.0, -105.0], [0.0] * 4, steer_limit_deg=100.0)
    vals100 = struct.unpack("<BB8h", f100[4:22])
    assert vals100 == (6, 0, 9500, 0, -9850, 0, 10000, 0, -10000, 0)


def test_lift_proto():
    assert lp.move_cmd(2500, 3000) == "2.500 + 3000\n"
    assert lp.move_cmd(-500, 100) == "0.500 - 250\n"
    assert lp.move_cmd(5, 3000) is None
    assert lp.parse_pos("POS: 1234 / travel 66000\r") == (1234, 66000)
    assert lp.parse_lim("LIM: top=0  bot=1") == (False, True)
    assert lp.is_error("ERR: rejected (limit/soft-limit)")
