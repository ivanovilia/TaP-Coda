import math

import pytest

from household_base.kinematics import SteeringEstimator, SwerveKinematics, rectangle, steering_slowdown


def kin():
    return SwerveKinematics(rectangle(0.4, 0.36), wheel_radius=0.05, max_wheel_speed=10.0)


def test_straight_forward():
    cmds = kin().inverse(0.3, 0.0, 0.0)
    for c in cmds:
        assert c.angle == pytest.approx(0.0)
        assert c.speed == pytest.approx(0.3)


def test_strafe_left_is_plus_90():
    cmds = kin().inverse(0.0, 0.2, 0.0)
    for c in cmds:
        assert abs(c.angle) == pytest.approx(math.pi / 2)
        assert c.speed * math.sin(c.angle) == pytest.approx(0.2)


def test_backwards_stays_straight_and_reverses_wheel():
    cmds = kin().inverse(-0.3, 0.0, 0.0)
    for c in cmds:
        assert c.angle == pytest.approx(0.0)
        assert c.speed == pytest.approx(-0.3)


def test_rotation_in_place_within_limits_and_tangent():
    k = kin()
    cmds = k.inverse(0.0, 0.0, 1.0)
    for m, c in zip(k.modules, cmds):
        assert abs(c.angle) <= math.pi / 2 + 1e-9
        vx, vy = c.speed * math.cos(c.angle), c.speed * math.sin(c.angle)
        assert vx == pytest.approx(-m.y)
        assert vy == pytest.approx(m.x)


def test_idle_keeps_last_angle():
    k = kin()
    k.inverse(0.1, 0.1, 0.0)
    a = k.last_angles
    cmds = k.inverse(0.0, 0.0, 0.0)
    assert [c.angle for c in cmds] == a
    assert all(c.speed == 0 for c in cmds)


def test_desaturation_keeps_direction():
    k = SwerveKinematics(rectangle(0.4, 0.36), wheel_radius=0.05, max_wheel_speed=0.5)
    cmds = k.inverse(1.0, 0.0, 2.0)
    assert max(abs(c.speed) for c in cmds) == pytest.approx(0.5)
    vx, vy, wz = k.forward([c.angle for c in cmds], [c.speed for c in cmds])
    assert wz / vx == pytest.approx(2.0)


@pytest.mark.parametrize("tw", [(0.3, 0.0, 0.0), (0.1, -0.2, 0.5), (0.0, 0.0, -1.0), (-0.2, 0.1, 0.3)])
def test_forward_inverts_inverse(tw):
    k = kin()
    cmds = k.inverse(*tw)
    assert k.forward([c.angle for c in cmds], [c.speed for c in cmds]) == pytest.approx(tw, abs=1e-9)


@pytest.mark.parametrize("drop_idx", [0, 1, 2, 3])
@pytest.mark.parametrize("tw", [(0.1, 0.0, 0.0), (0.08, -0.06, 0.3), (0.0, 0.0, -0.3)])
def test_forward_subset_recovers_twist_with_one_corner_dropped(drop_idx, tw):
    k = kin()
    cmds = k.inverse(*tw)
    angles = [c.angle for c in cmds]
    speeds = [c.speed for c in cmds]
    # Corrupt the dropped module to ensure it is ignored.
    angles[drop_idx] = 1.234
    speeds[drop_idx] = 99.0
    mask = [i != drop_idx for i in range(4)]
    assert k.forward_subset(angles, speeds, mask) == pytest.approx(tw, abs=1e-9)


def test_rpm_roundtrip():
    k = kin()
    assert k.rpm_to_speed(k.speed_to_rpm(0.37)) == pytest.approx(0.37)
    assert k.speed_to_rpm(2 * math.pi * 0.05) == pytest.approx(60.0)


def test_slowdown_and_estimator():
    assert steering_slowdown([0, 0], [0, 0]) == 1.0
    assert steering_slowdown([math.pi / 2], [0.0]) == pytest.approx(0.0)
    est = SteeringEstimator(1, rate=math.radians(10))
    est.update([math.radians(30)], 1.0)
    assert est.angles[0] == pytest.approx(math.radians(10))
    est.update([math.radians(30)], 5.0)
    assert est.angles[0] == pytest.approx(math.radians(30))


def test_extended_steer_limit_avoids_180_flip_near_90():
    k = SwerveKinematics(rectangle(0.26, 0.26), wheel_radius=0.05, steer_limit=math.radians(100.0))
    # Start near +89 deg, then jitter vx across 0 (+95 deg and back to +85 deg)
    c1 = k.inverse(0.002, 0.1, 0.0)
    assert all(math.degrees(c.angle) > 85.0 for c in c1)
    c2 = k.inverse(-0.009, 0.1, 0.0)  # ~+95.1 deg: stays on positive side instead of flipping to -84.9
    for a, b in zip(c1, c2):
        assert abs(math.degrees(b.angle - a.angle)) < 10.0
        assert math.degrees(b.angle) > 90.0
    # Crossing past +100 deg flips cleanly once, then stays on negative side across -90 deg
    c3 = k.inverse(-0.03, 0.1, 0.0)  # ~+106.7 deg -> flips to ~-73.3 deg
    assert all(math.degrees(c.angle) < -70.0 for c in c3)
    c4 = k.inverse(0.009, 0.1, 0.0)  # ~+84.9 deg -> stays at -95.1 deg (no snap back)
    assert all(math.degrees(c.angle) < -90.0 for c in c4)
