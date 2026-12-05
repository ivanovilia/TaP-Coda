import math

import pytest

from household_navigation.se3 import LioToBaseOdometry, Pose, q_from_rpy, qrot


def P(x, y, z, r=0.0, p=0.0, yw=0.0):
    return Pose((x, y, z), q_from_rpy(r, p, yw))


def close(a: Pose, b: Pose, tol=1e-9):
    assert a.t == pytest.approx(b.t, abs=tol)
    assert a.yaw == pytest.approx(b.yaw, abs=tol)


def test_inverse_and_compose():
    a = P(1, 2, 3, 0.1, -0.2, 0.3)
    close(a * a.inv(), Pose())
    v = qrot(q_from_rpy(0, math.pi / 2, 0), (0, 0, 1))  # lidar z (dome) -> base x
    assert v == pytest.approx((1, 0, 0), abs=1e-12)


def test_tilted_lidar_reports_base_motion():
    # L2 mounted at the front, dome forward: body = base * T_base_body
    T_base_body = P(0.25, 0.0, 0.2, 0.0, math.pi / 2, 0.0)
    conv = LioToBaseOdometry(T_base_body)
    # LIO world = body at start (not gravity aligned) placed arbitrarily
    W = P(5, -3, 1, 0.3, 0.2, 1.0)

    def lio_reading(base_pose: Pose) -> Pose:
        # pose of body in LIO world when the base is at base_pose (in the true odom frame)
        return W * (base_pose * T_base_body)

    first = conv.update(lio_reading(Pose()), 0.0)
    close(first, Pose())
    truth = P(1.0, 0.5, 0.0, 0, 0, 0.7)
    out = conv.update(lio_reading(truth), 1.0, alpha=1.0)
    close(out, truth)
    assert conv.twist[2] == pytest.approx(0.7)


def test_planar_drops_tilt_and_twist_in_base_frame():
    conv = LioToBaseOdometry(Pose(), planar=True)
    conv.update(Pose(), 0.0)
    out = conv.update(P(0, 0.1, 0.05, 0.02, 0.01, math.pi / 2), 0.1, alpha=1.0)
    assert out.t[2] == 0.0
    # moving +y in odom after a 90 deg turn = -x in the new... check in the previous frame: +y
    assert conv.twist[1] == pytest.approx(1.0, rel=1e-3)


def test_base_from_gravity_dome_forward():
    import math
    from household_navigation.se3 import Pose, base_from_gravity, qrot
    # L2 held dome forward, cable down: lidar z = forward, lidar -x = up  (pitch +90 mount)
    T = base_from_gravity((-1.0, 0.0, 0.0), (0, 0, 1), height=0.3)
    # body axes expressed in the base frame
    fwd = qrot(T.q, (0, 0, 1))
    up = qrot(T.q, (-1, 0, 0))
    assert all(abs(a - b) < 1e-9 for a, b in zip(fwd, (1, 0, 0)))
    assert all(abs(a - b) < 1e-9 for a, b in zip(up, (0, 0, 1)))
    assert abs(T.t[2] - 0.3) < 1e-9 and abs(T.t[0]) < 1e-9
    # same mount as the robot's static T_base_body (pitch +90) apart from x offset
    from household_navigation.se3 import q_from_rpy
    q = q_from_rpy(0, math.pi / 2, 0)
    assert min(sum(abs(a - b) for a, b in zip(T.q, q)), sum(abs(a + b) for a, b in zip(T.q, q))) < 1e-9


def test_base_from_gravity_tilted_and_rolled():
    import math
    from household_navigation.se3 import base_from_gravity, qrot
    # held upside down (cable up) and pointed 20 deg down: still level base, x forward
    a = math.radians(20)
    up = (math.cos(a), 0.0, math.sin(a))      # roughly +x up, forward tilted down
    T = base_from_gravity(up, (0, 0, 1), 0.0)
    u = qrot(T.q, up)
    assert abs(u[2] - 1) < 1e-9
    f = qrot(T.q, (0, 0, 1))
    assert f[0] > 0.9 and abs(f[1]) < 1e-9


def test_body_in_base_keeps_tilt():
    import math
    from household_navigation.se3 import LioToBaseOdometry, Pose, base_from_gravity, q_from_rpy
    T_base_body = base_from_gravity((-1.0, 0.0, 0.0), (0, 0, 1), 0.3)
    conv = LioToBaseOdometry(T_base_body)
    conv.update(Pose(), 0.0)
    # tilt the body 10 deg about the LIO x axis and raise it: base stays planar, residual shows it
    conv.update(Pose((0.0, 0.0, 0.0), q_from_rpy(math.radians(10), 0, 0)), 0.1)
    r = conv.body_in_base
    assert abs(r.t[2] - 0.3) < 1e-6
    assert abs(abs(r.q[0]) + abs(r.q[1]) + abs(r.q[2]) - 0) > 0.05  # not level any more


def test_handheld_tilt_preserves_wall_projection_and_floor_height():
    from household_navigation.se3 import HandheldProjection

    projection = HandheldProjection(1.0)
    wall = P(4, 0, 0.5)
    for tilt, z in [(0.2, 1.0), (-0.5, 1.2), (0.55, 0.9)]:
        lidar = P(1, 0, z, 0.0, math.pi / 2 + tilt, 0.4) * P(0, 0, 0, 0, 0, 0.35)
        footprint, mount = projection.split(lidar)
        assert footprint.t == pytest.approx((1, 0, 0))
        assert footprint.yaw == pytest.approx(0.4)
        assert mount.t == pytest.approx((0, 0, z))
        projected = mount * (lidar.inv() * wall)
        assert projected.t == pytest.approx((footprint.inv() * wall).t)
