import pytest

from household_base.safety import AccelLimiter, CommandGate, Odometry2D, Twist2D


def test_timeout_and_estop():
    g = CommandGate(timeout=0.5, max_lin=1.0, max_ang=1.0)
    assert g.target(0.0).is_zero() and g.timed_out
    g.on_cmd(Twist2D(0.3, 0, 0.2), 1.0)
    assert g.target(1.2).vx == 0.3
    assert g.target(1.6).is_zero() and g.timed_out
    g.on_cmd(Twist2D(0.3, 0, 0), 2.0)
    g.set_estop(True)
    assert g.target(2.1).is_zero()
    g.on_cmd(Twist2D(0.3, 0, 0), 2.2)  # a new command does not clear the e-stop
    assert g.target(2.3).is_zero()
    g.set_estop(False)
    assert g.target(2.3).vx == 0.3


def test_clip():
    g = CommandGate(timeout=1, max_lin=0.5, max_ang=1.0)
    g.on_cmd(Twist2D(0.6, 0.8, 5.0), 0)
    t = g.target(0)
    assert (t.vx, t.vy, t.wz) == pytest.approx((0.3, 0.4, 1.0))


def test_accel_limit():
    a = AccelLimiter(accel_lin=1.0, accel_ang=2.0, decel_lin=2.0)
    o = a.step(Twist2D(1.0, 0, 1.0), 0.1)
    assert (o.vx, o.wz) == pytest.approx((0.1, 0.2))
    for _ in range(20):
        a.step(Twist2D(1.0, 0, 0), 0.1)
    o = a.step(Twist2D(0, 0, 0), 0.1)
    assert o.vx == pytest.approx(0.8)
    assert a.hard_stop().is_zero()


def test_odometry_circle():
    import math
    o = Odometry2D()
    for _ in range(1000):
        o.step(Twist2D(math.pi / 10, 0, math.pi / 10), 0.02)  # 20 s = 1 full circle of r=1
    assert (o.x, o.y) == pytest.approx((0, 0), abs=1e-6)
