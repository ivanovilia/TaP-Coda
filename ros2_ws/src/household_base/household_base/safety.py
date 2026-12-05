"""Command watchdog, e-stop and acceleration limiting for the base (pure)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Twist2D:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    def is_zero(self, eps: float = 1e-6) -> bool:
        return abs(self.vx) < eps and abs(self.vy) < eps and abs(self.wz) < eps


class CommandGate:
    """Decides what the base should do now.

    - A cmd_vel older than `timeout` s is replaced by zero (the publisher died,
      Nav2 crashed, the joystick was unplugged...).
    - While the e-stop is latched every command is zero; it clears only on an
      explicit release (estop False), never on a new cmd_vel.
    - Commands are clipped to the velocity limits.
    """

    def __init__(self, timeout: float, max_lin: float, max_ang: float):
        self.timeout = timeout
        self.max_lin = max_lin
        self.max_ang = max_ang
        self._cmd = Twist2D()
        self._stamp: float | None = None
        self.estop = False
        self.timed_out = True

    def on_cmd(self, cmd: Twist2D, now: float) -> None:
        self._cmd = cmd
        self._stamp = now

    def set_estop(self, active: bool) -> None:
        self.estop = active

    def target(self, now: float) -> Twist2D:
        self.timed_out = self._stamp is None or now - self._stamp > self.timeout
        if self.estop or self.timed_out:
            return Twist2D()
        c = self._cmd
        lin = math.hypot(c.vx, c.vy)
        k = self.max_lin / lin if lin > self.max_lin > 0 else 1.0
        wz = max(-self.max_ang, min(self.max_ang, c.wz))
        return Twist2D(c.vx * k, c.vy * k, wz)


class AccelLimiter:
    """Limits the change of the commanded twist per step. An e-stop bypasses
    it (`hard_stop`), a timeout does not (ramps down at `decel` instead)."""

    def __init__(self, accel_lin: float, accel_ang: float, decel_lin: float | None = None):
        self.accel_lin = accel_lin
        self.accel_ang = accel_ang
        self.decel_lin = decel_lin if decel_lin is not None else accel_lin
        self.out = Twist2D()

    def step(self, target: Twist2D, dt: float) -> Twist2D:
        o = self.out
        dvx, dvy = target.vx - o.vx, target.vy - o.vy
        speeding_up = math.hypot(target.vx, target.vy) > math.hypot(o.vx, o.vy)
        lim = (self.accel_lin if speeding_up else self.decel_lin) * dt
        d = math.hypot(dvx, dvy)
        if d > lim > 0:
            dvx, dvy = dvx * lim / d, dvy * lim / d
        dw = max(-self.accel_ang * dt, min(self.accel_ang * dt, target.wz - o.wz))
        self.out = Twist2D(o.vx + dvx, o.vy + dvy, o.wz + dw)
        return self.out

    def hard_stop(self) -> Twist2D:
        self.out = Twist2D()
        return self.out


class Odometry2D:
    """Integrates a body twist into an (x, y, yaw) pose (midpoint rule)."""

    def __init__(self) -> None:
        self.x = self.y = self.yaw = 0.0

    def step(self, t: Twist2D, dt: float) -> None:
        mid = self.yaw + 0.5 * t.wz * dt
        c, s = math.cos(mid), math.sin(mid)
        self.x += (t.vx * c - t.vy * s) * dt
        self.y += (t.vx * s + t.vy * c) * dt
        self.yaw = math.atan2(math.sin(self.yaw + t.wz * dt), math.cos(self.yaw + t.wz * dt))
