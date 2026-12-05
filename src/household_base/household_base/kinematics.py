"""Swerve drive kinematics for the 4-module base (pure, no ROS).

Conventions (REP-103): x forward, y left, z up, angles CCW positive.
A module's steering angle is the direction of its wheel's ground velocity
relative to the base x axis. The ST3215 steering servos only reach
+-90 deg, so any target outside that range is mirrored by 180 deg and the
wheel spins backwards instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

MODULE_NAMES = ("front_left", "front_right", "rear_left", "rear_right")


@dataclass
class ModuleGeometry:
    name: str
    x: float  # m, from base_footprint
    y: float


@dataclass
class ModuleCommand:
    angle: float  # rad, in [-steer_limit, +steer_limit]
    speed: float  # m/s at the wheel contact, signed


@dataclass
class SwerveKinematics:
    modules: Sequence[ModuleGeometry]
    wheel_radius: float
    steer_limit: float = math.radians(90.0)
    max_wheel_speed: float = 1.0  # m/s, desaturation limit
    min_speed_for_steer: float = 1e-3  # below this the module keeps its angle
    _last: list[float] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if not self._last:
            self._last = [0.0] * len(self.modules)

    # ---------------------------------------------------------------- inverse
    def inverse(self, vx: float, vy: float, wz: float) -> list[ModuleCommand]:
        """Body twist -> per-module (angle, speed). Remembers the last angles so
        a module that is not moving keeps where it points, and so an
        ambiguous +-90 deg target picks the side with less steering travel."""
        cmds: list[ModuleCommand] = []
        for i, m in enumerate(self.modules):
            wvx = vx - wz * m.y
            wvy = vy + wz * m.x
            speed = math.hypot(wvx, wvy)
            if speed < self.min_speed_for_steer:
                cmds.append(ModuleCommand(self._last[i], 0.0))
                continue
            angle = math.atan2(wvy, wvx)
            angle, speed = self._fit_steer_range(angle, speed, self._last[i])
            cmds.append(ModuleCommand(angle, speed))
        # Desaturate: scale every wheel equally so the motion direction is kept.
        peak = max((abs(c.speed) for c in cmds), default=0.0)
        if peak > self.max_wheel_speed > 0:
            k = self.max_wheel_speed / peak
            for c in cmds:
                c.speed *= k
        for i, c in enumerate(cmds):
            self._last[i] = c.angle
        return cmds

    def _fit_steer_range(self, angle: float, speed: float, last: float) -> tuple[float, float]:
        candidates = []
        for a, s in ((angle, speed), (angle - math.pi, -speed), (angle + math.pi, -speed)):
            if -self.steer_limit - 1e-9 <= a <= self.steer_limit + 1e-9:
                candidates.append((abs(a - last), a, s))
        if not candidates:  # cannot happen with steer_limit >= 90 deg, kept for safety
            a = max(-self.steer_limit, min(self.steer_limit, angle))
            return a, speed * math.cos(angle - a)
        _, a, s = min(candidates)
        return max(-self.steer_limit, min(self.steer_limit, a)), s

    def reset_angles(self, angles: Sequence[float] | None = None) -> None:
        self._last = list(angles) if angles is not None else [0.0] * len(self.modules)

    @property
    def last_angles(self) -> list[float]:
        return list(self._last)

    # ---------------------------------------------------------------- forward
    def forward(self, angles: Sequence[float], speeds: Sequence[float]) -> tuple[float, float, float]:
        """Per-module measured (angle, speed) -> body twist, least squares.

        Each module gives two equations:
            vx - wz*y_i = s_i cos(a_i)
            vy + wz*x_i = s_i sin(a_i)
        """
        return self.forward_subset(angles, speeds, [True] * len(self.modules))

    def forward_subset(
        self,
        angles: Sequence[float],
        speeds: Sequence[float],
        valid: Sequence[bool],
    ) -> tuple[float, float, float]:
        """Least-squares body twist using only modules with `valid[i]` True (needs >= 2)."""
        sub = [(m, a, s) for m, a, s, ok in zip(self.modules, angles, speeds, valid) if ok]
        if len(sub) < 2:
            raise ValueError("forward_subset requires at least 2 valid modules")
        # Normal equations A^T A p = A^T b with p = (vx, vy, wz), solved in closed form.
        n = len(sub)
        sx = sum(m.x for m, _, _ in sub)
        sy = sum(m.y for m, _, _ in sub)
        sr2 = sum(m.x * m.x + m.y * m.y for m, _, _ in sub)
        bx = [s * math.cos(a) for _, a, s in sub]
        by = [s * math.sin(a) for _, a, s in sub]
        ata = [
            [n, 0.0, -sy],
            [0.0, n, sx],
            [-sy, sx, sr2],
        ]
        atb = [
            sum(bx),
            sum(by),
            sum(-m.y * bxi + m.x * byi for (m, _, _), bxi, byi in zip(sub, bx, by)),
        ]
        return tuple(_solve3(ata, atb))  # type: ignore[return-value]

    # ---------------------------------------------------------------- helpers
    def speed_to_rpm(self, speed: float) -> float:
        return speed / (2.0 * math.pi * self.wheel_radius) * 60.0

    def rpm_to_speed(self, rpm: float) -> float:
        return rpm * 2.0 * math.pi * self.wheel_radius / 60.0


def rectangle(wheelbase: float, track: float, x_offset: float = 0.0) -> list[ModuleGeometry]:
    """Module positions for a rectangular chassis, order FL, FR, RL, RR."""
    hx, hy = wheelbase / 2.0, track / 2.0
    return [
        ModuleGeometry("front_left", x_offset + hx, hy),
        ModuleGeometry("front_right", x_offset + hx, -hy),
        ModuleGeometry("rear_left", x_offset - hx, hy),
        ModuleGeometry("rear_right", x_offset - hx, -hy),
    ]


def steering_slowdown(target: Sequence[float], current: Sequence[float]) -> float:
    """Factor in [0, 1] to scale wheel speeds while modules are still turning:
    cos of the worst steering error, 0 beyond 90 deg. Keeps the base from
    dragging wheels sideways while the slow servos catch up."""
    worst = max((abs(t - c) for t, c in zip(target, current)), default=0.0)
    return max(0.0, math.cos(min(worst, math.pi / 2)))


class SteeringEstimator:
    """Open-loop estimate of where the steering servos are, for protocol v1
    which has no feedback: each servo is assumed to move at `rate` rad/s."""

    def __init__(self, n: int, rate: float):
        self.rate = rate
        self.angles = [0.0] * n

    def update(self, targets: Sequence[float], dt: float) -> list[float]:
        step = self.rate * dt
        for i, t in enumerate(targets):
            d = t - self.angles[i]
            self.angles[i] += max(-step, min(step, d))
        return list(self.angles)


def _solve3(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for a 3x3 system."""
    m = [row[:] + [bi] for row, bi in zip(a, b)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            return [0.0, 0.0, 0.0]
        m[c], m[p] = m[p], m[c]
        for r in range(3):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, 4):
                    m[r][k] -= f * m[c][k]
    return [m[i][3] / m[i][i] for i in range(3)]
