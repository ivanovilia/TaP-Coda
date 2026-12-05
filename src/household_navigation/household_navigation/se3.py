"""Tiny rigid-transform helpers (quaternions as (x, y, z, w)). Pure python."""

from __future__ import annotations

import math
from dataclasses import dataclass


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def qconj(q):
    return (-q[0], -q[1], -q[2], q[3])


def qnorm(q):
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return tuple(c / n for c in q)


def qrot(q, v):
    x, y, z, _ = qmul(qmul(q, (v[0], v[1], v[2], 0.0)), qconj(q))
    return (x, y, z)


def q_from_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def q_from_matrix(m):
    """Rotation matrix (3 rows of 3) -> quaternion (x, y, z, w)."""
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = ((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        q = (0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s)
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        q = ((m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s)
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        q = ((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s)
    return qnorm(q)


def _unit(v):
    n = math.sqrt(sum(c * c for c in v))
    if n < 1e-9:
        raise ValueError("zero vector")
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@dataclass(frozen=True)
class Pose:
    t: tuple = (0.0, 0.0, 0.0)
    q: tuple = (0.0, 0.0, 0.0, 1.0)

    def __mul__(self, o: "Pose") -> "Pose":
        r = qrot(self.q, o.t)
        return Pose((self.t[0] + r[0], self.t[1] + r[1], self.t[2] + r[2]), qnorm(qmul(self.q, o.q)))

    def inv(self) -> "Pose":
        qi = qconj(self.q)
        r = qrot(qi, self.t)
        return Pose((-r[0], -r[1], -r[2]), qi)

    def planar(self) -> "Pose":
        """Drop z, roll and pitch: keep x, y, yaw."""
        yaw = yaw_of(self.q)
        return Pose((self.t[0], self.t[1], 0.0), (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)))

    @property
    def yaw(self) -> float:
        return yaw_of(self.q)


def base_from_gravity(up_body, forward_body=(0.0, 0.0, 1.0), height: float = 0.0) -> "Pose":
    """T_base_body for a sensor held by hand (or mounted at an unknown angle).

    up_body: gravity "up" in the body (IMU) frame, i.e. the mean accelerometer reading at rest.
    forward_body: body axis that points the way you walk (L2 dome = +z).
    height: how far above the floor the body is held; base_footprint goes that far below it.

    The base frame is level (z = up), x = forward_body projected on the horizontal plane,
    origin `height` below the body. The same convention as `pcd_to_map --session`, so a
    handheld run started where the map recording started lands at the map origin.
    """
    z = _unit(up_body)
    f = tuple(forward_body)
    d = sum(a * b for a, b in zip(f, z))
    x = _unit(tuple(fi - d * zi for fi, zi in zip(f, z)))  # raises if forward is vertical
    y = _cross(z, x)
    # columns = base axes expressed in the body frame -> rotation body<-base
    R = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
    T_body_base = Pose((-height * z[0], -height * z[1], -height * z[2]), q_from_matrix(R))
    return T_body_base.inv()


class HandheldProjection:
    """Split a gravity-aligned L2 pose at the level footprint below the sensor."""

    def __init__(self, start_height: float):
        self.start_height = start_height
        self.floor_z = None
        self.heading = 0.0

    def split(self, lidar: Pose) -> tuple[Pose, Pose]:
        x, y, z = lidar.t
        if self.floor_z is None:
            self.floor_z = z - self.start_height
        # The dome points along lidar +Z. Keep the previous heading near vertical.
        dx, dy, _ = qrot(lidar.q, (0.0, 0.0, 1.0))
        if math.hypot(dx, dy) > 0.05:
            self.heading = math.atan2(dy, dx)
        footprint = Pose((x, y, self.floor_z), q_from_rpy(0.0, 0.0, self.heading))
        return footprint, footprint.inv() * lidar


class LioToBaseOdometry:
    """Turns the LIO pose of its body frame (IMU) in the LIO world frame into
    the pose of base_footprint in an `odom` frame that coincides with
    base_footprint at the first message:

        T_odom_base(t) = (T_w_body(0) * T_body_base)^-1 * T_w_body(t) * T_body_base

    This does not need the LIO world frame to be gravity aligned - the L2 is
    mounted with its dome forward, so its own frame is pitched by 90 deg -
    only that the base is level when LIO starts. `planar` then flattens the
    result to x, y, yaw for Nav2.
    """

    def __init__(self, T_base_body: Pose, planar: bool = True, jump_threshold: float = 0.5):
        self.T_base_body = T_base_body
        self.T_body_base = T_base_body.inv()
        # pose of the body in the (planar) base frame: the tilt/height the planar pose dropped.
        # For a handheld sensor this is published as TF so the 2D slice stays level.
        self.body_in_base = T_base_body
        self.planar = planar
        self.jump_threshold = jump_threshold
        self._origin_inv: Pose | None = None
        self.last: Pose | None = None
        self.last_t: float | None = None
        self.twist = (0.0, 0.0, 0.0)
        self.jumps = 0

    def reset(self) -> None:
        self._origin_inv = None
        self.last = None
        self.last_t = None

    def update(self, T_w_body: Pose, stamp: float, alpha: float = 0.5) -> Pose:
        T_w_base = T_w_body * self.T_body_base
        if self._origin_inv is None:
            self._origin_inv = T_w_base.inv()
        T = self._origin_inv * T_w_base
        if self.planar:
            full = T
            T = T.planar()
            self.body_in_base = T.inv() * full * self.T_base_body
        if self.last is not None and self.last_t is not None:
            dt = stamp - self.last_t
            d = self.last.inv() * T  # motion in the previous base frame
            if math.hypot(d.t[0], d.t[1]) > self.jump_threshold:
                self.jumps += 1
            if dt > 1e-4:
                raw = (d.t[0] / dt, d.t[1] / dt, d.yaw / dt)
                self.twist = tuple(alpha * r + (1 - alpha) * p for r, p in zip(raw, self.twist))
        self.last, self.last_t = T, stamp
        return T
