"""Pure-Python closed-loop swerve fine-docking, lateral table strafing, and /scan safety guard.

Designed for the F767 holonomic swerve base:
  - Stage 1 (Nav2) drives across the apartment with obstacle avoidance to ~0.15-0.20 m / 15 deg.
  - Stage 2 (FineDockController) snaps the robot to per-POI precision (e.g. +-3 cm, +-2 deg)
    using holonomic (vx, vy, wz) commands while checking the /scan swept-footprint guard.
  - StrafeController shifts purely laterally (+y = left, -y = right in base_footprint) along
    a table while holding distance (x) and heading (yaw) fixed and guarding side clearance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def wrap_angle(rad: float) -> float:
    return math.remainder(rad, 2.0 * math.pi)


def _apply_deadband_and_floor(val: float, tol: float, min_cmd: float, max_cmd: float) -> float:
    if abs(val) <= tol:
        return 0.0
    mag = max(min_cmd, min(max_cmd, abs(val)))
    return math.copysign(mag, val)


@dataclass(frozen=True)
class FootprintBox:
    """Robot footprint in base_footprint frame (matches nav2_common.yaml measured chassis)."""
    front_x: float = 0.42
    rear_x: float = -0.20
    half_y: float = 0.21
    side_pad: float = 0.03


@dataclass(frozen=True)
class ScanClearanceResult:
    blocked: bool
    min_clearance_m: float
    blocking_points: int
    reason: str = ""


def check_scan_clearance(
    ranges: Sequence[float],
    angle_min: float,
    angle_increment: float,
    vx: float,
    vy: float,
    min_clearance_m: float = 0.10,
    footprint: FootprintBox = FootprintBox(),
    min_blocking_points: int = 3,
    range_min: float = 0.15,
    range_max: float = 10.0,
) -> ScanClearanceResult:
    """Check whether any /scan points (in base_footprint) lie within `min_clearance_m`
    of the chassis side(s) moving into them.

    Using a directional rectangular swept check ensures that a table directly in front
    of the robot (x ~ 0.45 m) does NOT falsely block a pure lateral strafe (vy != 0, vx == 0),
    while a chair or leg to the side DOES immediately stop lateral motion into it.
    """
    if abs(vx) < 1e-4 and abs(vy) < 1e-4:
        return ScanClearanceResult(blocked=False, min_clearance_m=float("inf"), blocking_points=0)

    check_front = vx > 1e-3
    check_rear = vx < -1e-3
    check_left = vy > 1e-3
    check_right = vy < -1e-3

    hits = 0
    best_clear = float("inf")
    reasons: set[str] = set()

    for i, r in enumerate(ranges):
        if not math.isfinite(r) or r < range_min or r > range_max:
            continue
        ang = angle_min + i * angle_increment
        px = r * math.cos(ang)
        py = r * math.sin(ang)

        # Ignore points strictly inside chassis box (e.g. sensor housing/self-reflections)
        if (footprint.rear_x <= px <= footprint.front_x) and (abs(py) <= footprint.half_y):
            continue

        if check_front and (footprint.front_x < px <= footprint.front_x + min_clearance_m):
            if abs(py) <= footprint.half_y + footprint.side_pad:
                hits += 1
                best_clear = min(best_clear, px - footprint.front_x)
                reasons.add("front")

        if check_rear and (footprint.rear_x - min_clearance_m <= px < footprint.rear_x):
            if abs(py) <= footprint.half_y + footprint.side_pad:
                hits += 1
                best_clear = min(best_clear, footprint.rear_x - px)
                reasons.add("rear")

        if check_left and (footprint.half_y < py <= footprint.half_y + min_clearance_m):
            if (footprint.rear_x - footprint.side_pad) <= px <= (footprint.front_x + footprint.side_pad):
                hits += 1
                best_clear = min(best_clear, py - footprint.half_y)
                reasons.add("left")

        if check_right and (-footprint.half_y - min_clearance_m <= py < -footprint.half_y):
            if (footprint.rear_x - footprint.side_pad) <= px <= (footprint.front_x + footprint.side_pad):
                hits += 1
                best_clear = min(best_clear, -footprint.half_y - py)
                reasons.add("right")

    blocked = hits >= min_blocking_points
    reason = f"obstacle on {','.join(sorted(reasons))} ({best_clear*100:.1f} cm)" if blocked else ""
    return ScanClearanceResult(blocked=blocked, min_clearance_m=best_clear, blocking_points=hits, reason=reason)


@dataclass
class FineDockConfig:
    xy_tol: float = 0.04                 # m
    yaw_tol_deg: float = 3.0             # deg
    kp_xy: float = 0.9
    kp_yaw: float = 1.2
    max_vxy: float = 0.12                # m/s
    min_vxy: float = 0.025               # m/s (overcomes swerve stiction)
    max_wz: float = 0.30                 # rad/s
    min_wz: float = 0.06                 # rad/s
    yaw_first_deg: float = 20.0          # rotate in place first if |dyaw| exceeds this
    yaw_resume_deg: float = 10.0         # hysteresis threshold to resume XY translation
    settle_ticks: int = 3                # consecutive in-tolerance ticks before done
    max_correction_m: float = 0.65       # safety fence: refuse dock if farther than this
    min_clearance_m: float = 0.10        # /scan directional obstacle clearance
    max_time_s: float = 20.0


@dataclass(frozen=True)
class AlignStep:
    vx: float
    vy: float
    wz: float
    done: bool
    aborted: bool = False
    reason: str = ""
    err_xy_m: float = 0.0
    err_yaw_deg: float = 0.0


class FineDockController:
    """Closed-loop holonomic pose docker in map (or odom) frame."""

    def __init__(self, goal_x: float, goal_y: float, goal_yaw: float, cfg: FineDockConfig | None = None) -> None:
        self.goal_x = float(goal_x)
        self.goal_y = float(goal_y)
        self.goal_yaw = float(goal_yaw)
        self.cfg = cfg or FineDockConfig()
        self._settle_count = 0
        self._rotating_first = False

    def step(self, cur_x: float, cur_y: float, cur_yaw: float) -> AlignStep:
        dx_map = self.goal_x - cur_x
        dy_map = self.goal_y - cur_y
        dist = math.hypot(dx_map, dy_map)
        dyaw = wrap_angle(self.goal_yaw - cur_yaw)
        err_yaw_deg = math.degrees(dyaw)
        yaw_tol_rad = math.radians(self.cfg.yaw_tol_deg)

        if dist > self.cfg.max_correction_m:
            return AlignStep(
                0.0, 0.0, 0.0, done=False, aborted=True,
                reason=f"too far from goal for fine dock ({dist:.2f} m > {self.cfg.max_correction_m:.2f} m)",
                err_xy_m=dist, err_yaw_deg=err_yaw_deg,
            )

        xy_ok = dist <= self.cfg.xy_tol
        yaw_ok = abs(dyaw) <= yaw_tol_rad

        if xy_ok and yaw_ok:
            self._settle_count += 1
            done = self._settle_count >= self.cfg.settle_ticks
            return AlignStep(
                0.0, 0.0, 0.0, done=done,
                reason="converged" if done else f"settling ({self._settle_count}/{self.cfg.settle_ticks})",
                err_xy_m=dist, err_yaw_deg=err_yaw_deg,
            )
        self._settle_count = 0

        # Hysteresis for rotate-first when heading error is large
        if abs(err_yaw_deg) > self.cfg.yaw_first_deg:
            self._rotating_first = True
        elif abs(err_yaw_deg) < self.cfg.yaw_resume_deg:
            self._rotating_first = False

        # Pure in-place rotation when either rotating first OR XY is already within tolerance
        if self._rotating_first or xy_ok:
            wz = _apply_deadband_and_floor(self.cfg.kp_yaw * dyaw, 0.0, self.cfg.min_wz, self.cfg.max_wz)
            if yaw_ok:
                wz = 0.0
            return AlignStep(
                0.0, 0.0, wz, done=False,
                reason="yaw_trim" if xy_ok else "yaw_first",
                err_xy_m=dist, err_yaw_deg=err_yaw_deg,
            )

        # Rotate map error into robot base_footprint frame
        c = math.cos(cur_yaw)
        s = math.sin(cur_yaw)
        ex_body = c * dx_map + s * dy_map
        ey_body = -s * dx_map + c * dy_map

        # Vector-scaled XY command so direction stays exact and magnitude respects [min_vxy, max_vxy]
        speed = max(self.cfg.min_vxy, min(self.cfg.max_vxy, self.cfg.kp_xy * dist))
        vx = speed * (ex_body / dist)
        vy = speed * (ey_body / dist)

        # Gentle proportional yaw hold during translation (no stiction kick unless outside yaw_tol)
        wz = 0.0
        if not yaw_ok:
            wz = max(-self.cfg.max_wz * 0.5, min(self.cfg.max_wz * 0.5, self.cfg.kp_yaw * dyaw))

        return AlignStep(vx, vy, wz, done=False, reason="translate", err_xy_m=dist, err_yaw_deg=err_yaw_deg)


@dataclass
class StrafeConfig:
    xy_tol: float = 0.02                 # m
    yaw_tol_deg: float = 2.0             # deg
    max_strafe_m: float = 0.45           # hard lateral travel limit (m)
    kp_xy: float = 0.9
    kp_yaw: float = 1.0
    max_vxy: float = 0.08                # m/s
    min_vxy: float = 0.025               # m/s
    max_wz: float = 0.18                 # rad/s
    min_wz: float = 0.05                 # rad/s
    settle_ticks: int = 5
    min_clearance_m: float = 0.10
    max_time_s: float = 15.0


class StrafeController:
    """Pure lateral strafe controller (+dy_m = left, -dy_m = right in start base_footprint frame),
    implemented by computing the exact target pose in odom frame and holding x & yaw steady.
    """

    def __init__(
        self,
        start_x: float,
        start_y: float,
        start_yaw: float,
        dy_m: float,
        dx_m: float = 0.0,
        cfg: StrafeConfig | None = None,
    ) -> None:
        self.cfg = cfg or StrafeConfig()
        if abs(dy_m) > self.cfg.max_strafe_m:
            raise ValueError(f"Requested strafe {dy_m:+.3f} m exceeds max_strafe_m={self.cfg.max_strafe_m:.2f} m")
        if abs(dx_m) > self.cfg.max_strafe_m:
            raise ValueError(f"Requested dx {dx_m:+.3f} m exceeds max_strafe_m={self.cfg.max_strafe_m:.2f} m")

        c = math.cos(start_yaw)
        s = math.sin(start_yaw)
        goal_x = start_x + c * dx_m - s * dy_m
        goal_y = start_y + s * dx_m + c * dy_m
        self.goal_x = goal_x
        self.goal_y = goal_y
        self.goal_yaw = start_yaw

        dock_cfg = FineDockConfig(
            xy_tol=self.cfg.xy_tol,
            yaw_tol_deg=self.cfg.yaw_tol_deg,
            kp_xy=self.cfg.kp_xy,
            kp_yaw=self.cfg.kp_yaw,
            max_vxy=self.cfg.max_vxy,
            min_vxy=self.cfg.min_vxy,
            max_wz=self.cfg.max_wz,
            min_wz=self.cfg.min_wz,
            settle_ticks=self.cfg.settle_ticks,
            max_correction_m=self.cfg.max_strafe_m + 0.25,
            min_clearance_m=self.cfg.min_clearance_m,
            max_time_s=self.cfg.max_time_s,
        )
        self._dock = FineDockController(goal_x, goal_y, start_yaw, dock_cfg)

    def step(self, cur_x: float, cur_y: float, cur_yaw: float) -> AlignStep:
        return self._dock.step(cur_x, cur_y, cur_yaw)
