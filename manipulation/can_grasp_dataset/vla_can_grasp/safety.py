"""Safety clamp that every joint command passes through before reaching the follower arm.

Per joint, per tick:
  1. Position limits (clipped to calibrated range).
  2. Velocity clamp (max delta per tick).
  3. Acceleration clamp with discrete braking so step commands do not overshoot.
  4. Watchdog: after watchdog_ticks ticks with no valid command, brake and hold.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from vla_can_grasp.config import ACTION_KEYS, JOINTS, SafetyConfig

# Feetech STS3215: 4096 counts per revolution (0..4095).
_STS3215_MAX_RES = 4095


@dataclass
class ClampReport:
    """What the safety clamp did on one control tick."""

    stale_ticks: int = 0
    watchdog_tripped: bool = False
    rejected: str | None = None
    limited: dict[str, str] = field(default_factory=dict)  # joint -> position|velocity|accel


class SafetyClamp:
    def __init__(self, cfg: SafetyConfig):
        self.cfg = cfg
        self._out: dict[str, float] | None = None
        self._vel: dict[str, float] = {j: 0.0 for j in JOINTS}
        self._target: dict[str, float] | None = None
        self._stale = 0

    def reset(self, present: dict[str, float]) -> list[str]:
        """Initialize from measured joint positions. Returns joints outside limits."""
        _check_keys(present)
        if not all(math.isfinite(v) for v in present.values()):
            raise ValueError(f"Non-finite present position: {present}")
        self._out = {j: float(present[f"{j}.pos"]) for j in JOINTS}
        self._vel = {j: 0.0 for j in JOINTS}
        self._target = None
        self._stale = 0
        return [j for j in JOINTS if not self._within(j, self._out[j])]

    def step(self, command: dict[str, float] | None) -> tuple[dict[str, float], ClampReport]:
        """Advance one control tick. Returns (clamped_action, report)."""
        if self._out is None:
            raise RuntimeError("SafetyClamp.step() called before reset()")
        report = ClampReport()

        if command is not None:
            _check_keys(command)
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in command.values()):
                report.rejected = "non-finite value in command"
                command = None

        if command is not None:
            self._stale = 0
            self._target = {}
            for j in JOINTS:
                lo, hi = self.cfg.limits[j]
                raw = float(command[f"{j}.pos"])
                self._target[j] = min(hi, max(lo, raw))
                if self._target[j] != raw:
                    report.limited[j] = "position"
        else:
            self._stale += 1
            if self._stale >= self.cfg.watchdog_ticks:
                self._target = None
                report.watchdog_tripped = True
        report.stale_ticks = self._stale

        out = {j: self._advance(j, report) for j in JOINTS}
        self._out = out
        return {f"{j}.pos": out[j] for j in JOINTS}, report

    @property
    def output(self) -> dict[str, float] | None:
        return None if self._out is None else {f"{j}.pos": v for j, v in self._out.items()}

    def _advance(self, j: str, report: ClampReport) -> float:
        prev, v_prev = self._out[j], self._vel[j]
        v_max, a_max = self.cfg.max_velocity[j], self.cfg.max_accel[j]

        if self._target is None:
            v_want = 0.0
        else:
            err = self._target[j] - prev
            v_want = math.copysign(min(v_max, _brake_speed(abs(err), a_max)), err)
            if abs(err) > v_max:
                report.limited.setdefault(j, "velocity")

        v = min(v_prev + a_max, max(v_prev - a_max, v_want))
        if v != v_want and self._target is not None:
            report.limited.setdefault(j, "accel")

        lo, hi = self.cfg.limits[j]
        new = min(max(hi, prev), max(min(lo, prev), prev + v))
        self._vel[j] = new - prev
        return new

    def _within(self, j: str, value: float) -> bool:
        lo, hi = self.cfg.limits[j]
        return lo <= value <= hi


def _brake_speed(d: float, a: float) -> float:
    """Largest discrete step v so decelerating by a per tick stops within d."""
    if d <= 0:
        return 0.0
    n = 1
    while True:
        v = d / n + a * (n - 1) / 2
        if v <= n * a:
            return v
        n += 1


def _check_keys(d: dict[str, float]) -> None:
    if set(d) != set(ACTION_KEYS):
        missing = sorted(set(ACTION_KEYS) - set(d))
        extra = sorted(set(d) - set(ACTION_KEYS))
        raise ValueError(f"Action keys mismatch: missing={missing} extra={extra}")


def limits_from_calibration(
    calibration_path: str | Path, use_degrees: bool, margins: dict[str, float]
) -> dict[str, tuple[float, float]]:
    """Derive joint limits in action units from a LeRobot motor calibration JSON."""
    calib = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    limits: dict[str, tuple[float, float]] = {}
    for j in JOINTS:
        c = calib[j]
        if c.get("drive_mode", 0) != 0:
            raise ValueError(f"{j}: drive_mode {c['drive_mode']} not supported")
        rmin, rmax = c["range_min"], c["range_max"]
        if j == "gripper":
            lo, hi = 0.0, 100.0
        elif use_degrees:
            mid = (rmin + rmax) / 2
            lo = (rmin - mid) * 360 / _STS3215_MAX_RES
            hi = (rmax - mid) * 360 / _STS3215_MAX_RES
        else:
            lo, hi = -100.0, 100.0
        m = margins.get(j, 0.0)
        if hi - lo <= 2 * m:
            raise ValueError(f"{j}: margin {m} leaves no range in [{lo:.2f}, {hi:.2f}]")
        limits[j] = (round(lo + m, 2), round(hi - m, 2))
    return limits
