"""Multi-joint safety clamp and gentle leader synchronization for 7-DOF & 14-DOF arms."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .bench_config import SafetySpec

ENCODER_RESOLUTION = 4096  # STS3215 12-bit encoder (0..4095)


@dataclass
class ClampReport:
    watchdog_tripped: bool = False
    limited: dict[str, str] = field(default_factory=dict)
    rejected: list[str] = field(default_factory=list)


def limits_from_calibration_file(
    calib_path: Path,
    *,
    use_degrees: bool = True,
    gripper_motors: set[str] | None = None,
    margins: dict[str, float] | None = None,
) -> dict[str, tuple[float, float]]:
    """Compute normalized joint position limits from a LeRobot calibration JSON."""
    data = json.loads(calib_path.read_text(encoding="utf-8"))
    grippers = gripper_motors if gripper_motors is not None else {"gripper"}
    margins = margins or {}
    max_res = ENCODER_RESOLUTION - 1

    limits: dict[str, tuple[float, float]] = {}
    for joint, entry in data.items():
        r_min = int(entry["range_min"])
        r_max = int(entry["range_max"])
        if r_max <= r_min:
            raise ValueError(f"Invalid calibration range on '{joint}': [{r_min}, {r_max}]")
        margin = float(margins.get(joint, 0.0))

        if joint in grippers:
            lo, hi = 0.0 + margin, 100.0 - margin
        elif use_degrees:
            # LeRobot DEGREES mode centers at (range_min + range_max) / 2
            half_span_deg = ((r_max - r_min) / 2.0) * 360.0 / max_res
            lo, hi = -half_span_deg + margin, half_span_deg - margin
        else:
            lo, hi = -100.0 + margin, 100.0 - margin

        if lo >= hi:
            lo, hi = (lo + hi) / 2.0 - 0.5, (lo + hi) / 2.0 + 0.5
        limits[joint] = (round(lo, 3), round(hi, 3))
    return limits


class SafetyClamp:
    """Per-tick position, velocity, acceleration, and watchdog clamp over arbitrary joint keys."""

    def __init__(
        self,
        spec: SafetySpec,
        *,
        default_max_vel: float = 8.0,
        default_max_accel: float = 6.0,
    ):
        self.spec = spec
        self.default_max_vel = default_max_vel
        self.default_max_accel = default_max_accel
        self._pos: dict[str, float] = {}
        self._vel: dict[str, float] = {}
        self._missed_ticks = 0

    def _base_joint_name(self, key: str) -> str:
        bare = key.removesuffix(".pos")
        if bare.startswith("left_"):
            return bare[5:]
        if bare.startswith("right_"):
            return bare[6:]
        return bare

    def reset(self, current_positions: dict[str, float]) -> list[str]:
        """Seed internal state from measured robot positions (`<joint>.pos`). Returns keys outside limits."""
        self._pos = {k: float(v) for k, v in current_positions.items()}
        self._vel = {k: 0.0 for k in current_positions}
        self._missed_ticks = 0
        outside: list[str] = []
        for k, val in self._pos.items():
            joint_key = k.removesuffix(".pos")
            if joint_key in self.spec.limits:
                lo, hi = self.spec.limits[joint_key]
                if not (lo <= val <= hi):
                    outside.append(joint_key)
        return outside

    def step(self, target: dict[str, float] | None) -> tuple[dict[str, float], ClampReport]:
        report = ClampReport()
        if not self._pos:
            raise RuntimeError("SafetyClamp.reset() must be called before step()")

        if target is None:
            self._missed_ticks += 1
            if self._missed_ticks >= self.spec.watchdog_ticks:
                report.watchdog_tripped = True
                self._vel = {k: 0.0 for k in self._pos}
            return dict(self._pos), report

        for k, v in target.items():
            if not math.isfinite(float(v)):
                report.rejected.append(k)
        if report.rejected:
            self._missed_ticks += 1
            self._vel = {k: 0.0 for k in self._pos}
            return dict(self._pos), report

        self._missed_ticks = 0
        out: dict[str, float] = {}
        for k, cur in self._pos.items():
            desired = float(target.get(k, cur))
            joint_key = k.removesuffix(".pos")
            base_joint = self._base_joint_name(k)
            reasons: list[str] = []

            # 1. Position limit (if currently outside, only allow moving back toward [lo, hi])
            if joint_key in self.spec.limits:
                lo, hi = self.spec.limits[joint_key]
                eff_lo = min(lo, cur)
                eff_hi = max(hi, cur)
                clamped_pos = min(max(desired, eff_lo), eff_hi)
                if abs(clamped_pos - desired) > 1e-4:
                    reasons.append("pos")
                desired = clamped_pos

            if not getattr(self.spec, "rate_limit", True):
                # Position limits only: pass the (clamped) target straight through.
                out[k] = desired
                self._vel[k] = desired - cur
                self._pos[k] = desired
                if reasons:
                    report.limited[joint_key] = "+".join(reasons)
                continue

            # 2. Acceleration limit
            prev_v = self._vel.get(k, 0.0)
            max_a = self.spec.max_accel.get(
                joint_key, self.spec.max_accel.get(base_joint, self.default_max_accel)
            )
            raw_v = desired - cur
            dv = raw_v - prev_v
            if abs(dv) > max_a:
                raw_v = prev_v + math.copysign(max_a, dv)
                reasons.append("accel")

            # 3. Velocity limit
            max_v = self.spec.max_velocity.get(
                joint_key, self.spec.max_velocity.get(base_joint, self.default_max_vel)
            )
            if abs(raw_v) > max_v:
                raw_v = math.copysign(max_v, raw_v)
                reasons.append("vel")

            new_pos = cur + raw_v
            out[k] = new_pos
            self._pos[k] = new_pos
            self._vel[k] = raw_v
            if reasons:
                report.limited[joint_key] = "+".join(reasons)

        return out, report


def build_speed_scaled_safety(
    base_spec: SafetySpec,
    *,
    hz: int,
    speed_deg_s: float | None = None,
    limits: dict[str, tuple[float, float]] | None = None,
) -> SafetySpec:
    """Return a ``SafetySpec`` optionally rescaled to ``speed_deg_s`` (deg/s at ``hz``)."""
    eff_limits = dict(limits) if limits is not None else dict(base_spec.limits)
    if speed_deg_s is None:
        # Rescale config's 30 Hz per-tick defaults if running at a different Hz
        scale = 30.0 / max(1, int(hz))
        return SafetySpec(
            max_velocity={k: v * scale for k, v in base_spec.max_velocity.items()},
            max_accel={k: v * (scale**2) for k, v in base_spec.max_accel.items()},
            watchdog_ticks=max(2, round(base_spec.watchdog_ticks / scale)),
            limits=eff_limits,
            rate_limit=base_spec.rate_limit,
        )

    s = max(5.0, float(speed_deg_s))
    v_body = s / max(1, int(hz))
    a_body = 0.85 * v_body
    v_base = 0.85 * v_body
    a_base = 0.85 * v_base
    v_grip = max(12.0, (s * 1.5) / max(1, int(hz)))
    a_grip = 0.85 * v_grip
    return SafetySpec(
        max_velocity={
            "base_pan": v_base,
            "shoulder_pan": v_body,
            "shoulder_lift": v_body,
            "elbow_flex": v_body,
            "wrist_flex": v_body,
            "wrist_roll": v_body,
            "gripper": v_grip,
        },
        max_accel={
            "base_pan": a_base,
            "shoulder_pan": a_body,
            "shoulder_lift": a_body,
            "elbow_flex": a_body,
            "wrist_flex": a_body,
            "wrist_roll": a_body,
            "gripper": a_grip,
        },
        watchdog_ticks=base_spec.watchdog_ticks,
        limits=eff_limits,
        rate_limit=True,  # an explicit --speed always means "rate-limit to this speed"
    )


class LeaderSync:
    """Gently eases the *commanded* trajectory onto the leader at ``sync_speed`` (units/s),
    then passes the leader directly through.

    IMPORTANT: Integrates internal ``_cmd`` (never re-anchoring to measured ``Present_Position``
    each tick), otherwise P-controlled joints under gravity cannot build enough position error
    to lift back up and ``synced`` would never complete!
    """

    def __init__(
        self,
        *,
        fps: int,
        sync_speed: float = 60.0,
        tolerance: float = 3.0,
        limits: dict[str, tuple[float, float]] | None = None,
    ):
        self.max_step = max(0.2, float(sync_speed) / max(1, int(fps)))
        self.tolerance = float(tolerance)
        self.limits = dict(limits or {})
        self._cmd: dict[str, float] | None = None
        self.synced = False

    def reset(self, initial_positions: dict[str, float]) -> None:
        self._cmd = {k: float(v) for k, v in initial_positions.items()}
        self.synced = False

    def _clamp_target(self, key: str, val: float) -> float:
        joint_key = key.removesuffix(".pos")
        if joint_key in self.limits:
            lo, hi = self.limits[joint_key]
            return min(max(val, lo), hi)
        return val

    def step(
        self, follower_pos: dict[str, float], leader_pos: dict[str, float]
    ) -> tuple[dict[str, float], float]:
        if self._cmd is None:
            self.reset(follower_pos)
        assert self._cmd is not None

        if self.synced:
            return dict(leader_pos), 0.0

        max_gap = 0.0
        for k in list(self._cmd.keys()):
            raw_target = float(leader_pos.get(k, self._cmd[k]))
            clamped_target = self._clamp_target(k, raw_target)
            err = clamped_target - self._cmd[k]
            step = max(-self.max_step, min(self.max_step, err))
            self._cmd[k] += step
            max_gap = max(max_gap, abs(clamped_target - self._cmd[k]))

        if max_gap <= self.tolerance:
            self.synced = True
            return dict(leader_pos), max_gap
        return dict(self._cmd), max_gap
