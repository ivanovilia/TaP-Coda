"""Cosine-eased joint-space motion interpolation for smooth parking to HOME."""

from __future__ import annotations

import math

from vla_can_grasp.config import ACTION_KEYS


class MoveTo:
    """Cosine-eased joint interpolation from `start` to `target` respecting speed & accel limits."""

    def __init__(
        self,
        start: dict[str, float],
        target: dict[str, float],
        speeds: dict[str, float],
        fps: int,
        accels: dict[str, float] | None = None,
    ):
        if set(start) != set(ACTION_KEYS) or set(target) != set(ACTION_KEYS):
            raise ValueError("MoveTo needs every action key in start and target")
        self.start = {k: float(start[k]) for k in ACTION_KEYS}
        self.target = {k: float(target[k]) for k in ACTION_KEYS}
        duration = 0.0
        for k in ACTION_KEYS:
            if speeds[k] <= 0:
                raise ValueError(f"speed for {k} must be positive")
            duration = max(duration, (math.pi / 2) * abs(self.target[k] - self.start[k]) / speeds[k])
        for k, a in (accels or {}).items():
            if a <= 0:
                raise ValueError(f"acceleration for {k} must be positive")
            duration = max(duration, math.pi * math.sqrt(abs(self.target[k] - self.start[k]) / (2 * a)))
        self.ticks = math.ceil(duration * fps - 1e-9)
        self.duration_s = self.ticks / fps
        self._i = 0

    @property
    def done(self) -> bool:
        return self._i >= self.ticks

    def next(self) -> dict[str, float]:
        if self._i < self.ticks:
            self._i += 1
        if self._i >= self.ticks:
            return dict(self.target)
        s = 0.5 - 0.5 * math.cos(math.pi * self._i / self.ticks)
        return {k: self.start[k] + s * (self.target[k] - self.start[k]) for k in ACTION_KEYS}


def joint_speeds(body_deg_s: float, gripper_units_s: float) -> dict[str, float]:
    return {k: (gripper_units_s if k == "gripper.pos" else body_deg_s) for k in ACTION_KEYS}


def body_accels(deg_s2: float) -> dict[str, float]:
    return {k: deg_s2 for k in ACTION_KEYS if k != "gripper.pos"}


def body_error(measured: dict[str, float], target: dict[str, float]) -> tuple[str, float]:
    """Largest body-joint distance (gripper excluded): (key, abs error)."""
    return max(
        ((k, abs(measured[k] - target[k])) for k in ACTION_KEYS if k != "gripper.pos"),
        key=lambda kv: kv[1],
    )
