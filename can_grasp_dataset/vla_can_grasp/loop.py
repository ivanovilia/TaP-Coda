"""Control loop primitives: 30 Hz pacing, smooth leader sync, non-blocking stdin, and one teleop tick."""

from __future__ import annotations

import os
import select
import sys
import time
from dataclasses import dataclass
from typing import Any

from vla_can_grasp.config import ACTION_KEYS
from vla_can_grasp.safety import ClampReport


def stdin_line() -> str | None:
    """Return a line typed into the terminal without blocking, or None.
    On Windows (where select() does not work on stdin), returns None gracefully."""
    if os.name == "nt":
        return None
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip()
    return None


class Ticker:
    """Fixed-rate pacing on an absolute schedule. Measures achieved Hz and overruns."""

    def __init__(self, fps: int):
        self.period = 1.0 / fps
        self._next = time.perf_counter() + self.period
        self._last = time.perf_counter()
        self.rate = float(fps)
        self.overruns = 0

    def wait(self) -> None:
        try:
            from lerobot.utils.robot_utils import precise_sleep
        except ImportError:
            precise_sleep = time.sleep

        now = time.perf_counter()
        if now < self._next:
            precise_sleep(self._next - now)
            self._next += self.period
        else:
            if now - self._next > self.period:
                self.overruns += 1
            self._next = now + self.period
        t = time.perf_counter()
        dt, self._last = t - self._last, t
        if dt > 0:
            self.rate += 0.1 * (1.0 / dt - self.rate)


class LeaderSync:
    """Eases commanded position onto the leader at a slow fixed speed, then passes through."""

    def __init__(self, step_per_tick: float, tolerance: float):
        self.step = step_per_tick
        self.tolerance = tolerance
        self._cmd: dict[str, float] | None = None
        self.synced = False

    def reset(self, start: dict[str, float]) -> None:
        self._cmd = {k: float(start[k]) for k in ACTION_KEYS}
        self.synced = False

    def __call__(self, leader: dict[str, float]) -> dict[str, float]:
        if self._cmd is None:
            raise RuntimeError("LeaderSync used before reset()")
        if self.synced:
            return leader
        for k in ACTION_KEYS:
            d = leader[k] - self._cmd[k]
            self._cmd[k] += max(-self.step, min(self.step, d))
        if all(abs(leader[k] - self._cmd[k]) <= self.tolerance for k in ACTION_KEYS):
            self.synced = True
        return dict(self._cmd)

    def remaining(self, leader: dict[str, float]) -> float:
        if self._cmd is None:
            return float("inf")
        return max(abs(leader[k] - self._cmd[k]) for k in ACTION_KEYS)


@dataclass
class TeleopTick:
    obs: dict[str, Any]
    leader: dict[str, float] | None
    sent: dict[str, float]
    report: ClampReport
    synced: bool


class Teleop:
    """One tick = observe follower, read leader, sync, clamp, send."""

    def __init__(self, cell, max_leader_misses: int | None = None):
        cfg = cell.cfg
        self.cell = cell
        self.sync = LeaderSync(cfg.sync_speed / cfg.fps, cfg.sync_tolerance)
        start = cell.clamp.output
        if start is None:
            raise RuntimeError("Follower not connected")
        self.sync.reset(start)
        self.max_leader_misses = max_leader_misses if max_leader_misses is not None else cfg.fps
        self._misses = 0

    def step(self) -> TeleopTick:
        obs = self.cell.get_observation()
        try:
            leader = self.cell.get_leader_action()
            self._misses = 0
        except ConnectionError:
            leader = None
            self._misses += 1
            if self._misses > self.max_leader_misses:
                raise
        sent = self.cell.send(self.sync(leader) if leader is not None else None)
        return TeleopTick(obs, leader, sent, self.cell.last_report, self.sync.synced)
