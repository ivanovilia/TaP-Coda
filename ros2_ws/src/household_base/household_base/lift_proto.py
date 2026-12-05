"""ASCII protocol of lift_stepper_f411 (see docs/interfaces.md 1.2). Pure."""

from __future__ import annotations

import re

STEPS_PER_REV = 1000
SPEED_MIN, SPEED_MAX = 250.0, 20000.0
REVS_MIN, REVS_MAX = 0.01, 1000.0

_POS_RE = re.compile(r"POS:\s*(-?\d+)\s*/\s*travel\s*(-?\d+)")
_LIM_RE = re.compile(r"LIM:\s*top=(\d)\s+bot=(\d)")


def move_cmd(delta_steps: int, max_speed: float) -> str | None:
    """Relative move line, or None when the move is below one command's resolution."""
    revs = abs(delta_steps) / STEPS_PER_REV
    if revs < REVS_MIN:
        return None
    revs = min(revs, REVS_MAX)
    speed = max(SPEED_MIN, min(SPEED_MAX, max_speed))
    return f"{revs:.3f} {'+' if delta_steps > 0 else '-'} {speed:.0f}\n"


def parse_pos(line: str) -> tuple[int, int] | None:
    m = _POS_RE.search(line)
    return (int(m.group(1)), int(m.group(2))) if m else None


def parse_lim(line: str) -> tuple[bool, bool] | None:
    m = _LIM_RE.search(line)
    return (m.group(1) == "1", m.group(2) == "1") if m else None


def is_error(line: str) -> bool:
    return line.startswith("ERR") or line.startswith("BUSY")
