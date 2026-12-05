"""Grip state classification from gripper aperture, commanded aperture, and motor load.

Designed for aluminum can grasping (single-object or multi-size can calibration):
  - aperture below empty|one threshold           -> EMPTY
  - jaws still moving, or command not squeezing  -> OPENING
  - squeezing, settled (and below one|two if calibrated):
      -> HOLDING, or SLIPPING if aperture trends closed or load drops
  - squeezing, settled, above calibrated one|two -> MULTIPLE

Unlike narrow-cylinder pickers, an aluminum can cannot normally be grasped two at once,
so `one_two` is optional (None when calibrated with `--single`).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from vla_can_grasp.config import GripConfig


class GripState(Enum):
    UNKNOWN = "UNKNOWN"
    EMPTY = "EMPTY"
    HOLDING = "HOLDING"
    MULTIPLE = "MULTIPLE"
    SLIPPING = "SLIPPING"
    OPENING = "OPENING"


@dataclass(frozen=True)
class Thresholds:
    """Derived from gripper_calibration, in 0..100 gripper.pos units."""

    closed_is_low: bool
    empty_one: float
    one_two: float | None
    one_two_separated: bool
    slip_rate: float | None
    rim_load: float | None = None
    part_types: tuple[tuple[str, float | None], ...] = ()
    part_types_separated: bool = False

    @classmethod
    def from_calibration(cls, calib: dict | None) -> tuple[Thresholds | None, str]:
        if not calib:
            return None, "gripper uncalibrated: run scripts/calibrate_gripper.py"
        t = calib.get("thresholds") or {}
        try:
            rim_load_raw = t.get("rim_load")
            rim_load = None if rim_load_raw is None else float(rim_load_raw)
            if not calib["separated"]["empty_one"] and rim_load is None:
                return None, "calibration could not separate empty from one object: re-run calibrate_gripper.py"
            parts = tuple(
                (str(p["name"]), None if p.get("below") is None else float(p["below"]))
                for p in calib.get("part_types") or ()
            )
            one_two_raw = t.get("one_two")
            return cls(
                closed_is_low=bool(t["closed_is_low"]),
                empty_one=float(t["empty_one"]),
                one_two=None if one_two_raw is None else float(one_two_raw),
                one_two_separated=bool(calib["separated"].get("one_two", False)) and one_two_raw is not None,
                slip_rate=float(t["slip_rate"]) if t.get("slip_rate") is not None else None,
                rim_load=rim_load,
                part_types=parts,
                part_types_separated=bool(calib["separated"].get("part_types", False)),
            ), ""
        except (KeyError, TypeError, ValueError) as e:
            return None, f"gripper_calibration malformed ({e!r}): re-run calibrate_gripper.py"


@dataclass
class GripReading:
    state: GripState
    raw: GripState
    reason: str
    aperture: float | None
    load: float | None
    slope: float | None
    part: str | None = None

    @property
    def verified(self) -> bool:
        return self.state is GripState.HOLDING


@dataclass
class Transition:
    t: float
    old: GripState
    new: GripState


@dataclass
class GripMonitor:
    cfg: GripConfig
    thresholds: Thresholds | None = field(init=False)
    calibration_problem: str = field(init=False)
    transitions: deque = field(init=False)

    def __post_init__(self) -> None:
        self.thresholds, self.calibration_problem = Thresholds.from_calibration(self.cfg.calibration)
        self.transitions = deque(maxlen=20)
        self.reset()

    def reset(self) -> None:
        self._hist: deque[tuple[float, float, float | None]] = deque(maxlen=self.cfg.history_ticks)
        self._held: deque[tuple[float, float]] = deque(maxlen=self.cfg.history_ticks)
        self._state = GripState.UNKNOWN
        self._candidate = GripState.UNKNOWN
        self._candidate_ticks = 0
        self._peak_load: float | None = None
        self._part: str | None = None

    @property
    def state(self) -> GripState:
        return self._state

    def update(
        self,
        aperture: float,
        command: float,
        load: float | None = None,
        now: float | None = None,
    ) -> GripReading:
        now = time.monotonic() if now is None else now
        raw, reason, slope = self._classify(aperture, command, load, now)

        if raw is self._candidate:
            self._candidate_ticks += 1
        else:
            self._candidate, self._candidate_ticks = raw, 1
        if raw is not self._state and self._candidate_ticks >= self.cfg.hysteresis_ticks:
            self.transitions.append(Transition(now, self._state, raw))
            self._state = raw

        part = None
        if self._state in (GripState.HOLDING, GripState.SLIPPING) and raw is not GripState.OPENING:
            part = self._part = self._part_type(self._openness(aperture))
        elif self._state not in (GripState.HOLDING, GripState.SLIPPING):
            self._part = None
        else:
            part = self._part
        return GripReading(self._state, raw, reason, aperture, load, slope, part)

    def _part_type(self, o: float) -> str | None:
        th = self.thresholds
        if th is None or not th.part_types:
            return None
        if len(th.part_types) == 1:
            return th.part_types[0][0]
        if not th.part_types_separated:
            return None
        names = [n for n, _ in th.part_types]
        current = names.index(self._part) if self._part in names else None
        idx = 0
        for k, (_, below) in enumerate(th.part_types[:-1]):
            b = self._openness(below)
            if current is not None:
                b += self.cfg.threshold_band if current <= k else -self.cfg.threshold_band
            if o >= b:
                idx = k + 1
        return names[idx]

    def _classify(self, aperture: float, command: float, load: float | None, now: float):
        th = self.thresholds
        if th is None:
            return GripState.UNKNOWN, self.calibration_problem, None

        o = self._openness(aperture)
        cmd_o = self._openness(command)
        self._hist.append((now, o, None if load is None else abs(load)))
        if len(self._hist) < self.cfg.history_ticks:
            return GripState.UNKNOWN, "collecting history", None

        band = self.cfg.threshold_band
        held = self._state in (GripState.HOLDING, GripState.SLIPPING)
        empty_one = self._openness(th.empty_one)
        empty_one += (
            band if self._state is GripState.EMPTY
            else -band if held or self._state is GripState.MULTIPLE
            else 0.0
        )

        if o < empty_one:
            rim_ok = (
                th.rim_load is not None
                and load is not None
                and abs(load) >= th.rim_load
            )
            if not rim_ok:
                self._release()
                return GripState.EMPTY, "closed past the empty threshold", None

        settle = list(self._hist)[-self.cfg.settle_ticks:]
        moving = max(v for _, v, _ in settle) - min(v for _, v, _ in settle) > self.cfg.settle_eps
        squeezing = o - cmd_o > self.cfg.squeeze_margin
        if moving or not squeezing:
            self._release()
            return GripState.OPENING, "jaws moving" if moving else "not squeezing", None

        self._held.append((now, o))
        full = len(self._held) == self._held.maxlen
        slope = _slope(list(self._held)) if full else None

        if th.one_two is not None:
            one_two = self._openness(th.one_two)
            one_two += -band if self._state is GripState.MULTIPLE else band if held else 0.0
            if o >= one_two:
                if th.one_two_separated:
                    return GripState.MULTIPLE, "wider than one can", slope
                return GripState.HOLDING, "wider than one can (unseparated one|two)", slope

        if th.slip_rate is not None and slope is not None and slope < -th.slip_rate:
            return GripState.SLIPPING, f"closing at {-slope:.2f}/s", slope
        if load is not None and self.cfg.slip_load_drop is not None:
            self._peak_load = max(self._peak_load or 0.0, abs(load))
            if self._peak_load > 0 and abs(load) < (1 - self.cfg.slip_load_drop) * self._peak_load:
                return GripState.SLIPPING, f"load fell to {abs(load):.0f} from {self._peak_load:.0f}", slope
        return GripState.HOLDING, "holding can", slope

    def _release(self) -> None:
        self._held.clear()
        self._peak_load = None

    def _openness(self, pos: float) -> float:
        return pos if self.thresholds.closed_is_low else 100.0 - pos


def _slope(points: list[tuple[float, float]]) -> float:
    n = len(points)
    mt = sum(t for t, _ in points) / n
    mv = sum(v for _, v in points) / n
    den = sum((t - mt) ** 2 for t, _ in points)
    if den == 0:
        return 0.0
    return sum((t - mt) * (v - mv) for t, v in points) / den


MIN_SLIP_RATE = 3.0  # openness units/s floor (accounts for carry creep)


class CalibrationError(ValueError):
    pass


def derive_part_calibration(
    empty: list[dict[str, list[float]]],
    parts: dict[str, dict[str, list[dict[str, list[float]]]]],
    *,
    fps: int,
    history_ticks: int,
    threshold_band: float,
    count_size: float,
) -> dict:
    """Derive gripper thresholds for one or more object types (e.g. aluminum cans).

    Unlike narrow-part pickers, `two` samples are OPTIONAL (for aluminum cans
    you normally calibrate only `empty` and `one` via `--single`). When no type
    has `two` samples, `thresholds.one_two` is None and `separated.one_two` is False.
    """
    _require(empty, "empty")
    if not parts:
        raise CalibrationError("no part types")
    for name, cases in parts.items():
        _require(cases.get("one"), f"{name} one")
        if cases.get("two") is not None:
            _require(cases["two"], f"{name} two")

    empty_pool = _pool(empty)
    ones = {n: _pool(c["one"]) for n, c in parts.items()}
    twos = {n: _pool(c["two"]) for n, c in parts.items() if c.get("two")}

    def mean(vals: list[float]) -> float:
        return sum(vals) / len(vals)

    empty_mean = mean(empty_pool)
    furthest_mean = max((mean(v) for v in ones.values()), key=lambda m: abs(m - empty_mean))
    if abs(furthest_mean - empty_mean) > 1.0:
        closed_is_low = empty_mean < furthest_mean
    else:
        closed_is_low = empty_mean < 50.0
    o = _openness_fn(closed_is_low)
    for n in parts:
        if n in twos and not (o(mean(ones[n])) < o(mean(twos[n]))):
            raise CalibrationError(
                f"'{n}': means not ordered one < two in openness ({mean(ones[n]):.2f}, {mean(twos[n]):.2f})"
            )

    empty_edge = max(o(v) for v in empty_pool)
    thin_parts = [n for n, vals in ones.items() if min(o(v) for v in vals) <= empty_edge + 2 * threshold_band]
    thick_one = [v for n, vals in ones.items() if n not in thin_parts for v in vals]
    all_one = [v for vals in ones.values() for v in vals]
    all_two = [v for vals in twos.values() for v in vals]
    thresholds: dict = {"closed_is_low": closed_is_low}
    separated: dict = {}
    gaps: dict = {}
    if thick_one:
        thresholds["empty_one"], gaps["empty_one"], separated["empty_one"] = _boundary(
            empty_pool, thick_one, closed_is_low, threshold_band
        )
    else:
        # All calibrated parts are ultra-thin rims overlapping empty in aperture.
        _, gaps["empty_one"], separated["empty_one"] = _boundary(
            empty_pool, all_one, closed_is_low, threshold_band
        )
        edge_pos = empty_edge + 2 * threshold_band
        thresholds["empty_one"] = round(edge_pos if closed_is_low else 100.0 - edge_pos, 3)

    if thin_parts:
        empty_loads = [abs(v) for r in empty for v in r["load"] if v is not None]
        rim_loads = [abs(v) for n in thin_parts for r in parts[n]["one"] for v in r["load"] if v is not None]
        if empty_loads and rim_loads:
            e_max, r_min = max(empty_loads), min(rim_loads)
            if e_max < r_min:
                thresholds["rim_load"] = round((e_max + r_min) / 2, 1)
                separated["rim_load"] = True
            else:
                e_mean, r_mean = mean(empty_loads), mean(rim_loads)
                thresholds["rim_load"] = round((e_mean + r_mean) / 2, 1) if r_mean > e_mean else round(e_max + 5.0, 1)
                separated["rim_load"] = False
        else:
            thresholds["rim_load"] = 60.0
            separated["rim_load"] = False
    else:
        thresholds["rim_load"] = None
        separated["rim_load"] = False
    if all_two:
        thresholds["one_two"], gaps["one_two"], separated["one_two"] = _boundary(
            all_one, all_two, closed_is_low, threshold_band
        )
    else:
        thresholds["one_two"] = None
        gaps["one_two"] = None
        separated["one_two"] = False

    thresholds["slip_rate"] = _slip_rate(
        [r for c in parts.values() for r in c["one"]], o, fps, history_ticks, count_size
    )

    order = sorted(parts, key=lambda n: o(mean(ones[n])))
    part_types, gaps["part_types"], separated["part_types"] = [], {}, True
    for lo, hi in zip(order, order[1:]):
        below, gap, ok = _boundary(ones[lo], ones[hi], closed_is_low, threshold_band)
        part_types.append({"name": lo, "below": below})
        gaps["part_types"][f"{lo}|{hi}"] = gap
        separated["part_types"] &= ok
    part_types.append({"name": order[-1], "below": None})

    return {
        "fps": fps,
        "count_size": round(count_size, 5),
        "thresholds": thresholds,
        "separated": separated,
        "gaps": gaps,
        "part_types": part_types,
        "clusters": {
            "empty": _cluster(empty),
            "parts": {
                n: {c: _cluster(parts[n][c]) for c in ("one", "two") if parts[n].get(c)}
                for n in order
            },
        },
        "samples": {"empty": empty, "parts": {n: parts[n] for n in order}},
    }


def calibration_samples(calib: dict | None, legacy_name: str = "can") -> tuple[list, dict]:
    """Return (empty repeats, {type: {'one', 'two'?}}) from stored calibration."""
    if not calib or "samples" not in calib:
        return [], {}
    s = calib["samples"]
    if "parts" in s:
        return list(s.get("empty") or []), {n: dict(c) for n, c in s["parts"].items()}
    part_entry = {"one": s["one"]}
    if s.get("two"):
        part_entry["two"] = s["two"]
    return list(s.get("empty") or []), {legacy_name: part_entry}


def _require(repeats, what: str) -> None:
    if not repeats or not all(r["aperture"] for r in repeats):
        raise CalibrationError(f"no samples for '{what}'")


def _pool(repeats) -> list[float]:
    return [v for r in repeats for v in r["aperture"]]


def _stats(values) -> dict:
    n = len(values)
    mean = sum(values) / n
    std = (sum((v - mean) ** 2 for v in values) / n) ** 0.5
    return {"mean": round(mean, 3), "std": round(std, 3), "min": min(values), "max": max(values), "n": n}


def _cluster(repeats) -> dict:
    c = _stats(_pool(repeats))
    c["repeat_means"] = [round(sum(r["aperture"]) / len(r["aperture"]), 3) for r in repeats]
    loads = [abs(v) for r in repeats for v in r["load"] if v is not None]
    c["abs_load"] = _stats(loads) if loads else None
    return c


def _openness_fn(closed_is_low: bool):
    return (lambda x: x) if closed_is_low else (lambda x: 100.0 - x)


def _boundary(lo_vals, hi_vals, closed_is_low: bool, band: float) -> tuple[float, float, bool]:
    o = _openness_fn(closed_is_low)
    lo_edge = max(o(v) for v in lo_vals)
    hi_edge = min(o(v) for v in hi_vals)
    gap = hi_edge - lo_edge
    mid = (lo_edge + hi_edge) / 2
    return round(mid if closed_is_low else 100.0 - mid, 3), round(gap, 3), gap > 2 * band


def _slip_rate(one_repeats, o, fps: int, history_ticks: int, count_size: float) -> float | None:
    window_slopes = []
    for r in one_repeats:
        series = [o(v) for v in r["aperture"]]
        for i in range(len(series) - history_ticks + 1):
            pts = [(k / fps, series[i + k]) for k in range(history_ticks)]
            window_slopes.append(_slope(pts))
    if not window_slopes:
        return None
    window_s = (history_ticks - 1) / fps
    floor = max(2 * count_size / window_s, MIN_SLIP_RATE)
    m = sum(window_slopes) / len(window_slopes)
    sd = (sum((s - m) ** 2 for s in window_slopes) / len(window_slopes)) ** 0.5
    return round(max(5 * sd, floor), 3)
