"""Pure-Python receptacle (`trash_bin`, `sink`) localization, lateral alignment, and drop-off planning."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from household_perception.table_planner import DROP_TARGET_FOR_CLASS

RECEPTACLE_CLASSES = ("trash_bin", "sink")


@dataclass
class DropoffConfig:
    mode: str = "trajectory"  # "trajectory" | "ik" | "auto"
    trajectories: dict[tuple[str, str], str] = field(
        default_factory=lambda: {
            ("trash_bin", "right"): "bin_right",
            ("trash_bin", "left"): "bin_left",
            ("sink", "right"): "sink_right",
            ("sink", "left"): "sink_left",
        }
    )
    min_score: float = 0.40
    sink_conf_threshold: float = 0.47
    bin_conf_threshold: float | None = None
    min_frame_votes: int = 2
    # Inward shift along +x (base_footprint forward) from detected front rim into bin/sink opening
    bin_inward_x_m: float = 0.09
    sink_inward_x_m: float = 0.05
    # Valid detection zone for receptacles in base_footprint (metres)
    detect_x_min_m: float = 0.25
    detect_x_max_m: float = 1.60
    detect_y_abs_max_m: float = 0.90
    detect_z_min_m: float = 0.15
    detect_z_max_m: float = 1.30
    # Arm reach envelope & lateral alignment sweet spot
    arm_sweet_spot_y: dict[str, float] = field(default_factory=lambda: {"left": 0.16, "right": -0.16})
    max_strafe_m: float = 0.45
    strafe_deadband_m: float = 0.04
    reach_x_min_m: float = 0.32
    reach_x_max_m: float = 0.68
    # If rim x is slightly beyond reach_x_max_m (up to this margin), clamp onto reachable rim edge
    reach_clamp_margin_m: float = 0.08
    # Drop / gentle-place clearances
    bin_drop_clearance_m: float = 0.14
    bin_min_drop_z_m: float = 0.62
    sink_hover_clearance_m: float = 0.14
    sink_release_clearance_m: float = 0.02
    sink_min_release_z_m: float = 0.62
    grip_open_pos: float = 60.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DropoffConfig":
        p = Path(path).expanduser()
        if not p.is_file():
            return cls()
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        sec = raw.get("dropoff") or {}
        cfg = cls()
        if "mode" in sec and sec["mode"]:
            cfg.mode = str(sec["mode"]).strip().lower()
        if isinstance(sec.get("trajectories"), Mapping):
            trajs: dict[tuple[str, str], str] = {}
            for rec, amap in (sec["trajectories"] or {}).items():
                if not isinstance(amap, Mapping):
                    continue
                for arm, tname in amap.items():
                    if tname:
                        trajs[(str(rec), str(arm))] = str(tname)
            if trajs:
                cfg.trajectories = trajs
        if "arm_sweet_spot_y" in sec:
            cfg.arm_sweet_spot_y = {str(k): float(v) for k, v in (sec["arm_sweet_spot_y"] or {}).items()}
        for attr in (
            "min_score",
            "sink_conf_threshold",
            "bin_conf_threshold",
            "bin_inward_x_m",
            "sink_inward_x_m",
            "detect_x_min_m",
            "detect_x_max_m",
            "detect_y_abs_max_m",
            "detect_z_min_m",
            "detect_z_max_m",
            "max_strafe_m",
            "strafe_deadband_m",
            "reach_x_min_m",
            "reach_x_max_m",
            "reach_clamp_margin_m",
            "bin_drop_clearance_m",
            "bin_min_drop_z_m",
            "sink_hover_clearance_m",
            "sink_release_clearance_m",
            "sink_min_release_z_m",
            "grip_open_pos",
        ):
            if attr in sec and sec[attr] is not None:
                setattr(cfg, attr, float(sec[attr]))
        if "min_frame_votes" in sec:
            cfg.min_frame_votes = int(sec["min_frame_votes"])
        return cfg


@dataclass(frozen=True)
class ReceptacleEstimate:
    class_name: str
    raw_rim_xyz_bf: tuple[float, float, float]
    drop_xyz_bf: tuple[float, float, float]
    score: float
    votes: int
    used_rim_depth: bool


@dataclass(frozen=True)
class DropoffAlignmentPlan:
    ok: bool
    arm: str
    object_class: str
    receptacle_class: str
    estimate: ReceptacleEstimate
    strafe_dy_m: float
    target_after_strafe_xyz_bf: tuple[float, float, float]
    approach_dx_needed_m: float
    reason: str = ""


def receptacle_for_object(object_class: str) -> str:
    return DROP_TARGET_FOR_CLASS.get(object_class, "trash_bin")


def estimate_receptacle_from_frames(
    payloads: Sequence[Mapping[str, Any]],
    target_class: str,
    cfg: DropoffConfig | None = None,
) -> ReceptacleEstimate | None:
    """Aggregate multi-frame `/perception/detections_json` payloads for one receptacle class."""
    cfg = cfg or DropoffConfig()
    pts: list[tuple[float, float, float]] = []
    scores: list[float] = []
    rim_hits = 0

    for payload in payloads:
        dets = payload.get("detections") or []
        best_det: Mapping[str, Any] | None = None
        best_score = -1.0
        for d in dets:
            if str(d.get("class_name", "")) != target_class:
                continue
            sc = float(d.get("score", 0.0))
            if sc < cfg.min_score:
                continue
            pos = d.get("rim_base_m") or d.get("position_base_m")
            if not isinstance(pos, (list, tuple)) or len(pos) < 3:
                continue
            x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
            if not (
                cfg.detect_x_min_m <= x <= cfg.detect_x_max_m
                and abs(y) <= cfg.detect_y_abs_max_m
                and cfg.detect_z_min_m <= z <= cfg.detect_z_max_m
            ):
                continue
            if sc > best_score:
                best_score = sc
                best_det = d
        if best_det is not None:
            has_rim = isinstance(best_det.get("rim_base_m"), (list, tuple)) and len(best_det["rim_base_m"]) >= 3
            raw_pos = best_det["rim_base_m"] if has_rim else best_det["position_base_m"]
            pts.append((float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2])))
            scores.append(best_score)
            if has_rim:
                rim_hits += 1

    min_votes = min(cfg.min_frame_votes, max(1, len(payloads)))
    if len(pts) < min_votes:
        return None

    arr = np.asarray(pts, dtype=np.float64)
    rx, ry, rz = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])), float(np.median(arr[:, 2])))
    inward = cfg.bin_inward_x_m if target_class == "trash_bin" else cfg.sink_inward_x_m
    return ReceptacleEstimate(
        class_name=target_class,
        raw_rim_xyz_bf=(rx, ry, rz),
        drop_xyz_bf=(rx + inward, ry, rz),
        score=float(np.median(scores)),
        votes=len(pts),
        used_rim_depth=rim_hits >= max(1, len(pts) // 2),
    )


def plan_receptacle_alignment(
    estimate: ReceptacleEstimate,
    *,
    arm: str,
    object_class: str,
    cfg: DropoffConfig | None = None,
) -> DropoffAlignmentPlan:
    """Compute lateral swerve strafe & post-strafe 3D drop target for the holding arm."""
    cfg = cfg or DropoffConfig()
    dx_raw, dy_raw, dz_raw = estimate.drop_xyz_bf
    sweet_y = float(cfg.arm_sweet_spot_y.get(arm, -0.16 if arm == "right" else 0.16))

    # Strafe robot by dy_strafe (+left / -right) so object moves to y' = dy_raw - dy_strafe ~= sweet_y
    want_strafe = dy_raw - sweet_y
    if abs(want_strafe) < cfg.strafe_deadband_m:
        strafe_dy = 0.0
    else:
        strafe_dy = max(-cfg.max_strafe_m, min(cfg.max_strafe_m, want_strafe))
    y_after = dy_raw - strafe_dy

    # Check forward reach X
    if dx_raw > cfg.reach_x_max_m + cfg.reach_clamp_margin_m:
        return DropoffAlignmentPlan(
            ok=False,
            arm=arm,
            object_class=object_class,
            receptacle_class=estimate.class_name,
            estimate=estimate,
            strafe_dy_m=strafe_dy,
            target_after_strafe_xyz_bf=(dx_raw, y_after, dz_raw),
            approach_dx_needed_m=round(dx_raw - cfg.reach_x_max_m, 3),
            reason=(
                f"{estimate.class_name} too far forward (x={dx_raw:.2f}m > "
                f"{cfg.reach_x_max_m + cfg.reach_clamp_margin_m:.2f}m; dock ~{dx_raw - cfg.reach_x_max_m:.2f}m closer)"
            ),
        )

    x_drop = max(cfg.reach_x_min_m, min(cfg.reach_x_max_m, dx_raw))
    return DropoffAlignmentPlan(
        ok=True,
        arm=arm,
        object_class=object_class,
        receptacle_class=estimate.class_name,
        estimate=estimate,
        strafe_dy_m=strafe_dy,
        target_after_strafe_xyz_bf=(x_drop, y_after, dz_raw),
        approach_dx_needed_m=0.0,
    )
