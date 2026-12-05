"""Pure-Python mission configuration and routing logic for `clean_kitchen_table` (Phase 5)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import yaml

from household_perception.table_planner import (
    DROP_TARGET_FOR_CLASS,
    TableObject,
    TablePlannerConfig,
    select_next_target,
)


@dataclass
class MissionConfig:
    locations_file: str = "~/household_maps/locations.yaml"
    home_poi: str = "home"
    table_poi: str = "kitchen_table"
    drop_pois: dict[str, str] = field(
        default_factory=lambda: {"trash_bin": "trash_bin", "sink": "sink"}
    )
    max_objects: int = 10
    two_hand_carry: bool = True
    empty_confirm_scans: int = 2
    max_consecutive_failures: int = 3
    nav_timeout_s: float = 120.0
    fine_dock_clearance_m: float = 0.10
    scan_frames: int = 4
    strafe_enabled: bool = True
    verify_pick_after_grasp: bool = False
    verify_pick_frames: int = 2
    verify_pick_radius_xy_m: float = 0.08
    verify_pick_radius_z_m: float = 0.09
    search_strafe_step_m: float = 0.18
    search_strafe_max_steps: int = 4
    table_backup_m: float = 0.10
    yolo_model: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MissionConfig":
        p = Path(path).expanduser()
        if not p.is_file():
            return cls()
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        sec = raw.get("mission") or {}
        cfg = cls()
        for attr in ("locations_file", "home_poi", "table_poi", "yolo_model"):
            if attr in sec and sec[attr]:
                setattr(cfg, attr, str(sec[attr]))
        if isinstance(sec.get("drop_pois"), Mapping):
            cfg.drop_pois = {str(k): str(v) for k, v in sec["drop_pois"].items() if v}
        for attr in ("max_objects", "empty_confirm_scans", "max_consecutive_failures", "scan_frames", "verify_pick_frames", "search_strafe_max_steps"):
            if attr in sec:
                setattr(cfg, attr, int(sec[attr]))
        for attr in ("nav_timeout_s", "fine_dock_clearance_m", "verify_pick_radius_xy_m", "verify_pick_radius_z_m", "search_strafe_step_m", "table_backup_m"):
            if attr in sec:
                setattr(cfg, attr, float(sec[attr]))
        for attr in ("two_hand_carry", "strafe_enabled", "verify_pick_after_grasp"):
            if attr in sec:
                setattr(cfg, attr, bool(sec[attr]))
        return cfg


@dataclass(frozen=True)
class DeliveryStop:
    receptacle_class: str           # "trash_bin" | "sink"
    poi_name: str                   # POI key in locations.yaml
    drops: tuple[tuple[str, str], ...]  # ((arm, object_class), ...)


def plan_delivery_stops(
    held: Mapping[str, str],
    drop_pois: Mapping[str, str] | None = None,
) -> list[DeliveryStop]:
    """Group held arms by destination receptacle and order stops (`trash_bin` before `sink`)."""
    poi_map = drop_pois or {"trash_bin": "trash_bin", "sink": "sink"}
    grouped: dict[str, list[tuple[str, str]]] = {}
    for arm in ("right", "left"):
        obj = held.get(arm)
        if not obj:
            continue
        rec = DROP_TARGET_FOR_CLASS.get(obj, "trash_bin")
        grouped.setdefault(rec, []).append((arm, obj))

    stops: list[DeliveryStop] = []
    # Deterministic, short-path order: trash_bin -> sink (then any custom receptacle)
    order = ["trash_bin", "sink", *[k for k in sorted(grouped) if k not in ("trash_bin", "sink")]]
    for rec in order:
        items = grouped.get(rec)
        if not items:
            continue
        stops.append(
            DeliveryStop(
                receptacle_class=rec,
                poi_name=poi_map.get(rec, rec),
                drops=tuple(items),
            )
        )
    return stops


def should_grab_second_object(
    *,
    last_scan_objects: Sequence[TableObject],
    held: Mapping[str, str],
    objects_cleaned: int,
    blacklist_xy: Sequence[tuple[float, float]],
    planner_cfg: TablePlannerConfig,
    mission_cfg: MissionConfig,
    picked_target: TableObject | None = None,
    image_width: int = 640,
) -> bool:
    """Return True if we should stay at `kitchen_table` to grab a 2nd object with the free arm.

    Checks that:
      - `two_hand_carry` is enabled,
      - exactly 1 arm is currently holding (1 arm still free),
      - `objects_cleaned + len(held) < max_objects`,
      - at least one remaining object (excluding `picked_target`) has a trained policy for the free arm.
    """
    if not mission_cfg.two_hand_carry:
        return False
    if len(held) != 1:
        return False
    if objects_cleaned + len(held) >= mission_cfg.max_objects:
        return False

    remaining = [obj for obj in last_scan_objects if obj is not picked_target]
    if not remaining:
        return False

    probe = select_next_target(
        remaining,
        image_width=image_width,
        cfg=planner_cfg,
        held_arms=held,
        blacklist_xy=blacklist_xy,
    )
    return probe is not None


def verify_target_removed(
    post_scan_objects: Sequence[TableObject],
    *,
    expected_xyz_bf: tuple[float, float, float] | None,
    target_class: str,
    radius_xy_m: float = 0.08,
    radius_z_m: float = 0.09,
) -> tuple[bool, str]:
    """Check whether the grasped object is gone from its expected 3D table spot after transport.

    Ignores detections of different classes or detections at a noticeably different height Z
    (such as the held object itself lifted into a carry pose above the table).
    """
    if expected_xyz_bf is None:
        return True, "no_3d_reference_skipped"
    tx, ty, tz = expected_xyz_bf
    for obj in post_scan_objects:
        if obj.class_name != target_class or obj.position_base_m is None:
            continue
        ox, oy, oz = obj.position_base_m
        d_xy = ((ox - tx) ** 2 + (oy - ty) ** 2) ** 0.5
        d_z = abs(oz - tz)
        if d_xy <= radius_xy_m and d_z <= radius_z_m:
            return (
                False,
                f"{target_class} still detected on table at ({ox:.2f},{oy:.2f},{oz:.2f}) "
                f"(d_xy={d_xy*100:.1f}cm, d_z={d_z*100:.1f}cm from target)",
            )
    return True, f"{target_class} confirmed absent from table target spot"


def matches_mission_command(text: str) -> bool:
    """Check whether a `/mission/command` or voice intent string requests table cleaning."""
    norm = " ".join(text.strip().lower().replace("-", "_").split())
    return norm in {
        "clean_kitchen_table",
        "clean_table",
        "clean kitchen table",
        "clean the kitchen table",
        "clean table",
        "start",
    }
