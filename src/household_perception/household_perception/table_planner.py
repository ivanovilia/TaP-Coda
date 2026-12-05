"""Pure-Python table object selection, occlusion check, arm assignment, and lateral strafe planning.

Consumes `/perception/detections_json` dicts (with `position_base_m` in `base_footprint`,
`bbox`, `mask_area_px`, `class_name`, `score`) and returns a deterministic `GraspPlan`
identifying which object to grasp next, which arm (`left` | `right`) to use, how far to
strafe laterally (`dy_m`, +left / -right) before launching ACT, which checkpoint to load,
and which per-object carry pose (`TRANSPORT_CAN` / `TRANSPORT_CUP` / `TRANSPORT_BOWL`) to use.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

GRASPABLE_CLASSES = ("can", "cup", "bowl")
DROP_TARGET_FOR_CLASS = {
    "can": "trash_bin",
    "cup": "sink",
    "bowl": "sink",
}


@dataclass(frozen=True)
class TableObject:
    class_name: str
    score: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 (px)
    center_px: tuple[float, float]
    mask_area_px: float
    position_base_m: tuple[float, float, float] | None = None
    occluded: bool = False

    @property
    def bbox_area_px(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0]) * max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def area_px(self) -> float:
        return self.mask_area_px if self.mask_area_px > 0 else self.bbox_area_px


@dataclass
class TablePlannerConfig:
    graspable_classes: tuple[str, ...] = GRASPABLE_CLASSES
    # Map (arm, class_name) -> checkpoint path on Jetson
    arm_policies: dict[tuple[str, str], str] = field(
        default_factory=lambda: {
            ("right", "can"): "~/outputs/can_right_v2",
            ("right", "cup"): "~/outputs/cup_right_v1",
            ("right", "bowl"): "~/outputs/bowl_right_v1",
            ("left", "cup"): "~/outputs/cup_left_v1",
            ("left", "bowl"): "~/outputs/bowl_left_v1",
        }
    )
    # Per-object carry pose name recorded in arm_left.yaml / arm_right.yaml
    carry_poses: dict[str, str] = field(
        default_factory=lambda: {
            "can": "TRANSPORT_CAN",
            "cup": "TRANSPORT_CUP",
            "bowl": "TRANSPORT_BOWL",
        }
    )
    # Desired object Y coordinate in base_footprint (+left, -right) before launching ACT
    arm_sweet_spot_y: dict[str, float] = field(default_factory=lambda: {"left": 0.05, "right": -0.05})
    max_strafe_m: float = 0.45
    max_strafe_left_m: float | None = None
    max_strafe_right_m: float | None = None
    strafe_deadband_m: float = 0.04
    # Minimum post-strafe Y offset onto the chosen arm's side:
    # right arm requires y_after <= -min_arm_side_y_m; left arm requires y_after >= +min_arm_side_y_m.
    min_arm_side_y_m: float = 0.01
    # Reachable table zone in base_footprint (filters floor clutter & distant counters)
    reachable_x_min: float = 0.20
    reachable_x_max: float = 1.40
    reachable_y_abs_max: float = 0.85
    reachable_z_min: float = 0.30
    reachable_z_max: float = 1.35
    min_score: float = 0.50
    # Pairwise occlusion check (closer object overlapping candidate horizontally)
    occlusion_horiz_overlap: float = 0.35
    occlusion_depth_margin_m: float = 0.04
    # Failed-grasp blacklist radius in base_footprint XY
    blacklist_radius_m: float = 0.08
    # Multi-frame aggregation: cluster detections within this XY (or px) threshold
    cluster_xy_m: float = 0.07
    cluster_px: float = 35.0
    min_frame_votes: int = 2

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TablePlannerConfig":
        p = Path(path).expanduser()
        if not p.exists():
            return cls()
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        sec = raw.get("table_planner", raw)
        cfg = cls()
        if "graspable_classes" in sec:
            cfg.graspable_classes = tuple(str(c) for c in sec["graspable_classes"])
        if "arm_policies" in sec:
            policies: dict[tuple[str, str], str] = {}
            for arm, cmap in (sec["arm_policies"] or {}).items():
                for cname, model_path in (cmap or {}).items():
                    if model_path:
                        policies[(str(arm), str(cname))] = str(model_path)
            cfg.arm_policies = policies
        if "carry_poses" in sec:
            cfg.carry_poses = {str(k): str(v) for k, v in (sec["carry_poses"] or {}).items()}
        if "arm_sweet_spot_y" in sec:
            cfg.arm_sweet_spot_y = {str(k): float(v) for k, v in (sec["arm_sweet_spot_y"] or {}).items()}
        for attr in (
            "max_strafe_m",
            "max_strafe_left_m",
            "max_strafe_right_m",
            "strafe_deadband_m",
            "min_arm_side_y_m",
            "reachable_x_min",
            "reachable_x_max",
            "reachable_y_abs_max",
            "reachable_z_min",
            "reachable_z_max",
            "min_score",
            "occlusion_horiz_overlap",
            "occlusion_depth_margin_m",
            "blacklist_radius_m",
            "cluster_xy_m",
            "cluster_px",
        ):
            if attr in sec:
                setattr(cfg, attr, float(sec[attr]))
        if "min_frame_votes" in sec:
            cfg.min_frame_votes = int(sec["min_frame_votes"])
        return cfg


@dataclass(frozen=True)
class GraspPlan:
    target: TableObject
    arm: str                     # "left" | "right"
    policy_path: str
    carry_pose: str              # e.g. "TRANSPORT_CAN", "TRANSPORT_CUP", "TRANSPORT_BOWL"
    drop_poi: str                # "trash_bin" | "sink"
    strafe_dy_m: float           # +left, -right in base_footprint
    total_table_objects: int
    candidates_considered: int
    reason: str = ""


def parse_detections_payload(payload: Mapping[str, Any]) -> tuple[list[TableObject], tuple[int, int]]:
    img_sz = payload.get("image_size") or [640, 480]
    size = (int(img_sz[0]) if img_sz[0] else 640, int(img_sz[1]) if img_sz[1] else 480)
    objs: list[TableObject] = []
    for d in payload.get("detections") or []:
        bbox = d.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in bbox)
        cpx = d.get("center_px")
        cx, cy = (float(cpx[0]), float(cpx[1])) if (cpx and len(cpx) == 2) else (0.5 * (x1 + x2), 0.5 * (y1 + y2))
        pos_raw = d.get("position_base_m")
        pos = (float(pos_raw[0]), float(pos_raw[1]), float(pos_raw[2])) if (pos_raw and len(pos_raw) == 3) else None
        objs.append(
            TableObject(
                class_name=str(d.get("class_name", "")),
                score=float(d.get("score", 0.0)),
                bbox=(x1, y1, x2, y2),
                center_px=(cx, cy),
                mask_area_px=float(d.get("mask_area_px", 0.0)),
                position_base_m=pos,
            )
        )
    return objs, size


def aggregate_frames(
    frames: Sequence[Sequence[TableObject]],
    cfg: TablePlannerConfig | None = None,
) -> list[TableObject]:
    """Merge detections across multiple frames to suppress single-frame flicker."""
    cfg = cfg or TablePlannerConfig()
    if not frames:
        return []
    if len(frames) == 1:
        return list(frames[0])

    clusters: list[list[TableObject]] = []
    for frame in frames:
        for obj in frame:
            matched = None
            for cl in clusters:
                rep = cl[0]
                if rep.class_name != obj.class_name:
                    continue
                if rep.position_base_m is not None and obj.position_base_m is not None:
                    d = math.hypot(
                        rep.position_base_m[0] - obj.position_base_m[0],
                        rep.position_base_m[1] - obj.position_base_m[1],
                    )
                    if d <= cfg.cluster_xy_m:
                        matched = cl
                        break
                else:
                    dpx = math.hypot(rep.center_px[0] - obj.center_px[0], rep.center_px[1] - obj.center_px[1])
                    if dpx <= cfg.cluster_px:
                        matched = cl
                        break
            if matched is not None:
                matched.append(obj)
            else:
                clusters.append([obj])

    min_votes = min(cfg.min_frame_votes, len(frames))
    merged: list[TableObject] = []
    for cl in clusters:
        if len(cl) < min_votes:
            continue
        scores = sorted(o.score for o in cl)
        med_score = scores[len(scores) // 2]
        bboxes = [o.bbox for o in cl]
        med_bbox = tuple(sorted(b[i] for b in bboxes)[len(bboxes) // 2] for i in range(4))
        med_cx = sorted(o.center_px[0] for o in cl)[len(cl) // 2]
        med_cy = sorted(o.center_px[1] for o in cl)[len(cl) // 2]
        med_area = sorted(o.mask_area_px for o in cl)[len(cl) // 2]
        with_pos = [o.position_base_m for o in cl if o.position_base_m is not None]
        med_pos = None
        if with_pos:
            med_pos = tuple(sorted(p[i] for p in with_pos)[len(with_pos) // 2] for i in range(3))
        merged.append(
            TableObject(
                class_name=cl[0].class_name,
                score=med_score,
                bbox=med_bbox,  # type: ignore[arg-type]
                center_px=(med_cx, med_cy),
                mask_area_px=med_area,
                position_base_m=med_pos,  # type: ignore[arg-type]
            )
        )
    return merged


def _horiz_overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    width_a = max(1e-6, a[2] - a[0])
    return inter / width_a


def mark_occlusions(objs: Sequence[TableObject], cfg: TablePlannerConfig) -> list[TableObject]:
    """Mark candidate `a` as occluded if another object `b` sits closer in depth (or lower/closer
    in image when depth is missing) and overlaps `a` horizontally."""
    out: list[TableObject] = []
    for i, a in enumerate(objs):
        occluded = False
        for j, b in enumerate(objs):
            if i == j:
                continue
            if _horiz_overlap_ratio(a.bbox, b.bbox) < cfg.occlusion_horiz_overlap:
                continue
            # Also require vertical overlap or b strictly lower in image (closer on table)
            vert_overlap = min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1])
            if a.position_base_m is not None and b.position_base_m is not None:
                closer = (a.position_base_m[0] - b.position_base_m[0]) >= cfg.occlusion_depth_margin_m
                if closer and (vert_overlap > 0.0 or b.bbox[3] > a.bbox[3]):
                    occluded = True
                    break
            else:
                # 2D fallback: higher y2 (lower in camera image) means closer on the table
                if b.bbox[3] > a.bbox[3] + 8.0 and vert_overlap > 0.0:
                    occluded = True
                    break
        out.append(
            TableObject(
                class_name=a.class_name,
                score=a.score,
                bbox=a.bbox,
                center_px=a.center_px,
                mask_area_px=a.mask_area_px,
                position_base_m=a.position_base_m,
                occluded=occluded,
            )
        )
    return out


def _in_reachable_zone(obj: TableObject, cfg: TablePlannerConfig) -> bool:
    if obj.position_base_m is None:
        return True
    x, y, z = obj.position_base_m
    return (
        cfg.reachable_x_min <= x <= cfg.reachable_x_max
        and abs(y) <= cfg.reachable_y_abs_max
        and cfg.reachable_z_min <= z <= cfg.reachable_z_max
    )


def _is_blacklisted(obj: TableObject, blacklist_xy: Sequence[tuple[float, float]], radius_m: float) -> bool:
    if obj.position_base_m is None or not blacklist_xy:
        return False
    ox, oy = obj.position_base_m[0], obj.position_base_m[1]
    return any(math.hypot(ox - bx, oy - by) <= radius_m for bx, by in blacklist_xy)


def is_on_arm_side(y_bf: float, arm: str, min_side_y_m: float) -> bool:
    """Return True if object Y in base_footprint is at least `min_side_y_m` onto `arm`'s side."""
    margin = max(0.0, float(min_side_y_m))
    if arm == "right":
        return y_bf <= -margin + 1e-6
    if arm == "left":
        return y_bf >= margin - 1e-6
    return True


def _plan_strafe_for_arm(
    obj: TableObject,
    arm: str,
    image_width: int,
    cfg: TablePlannerConfig,
) -> tuple[bool, float]:
    """Compute clamped lateral strafe for `(obj, arm)` and verify post-strafe object sits on `arm`'s side."""
    if obj.position_base_m is None:
        # 2D fallback when depth is unavailable: ensure object is on the arm's half of the image
        cx = obj.center_px[0]
        if arm == "right" and cx < image_width * 0.5:
            return False, 0.0
        if arm == "left" and cx > image_width * 0.5:
            return False, 0.0
        return True, 0.0

    y_obj = obj.position_base_m[1]
    sweet_y = cfg.arm_sweet_spot_y.get(arm, 0.0)
    raw_dy = y_obj - sweet_y
    already_on_side = is_on_arm_side(y_obj, arm, cfg.min_arm_side_y_m)

    # Always strafe if outside deadband OR if currently not yet on the arm's side
    if abs(raw_dy) > cfg.strafe_deadband_m or not already_on_side:
        max_left = cfg.max_strafe_m if cfg.max_strafe_left_m is None else abs(cfg.max_strafe_left_m)
        max_right = cfg.max_strafe_m if cfg.max_strafe_right_m is None else abs(cfg.max_strafe_right_m)
        strafe_dy = max(-max_right, min(max_left, raw_dy))
    else:
        strafe_dy = 0.0

    y_after = y_obj - strafe_dy
    return is_on_arm_side(y_after, arm, cfg.min_arm_side_y_m), strafe_dy


def select_next_target(
    detections: Sequence[TableObject],
    image_width: int = 640,
    held_arms: Mapping[str, str | None] | None = None,
    blacklist_xy: Sequence[tuple[float, float]] = (),
    cfg: TablePlannerConfig | None = None,
) -> GraspPlan | None:
    """Choose the best unoccluded table object, free arm with a trained policy, and lateral strafe."""
    cfg = cfg or TablePlannerConfig()
    held = {"left": None, "right": None}
    if held_arms:
        held.update(held_arms)
    free_arms = [arm for arm in ("left", "right") if held.get(arm) is None]
    if not free_arms:
        return None

    # 1. Keep graspable objects on the table above min_score
    table_objs = [
        o for o in detections
        if o.class_name in cfg.graspable_classes
        and o.score >= cfg.min_score
        and _in_reachable_zone(o, cfg)
    ]
    total_table = len(table_objs)
    if total_table == 0:
        return None

    # 2. Mark occlusions across all table objects before filtering blacklist/policy availability
    table_objs = mark_occlusions(table_objs, cfg)

    # 3. Filter to objects that are not blacklisted and have at least one free trained arm
    #    whose clamped lateral strafe places the object onto that arm's side (>= min_arm_side_y_m).
    eligible: list[tuple[TableObject, dict[str, float]]] = []
    for o in table_objs:
        if _is_blacklisted(o, blacklist_xy, cfg.blacklist_radius_m):
            continue
        feasible_strafes: dict[str, float] = {}
        for a in free_arms:
            if (a, o.class_name) not in cfg.arm_policies:
                continue
            side_ok, s_dy = _plan_strafe_for_arm(o, a, image_width, cfg)
            if side_ok:
                feasible_strafes[a] = s_dy
        if feasible_strafes:
            eligible.append((o, feasible_strafes))
    if not eligible:
        return None

    # 4. Prefer unoccluded; rank nearest in 3D x (if available), then largest mask/bbox area, then score
    def rank_key(item: tuple[TableObject, dict[str, float]]) -> tuple:
        o = item[0]
        dist_key = o.position_base_m[0] if o.position_base_m is not None else 999.0
        return (1 if o.occluded else 0, round(dist_key, 2), -o.area_px, -o.score)

    eligible.sort(key=rank_key)
    target, feasible_strafes = eligible[0]
    arms_for_obj = list(feasible_strafes.keys())

    # 5. Choose arm: if both free & feasible, pick side relative to camera symmetry / base_footprint y=0
    if len(arms_for_obj) == 1:
        arm = arms_for_obj[0]
        arm_reason = f"only feasible free arm for {target.class_name}"
    else:
        if target.position_base_m is not None:
            arm = "left" if target.position_base_m[1] >= 0.0 else "right"
            arm_reason = f"base_footprint y={target.position_base_m[1]:+.2f}m"
        else:
            arm = "left" if target.center_px[0] < (image_width * 0.5) else "right"
            arm_reason = f"image cx={target.center_px[0]:.0f}/{image_width}"

    strafe_dy = feasible_strafes[arm]

    policy_path = cfg.arm_policies[(arm, target.class_name)]
    carry_pose = cfg.carry_poses.get(target.class_name, "TRANSPORT")
    drop_poi = DROP_TARGET_FOR_CLASS.get(target.class_name, "trash_bin")

    return GraspPlan(
        target=target,
        arm=arm,
        policy_path=policy_path,
        carry_pose=carry_pose,
        drop_poi=drop_poi,
        strafe_dy_m=round(strafe_dy, 3),
        total_table_objects=total_table,
        candidates_considered=len(eligible),
        reason=f"{'unoccluded' if not target.occluded else 'occluded-fallback'}, {arm_reason}",
    )
