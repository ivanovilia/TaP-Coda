"""Pure-math RGB-D visual yaw (and planar velocity) estimator with dynamic-object masking.

Uses Shi-Tomasi features + forward-backward Lucas-Kanade optical flow on the
downscaled grayscale image, lifts valid tracks to 3D using aligned depth from
RealSense D435, rotates points into the robot's horizontal base frame
(`base_footprint`), and solves planar rigid motion (dx, dy, d_yaw) via 2-point
RANSAC + 2D Kabsch refinement.

Because 3D depth is used before solving rigid motion:
  - Pure swerve strafing (dy) is cleanly separated from yaw rotation (d_yaw).
  - Downward camera pitch (e.g. 40-55 deg on top of the robot) does not bias
    d_yaw or mix roll into horizontal pixel flow.
  - Dynamic objects detected by YOLO (e.g. people) and the robot's own arms
    (bottom ROI + min_depth_m cutoff) are masked out before feature tracking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def scaled(self, scale: float) -> CameraIntrinsics:
        if abs(scale - 1.0) < 1e-9:
            return self
        return CameraIntrinsics(
            fx=self.fx * scale,
            fy=self.fy * scale,
            cx=self.cx * scale,
            cy=self.cy * scale,
            width=max(1, int(round(self.width * scale))),
            height=max(1, int(round(self.height * scale))),
        )


@dataclass(frozen=True)
class YawEstimate:
    valid: bool
    dx: float = 0.0
    dy: float = 0.0
    d_yaw: float = 0.0
    dt: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    inliers: int = 0
    total_tracks: int = 0
    rmse_m: float = 0.0
    reason: str = ""
    pts_prev_px: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float32))
    pts_curr_px: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float32))
    inlier_mask: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=bool))


def optical_to_base_rotation(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Rotation matrix R_base_optical mapping optical frame (+X right, +Y down, +Z fwd)
    to robot base frame (+X fwd, +Y left, +Z up).

    `pitch_deg > 0` tilts the camera downward (standard ROS right-hand rule around +Y left).
    """
    # Optical -> camera_link (+X fwd = +Z_opt, +Y left = -X_opt, +Z up = -Y_opt)
    r_link_opt = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    rx = math.radians(roll_deg)
    ry = math.radians(pitch_deg)
    rz = math.radians(yaw_deg)

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    R_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    R_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    R_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_base_link = R_z @ R_y @ R_x
    return r_base_link @ r_link_opt


def build_static_mask(
    height: int,
    width: int,
    *,
    bottom_mask_ratio: float = 0.25,
    top_mask_ratio: float = 0.0,
    dynamic_boxes_xyxy: Iterable[Sequence[float]] = (),
    bbox_pad_px: int = 20,
    scale: float = 1.0,
) -> np.ndarray:
    """Return uint8 mask (255 = static/allowed, 0 = excluded arms/dynamic objects)."""
    mask = np.full((height, width), 255, dtype=np.uint8)
    if bottom_mask_ratio > 0.0:
        y_cut = max(0, min(height, int(round(height * (1.0 - bottom_mask_ratio)))))
        mask[y_cut:, :] = 0
    if top_mask_ratio > 0.0:
        y_top = max(0, min(height, int(round(height * top_mask_ratio))))
        mask[:y_top, :] = 0
    pad = max(0, int(round(bbox_pad_px * scale)))
    for box in dynamic_boxes_xyxy:
        x1 = max(0, int(math.floor(float(box[0]) * scale)) - pad)
        y1 = max(0, int(math.floor(float(box[1]) * scale)) - pad)
        x2 = min(width, int(math.ceil(float(box[2]) * scale)) + pad)
        y2 = min(height, int(math.ceil(float(box[3]) * scale)) + pad)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 0
    return mask


def sample_depth_m(
    depth_m: np.ndarray,
    pts_px: np.ndarray,
    *,
    patch_radius: int = 1,
    min_depth_m: float = 0.7,
    max_depth_m: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample median valid depth in metres around each (u, v) pixel coordinate."""
    h, w = depth_m.shape[:2]
    n = len(pts_px)
    out = np.zeros(n, dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    r = max(0, int(patch_radius))
    for i in range(n):
        u = int(round(float(pts_px[i, 0])))
        v = int(round(float(pts_px[i, 1])))
        if u < 0 or u >= w or v < 0 or v >= h:
            continue
        patch = depth_m[max(0, v - r) : min(h, v + r + 1), max(0, u - r) : min(w, u + r + 1)]
        valid = patch[np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)]
        if valid.size > 0:
            out[i] = float(np.median(valid))
            ok[i] = True
    return out, ok


def backproject_to_base(
    pts_px: np.ndarray,
    depths_m: np.ndarray,
    intr: CameraIntrinsics,
    r_base_opt: np.ndarray,
) -> np.ndarray:
    """Backproject pixel (u, v) + depth_m to 3D points oriented in `base_footprint`."""
    u = pts_px[:, 0].astype(np.float64)
    v = pts_px[:, 1].astype(np.float64)
    z = depths_m.astype(np.float64)
    x = (u - intr.cx) * z / intr.fx
    y = (v - intr.cy) * z / intr.fy
    pts_opt = np.stack([x, y, z], axis=1)  # (N, 3)
    return pts_opt @ r_base_opt.T


def solve_planar_rigid_kabsch(p0_xy: np.ndarray, p1_xy: np.ndarray) -> tuple[float, float, float]:
    """Exact 2D rigid fit p0 ≈ R_z(d_yaw) @ p1 + [dx, dy]. Returns (dx, dy, d_yaw)."""
    c0 = p0_xy.mean(axis=0)
    c1 = p1_xy.mean(axis=0)
    q0 = p0_xy - c0
    q1 = p1_xy - c1
    # Maximize sum_i q0_i . (R(theta) q1_i)
    # q0_x*(cos*q1_x - sin*q1_y) + q0_y*(sin*q1_x + cos*q1_y)
    # = cos*(q0_x*q1_x + q0_y*q1_y) + sin*(q0_y*q1_x - q0_x*q1_y)
    c_num = float(np.sum(q0[:, 0] * q1[:, 0] + q0[:, 1] * q1[:, 1]))
    s_num = float(np.sum(q0[:, 1] * q1[:, 0] - q0[:, 0] * q1[:, 1]))
    d_yaw = math.atan2(s_num, c_num)
    c, s = math.cos(d_yaw), math.sin(d_yaw)
    r_c1 = np.array([c * c1[0] - s * c1[1], s * c1[0] + c * c1[1]], dtype=np.float64)
    t = c0 - r_c1
    return float(t[0]), float(t[1]), d_yaw


def solve_planar_rigid_ransac(
    p0_xyz: np.ndarray,
    p1_xyz: np.ndarray,
    *,
    inlier_thresh_m: float = 0.04,
    max_dz_m: float = 0.08,
    min_inliers: int = 15,
    iterations: int = 80,
    seed: int = 42,
) -> tuple[bool, float, float, float, np.ndarray, float]:
    """Robustly solve planar robot motion (dx, dy, d_yaw) from 3D point pairs in base orientation.

    Stationary world points satisfy p0 ≈ R_z(d_yaw) @ p1 + [dx, dy, 0].
    """
    n = len(p0_xyz)
    if n < max(4, min_inliers):
        return False, 0.0, 0.0, 0.0, np.zeros(n, dtype=bool), 0.0

    # Pre-filter impossible vertical jumps (e.g. depth edge bleeding onto background)
    z_ok = np.abs(p0_xyz[:, 2] - p1_xyz[:, 2]) <= max_dz_m
    cand_idx = np.flatnonzero(z_ok)
    if cand_idx.size < max(4, min_inliers):
        return False, 0.0, 0.0, 0.0, np.zeros(n, dtype=bool), 0.0

    p0 = p0_xyz[:, :2]
    p1 = p1_xyz[:, :2]
    rng = np.random.default_rng(seed)

    best_mask = np.zeros(n, dtype=bool)
    best_count = 0
    best_err_sum = float("inf")

    m = cand_idx.size
    for _ in range(iterations):
        i0 = cand_idx[int(rng.integers(0, m))]
        i1 = cand_idx[int(rng.integers(0, m - 1))]
        if i1 >= i0:
            i1 = cand_idx[(np.searchsorted(cand_idx, i1) + 1) % m]
        v0 = p0[i1] - p0[i0]
        v1 = p1[i1] - p1[i0]
        l0 = float(np.hypot(v0[0], v0[1]))
        l1 = float(np.hypot(v1[0], v1[1]))
        if l0 < 0.10 or l1 < 0.10 or abs(l0 - l1) > inlier_thresh_m * 2.0:
            continue
        ang = math.atan2(v0[1], v0[0]) - math.atan2(v1[1], v1[0])
        c, s = math.cos(ang), math.sin(ang)
        tx = p0[i0, 0] - (c * p1[i0, 0] - s * p1[i0, 1])
        ty = p0[i0, 1] - (s * p1[i0, 0] + c * p1[i0, 1])

        pred_x = c * p1[:, 0] - s * p1[:, 1] + tx
        pred_y = s * p1[:, 0] + c * p1[:, 1] + ty
        err = np.hypot(p0[:, 0] - pred_x, p0[:, 1] - pred_y)
        mask = z_ok & (err <= inlier_thresh_m)
        cnt = int(mask.sum())
        if cnt > best_count or (cnt == best_count and cnt > 0 and float(err[mask].sum()) < best_err_sum):
            best_count = cnt
            best_mask = mask
            best_err_sum = float(err[mask].sum()) if cnt > 0 else float("inf")

    if best_count < min_inliers:
        return False, 0.0, 0.0, 0.0, best_mask, 0.0

    # Final exact Kabsch refinement over all inliers
    dx, dy, d_yaw = solve_planar_rigid_kabsch(p0[best_mask], p1[best_mask])
    c, s = math.cos(d_yaw), math.sin(d_yaw)
    pred_x = c * p1[best_mask, 0] - s * p1[best_mask, 1] + dx
    pred_y = s * p1[best_mask, 0] + c * p1[best_mask, 1] + dy
    res = np.hypot(p0[best_mask, 0] - pred_x, p0[best_mask, 1] - pred_y)
    rmse = float(np.sqrt(np.mean(res * res)))
    return True, dx, dy, d_yaw, best_mask, rmse


class VisualYawEstimator:
    """Stateful frame-to-frame RGB-D visual yaw & planar velocity estimator."""

    def __init__(
        self,
        *,
        r_base_opt: np.ndarray,
        scale: float = 0.5,
        max_features: int = 160,
        quality_level: float = 0.01,
        min_distance_px: int = 12,
        fb_err_thresh_px: float = 1.5,
        min_depth_m: float = 0.7,
        max_depth_m: float = 6.0,
        bottom_mask_ratio: float = 0.25,
        top_mask_ratio: float = 0.0,
        bbox_pad_px: int = 20,
        inlier_thresh_m: float = 0.04,
        max_dz_m: float = 0.08,
        min_inliers: int = 15,
        max_wz_rad_s: float = 3.0,
        max_v_m_s: float = 2.0,
        max_dt_s: float = 0.35,
    ):
        self.r_base_opt = np.asarray(r_base_opt, dtype=np.float64)
        self.scale = float(scale)
        self.max_features = int(max_features)
        self.quality_level = float(quality_level)
        self.min_distance_px = int(min_distance_px)
        self.fb_err_thresh_px = float(fb_err_thresh_px)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.bottom_mask_ratio = float(bottom_mask_ratio)
        self.top_mask_ratio = float(top_mask_ratio)
        self.bbox_pad_px = int(bbox_pad_px)
        self.inlier_thresh_m = float(inlier_thresh_m)
        self.max_dz_m = float(max_dz_m)
        self.min_inliers = int(min_inliers)
        self.max_wz_rad_s = float(max_wz_rad_s)
        self.max_v_m_s = float(max_v_m_s)
        self.max_dt_s = float(max_dt_s)

        self._prev_gray: np.ndarray | None = None
        self._prev_depth_m: np.ndarray | None = None
        self._prev_t: float | None = None
        self._prev_mask: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_depth_m = None
        self._prev_t = None
        self._prev_mask = None

    def update(
        self,
        *,
        t_s: float,
        gray_or_bgr: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: CameraIntrinsics,
        dynamic_boxes_xyxy: Iterable[Sequence[float]] = (),
    ) -> YawEstimate:
        """Process one synchronized (image, aligned_depth_m) frame and return planar motion estimate."""
        gray = cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2GRAY) if gray_or_bgr.ndim == 3 else gray_or_bgr
        if abs(self.scale - 1.0) > 1e-6:
            intr = intrinsics.scaled(self.scale)
            gray_s = cv2.resize(gray, (intr.width, intr.height), interpolation=cv2.INTER_AREA)
            depth_s = cv2.resize(depth_m.astype(np.float32), (intr.width, intr.height), interpolation=cv2.INTER_NEAREST)
        else:
            intr = intrinsics
            gray_s = gray
            depth_s = depth_m.astype(np.float32)

        curr_mask = build_static_mask(
            intr.height,
            intr.width,
            bottom_mask_ratio=self.bottom_mask_ratio,
            top_mask_ratio=self.top_mask_ratio,
            dynamic_boxes_xyxy=dynamic_boxes_xyxy,
            bbox_pad_px=self.bbox_pad_px,
            scale=self.scale,
        )

        if self._prev_gray is None or self._prev_t is None or self._prev_depth_m is None or self._prev_mask is None:
            self._store(t_s, gray_s, depth_s, curr_mask)
            return YawEstimate(valid=False, reason="init")

        dt = t_s - self._prev_t
        if dt <= 1e-4 or dt > self.max_dt_s:
            self._store(t_s, gray_s, depth_s, curr_mask)
            return YawEstimate(valid=False, dt=dt, reason=f"dt_out_of_range ({dt:.3f}s)")

        # Mask out dynamic boxes from BOTH previous and current frames when selecting features
        feat_mask = cv2.bitwise_and(self._prev_mask, curr_mask)
        if int(np.count_nonzero(feat_mask)) < 0.10 * feat_mask.size:
            self._store(t_s, gray_s, depth_s, curr_mask)
            return YawEstimate(valid=False, dt=dt, reason="occluded_by_dynamic_mask")

        pts0 = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_features,
            qualityLevel=self.quality_level,
            minDistance=max(4, int(round(self.min_distance_px * self.scale))),
            mask=feat_mask,
        )
        if pts0 is None or len(pts0) < self.min_inliers:
            self._store(t_s, gray_s, depth_s, curr_mask)
            return YawEstimate(valid=False, dt=dt, reason="too_few_features")

        lk_params = dict(
            winSize=(15, 15),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        pts1, st_f, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray_s, pts0, None, **lk_params)
        pts0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray_s, self._prev_gray, pts1, None, **lk_params)
        fb_err = np.linalg.norm((pts0 - pts0_back).reshape(-1, 2), axis=1)
        p0_2d = pts0.reshape(-1, 2)
        p1_2d = pts1.reshape(-1, 2)

        in_bounds = (
            (p1_2d[:, 0] >= 0)
            & (p1_2d[:, 0] < intr.width - 1)
            & (p1_2d[:, 1] >= 0)
            & (p1_2d[:, 1] < intr.height - 1)
        )
        # Also ensure tracked destination point did not land inside a dynamic mask
        dst_static = np.zeros(len(p1_2d), dtype=bool)
        ib_idx = np.flatnonzero(in_bounds)
        if ib_idx.size > 0:
            ui = np.round(p1_2d[ib_idx, 0]).astype(int)
            vi = np.round(p1_2d[ib_idx, 1]).astype(int)
            dst_static[ib_idx] = curr_mask[vi, ui] > 0

        track_ok = (st_f.reshape(-1) == 1) & (st_b.reshape(-1) == 1) & (fb_err <= self.fb_err_thresh_px) & dst_static
        p0_2d = p0_2d[track_ok]
        p1_2d = p1_2d[track_ok]
        if len(p0_2d) < self.min_inliers:
            self._store(t_s, gray_s, depth_s, curr_mask)
            return YawEstimate(valid=False, dt=dt, total_tracks=len(p0_2d), reason="too_few_lk_tracks")

        d0, ok0 = sample_depth_m(self._prev_depth_m, p0_2d, min_depth_m=self.min_depth_m, max_depth_m=self.max_depth_m)
        d1, ok1 = sample_depth_m(depth_s, p1_2d, min_depth_m=self.min_depth_m, max_depth_m=self.max_depth_m)
        both_ok = ok0 & ok1
        p0_2d = p0_2d[both_ok]
        p1_2d = p1_2d[both_ok]
        d0 = d0[both_ok]
        d1 = d1[both_ok]
        if len(p0_2d) < self.min_inliers:
            self._store(t_s, gray_s, depth_s, curr_mask)
            return YawEstimate(valid=False, dt=dt, total_tracks=len(p0_2d), reason="too_few_depth_tracks")

        p0_base = backproject_to_base(p0_2d, d0, intr, self.r_base_opt)
        p1_base = backproject_to_base(p1_2d, d1, intr, self.r_base_opt)

        ok, dx, dy, d_yaw, inlier_mask, rmse = solve_planar_rigid_ransac(
            p0_base,
            p1_base,
            inlier_thresh_m=self.inlier_thresh_m,
            max_dz_m=self.max_dz_m,
            min_inliers=self.min_inliers,
        )
        self._store(t_s, gray_s, depth_s, curr_mask)

        if not ok:
            return YawEstimate(
                valid=False,
                dt=dt,
                inliers=int(inlier_mask.sum()),
                total_tracks=len(p0_2d),
                reason="ransac_failed",
                pts_prev_px=p0_2d,
                pts_curr_px=p1_2d,
                inlier_mask=inlier_mask,
            )

        wz = d_yaw / dt
        vx = dx / dt
        vy = dy / dt
        if abs(wz) > self.max_wz_rad_s or math.hypot(vx, vy) > self.max_v_m_s:
            return YawEstimate(
                valid=False,
                dt=dt,
                dx=dx,
                dy=dy,
                d_yaw=d_yaw,
                vx=vx,
                vy=vy,
                wz=wz,
                inliers=int(inlier_mask.sum()),
                total_tracks=len(p0_2d),
                rmse_m=rmse,
                reason="velocity_outlier",
                pts_prev_px=p0_2d,
                pts_curr_px=p1_2d,
                inlier_mask=inlier_mask,
            )

        return YawEstimate(
            valid=True,
            dx=dx,
            dy=dy,
            d_yaw=d_yaw,
            dt=dt,
            vx=vx,
            vy=vy,
            wz=wz,
            inliers=int(inlier_mask.sum()),
            total_tracks=len(p0_2d),
            rmse_m=rmse,
            reason="ok",
            pts_prev_px=p0_2d,
            pts_curr_px=p1_2d,
            inlier_mask=inlier_mask,
        )

    def _store(self, t_s: float, gray: np.ndarray, depth_m: np.ndarray, mask: np.ndarray) -> None:
        self._prev_t = t_s
        self._prev_gray = gray
        self._prev_depth_m = depth_m
        self._prev_mask = mask
