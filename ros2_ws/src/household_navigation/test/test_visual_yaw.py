"""Hardware-free unit tests for RGB-D visual yaw estimation and YOLO dynamic masking."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from household_navigation.visual_yaw_core import (
    CameraIntrinsics,
    VisualYawEstimator,
    build_static_mask,
    optical_to_base_rotation,
    solve_planar_rigid_ransac,
)


def _render_synthetic_rgbd(
    *,
    intr: CameraIntrinsics,
    r_base_opt: np.ndarray,
    robot_dx: float,
    robot_dy: float,
    robot_dyaw: float,
    world_landmarks: np.ndarray,
    world_colors: np.ndarray,
    moving_box_xyxy: tuple[int, int, int, int] | None = None,
    moving_shift_u: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a crisp textured synthetic RGB-D view of static 3D landmarks from a posed robot.

    Robot pose relative to initial frame is (robot_dx, robot_dy, robot_dyaw) in base_footprint.
    """
    h, w = intr.height, intr.width
    gray = np.full((h, w), 120, dtype=np.uint8)
    depth = np.zeros((h, w), dtype=np.float32)

    c, s = math.cos(-robot_dyaw), math.sin(-robot_dyaw)
    rz_inv = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Transform static world point into current robot base frame: p_curr = R(-dyaw) @ (p_w - t)
    shifted = world_landmarks - np.array([robot_dx, robot_dy, 0.0], dtype=np.float64)
    pts_base = shifted @ rz_inv.T
    # Transform from base frame to optical frame: p_opt = R_base_opt^T @ p_base
    pts_opt = pts_base @ r_base_opt

    # Draw far-to-near so nearer features occlude farther ones
    order = np.argsort(-pts_opt[:, 2])
    for idx in order:
        x, y, z = pts_opt[idx]
        if z < 0.4 or z > 7.0:
            continue
        u = int(round(intr.fx * x / z + intr.cx))
        v = int(round(intr.fy * y / z + intr.cy))
        if 8 <= u < w - 8 and 8 <= v < h - 8:
            col = int(world_colors[idx])
            # Draw high-contrast checkerboard corner patch so Shi-Tomasi + LK lock tightly
            cv2.rectangle(gray, (u - 5, v - 5), (u, v), col, -1)
            cv2.rectangle(gray, (u, v), (u + 5, v + 5), col, -1)
            cv2.rectangle(gray, (u, v - 5), (u + 5, v), 255 - col, -1)
            cv2.rectangle(gray, (u - 5, v), (u, v + 5), 255 - col, -1)
            depth[v - 6 : v + 7, u - 6 : u + 7] = float(z)

    if moving_box_xyxy is not None:
        x1, y1, x2, y2 = moving_box_xyxy
        x1s = max(0, x1 + moving_shift_u)
        x2s = min(w, x2 + moving_shift_u)
        if x2s > x1s and y2 > y1:
            # Textured moving "person" at 1.4 m depth
            for yy in range(y1, y2 - 12, 16):
                for xx in range(x1s, x2s - 12, 16):
                    cv2.rectangle(gray, (xx, yy), (xx + 7, yy + 7), 20, -1)
                    cv2.rectangle(gray, (xx + 7, yy + 7), (xx + 14, yy + 14), 240, -1)
            depth[y1:y2, x1s:x2s] = 1.4

    return gray, depth


def _make_room_landmarks(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Static 3D textured landmarks distributed in front and below the top-mounted camera."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(1.3, 4.2, size=320)
    ys = rng.uniform(-2.5, 2.5, size=320)
    zs = rng.uniform(-3.6, 0.4, size=320)
    pts = np.stack([xs, ys, zs], axis=1)
    cols = rng.integers(15, 70, size=320)
    return pts, cols


def test_pure_yaw_at_45deg_downward_camera_pitch() -> None:
    """Downward-tilted top camera (pitch=45 deg) must still recover exact robot yaw."""
    intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    r_base_opt = optical_to_base_rotation(roll_deg=0.0, pitch_deg=45.0, yaw_deg=0.0)
    pts, cols = _make_room_landmarks(1)

    est = VisualYawEstimator(r_base_opt=r_base_opt, scale=1.0, bottom_mask_ratio=0.15, min_inliers=12)
    g0, d0 = _render_synthetic_rgbd(
        intr=intr, r_base_opt=r_base_opt, robot_dx=0.0, robot_dy=0.0, robot_dyaw=0.0,
        world_landmarks=pts, world_colors=cols,
    )
    true_dyaw = math.radians(1.5)  # +1.5 deg CCW turn (~0.52 rad/s over 50 ms)
    g1, d1 = _render_synthetic_rgbd(
        intr=intr, r_base_opt=r_base_opt, robot_dx=0.0, robot_dy=0.0, robot_dyaw=true_dyaw,
        world_landmarks=pts, world_colors=cols,
    )

    assert not est.update(t_s=1.00, gray_or_bgr=g0, depth_m=d0, intrinsics=intr).valid
    res = est.update(t_s=1.05, gray_or_bgr=g1, depth_m=d1, intrinsics=intr)
    assert res.valid, f"Expected valid estimate, got reason={res.reason} inliers={res.inliers}"
    assert math.degrees(abs(res.d_yaw - true_dyaw)) < 0.25
    assert abs(res.dx) < 0.02
    assert abs(res.dy) < 0.02


def test_pure_swerve_strafe_does_not_produce_false_yaw() -> None:
    """Sideways swerve motion must NOT be confused with yaw rotation."""
    intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    r_base_opt = optical_to_base_rotation(roll_deg=0.0, pitch_deg=35.0, yaw_deg=0.0)
    pts, cols = _make_room_landmarks(2)

    est = VisualYawEstimator(r_base_opt=r_base_opt, scale=1.0, bottom_mask_ratio=0.15, min_inliers=12)
    g0, d0 = _render_synthetic_rgbd(
        intr=intr, r_base_opt=r_base_opt, robot_dx=0.0, robot_dy=0.0, robot_dyaw=0.0,
        world_landmarks=pts, world_colors=cols,
    )
    g1, d1 = _render_synthetic_rgbd(
        intr=intr, r_base_opt=r_base_opt, robot_dx=0.0, robot_dy=0.06, robot_dyaw=0.0,
        world_landmarks=pts, world_colors=cols,
    )

    est.update(t_s=2.00, gray_or_bgr=g0, depth_m=d0, intrinsics=intr)
    res = est.update(t_s=2.05, gray_or_bgr=g1, depth_m=d1, intrinsics=intr)
    assert res.valid, f"Expected valid estimate, got reason={res.reason}"
    assert math.degrees(abs(res.d_yaw)) < 0.25
    assert abs(res.dy - 0.06) < 0.015


def test_combined_strafe_forward_and_yaw() -> None:
    intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    r_base_opt = optical_to_base_rotation(roll_deg=0.0, pitch_deg=30.0, yaw_deg=0.0)
    pts, cols = _make_room_landmarks(3)

    est = VisualYawEstimator(r_base_opt=r_base_opt, scale=1.0, bottom_mask_ratio=0.15, min_inliers=12)
    g0, d0 = _render_synthetic_rgbd(
        intr=intr, r_base_opt=r_base_opt, robot_dx=0.0, robot_dy=0.0, robot_dyaw=0.0,
        world_landmarks=pts, world_colors=cols,
    )
    true_dyaw = math.radians(-1.5)
    g1, d1 = _render_synthetic_rgbd(
        intr=intr, r_base_opt=r_base_opt, robot_dx=0.03, robot_dy=-0.02, robot_dyaw=true_dyaw,
        world_landmarks=pts, world_colors=cols,
    )

    est.update(t_s=3.00, gray_or_bgr=g0, depth_m=d0, intrinsics=intr)
    res = est.update(t_s=3.05, gray_or_bgr=g1, depth_m=d1, intrinsics=intr)
    assert res.valid, f"Expected valid estimate, got reason={res.reason}"
    assert math.degrees(abs(res.d_yaw - true_dyaw)) < 0.25
    assert abs(res.dx - 0.03) < 0.015
    assert abs(res.dy - (-0.02)) < 0.015


def test_yolo_dynamic_mask_blocks_walking_person_corruption() -> None:
    """A large textured person walking across a stationary robot must be ignored when YOLO masks them."""
    intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    r_base_opt = optical_to_base_rotation(roll_deg=0.0, pitch_deg=30.0, yaw_deg=0.0)
    pts, cols = _make_room_landmarks(4)

    person_box_0 = (180, 40, 440, 380)
    person_box_1 = (194, 40, 454, 380)
    g0, d0 = _render_synthetic_rgbd(
        intr=intr, r_base_opt=r_base_opt, robot_dx=0.0, robot_dy=0.0, robot_dyaw=0.0,
        world_landmarks=pts, world_colors=cols, moving_box_xyxy=person_box_0, moving_shift_u=0,
    )
    g1, d1 = _render_synthetic_rgbd(
        intr=intr, r_base_opt=r_base_opt, robot_dx=0.0, robot_dy=0.0, robot_dyaw=0.0,
        world_landmarks=pts, world_colors=cols, moving_box_xyxy=person_box_0, moving_shift_u=14,
    )

    est = VisualYawEstimator(r_base_opt=r_base_opt, scale=1.0, bottom_mask_ratio=0.15, min_inliers=10)
    est.update(t_s=4.00, gray_or_bgr=g0, depth_m=d0, intrinsics=intr, dynamic_boxes_xyxy=[person_box_0])
    res = est.update(t_s=4.05, gray_or_bgr=g1, depth_m=d1, intrinsics=intr, dynamic_boxes_xyxy=[person_box_1])
    assert res.valid, f"Expected static background around masked person to remain valid, got {res.reason}"
    assert math.degrees(abs(res.d_yaw)) < 0.25


def test_full_occlusion_or_blank_wall_returns_invalid() -> None:
    intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    r_base_opt = optical_to_base_rotation(0.0, 35.0, 0.0)
    est = VisualYawEstimator(r_base_opt=r_base_opt, scale=0.5)

    blank = np.full((480, 640), 128, dtype=np.uint8)
    depth = np.full((480, 640), 2.0, dtype=np.float32)
    est.update(t_s=0.0, gray_or_bgr=blank, depth_m=depth, intrinsics=intr)
    res_blank = est.update(t_s=0.05, gray_or_bgr=blank, depth_m=depth, intrinsics=intr)
    assert not res_blank.valid
    assert res_blank.reason == "too_few_features"

    # Full-frame dynamic mask (person standing right in front of camera)
    est.reset()
    full_box = [(0, 0, 640, 480)]
    est.update(t_s=1.0, gray_or_bgr=blank, depth_m=depth, intrinsics=intr, dynamic_boxes_xyxy=full_box)
    res_occ = est.update(t_s=1.05, gray_or_bgr=blank, depth_m=depth, intrinsics=intr, dynamic_boxes_xyxy=full_box)
    assert not res_occ.valid
    assert res_occ.reason == "occluded_by_dynamic_mask"


def test_ransac_rejects_moving_outliers() -> None:
    rng = np.random.default_rng(11)
    p1 = np.column_stack([rng.uniform(1.0, 4.0, 50), rng.uniform(-2.0, 2.0, 50), rng.uniform(-0.5, 0.5, 50)])
    dyaw = math.radians(3.0)
    c, s = math.cos(dyaw), math.sin(dyaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    p0 = p1 @ R.T + np.array([0.05, -0.02, 0.0])
    # Corrupt 30% of points with wild motion
    p0[:15, 1] += 0.6
    ok, dx, dy, yaw, mask, rmse = solve_planar_rigid_ransac(p0, p1, min_inliers=20)
    assert ok
    assert int(mask.sum()) == 35
    assert abs(dx - 0.05) < 1e-4
    assert abs(dy - (-0.02)) < 1e-4
    assert abs(yaw - dyaw) < 1e-4
    assert rmse < 1e-4


def test_build_static_mask_excludes_bottom_and_padded_boxes() -> None:
    m = build_static_mask(100, 200, bottom_mask_ratio=0.2, dynamic_boxes_xyxy=[(40, 20, 80, 50)], bbox_pad_px=5)
    assert m[90, 10] == 0   # bottom 20%
    assert m[10, 10] == 255 # static background
    assert m[16, 36] == 0   # inside 5px padded box
    assert m[35, 60] == 0   # inside box
