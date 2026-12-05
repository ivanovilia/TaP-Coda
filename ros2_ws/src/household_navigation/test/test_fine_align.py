import math
from pathlib import Path

import pytest

from household_navigation import locations
from household_navigation.fine_align import (
    FineDockConfig,
    FineDockController,
    FootprintBox,
    StrafeConfig,
    StrafeController,
    check_scan_clearance,
)


def _make_scan(points_xy, n_rays=360):
    angle_min = -math.pi
    angle_inc = 2.0 * math.pi / n_rays
    ranges = [float("inf")] * n_rays
    for px, py in points_xy:
        ang = math.atan2(py, px)
        idx = int(round((ang - angle_min) / angle_inc)) % n_rays
        ranges[idx] = min(ranges[idx], math.hypot(px, py))
    return ranges, angle_min, angle_inc


def test_locations_per_poi_tolerances_roundtrip(tmp_path: Path):
    p = tmp_path / "locations.yaml"
    locs = {
        "home": locations.Location("home", 0.0, 0.0, 0.0),
        "kitchen_table": locations.Location(
            "kitchen_table", 1.5, -0.4, math.radians(90.0), type="table", xy_tol=0.04, yaw_tol_deg=2.5
        ),
    }
    locations.save(p, locs)
    loaded = locations.load(p)
    assert loaded["home"].xy_tol is None
    assert loaded["home"].yaw_tol_deg is None
    assert not loaded["home"].needs_fine_dock
    assert loaded["kitchen_table"].xy_tol == pytest.approx(0.04)
    assert loaded["kitchen_table"].yaw_tol_deg == pytest.approx(2.5)
    assert loaded["kitchen_table"].needs_fine_dock


def test_fine_dock_converges_in_simulation():
    cfg = FineDockConfig(xy_tol=0.03, yaw_tol_deg=2.0, settle_ticks=3, max_correction_m=0.60)
    ctrl = FineDockController(goal_x=2.0, goal_y=1.0, goal_yaw=math.radians(90.0), cfg=cfg)
    x, y, yaw = 1.82, 0.88, math.radians(55.0)
    dt = 0.05
    step = None
    for _ in range(400):
        step = ctrl.step(x, y, yaw)
        assert not step.aborted
        if step.done:
            break
        # Integrate holonomic body velocity into world frame
        c, s = math.cos(yaw), math.sin(yaw)
        x += (c * step.vx - s * step.vy) * dt
        y += (s * step.vx + c * step.vy) * dt
        yaw += step.wz * dt
    assert step is not None and step.done
    assert math.hypot(x - 2.0, y - 1.0) <= 0.03
    assert abs(math.degrees(math.remainder(yaw - math.radians(90.0), 2 * math.pi))) <= 2.0


def test_fine_dock_refuses_too_far():
    ctrl = FineDockController(0.0, 0.0, 0.0, FineDockConfig(max_correction_m=0.50))
    step = ctrl.step(0.80, 0.0, 0.0)
    assert step.aborted
    assert step.vx == 0.0 and step.vy == 0.0 and step.wz == 0.0


def test_fine_dock_yaw_first_when_large_angle():
    ctrl = FineDockController(0.10, 0.0, math.radians(45.0), FineDockConfig(yaw_first_deg=20.0))
    step = ctrl.step(0.0, 0.0, 0.0)
    assert step.reason == "yaw_first"
    assert step.vx == 0.0 and step.vy == 0.0 and step.wz > 0.0


def test_strafe_moves_purely_laterally_in_rotated_frame():
    # Robot facing +90 deg (+Y world), strafe +0.20 m left -> moves -0.20 m in world X
    ctrl = StrafeController(start_x=1.0, start_y=2.0, start_yaw=math.radians(90.0), dy_m=0.20)
    assert ctrl.goal_x == pytest.approx(0.8, abs=1e-6)
    assert ctrl.goal_y == pytest.approx(2.0, abs=1e-6)
    x, y, yaw = 1.0, 2.0, math.radians(90.0)
    dt = 0.05
    step = None
    for _ in range(300):
        step = ctrl.step(x, y, yaw)
        if step.done:
            break
        c, s = math.cos(yaw), math.sin(yaw)
        x += (c * step.vx - s * step.vy) * dt
        y += (s * step.vx + c * step.vy) * dt
        yaw += step.wz * dt
    assert step is not None and step.done
    assert x == pytest.approx(0.8, abs=0.025)
    assert y == pytest.approx(2.0, abs=0.025)


def test_strafe_rejects_excessive_distance():
    with pytest.raises(ValueError):
        StrafeController(0.0, 0.0, 0.0, dy_m=0.80, cfg=StrafeConfig(max_strafe_m=0.45))


def test_scan_clearance_table_in_front_allows_lateral_strafe():
    # Table edge 5 cm in front of chassis (x=0.47 m, y in [-0.15..0.15])
    pts = [(0.47, y * 0.03) for y in range(-5, 6)]
    ranges, a0, ainc = _make_scan(pts)

    # Moving forward into table MUST be blocked
    fwd = check_scan_clearance(ranges, a0, ainc, vx=0.05, vy=0.0, min_clearance_m=0.10)
    assert fwd.blocked
    assert "front" in fwd.reason

    # Strafing left or right along the table MUST be allowed
    left = check_scan_clearance(ranges, a0, ainc, vx=0.0, vy=0.05, min_clearance_m=0.10)
    right = check_scan_clearance(ranges, a0, ainc, vx=0.0, vy=-0.05, min_clearance_m=0.10)
    assert not left.blocked
    assert not right.blocked


def test_scan_clearance_side_chair_blocks_into_not_away():
    # Chair leg 6 cm to the left of chassis (y = 0.21 + 0.06 = 0.27 m, x in [0.05..0.25])
    pts = [(0.05 + 0.04 * i, 0.27) for i in range(6)]
    ranges, a0, ainc = _make_scan(pts)

    into = check_scan_clearance(ranges, a0, ainc, vx=0.0, vy=0.05, min_clearance_m=0.10)
    away = check_scan_clearance(ranges, a0, ainc, vx=0.0, vy=-0.05, min_clearance_m=0.10)
    assert into.blocked
    assert "left" in into.reason
    assert not away.blocked


def test_backup_from_table_dx_negative_ignores_front_table_and_guards_rear():
    # Table 4 cm in front of chassis (front_x=0.42 -> x=0.46)
    front_pts = [(0.46, y * 0.03) for y in range(-5, 6)]
    ranges, a0, ainc = _make_scan(front_pts)
    back_clear = check_scan_clearance(ranges, a0, ainc, vx=-0.06, vy=0.0, min_clearance_m=0.10)
    assert not back_clear.blocked

    # Obstacle 5 cm behind rear bumper (rear_x=-0.20 -> x=-0.25) MUST block backing up
    rear_pts = [(-0.25, y * 0.03) for y in range(-4, 5)]
    ranges_r, a0_r, ainc_r = _make_scan(rear_pts)
    back_blocked = check_scan_clearance(ranges_r, a0_r, ainc_r, vx=-0.06, vy=0.0, min_clearance_m=0.10)
    assert back_blocked.blocked
    assert "rear" in back_blocked.reason

    # StrafeController with dx_m=-0.10 moves 10 cm straight back in robot frame (facing +Y -> -0.10 in world Y)
    ctrl = StrafeController(start_x=1.0, start_y=2.0, start_yaw=math.radians(90.0), dy_m=0.0, dx_m=-0.10)
    assert ctrl.goal_x == pytest.approx(1.0, abs=1e-6)
    assert ctrl.goal_y == pytest.approx(1.9, abs=1e-6)
