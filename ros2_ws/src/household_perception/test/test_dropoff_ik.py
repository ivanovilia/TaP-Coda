"""Unit tests for Phase 4 7-DOF SO-101 FK/IK solver and drop-off waypoint planner."""
from __future__ import annotations

from pathlib import Path

import pytest

from household_perception.so101_kinematics import (
    ArmKinematicsConfig,
    BODY_JOINTS,
    SO101Kinematics,
    plan_dropoff_waypoints,
)

URDF_PATH = (
    Path(__file__).resolve().parents[2]
    / "household_bot_description"
    / "VLA_Bot_FOR_URDF_V2"
    / "VLA_Bot_FOR_URDF_V2.urdf"
)

RIGHT_HOME = {
    "base_pan.pos": 34.8,
    "shoulder_pan.pos": -10.7,
    "shoulder_lift.pos": -103.6,
    "elbow_flex.pos": 21.9,
    "wrist_flex.pos": 102.5,
    "wrist_roll.pos": -3.5,
    "gripper.pos": 0.6,
}

RIGHT_CARRY_CAN = {
    "base_pan.pos": 34.8,
    "shoulder_pan.pos": -19.2,
    "shoulder_lift.pos": -64.8,
    "elbow_flex.pos": 19.3,
    "wrist_flex.pos": 48.0,
    "wrist_roll.pos": 98.0,
    "gripper.pos": 12.0,
}

LEFT_HOME = {
    "base_pan.pos": -33.6,
    "shoulder_pan.pos": -10.1,
    "shoulder_lift.pos": -104.4,
    "elbow_flex.pos": 27.7,
    "wrist_flex.pos": 99.8,
    "wrist_roll.pos": -0.4,
    "gripper.pos": 0.0,
}

LEFT_CARRY_CAN = {
    "base_pan.pos": -31.0,
    "shoulder_pan.pos": 0.3,
    "shoulder_lift.pos": -104.1,
    "elbow_flex.pos": 19.5,
    "wrist_flex.pos": 87.4,
    "wrist_roll.pos": -93.0,
    "gripper.pos": 14.5,
}


def test_urdf_matches_embedded_fallback():
    kin_fb = SO101Kinematics()
    assert URDF_PATH.is_file()
    kin_urdf = SO101Kinematics(ArmKinematicsConfig(urdf_path=str(URDF_PATH)))
    for arm, pose in (("right", RIGHT_CARRY_CAN), ("left", LEFT_CARRY_CAN)):
        fk1 = kin_fb.forward_kinematics(arm, pose)
        fk2 = kin_urdf.forward_kinematics(arm, pose)
        for a, b in zip(fk1.tip_xyz_bf, fk2.tip_xyz_bf):
            assert abs(a - b) < 1e-5


def test_fk_symmetry_and_real_grasp_pitch():
    kin = SO101Kinematics()
    # Mirrored pan pose should produce mirrored Y and similar X/Z
    # (both physical SO-101 arms are identical assemblies with -0.0183 m shoulder Y offset)
    fk_r = kin.forward_kinematics("right", [30.0, 10.0, -30.0, 15.0, 15.0])
    fk_l = kin.forward_kinematics("left", [-30.0, -10.0, -30.0, 15.0, 15.0])
    assert abs(fk_r.tip_xyz_bf[0] - fk_l.tip_xyz_bf[0]) < 0.03
    assert abs(fk_r.tip_xyz_bf[1] + fk_l.tip_xyz_bf[1]) < 0.04
    assert abs(fk_r.tip_xyz_bf[2] - fk_l.tip_xyz_bf[2]) < 0.002
    # Sum sh+el+wf = 0 => horizontal gripper
    assert abs(fk_r.pitch_deg) < 5.0
    assert abs(fk_l.pitch_deg) < 5.0


@pytest.mark.parametrize(
    "arm,target,pitch",
    [
        ("right", (0.58, -0.18, 0.72), 0.0),   # trash_bin hover right
        ("right", (0.54, -0.12, 0.92), 0.0),   # sink hover right
        ("right", (0.56, -0.15, 0.80), 0.0),   # sink lower right
        ("left", (0.58, 0.18, 0.72), 0.0),     # trash_bin hover left
        ("left", (0.54, 0.12, 0.92), 0.0),     # sink hover left
    ],
)
def test_ik_solves_dropoff_targets_within_limits(arm, target, pitch):
    kin = SO101Kinematics()
    seed = RIGHT_CARRY_CAN if arm == "right" else LEFT_CARRY_CAN
    res = kin.solve_ik(arm, target, seed_deg=seed, desired_pitch_deg=pitch)
    assert res.success, res.reason
    assert res.pos_error_m < 0.008
    assert res.pitch_error_deg < 6.0
    lims = kin.cfg.limits_deg[arm]
    for j in BODY_JOINTS:
        lo, hi = lims[j]
        assert lo <= res.joints_deg[j] <= hi


def test_plan_dropoff_can_to_trash_bin():
    kin = SO101Kinematics()
    wps, info = plan_dropoff_waypoints(
        kin,
        arm="right",
        object_class="can",
        receptacle_rim_xyz_bf=(0.56, -0.18, 0.58),
        carry_pose=RIGHT_CARRY_CAN,
        home_pose=RIGHT_HOME,
    )
    assert info["ok"] is True
    names = [w.name for w in wps]
    assert names == ["hover_above_rim", "drop_object", "return_home"]
    # Carry move keeps vertical and holds squeeze; drop opens gripper; home uses empty fast speed
    assert wps[0].speed_mode == "carry" and wps[0].keep_vertical is True
    assert wps[0].pose["gripper.pos"] == pytest.approx(12.0)
    assert wps[1].pose["gripper.pos"] == pytest.approx(60.0)
    assert wps[2].speed_mode == "empty"
    # wrist_roll stayed locked to carry pose
    assert wps[0].pose["wrist_roll.pos"] == pytest.approx(RIGHT_CARRY_CAN["wrist_roll.pos"])


def test_plan_dropoff_cup_and_bowl_gentle_sink_place():
    kin = SO101Kinematics()
    wps, info = plan_dropoff_waypoints(
        kin,
        arm="right",
        object_class="bowl",
        receptacle_rim_xyz_bf=(0.55, -0.16, 0.80),
        carry_pose=RIGHT_CARRY_CAN,
        home_pose=RIGHT_HOME,
    )
    assert info["ok"] is True
    names = [w.name for w in wps]
    assert names == ["hover_above_rim", "lower_into_sink", "release_object", "retract_clear", "return_home"]
    # Retract height must be strictly higher than release height
    assert info["hover_xyz_bf"][2] > info["release_xyz_bf"][2] + 0.05
    assert wps[1].pose["gripper.pos"] == pytest.approx(12.0)
    assert wps[2].pose["gripper.pos"] == pytest.approx(60.0)
    assert wps[3].pose["gripper.pos"] == pytest.approx(60.0)
    assert wps[3].speed_mode == "empty"
    assert wps[4].speed_mode == "empty"


def test_ik_rejects_unreachable_target():
    kin = SO101Kinematics()
    wps, info = plan_dropoff_waypoints(
        kin,
        arm="right",
        object_class="can",
        receptacle_rim_xyz_bf=(1.40, -0.20, 0.60),
        carry_pose=RIGHT_CARRY_CAN,
        home_pose=RIGHT_HOME,
    )
    assert info["ok"] is False
    assert wps == []


def test_project_receptacle_rim_ignores_dark_interior_and_wall():
    import numpy as np
    from household_perception.postprocess import Detection, project_receptacle_rim_to_3d

    h, w = 480, 640
    depth = np.full((h, w), 3.0, dtype=np.float32)  # background wall at 3.0 m
    mask = np.zeros((h, w), dtype=bool)
    mask[180:400, 260:380] = True
    # Top rim (rows 180..235): real rim at 0.60 m, with dark hollow interior zeros + a few wall leaks
    depth[180:235, 260:380] = 0.60
    depth[190:230, 290:350] = 0.0   # dark hollow opening (no depth)
    depth[180:185, 260:275] = 3.0   # wall leak at corner
    # Lower front wall of bin closer at 0.52 m (should NOT bias the top rim)
    depth[235:400, 260:380] = 0.52

    det = Detection(class_id=3, class_name="trash_bin", score=0.88, x1=260.0, y1=180.0, x2=380.0, y2=400.0, mask=mask)
    pt = project_receptacle_rim_to_3d(det, depth, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    assert pt is not None
    x_cam, y_cam, z_cam = pt
    assert z_cam == pytest.approx(0.60, abs=0.02)
    # y_cam should be near top rim (v ~ 205 -> negative y_cam), not bbox center (v=290 -> positive)
    assert y_cam < -0.02
    assert abs(x_cam) < 0.03


def test_dropoff_planner_aggregates_and_plans_strafe():
    from household_perception.dropoff_planner import (
        DropoffConfig,
        estimate_receptacle_from_frames,
        plan_receptacle_alignment,
    )

    frames = [
        {"detections": [{"class_name": "trash_bin", "score": 0.85, "rim_base_m": [0.50, 0.06, 0.55]}]},
        {"detections": [{"class_name": "trash_bin", "score": 0.90, "rim_base_m": [0.52, 0.04, 0.56]}]},
        {"detections": [{"class_name": "trash_bin", "score": 0.80, "rim_base_m": [0.51, 0.05, 0.55]}]},
    ]
    cfg = DropoffConfig()
    est = estimate_receptacle_from_frames(frames, "trash_bin", cfg)
    assert est is not None
    assert est.votes == 3
    assert est.used_rim_depth is True
    assert est.drop_xyz_bf[0] == pytest.approx(0.51 + cfg.bin_inward_x_m, abs=1e-3)

    # Right arm sweet spot is -0.16; bin is at y=+0.05 -> strafe left by +0.21 m so y'=-0.16
    plan = plan_receptacle_alignment(est, arm="right", object_class="can", cfg=cfg)
    assert plan.ok is True
    assert plan.strafe_dy_m == pytest.approx(0.21, abs=1e-3)
    assert plan.target_after_strafe_xyz_bf[1] == pytest.approx(-0.16, abs=1e-3)


def test_dropoff_config_uses_sink_only_conf_047():
    from household_perception.dropoff_planner import DropoffConfig

    cfg_path = Path(__file__).resolve().parents[1] / "config" / "table_demo.yaml"
    cfg = DropoffConfig.from_yaml(cfg_path)
    assert cfg.sink_conf_threshold == pytest.approx(0.47)
    assert cfg.bin_conf_threshold is None

