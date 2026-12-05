"""Unit tests for Phase 5 `clean_kitchen_table` mission planning and routing logic."""
from __future__ import annotations

from pathlib import Path

from household_perception.clean_table_mission import (
    MissionConfig,
    matches_mission_command,
    plan_delivery_stops,
    should_grab_second_object,
)
from household_perception.table_planner import TableObject, TablePlannerConfig

TABLE_DEMO_YAML = Path(__file__).resolve().parents[1] / "config" / "table_demo.yaml"


def _obj(cls: str, x: float, y: float, z: float = 0.78, score: float = 0.9) -> TableObject:
    cx = 320.0 - y * 400.0
    return TableObject(
        class_name=cls,
        score=score,
        bbox=(cx - 25.0, 200.0, cx + 25.0, 280.0),
        center_px=(cx, 240.0),
        mask_area_px=3500.0,
        position_base_m=(x, y, z),
    )


def test_mission_config_loads_from_table_demo_yaml():
    cfg = MissionConfig.from_yaml(TABLE_DEMO_YAML)
    assert cfg.home_poi == "home"
    assert cfg.table_poi == "kitchen_table"
    assert cfg.drop_pois == {"trash_bin": "trash_bin", "sink": "sink"}
    assert cfg.empty_confirm_scans == 2
    assert cfg.two_hand_carry is True
    assert cfg.search_strafe_max_steps == 4
    assert cfg.search_strafe_step_m == 0.18


def test_plan_delivery_stops_groups_and_orders_bin_before_sink():
    # Both hands holding cans -> single trash_bin stop with both arms
    stops = plan_delivery_stops({"right": "can", "left": "can"})
    assert len(stops) == 1
    assert stops[0].poi_name == "trash_bin"
    assert stops[0].drops == (("right", "can"), ("left", "can"))

    # Right holding cup (sink) + left holding can (trash_bin) -> trash_bin first, then sink
    stops2 = plan_delivery_stops({"right": "cup", "left": "can"})
    assert [(s.poi_name, s.drops) for s in stops2] == [
        ("trash_bin", (("left", "can"),)),
        ("sink", (("right", "cup"),)),
    ]


def test_two_hand_carry_only_stays_when_free_arm_has_trained_policy():
    pcfg = TablePlannerConfig()
    mcfg = MissionConfig(two_hand_carry=True, max_objects=5)

    # Right holds cup, only a can remains -> cans are right-arm-only, so left won't grab can -> deliver!
    cup = _obj("cup", 0.50, -0.15)
    can = _obj("can", 0.55, 0.18)
    objs_with_can = [cup, can]
    assert should_grab_second_object(
        last_scan_objects=objs_with_can,
        held={"right": "cup"},
        objects_cleaned=0,
        blacklist_xy=[],
        planner_cfg=pcfg,
        mission_cfg=mcfg,
        picked_target=cup,
    ) is False

    # Left holds cup, a can remains -> right arm HAS can policy -> stay for 2nd grasp!
    assert should_grab_second_object(
        last_scan_objects=objs_with_can,
        held={"left": "cup"},
        objects_cleaned=0,
        blacklist_xy=[],
        planner_cfg=pcfg,
        mission_cfg=mcfg,
        picked_target=cup,
    ) is True

    # Right holds can, bowl remains -> left arm HAS bowl policy -> stay for 2nd grasp!
    bowl = _obj("bowl", 0.55, 0.10)
    assert should_grab_second_object(
        last_scan_objects=[can, bowl],
        held={"right": "can"},
        objects_cleaned=0,
        blacklist_xy=[],
        planner_cfg=pcfg,
        mission_cfg=mcfg,
        picked_target=can,
    ) is True

    # When free left arm lacks a policy for the remaining bowl -> deliver immediately!
    pcfg_no_left_bowl = TablePlannerConfig(
        arm_policies={
            ("right", "can"): "~/outputs/can_right_v2",
            ("right", "cup"): "~/outputs/cup_right_v1",
            ("right", "bowl"): "~/outputs/bowl_right_v1",
            ("left", "can"): "~/outputs/can_left_v1",
        }
    )
    assert should_grab_second_object(
        last_scan_objects=[can, bowl],
        held={"right": "can"},
        objects_cleaned=0,
        blacklist_xy=[],
        planner_cfg=pcfg_no_left_bowl,
        mission_cfg=mcfg,
        picked_target=can,
    ) is False

    objs_only_bowl = [cup, bowl]
    assert should_grab_second_object(
        last_scan_objects=objs_only_bowl,
        held={"right": "cup"},
        objects_cleaned=0,
        blacklist_xy=[],
        planner_cfg=pcfg_no_left_bowl,
        mission_cfg=mcfg,
        picked_target=cup,
    ) is False

    # Single-hand mode -> always deliver immediately
    assert should_grab_second_object(
        last_scan_objects=objs_with_can,
        held={"right": "cup"},
        objects_cleaned=0,
        blacklist_xy=[],
        planner_cfg=pcfg,
        mission_cfg=MissionConfig(two_hand_carry=False, max_objects=5),
    ) is False

    # Respects max_objects cap (already at cap with 1 held object)
    assert should_grab_second_object(
        last_scan_objects=objs_with_can,
        held={"right": "cup"},
        objects_cleaned=4,
        blacklist_xy=[],
        planner_cfg=pcfg,
        mission_cfg=MissionConfig(two_hand_carry=True, max_objects=5),
    ) is False


def test_matches_mission_command():
    assert matches_mission_command("clean_kitchen_table")
    assert matches_mission_command("  Clean Kitchen Table ")
    assert matches_mission_command("clean-table")
    assert not matches_mission_command("go_to_bedroom")


def test_verify_target_removed_distinguishes_still_on_table_vs_lifted():
    from household_perception.clean_table_mission import verify_target_removed

    # 1. Object gone -> confirmed removed
    ok, _ = verify_target_removed([], expected_xyz_bf=(0.55, -0.15, 0.78), target_class="can")
    assert ok is True

    # 2. Same object still sitting at same 3D table spot -> false grasp caught!
    still_there = [_obj("can", 0.56, -0.13, z=0.79)]
    ok, msg = verify_target_removed(still_there, expected_xyz_bf=(0.55, -0.15, 0.78), target_class="can")
    assert ok is False
    assert "still detected" in msg

    # 3. Same class visible HIGHER UP (in carry pose, z=0.98) -> NOT confused with table spot!
    held_in_air = [_obj("can", 0.52, -0.15, z=0.98)]
    ok, _ = verify_target_removed(held_in_air, expected_xyz_bf=(0.55, -0.15, 0.78), target_class="can")
    assert ok is True

    # 4. Another can elsewhere on the table (>8 cm away) -> original target confirmed picked!
    other_can = [_obj("can", 0.55, 0.18, z=0.78)]
    ok, _ = verify_target_removed(other_can, expected_xyz_bf=(0.55, -0.15, 0.78), target_class="can")
    assert ok is True
