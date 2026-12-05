import pytest

from household_perception.table_planner import (
    TableObject,
    TablePlannerConfig,
    aggregate_frames,
    mark_occlusions,
    parse_detections_payload,
    select_next_target,
)


def _obj(cls, x, y, z=0.78, bbox=(280, 220, 340, 320), area=4000.0, score=0.90):
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    return TableObject(
        class_name=cls,
        score=score,
        bbox=bbox,
        center_px=(cx, cy),
        mask_area_px=area,
        position_base_m=(x, y, z),
    )


def test_selects_nearest_unoccluded_object_and_assigns_arm_by_side():
    cfg = TablePlannerConfig()
    # Closer cup on the left (+y), further bowl on the right (-y) -> left arm for cup
    cup_left = _obj("cup", x=0.58, y=+0.07, bbox=(180, 240, 230, 330), area=3200)
    bowl_far = _obj("bowl", x=0.82, y=-0.12, bbox=(380, 200, 480, 290), area=7500)
    plan = select_next_target([bowl_far, cup_left], cfg=cfg)
    assert plan is not None
    assert plan.target.class_name == "cup"
    assert plan.arm == "left"
    assert plan.policy_path == "~/outputs/cup_left_v1"
    assert plan.carry_pose == "TRANSPORT_CUP"
    assert plan.drop_poi == "sink"
    assert plan.total_table_objects == 2
    # y=+0.07 is within 4 cm deadband of left sweet spot (+0.05) and >= 0.01 m left
    assert plan.strafe_dy_m == 0.0

    # Can on the left (+y) MUST still use the right arm (can is right-arm-only)
    can_left = _obj("can", x=0.58, y=+0.18, bbox=(180, 240, 230, 330), area=3200)
    can_plan = select_next_target([can_left], cfg=cfg)
    assert can_plan is not None
    assert can_plan.arm == "right"
    assert can_plan.policy_path == "~/outputs/can_right_v2"
    assert can_plan.drop_poi == "trash_bin"
    # +0.18 -> right sweet spot -0.05 requires +0.23 m left strafe
    assert can_plan.strafe_dy_m == pytest.approx(+0.23, abs=1e-3)


def test_occlusion_prefers_front_blocker_over_larger_rear_object():
    cfg = TablePlannerConfig()
    # Small can directly in front of larger cup (overlapping horizontally)
    front_can = _obj("can", x=0.55, y=-0.15, bbox=(350, 260, 410, 350), area=3000)
    rear_cup = _obj("cup", x=0.72, y=-0.16, bbox=(345, 210, 425, 310), area=5500)
    marked = mark_occlusions([front_can, rear_cup], cfg)
    assert not marked[0].occluded
    assert marked[1].occluded

    plan = select_next_target([rear_cup, front_can], cfg=cfg)
    assert plan is not None
    assert plan.target.class_name == "can"
    assert plan.arm == "right"


def test_cup_on_left_assigns_left_arm_when_both_arms_trained():
    cfg = TablePlannerConfig()
    cup = _obj("cup", x=0.62, y=+0.10, bbox=(240, 230, 300, 320), area=4200)
    plan = select_next_target([cup], cfg=cfg)
    assert plan is not None
    assert plan.arm == "left"
    assert plan.policy_path == "~/outputs/cup_left_v1"
    assert plan.carry_pose == "TRANSPORT_CUP"
    assert plan.drop_poi == "sink"
    # To shift object from +0.10 to left sweet spot +0.05, robot strafes LEFT (+0.05 m)
    assert plan.strafe_dy_m == pytest.approx(+0.05, abs=1e-3)


def test_cup_on_left_assigns_only_trained_right_arm_and_computes_strafe():
    cfg = TablePlannerConfig(arm_policies={("right", "cup"): "~/outputs/cup_right_v1"})
    # Cup currently sits at y=+0.10 m (slightly left), only right arm has cup policy (sweet spot -0.05 m)
    cup = _obj("cup", x=0.62, y=+0.10, bbox=(240, 230, 300, 320), area=4200)
    plan = select_next_target([cup], cfg=cfg)
    assert plan is not None
    assert plan.arm == "right"
    assert plan.policy_path == "~/outputs/cup_right_v1"
    assert plan.carry_pose == "TRANSPORT_CUP"
    assert plan.drop_poi == "sink"
    # To shift object from +0.10 to -0.05 in base frame, robot must strafe LEFT (+0.15 m)
    assert plan.strafe_dy_m == pytest.approx(+0.15, abs=1e-3)


def test_two_hand_carry_uses_remaining_free_arm():
    cfg = TablePlannerConfig()
    cup = _obj("cup", x=0.60, y=-0.14, bbox=(360, 240, 410, 330))
    plan = select_next_target([cup], held_arms={"right": "can", "left": None}, cfg=cfg)
    assert plan is not None
    assert plan.arm == "left"
    assert plan.policy_path == "~/outputs/cup_left_v1"
    # Robot must strafe RIGHT (-0.19 m) to bring y=-0.14 to left sweet spot +0.05
    assert plan.strafe_dy_m == pytest.approx(-0.19, abs=1e-3)

    # Can is right-arm-only, so if right arm is already occupied, left arm will NOT grab a can
    can = _obj("can", x=0.60, y=+0.14, bbox=(180, 240, 230, 330))
    assert select_next_target([can], held_arms={"right": "cup", "left": None}, cfg=cfg) is None


def test_blacklist_and_floor_objects_are_skipped():
    cfg = TablePlannerConfig()
    floor_bin = _obj("trash_bin", x=0.70, y=0.0, z=0.20)
    failed_can = _obj("can", x=0.60, y=-0.15, z=0.78)
    ok_bowl = _obj("bowl", x=0.68, y=-0.18, z=0.78)
    plan = select_next_target([floor_bin, failed_can, ok_bowl], blacklist_xy=[(0.61, -0.14)], cfg=cfg)
    assert plan is not None
    assert plan.target.class_name == "bowl"
    assert plan.carry_pose == "TRANSPORT_BOWL"


def test_aggregate_frames_drops_single_frame_flicker():
    cfg = TablePlannerConfig(min_frame_votes=2)
    f1 = [_obj("can", x=0.60, y=-0.15, score=0.88), _obj("cup", x=0.90, y=0.20, score=0.76)]
    f2 = [_obj("can", x=0.61, y=-0.14, score=0.92)]
    f3 = [_obj("can", x=0.59, y=-0.16, score=0.90)]
    merged = aggregate_frames([f1, f2, f3], cfg)
    assert len(merged) == 1
    assert merged[0].class_name == "can"
    assert merged[0].position_base_m[0] == pytest.approx(0.60, abs=0.01)


def test_parse_detections_payload_reads_base_position():
    payload = {
        "image_size": [640, 480],
        "detections": [
            {
                "class_name": "can",
                "score": 0.91,
                "bbox": [300, 200, 350, 310],
                "center_px": [325, 255],
                "mask_area_px": 3900,
                "position_base_m": [0.62, -0.14, 0.78],
            }
        ],
    }
    objs, sz = parse_detections_payload(payload)
    assert sz == (640, 480)
    assert len(objs) == 1
    assert objs[0].position_base_m == pytest.approx((0.62, -0.14, 0.78))


def test_asymmetric_right_strafe_cap():
    cfg = TablePlannerConfig(
        arm_policies={("right", "cup"): "~/outputs/cup_right_v1"},
        max_strafe_left_m=0.45,
        max_strafe_right_m=0.15,
    )
    # Cup far on right (y=-0.44): wants -0.28 m right strafe, must clamp to -0.15 m
    cup_far_right = _obj("cup", x=0.58, y=-0.44, bbox=(480, 220, 540, 320))
    plan = select_next_target([cup_far_right], cfg=cfg)
    assert plan is not None
    assert plan.arm == "right"
    assert plan.strafe_dy_m == pytest.approx(-0.15)

    # Cup far on left (y=+0.20): wants +0.25 m left strafe, allowed up to +0.45 m
    cup_left = _obj("cup", x=0.58, y=0.20, bbox=(180, 220, 240, 320))
    plan2 = select_next_target([cup_left], cfg=cfg)
    assert plan2 is not None
    assert plan2.arm == "right"
    assert plan2.strafe_dy_m == pytest.approx(0.25)


def test_strafe_enforces_object_is_on_chosen_arm_side():
    cfg = TablePlannerConfig(
        max_strafe_left_m=0.45,
        max_strafe_right_m=0.15,
        min_arm_side_y_m=0.01,
    )
    # 1. Right arm busy; cup sits at y=-0.15 m. Left arm can strafe right at most 0.15 m -> y_after=0.00 m
    #    (< 1 cm onto left side!), so left arm MUST reject it instead of reaching across.
    cup_right = _obj("cup", x=0.58, y=-0.15, bbox=(360, 220, 420, 320))
    assert select_next_target([cup_right], held_arms={"right": "can", "left": None}, cfg=cfg) is None

    # 2. Cup at y=-0.14 m with right arm busy -> left strafes -0.15 m right -> y_after=+0.01 m (1 cm left OK!)
    cup_mid_right = _obj("cup", x=0.58, y=-0.14, bbox=(330, 220, 390, 320))
    plan_left = select_next_target([cup_mid_right], held_arms={"right": "can", "left": None}, cfg=cfg)
    assert plan_left is not None
    assert plan_left.arm == "left"
    assert plan_left.strafe_dy_m == pytest.approx(-0.15)
    assert cup_mid_right.position_base_m[1] - plan_left.strafe_dy_m >= 0.01 - 1e-6

    # 3. Can far on the left (y=+0.45 m, right-arm-only): max +0.45 m left strafe leaves y_after=0.00 m
    #    (< 1 cm on right side) -> rejected so SEARCH_STRAFE shifts left first!
    can_far_left = _obj("can", x=0.58, y=+0.45, bbox=(120, 220, 180, 320))
    assert select_next_target([can_far_left], cfg=cfg) is None

    # 4. Can at y=+0.44 m -> +0.45 m left strafe puts it at y_after=-0.01 m (1 cm right -> OK!)
    can_reachable = _obj("can", x=0.58, y=+0.44, bbox=(140, 220, 200, 320))
    plan_right = select_next_target([can_reachable], cfg=cfg)
    assert plan_right is not None
    assert plan_right.arm == "right"
    assert plan_right.strafe_dy_m == pytest.approx(+0.45)
    assert can_reachable.position_base_m[1] - plan_right.strafe_dy_m <= -0.01 + 1e-6
