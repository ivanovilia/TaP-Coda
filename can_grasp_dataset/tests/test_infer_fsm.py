"""Hardware-free unit tests for InferenceFSM and VerticalMoveTo."""

from __future__ import annotations

import unittest

from vla_can_grasp.config import ACTION_KEYS, FsmConfig
from vla_can_grasp.grip import GripReading, GripState
from vla_can_grasp.infer_fsm import (
    ELBOW,
    GRIPPER,
    SH_LIFT,
    W_FLEX,
    W_ROLL,
    InferenceFSM,
    InferPhase,
    StuckLoopDetector,
    VerticalMoveTo,
)
from vla_can_grasp.motion import body_accels, joint_speeds
from vla_can_grasp.recording import EndRule

HOME_POSE = {
    "base_pan.pos": 34.8,
    "shoulder_pan.pos": -10.7,
    "shoulder_lift.pos": -103.6,
    "elbow_flex.pos": 21.9,
    "wrist_flex.pos": 102.5,
    "wrist_roll.pos": -3.5,
    "gripper.pos": 0.6,
}

PICK_START_POSE = {
    "base_pan.pos": 34.9,
    "shoulder_pan.pos": -10.3,
    "shoulder_lift.pos": -103.8,
    "elbow_flex.pos": 24.1,
    "wrist_flex.pos": 102.5,
    "wrist_roll.pos": 87.0,
    "gripper.pos": 0.5,
}

GRASP_POSE = {
    "base_pan.pos": 40.0,
    "shoulder_pan.pos": 0.0,
    "shoulder_lift.pos": -22.0,
    "elbow_flex.pos": 10.0,
    "wrist_flex.pos": 22.0,  # sum = +10.0 deg
    "wrist_roll.pos": 92.0,
    "gripper.pos": 14.0,     # measured aperture around can
}


def _fsm_cfg() -> FsmConfig:
    return FsmConfig(
        move_speed=60.0,
        max_move_speed=150.0,
        move_accel=400.0,
        gripper_speed=100.0,
        grip_open=60.0,
        grip_close=0.0,
        lift_sign=-1,
        takeover_lift_deg=6.0,
        takeover_after_holding_s=0.35,
        arrive_tolerance=6.0,
        arrive_timeout_s=2.5,
    )


def _reading(state: GripState, aperture: float = 14.0) -> GripReading:
    return GripReading(
        state=state,
        raw=state,
        reason="test",
        aperture=aperture,
        load=200.0,
        slope=0.0,
        part="can" if state is GripState.HOLDING else None,
    )


def _make_fsm(*, max_retries: int = 3, max_episode_s: float = 2.0, go_start: bool = False, auto_start: bool = False) -> InferenceFSM:
    cfg = _fsm_cfg()
    return InferenceFSM(
        fsm_cfg=cfg,
        fps=30,
        pick_start_pose=PICK_START_POSE,
        transport_pose=HOME_POSE,
        home_pose=HOME_POSE,
        wrist_flex_limits=(-102.6, 102.6),
        end_rule=EndRule(
            lift_deg=cfg.takeover_lift_deg,
            holding_s=cfg.takeover_after_holding_s,
            tail_s=0.25,
            lift_sign=cfg.lift_sign,
        ),
        max_episode_s=max_episode_s,
        max_retries=max_retries,
        go_start=go_start,
        auto_start=auto_start,
        keep_vertical=True,
        lock_wrist_roll=True,
        drop_confirm_ticks=3,
    )


class TestInferFSM(unittest.TestCase):
    def test_vertical_move_keeps_pitch_roll_and_squeeze_constant(self) -> None:
        cfg = _fsm_cfg()
        mover = VerticalMoveTo(
            GRASP_POSE,
            HOME_POSE,
            joint_speeds(cfg.move_speed, cfg.gripper_speed),
            fps=30,
            accels=body_accels(cfg.move_accel),
            wrist_flex_limits=(-102.6, 102.6),
            keep_vertical=True,
            lock_wrist_roll=True,
            hold_gripper=0.0,
        )
        expected_pitch = GRASP_POSE[SH_LIFT] + GRASP_POSE[ELBOW] + GRASP_POSE[W_FLEX]
        self.assertGreater(mover.ticks, 10)
        while not mover.done:
            cmd = mover.next()
            pitch = cmd[SH_LIFT] + cmd[ELBOW] + cmd[W_FLEX]
            self.assertAlmostEqual(pitch, expected_pitch, places=6)
            self.assertAlmostEqual(cmd[W_ROLL], GRASP_POSE[W_ROLL], places=6)
            self.assertAlmostEqual(cmd[GRIPPER], 0.0, places=6)
        # Final target has HOME shoulder/elbow and pitch-compensated wrist_flex.
        self.assertAlmostEqual(cmd[SH_LIFT], HOME_POSE[SH_LIFT], places=4)
        self.assertAlmostEqual(cmd[ELBOW], HOME_POSE[ELBOW], places=4)
        self.assertAlmostEqual(cmd[W_FLEX], expected_pitch - HOME_POSE[SH_LIFT] - HOME_POSE[ELBOW], places=4)

    def test_happy_path_grasp_transport_and_hold(self) -> None:
        fsm = _make_fsm(go_start=False, auto_start=False)
        fsm.initialize(PICK_START_POSE)
        self.assertEqual(fsm.phase, InferPhase.READY)

        # Press Space -> RUNNING
        t = 1.0
        st = fsm.step(now=t, obs=PICK_START_POSE, clamp_output=PICK_START_POSE, reading=_reading(GripState.EMPTY, 0.5), key="toggle")
        self.assertEqual(st.phase, InferPhase.RUNNING)
        self.assertTrue(st.run_policy)
        self.assertTrue(st.need_policy_reset)

        # Hold can & lift by 7 deg (lift_sign=-1 -> shoulder_lift decreases) + tail 0.25s -> TRANSPORTING
        obs = dict(GRASP_POSE)
        clamp = dict(GRASP_POSE)
        clamp[GRIPPER] = 0.0  # squeezing
        fsm.step(now=t + 0.1, obs=obs, clamp_output=clamp, reading=_reading(GripState.HOLDING), key=None)
        obs[SH_LIFT] -= 7.0
        fsm.step(now=t + 0.2, obs=obs, clamp_output=clamp, reading=_reading(GripState.HOLDING), key=None)
        st = fsm.step(now=t + 0.50, obs=obs, clamp_output=clamp, reading=_reading(GripState.HOLDING), key=None)
        self.assertEqual(st.phase, InferPhase.TRANSPORTING)
        self.assertFalse(st.run_policy)
        self.assertIsNotNone(st.command)
        self.assertAlmostEqual(st.command[GRIPPER], 0.0, places=6)

        # Advance transport until arrival -> HOLDING_CAN
        cur = dict(st.command)
        for i in range(1, 300):
            st = fsm.step(now=t + 0.50 + i / 30.0, obs=cur, clamp_output=cur, reading=_reading(GripState.HOLDING), key=None)
            cur = dict(st.command)
            if st.phase is InferPhase.HOLDING_CAN:
                break
        self.assertEqual(fsm.phase, InferPhase.HOLDING_CAN)
        self.assertEqual(fsm.successes, 1)
        self.assertAlmostEqual(cur[W_ROLL], GRASP_POSE[W_ROLL], places=4)
        self.assertAlmostEqual(cur[GRIPPER], 0.0, places=4)

        # Press 'o' -> opens gripper while staying in HOLDING_CAN
        st = fsm.step(now=t + 20.0, obs=cur, clamp_output=cur, reading=_reading(GripState.HOLDING), key="open_gripper")
        self.assertAlmostEqual(st.command[GRIPPER], 60.0, places=4)

    def test_timeout_auto_retries_then_waits_for_operator(self) -> None:
        fsm = _make_fsm(max_retries=3, max_episode_s=1.0, go_start=False, auto_start=True)
        fsm.initialize(PICK_START_POSE)
        self.assertEqual(fsm.phase, InferPhase.RUNNING)
        self.assertEqual(fsm.attempt, 1)

        t = 10.0
        cur = dict(PICK_START_POSE)
        for expected_retry in (1, 2, 3):
            # Trigger timeout
            fsm.step(now=t, obs=cur, clamp_output=cur, reading=_reading(GripState.EMPTY, 0.5), key=None)
            st = fsm.step(now=t + 1.1, obs=cur, clamp_output=cur, reading=_reading(GripState.EMPTY, 0.5), key=None)
            self.assertEqual(st.phase, InferPhase.RETRY_RESET)
            self.assertEqual(fsm.retries_used, expected_retry)
            # Step reset move back to PICK_START -> auto-restarts RUNNING
            cur = dict(st.command)
            t += 1.2
            for _ in range(200):
                t += 1.0 / 30.0
                st = fsm.step(now=t, obs=cur, clamp_output=cur, reading=_reading(GripState.EMPTY, 60.0), key=None)
                if st.phase is InferPhase.RUNNING:
                    self.assertTrue(st.need_policy_reset)
                    break
                cur = dict(st.command)
            self.assertEqual(fsm.phase, InferPhase.RUNNING)
            self.assertEqual(fsm.attempt, expected_retry + 1)

        # 4th failure exhausts retries -> FAILED (waits for operator)
        st = fsm.step(now=t + 1.1, obs=cur, clamp_output=cur, reading=_reading(GripState.EMPTY, 0.5), key=None)
        self.assertEqual(st.phase, InferPhase.FAILED)
        self.assertFalse(st.run_policy)

        # Operator presses Space -> resets retry counter and moves to PICK_START
        st = fsm.step(now=t + 1.2, obs=cur, clamp_output=cur, reading=_reading(GripState.EMPTY, 0.5), key="toggle")
        self.assertEqual(st.phase, InferPhase.MOVING_TO_START)
        self.assertEqual(fsm.retries_used, 0)

    def test_drop_during_transport_triggers_auto_retry(self) -> None:
        fsm = _make_fsm(max_retries=2, go_start=False, auto_start=True)
        fsm.initialize(PICK_START_POSE)
        obs = dict(GRASP_POSE)
        clamp = dict(GRASP_POSE)
        clamp[GRIPPER] = 0.0
        # Trigger grasp -> TRANSPORTING
        fsm.step(now=1.0, obs=obs, clamp_output=clamp, reading=_reading(GripState.HOLDING), key=None)
        obs[SH_LIFT] -= 7.0
        fsm.step(now=1.1, obs=obs, clamp_output=clamp, reading=_reading(GripState.HOLDING), key=None)
        st = fsm.step(now=1.4, obs=obs, clamp_output=clamp, reading=_reading(GripState.HOLDING), key=None)
        self.assertEqual(st.phase, InferPhase.TRANSPORTING)

        # 3 consecutive EMPTY ticks -> drop detected -> RETRY_RESET
        cur = dict(st.command)
        for i in range(3):
            st = fsm.step(now=1.4 + (i + 1) / 30.0, obs=cur, clamp_output=cur, reading=_reading(GripState.EMPTY, 0.5), key=None)
            if st.command is not None:
                cur = dict(st.command)
        self.assertEqual(st.phase, InferPhase.RETRY_RESET)
        self.assertEqual(fsm.retries_used, 1)

    def test_stuck_air_regrasping_triggers_two_stage_retry_and_closes_gripper_at_pick_start(self) -> None:
        fsm = _make_fsm(max_retries=2, max_episode_s=20.0, go_start=False, auto_start=True)
        fsm.initialize(PICK_START_POSE)
        self.assertEqual(fsm.phase, InferPhase.RUNNING)

        # Simulate arm down at table pumping gripper OPEN(35) -> CLOSE(7) twice
        t = 1.0
        cur = dict(GRASP_POSE)
        cur[GRIPPER] = 35.0
        st = fsm.step(now=t, obs=cur, clamp_output=cur, reading=_reading(GripState.OPENING, 35.0), key=None)
        self.assertEqual(st.phase, InferPhase.RUNNING)
        cur[GRIPPER] = 7.0
        st = fsm.step(now=t + 0.5, obs=cur, clamp_output=cur, reading=_reading(GripState.OPENING, 7.0), key=None)
        self.assertEqual(st.phase, InferPhase.RUNNING)  # 1st cycle allowed (self-recovery chance)

        cur[GRIPPER] = 32.0
        st = fsm.step(now=t + 1.0, obs=cur, clamp_output=cur, reading=_reading(GripState.OPENING, 32.0), key=None)
        self.assertEqual(st.phase, InferPhase.RUNNING)
        cur[GRIPPER] = 8.0
        st = fsm.step(now=t + 1.5, obs=cur, clamp_output=cur, reading=_reading(GripState.OPENING, 8.0), key=None)
        self.assertEqual(st.phase, InferPhase.RETRY_RESET)
        self.assertIn("stuck regrasping air", st.event_message or "")

        # Verify Stage 1 lifts shoulder_lift (decreases, lift_sign=-1) & opens gripper,
        # and Stage 2 finishes at exact PICK_START with gripper closed (~0.5) before RUNNING.
        saw_lift_stage = False
        cur = dict(st.command)
        for i in range(1, 400):
            st = fsm.step(now=t + 1.5 + i / 30.0, obs=cur, clamp_output=cur, reading=_reading(GripState.OPENING, cur[GRIPPER]), key=None)
            if st.phase is InferPhase.RUNNING:
                self.assertTrue(st.need_policy_reset)
                break
            cur = dict(st.command)
            if cur[GRIPPER] > 40.0 and cur[SH_LIFT] < GRASP_POSE[SH_LIFT] - 5.0:
                saw_lift_stage = True
        self.assertTrue(saw_lift_stage)
        self.assertEqual(fsm.phase, InferPhase.RUNNING)
        self.assertAlmostEqual(cur[GRIPPER], PICK_START_POSE[GRIPPER], delta=0.5)

    def test_body_stall_triggers_retry(self) -> None:
        det = StuckLoopDetector(max_empty_closes=2, stall_s=2.0, stall_deg=4.0)
        pose = dict(GRASP_POSE)
        pose[GRIPPER] = 25.0
        res = None
        for i in range(70):
            res = det.update(i / 30.0, pose, GripState.OPENING)
            if res is not None:
                break
        self.assertIsNotNone(res)
        self.assertIn("arm stalled", res)

    def test_holding_can_space_returns_to_pick_start_before_running(self) -> None:
        fsm = _make_fsm(go_start=False, auto_start=False)
        fsm.initialize(HOME_POSE)
        fsm.phase = InferPhase.HOLDING_CAN
        cur = dict(HOME_POSE)
        cur[GRIPPER] = 60.0
        st = fsm.step(now=5.0, obs=cur, clamp_output=cur, reading=_reading(GripState.OPENING, 60.0), key="toggle")
        self.assertEqual(st.phase, InferPhase.MOVING_TO_START)
        cur = dict(st.command)
        for i in range(1, 300):
            st = fsm.step(now=5.0 + i / 30.0, obs=cur, clamp_output=cur, reading=_reading(GripState.OPENING, cur[GRIPPER]), key=None)
            if st.phase is InferPhase.RUNNING:
                break
            cur = dict(st.command)
        self.assertEqual(fsm.phase, InferPhase.RUNNING)
        self.assertAlmostEqual(cur[GRIPPER], PICK_START_POSE[GRIPPER], delta=0.5)

    def test_verifying_hold_rejects_empty_gripper_at_transport_pose(self) -> None:
        fsm = _make_fsm(go_start=False, auto_start=True, max_retries=2)
        fsm.initialize(PICK_START_POSE)
        t = 1.0
        obs = dict(GRASP_POSE)
        # Trigger grasp -> TRANSPORTING
        for _ in range(30):
            st = fsm.step(now=t, obs=obs, clamp_output=obs, reading=_reading(GripState.HOLDING, 14.0), key=None)
            t += 1.0 / 30.0
            if st.phase is InferPhase.TRANSPORTING:
                break
        self.assertEqual(fsm.phase, InferPhase.TRANSPORTING)
        # Advance transport until VERIFYING_HOLD
        cur = dict(st.command)
        for _ in range(400):
            st = fsm.step(now=t, obs=cur, clamp_output=cur, reading=_reading(GripState.HOLDING, 14.0), key=None)
            t += 1.0 / 30.0
            cur = dict(st.command)
            if st.phase is InferPhase.VERIFYING_HOLD:
                break
        self.assertEqual(fsm.phase, InferPhase.VERIFYING_HOLD)
        # Object slips out at transport pose -> gripper reports EMPTY -> triggers RETRY_RESET (not HOLDING!)
        for _ in range(10):
            st = fsm.step(now=t, obs=cur, clamp_output=cur, reading=_reading(GripState.EMPTY, 1.0), key=None)
            t += 1.0 / 30.0
            if st.phase is InferPhase.RETRY_RESET:
                break
        self.assertEqual(fsm.phase, InferPhase.RETRY_RESET)
        self.assertEqual(fsm.successes, 0)


if __name__ == "__main__":
    unittest.main()
