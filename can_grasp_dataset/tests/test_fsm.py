"""End-to-end tests for RecordingFSM (auto-start, auto-end, cancel+park, retry, flag, done)."""

from __future__ import annotations

import unittest

import numpy as np

from vla_can_grasp.config import ACTION_KEYS, load_config
from vla_can_grasp.fsm import RecordingFSM, RecPhase
from vla_can_grasp.grip import GripReading, GripState
from vla_can_grasp.recording import EndRule, PreRoll, StartGate


class _FakeWriter:
    def __init__(self) -> None:
        self.saved = 0
        self.buffer: list[dict] = []
        self.saved_rows: list[dict] = []
        self.discarded_rows: list[dict] = []
        self.flagged: list[int] = []

    def add(self, frame: dict) -> None:
        self.buffer.append(frame)

    def save(self, **row) -> int:
        idx = self.saved
        self.saved += 1
        self.saved_rows.append({"episode_index": idx, "frames": len(self.buffer), **row})
        self.buffer.clear()
        return idx

    def discard(self, **row) -> None:
        self.discarded_rows.append({"frames": len(self.buffer), **row})
        self.buffer.clear()

    def flag(self, idx: int, reason: str = "flagged") -> None:
        self.flagged.append(idx)


def _pose(val: float = 0.0, lift: float = 0.0, grip: float = 0.0) -> dict[str, float]:
    d = {k: (grip if k == "gripper.pos" else val) for k in ACTION_KEYS}
    d["shoulder_lift.pos"] = lift
    return d


def _obs(pose: dict[str, float]) -> dict:
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    return {**pose, "gripper.load": 0.0, "top": img, "right_wrist": img}


def _reading(state: GripState, part: str | None = None) -> GripReading:
    return GripReading(state=state, raw=state, reason="test", aperture=40.0, load=200.0, slope=0.0, part=part)


class TestRecordingFSM(unittest.TestCase):
    def _make_fsm(self, *, target_episodes: int | None = None):
        cfg = load_config(arm="right")
        home = _pose(0.0, lift=0.0, grip=0.0)
        pick_start = _pose(10.0, lift=-10.0, grip=0.0)
        writer = _FakeWriter()
        fsm = RecordingFSM(
            fsm_cfg=cfg.fsm,
            fps=30,
            home_pose=home,
            camera_map=cfg.recording.camera_map,
            task=cfg.recording.task,
            start_mode="pick_start",
            scene=["table", "upright"],
            gate=StartGate(pick_start, tolerance=8.0, still_ticks=3, onset_deg=1.5),
            end_rule=EndRule(lift_deg=10.0, holding_s=0.6, tail_s=0.3, lift_sign=-1),
            pre_roll=PreRoll(3),
            writer=writer,
            target_episodes=target_episodes,
            max_episode_s=20.0,
        )
        return fsm, writer, home, pick_start

    def test_full_auto_start_and_auto_end_cycle(self) -> None:
        fsm, writer, _, ps = self._make_fsm(target_episodes=1)
        t = 0.0
        # 1. SYNC -> WAIT -> ARMED at PICK_START
        for _ in range(5):
            st = fsm.step(now=t, obs=_obs(ps), leader=ps, synced=True, clamp_output=ps,
                          reading=_reading(GripState.EMPTY), key=None)
            t += 1 / 30
        self.assertEqual(st.phase, RecPhase.WAIT)
        self.assertTrue(fsm.gate.armed)

        # 2. First movement -> RECORDING (with pre-roll frames flushed)
        moved = _pose(15.0, lift=-10.0, grip=50.0)
        st = fsm.step(now=t, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                      reading=_reading(GripState.OPENING), key=None)
        self.assertEqual(st.phase, RecPhase.RECORDING)
        self.assertEqual(len(writer.buffer), 3)

        # 3. Grasp can (HOLDING) and lift by > 10 deg -> takeover + tail -> auto-save -> DONE (target=1)
        t += 0.5
        grasp = _pose(15.0, lift=-10.0, grip=42.0)
        fsm.step(now=t, obs=_obs(grasp), leader=grasp, synced=True, clamp_output=grasp,
                 reading=_reading(GripState.HOLDING, part="can"), key=None)
        t += 0.2
        lifted = _pose(15.0, lift=-22.0, grip=42.0)
        fsm.step(now=t, obs=_obs(lifted), leader=lifted, synced=True, clamp_output=lifted,
                 reading=_reading(GripState.HOLDING, part="can"), key=None)
        t += 0.35  # > tail_s (0.3)
        st = fsm.step(now=t, obs=_obs(lifted), leader=lifted, synced=True, clamp_output=lifted,
                      reading=_reading(GripState.HOLDING, part="can"), key=None)
        self.assertEqual(writer.saved, 1)
        self.assertEqual(writer.saved_rows[0]["end_reason"], "takeover+tail")
        self.assertEqual(writer.saved_rows[0]["takeover_by"], "lift")
        self.assertTrue(st.need_sync_reset)
        self.assertEqual(st.phase, RecPhase.DONE)

    def test_holding_can_at_pick_start_does_not_arm(self) -> None:
        fsm, _, _, ps = self._make_fsm()
        t = 0.0
        for _ in range(10):
            fsm.step(now=t, obs=_obs(ps), leader=ps, synced=True, clamp_output=ps,
                     reading=_reading(GripState.HOLDING, part="can"), key=None)
            t += 1 / 30
        self.assertFalse(fsm.gate.armed)
        self.assertEqual(fsm.phase, RecPhase.WAIT)

    def test_space_discard_stays_live_in_wait(self) -> None:
        fsm, writer, _, ps = self._make_fsm()
        t = 0.0
        for _ in range(5):
            fsm.step(now=t, obs=_obs(ps), leader=ps, synced=True, clamp_output=ps,
                     reading=_reading(GripState.EMPTY), key=None)
            t += 1 / 30
        moved = _pose(20.0, lift=-10.0, grip=35.0)
        fsm.step(now=t, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                 reading=_reading(GripState.OPENING), key=None)
        self.assertEqual(fsm.phase, RecPhase.RECORDING)

        # Operator presses Space (key='arm') -> instant discard, stays live in WAIT (not parked!)
        t += 0.1
        st = fsm.step(now=t, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                      reading=_reading(GripState.OPENING), key="arm")
        self.assertEqual(st.phase, RecPhase.WAIT)
        self.assertEqual(fsm.discarded, 1)
        self.assertFalse(fsm.is_parked)
        self.assertFalse(st.need_sync_reset)
        self.assertFalse(fsm.gate.armed)

        # Operator returns to PICK_START -> automatically re-arms without any extra keypresses
        for _ in range(5):
            t += 1 / 30
            st = fsm.step(now=t, obs=_obs(ps), leader=ps, synced=True, clamp_output=ps,
                          reading=_reading(GripState.EMPTY), key=None)
        self.assertEqual(st.phase, RecPhase.WAIT)
        self.assertTrue(fsm.gate.armed)

    def test_manual_save_and_flag_and_release(self) -> None:
        fsm, writer, _, ps = self._make_fsm()
        t = 0.0
        for _ in range(5):
            fsm.step(now=t, obs=_obs(ps), leader=ps, synced=True, clamp_output=ps,
                     reading=_reading(GripState.EMPTY), key=None)
            t += 1 / 30
        moved = _pose(15.0, lift=-10.0, grip=20.0)
        fsm.step(now=t, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                 reading=_reading(GripState.OPENING), key=None)

        # Manual save with E
        st = fsm.step(now=t + 0.5, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                      reading=_reading(GripState.OPENING), key="end")
        self.assertEqual(writer.saved, 1)
        self.assertEqual(writer.saved_rows[0]["end_reason"], "ended by operator")

        # Flag last saved with X
        fsm.step(now=t + 0.6, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                 reading=_reading(GripState.EMPTY), key="flag")
        self.assertEqual(writer.flagged, [0])

        # Release with Esc
        st = fsm.step(now=t + 0.7, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                      reading=_reading(GripState.EMPTY), key="release")
        self.assertTrue(st.should_exit)

    def test_end_rule_requires_vertical_lift_when_holding_s_none(self) -> None:
        rule = EndRule(lift_deg=8.0, holding_s=None, tail_s=0.25, lift_sign=-1)
        # Extended forward / descending while HOLDING: must NOT trigger even after 5 seconds
        for i in range(150):
            t = i / 30.0
            lift = 40.0 + min(20.0, i * 0.2)  # reaching further down/out
            self.assertFalse(rule.update(t, GripState.HOLDING, lift, "cup"))
        self.assertIsNone(rule.takeover_t)

        # Lifting up by 5 deg (< 8 deg) from deepest point (60.0): still not triggered
        self.assertFalse(rule.update(5.1, GripState.HOLDING, 55.0, "cup"))
        self.assertIsNone(rule.takeover_t)

        # Lifting up by 9 deg (>= 8 deg) from 60.0 -> 51.0: triggers lift takeover
        self.assertFalse(rule.update(5.2, GripState.HOLDING, 51.0, "cup"))
        self.assertEqual(rule.takeover_by, "lift")
        self.assertTrue(rule.update(5.5, GripState.HOLDING, 45.0, "cup"))

    def test_end_rule_close_range_elbow_lift_without_horizontal_false_trigger(self) -> None:
        rule = EndRule(lift_deg=8.0, holding_s=None, tail_s=0.25, lift_sign=-1)
        # 1. Reaching forward horizontally (shoulder_lift +15, elbow_flex -15): sum = 0 -> must NOT trigger
        self.assertFalse(rule.update(0.0, GripState.HOLDING, -40.0, "bowl", elbow=30.0))
        self.assertFalse(rule.update(0.2, GripState.HOLDING, -25.0, "bowl", elbow=15.0))
        self.assertIsNone(rule.takeover_t)

        # 2. Close-range vertical lift: shoulder_lift barely moves (-3 deg), elbow_flex lifts (-7 deg) -> sum = +10 >= 8
        rule.reset()
        self.assertFalse(rule.update(1.0, GripState.HOLDING, -50.0, "bowl", elbow=40.0))
        self.assertFalse(rule.update(1.2, GripState.HOLDING, -53.0, "bowl", elbow=33.0))
        self.assertEqual(rule.takeover_by, "lift")
        self.assertTrue(rule.update(1.5, GripState.HOLDING, -55.0, "bowl", elbow=28.0))

    def test_flagged_episode_extends_target_and_space_after_save_resumes(self) -> None:
        fsm, writer, _, ps = self._make_fsm(target_episodes=1)
        t = 0.0
        # Episode 0: auto-start -> manual save -> hits target=1 -> DONE
        for _ in range(5):
            fsm.step(now=t, obs=_obs(ps), leader=ps, synced=True, clamp_output=ps,
                     reading=_reading(GripState.EMPTY), key=None)
            t += 1 / 30
        moved = _pose(15.0, lift=-10.0, grip=20.0)
        fsm.step(now=t, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                 reading=_reading(GripState.OPENING), key=None)
        t += 0.5
        st = fsm.step(now=t, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                      reading=_reading(GripState.OPENING), key="end")
        self.assertEqual(st.phase, RecPhase.DONE)
        self.assertEqual(fsm.good_saved, 1)

        # Operator pressed Space during SAVING / right after -> flags #0 and resumes from DONE -> SYNC
        t += 0.05
        st = fsm.step(now=t, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                      reading=_reading(GripState.EMPTY), key="arm")
        self.assertEqual(writer.flagged, [0])
        self.assertEqual(fsm.flagged, 1)
        self.assertEqual(fsm.good_saved, 0)
        self.assertEqual(st.phase, RecPhase.SYNC)
        self.assertTrue(st.need_sync_reset)

        # Pressing X again on the same #0 is idempotent (no double-count)
        t += 0.05
        fsm.step(now=t, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                 reading=_reading(GripState.EMPTY), key="flag")
        self.assertEqual(fsm.flagged, 1)

        # Record replacement episode #1 -> now writer.saved == 2, good_saved == 1 == target -> DONE
        for _ in range(5):
            t += 1 / 30
            fsm.step(now=t, obs=_obs(ps), leader=ps, synced=True, clamp_output=ps,
                     reading=_reading(GripState.EMPTY), key=None)
        t += 1 / 30
        fsm.step(now=t, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                 reading=_reading(GripState.OPENING), key=None)
        t += 0.5
        st = fsm.step(now=t, obs=_obs(moved), leader=moved, synced=True, clamp_output=moved,
                      reading=_reading(GripState.OPENING), key="end")
        self.assertEqual(writer.saved, 2)
        self.assertEqual(fsm.good_saved, 1)
        self.assertEqual(st.phase, RecPhase.DONE)


if __name__ == "__main__":
    unittest.main()
