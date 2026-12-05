"""Tests for single-can gripper calibration, GripMonitor, StartGate, EndRule, and episode_checks."""

from __future__ import annotations

import unittest

import numpy as np

from vla_can_grasp.config import ACTION_KEYS, load_config
from vla_can_grasp.grip import GripMonitor, GripState, derive_part_calibration
from vla_can_grasp.recording import EndRule, PreRoll, StartGate, episode_checks


def _repeat(val: float, cmd: float = 0.0, load: float = 180.0, n: int = 30) -> dict[str, list[float]]:
    return {"aperture": [val] * n, "command": [cmd] * n, "load": [load] * n}


def _pose(val: float = 0.0, lift: float | None = None, grip: float = 0.0) -> dict[str, float]:
    d = {k: (grip if k == "gripper.pos" else val) for k in ACTION_KEYS}
    if lift is not None:
        d["shoulder_lift.pos"] = lift
    return d


class TestGripAndRecording(unittest.TestCase):
    def _single_can_calib(self) -> dict:
        empty = [_repeat(0.5, cmd=0.0, load=25.0) for _ in range(3)]
        can = [_repeat(42.0, cmd=0.0, load=220.0) for _ in range(3)]
        return derive_part_calibration(
            empty,
            {"can": {"one": can}},
            fps=30,
            history_ticks=15,
            threshold_band=1.0,
            count_size=0.07,
        )

    def test_single_can_calibration_without_two_samples(self) -> None:
        calib = self._single_can_calib()
        self.assertTrue(calib["separated"]["empty_one"])
        self.assertIsNone(calib["thresholds"]["one_two"])
        self.assertFalse(calib["separated"]["one_two"])
        self.assertAlmostEqual(calib["thresholds"]["empty_one"], 21.25, places=2)

    def test_multi_object_calibration_bowl_can_cup(self) -> None:
        empty = [_repeat(0.5, cmd=0.0, load=20.0) for _ in range(3)]
        bowl = [_repeat(8.0, cmd=0.0, load=190.0) for _ in range(3)]   # rim grasp
        can = [_repeat(40.0, cmd=0.0, load=220.0) for _ in range(3)]   # 66 mm can
        cup = [_repeat(62.0, cmd=0.0, load=210.0) for _ in range(3)]   # wider cup
        calib = derive_part_calibration(
            empty,
            {"can": {"one": can}, "cup": {"one": cup}, "bowl": {"one": bowl}},
            fps=30,
            history_ticks=15,
            threshold_band=1.0,
            count_size=0.07,
        )
        self.assertTrue(calib["separated"]["empty_one"])
        self.assertTrue(calib["separated"]["part_types"])
        self.assertEqual([p["name"] for p in calib["part_types"]], ["bowl", "can", "cup"])

        cfg = load_config(arm="right")
        grip_cfg = cfg.grip.__class__(**{**cfg.grip.__dict__, "calibration": calib})
        mon = GripMonitor(grip_cfg)
        t = 0.0
        for expected, ap in (("bowl", 8.0), ("can", 40.0), ("cup", 62.0)):
            mon.reset()
            for _ in range(20):
                r = mon.update(aperture=ap, command=0.0, load=200.0, now=t)
                t += 1 / 30
            self.assertEqual(r.state, GripState.HOLDING)
            self.assertEqual(r.part, expected)

    def test_grip_monitor_detects_empty_opening_holding_and_slip(self) -> None:
        cfg = load_config(arm="right")
        grip_cfg = cfg.grip.__class__(**{**cfg.grip.__dict__, "calibration": self._single_can_calib()})
        mon = GripMonitor(grip_cfg)
        self.assertIsNotNone(mon.thresholds)

        t = 0.0
        # Collect history while closed empty -> EMPTY
        for _ in range(20):
            r = mon.update(aperture=0.5, command=0.0, load=20.0, now=t)
            t += 1 / 30
        self.assertEqual(r.state, GripState.EMPTY)

        # Open wide without squeezing -> OPENING
        for _ in range(10):
            r = mon.update(aperture=70.0, command=70.0, load=10.0, now=t)
            t += 1 / 30
        self.assertEqual(r.state, GripState.OPENING)

        # Close onto aluminum can (aperture settles at 42 while cmd=0 -> squeezing) -> HOLDING
        for _ in range(15):
            r = mon.update(aperture=42.0, command=0.0, load=220.0, now=t)
            t += 1 / 30
        self.assertEqual(r.state, GripState.HOLDING)
        self.assertEqual(r.part, "can")

        # Simulate steady slip (6.0 units/s closing > slip_rate 3.0, within settle_eps per 5 ticks) -> SLIPPING
        ap = 42.0
        for _ in range(20):
            ap -= 0.2
            r = mon.update(aperture=ap, command=0.0, load=180.0, now=t)
            t += 1 / 30
        self.assertEqual(r.state, GripState.SLIPPING)

    def test_thin_rim_cup_calibration_alongside_can(self) -> None:
        empty = [_repeat(0.97, cmd=0.0, load=56.0) for _ in range(3)]
        can = [_repeat(24.6, cmd=0.0, load=157.0) for _ in range(3)]
        cup_rim = [
            _repeat(0.94, cmd=0.16, load=93.0),
            _repeat(0.81, cmd=0.32, load=65.0),
            _repeat(0.87, cmd=0.24, load=79.0),
        ]
        calib = derive_part_calibration(
            empty,
            {"can": {"one": can}, "cup": {"one": cup_rim}},
            fps=30,
            history_ticks=15,
            threshold_band=0.5,
            count_size=0.067,
        )
        self.assertTrue(calib["thresholds"]["closed_is_low"])
        self.assertTrue(calib["separated"]["empty_one"])
        self.assertIsNotNone(calib["thresholds"]["rim_load"])
        self.assertTrue(calib["separated"]["rim_load"])
        self.assertAlmostEqual(calib["thresholds"]["rim_load"], 60.5, places=1)

        cfg = load_config(arm="right")
        grip_cfg = cfg.grip.__class__(**{**cfg.grip.__dict__, "calibration": calib})
        mon = GripMonitor(grip_cfg)
        self.assertIsNotNone(mon.thresholds)

        t = 0.0
        # Empty closed at PICK_START (load=56 < 60.5) -> EMPTY
        for _ in range(20):
            r = mon.update(aperture=0.97, command=0.0, load=56.0, now=t)
            t += 1 / 30
        self.assertEqual(r.state, GripState.EMPTY)

        # Thin cup rim grasp (aperture=0.87 < empty_one, squeezing cmd=0.24, load=79 >= 60.5) -> HOLDING
        for _ in range(20):
            r = mon.update(aperture=0.87, command=0.24, load=79.0, now=t)
            t += 1 / 30
        self.assertEqual(r.state, GripState.HOLDING)

        # Normal can grasp -> HOLDING
        for _ in range(20):
            r = mon.update(aperture=24.6, command=5.0, load=150.0, now=t)
            t += 1 / 30
        self.assertEqual(r.state, GripState.HOLDING)

    def test_start_gate_arms_at_pick_start_and_triggers_on_onset(self) -> None:
        ps = _pose(10.0, grip=2.0)
        gate = StartGate(ps, tolerance=8.0, still_ticks=5, onset_deg=1.5)
        # Too far from PICK_START: never arms
        for _ in range(10):
            self.assertFalse(gate.update(_pose(30.0, grip=2.0)))
        self.assertFalse(gate.armed)

        # Hold still at PICK_START: arms after still_ticks + 1 readings
        for _ in range(6):
            self.assertFalse(gate.update(ps))
        self.assertTrue(gate.armed)

        # Small jitter <= onset_deg does not start
        self.assertFalse(gate.update(_pose(10.5, grip=2.0)))
        # Real movement > onset_deg starts recording
        self.assertTrue(gate.update(_pose(12.5, grip=2.0)))

    def test_end_rule_lift_sign_both_directions_and_time(self) -> None:
        # Standard arm: lifting DECREASES shoulder_lift (lift_sign = -1)
        rule_neg = EndRule(lift_deg=10.0, holding_s=0.6, tail_s=0.5, lift_sign=-1)
        self.assertFalse(rule_neg.update(1.0, GripState.HOLDING, lift=0.0, part="can"))
        self.assertFalse(rule_neg.update(1.2, GripState.HOLDING, lift=-11.0, part="can"))
        self.assertEqual(rule_neg.takeover_by, "lift")
        self.assertFalse(rule_neg.update(1.5, GripState.HOLDING, lift=-15.0, part="can"))
        self.assertTrue(rule_neg.update(1.75, GripState.HOLDING, lift=-15.0, part="can"))

        # Mirrored arm: lifting INCREASES shoulder_lift (lift_sign = +1)
        rule_pos = EndRule(lift_deg=10.0, holding_s=0.6, tail_s=0.5, lift_sign=+1)
        self.assertFalse(rule_pos.update(1.0, GripState.HOLDING, lift=0.0, part="can"))
        self.assertFalse(rule_pos.update(1.2, GripState.HOLDING, lift=+11.0, part="can"))
        self.assertEqual(rule_pos.takeover_by, "lift")
        self.assertTrue(rule_pos.update(1.75, GripState.HOLDING, lift=+15.0, part="can"))

        # Holding time fallback
        rule_time = EndRule(lift_deg=10.0, holding_s=0.6, tail_s=0.4, lift_sign=-1)
        self.assertFalse(rule_time.update(0.0, GripState.HOLDING, lift=0.0, part="can"))
        self.assertFalse(rule_time.update(0.7, GripState.HOLDING, lift=0.0, part="can"))
        self.assertEqual(rule_time.takeover_by, "time")
        self.assertTrue(rule_time.update(1.15, GripState.HOLDING, lift=0.0, part="can"))

    def test_preroll_and_episode_checks(self) -> None:
        pre = PreRoll(3)
        for i in range(5):
            pre.add({"i": i})
        self.assertEqual([f["i"] for f in pre.take()], [2, 3, 4])
        self.assertEqual(pre.take(), [])

        fps = 30
        n = 90
        action = np.zeros((n, 7), dtype=np.float32)
        state = np.zeros((n, 7), dtype=np.float32)
        action[:, 2] = np.linspace(0, 40, n)  # continuous motion
        action[20:50, 6] = 55.0  # single open-and-close grasp on aluminum can
        _, problems = episode_checks(action, state, fps, pick_start=_pose(0.0, grip=0.0))
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
