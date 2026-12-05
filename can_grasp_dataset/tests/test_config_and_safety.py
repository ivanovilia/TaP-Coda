"""Tests for per-arm config loading, atomic YAML updates, SafetyClamp, MoveTo, and LeaderSync."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from vla_can_grasp.config import ACTION_KEYS, JOINTS, config_path_for_arm, load_config, update_section
from vla_can_grasp.loop import LeaderSync
from vla_can_grasp.motion import MoveTo, body_accels, joint_speeds
from vla_can_grasp.safety import SafetyClamp


def _pose(val: float = 0.0, grip: float = 0.0) -> dict[str, float]:
    return {k: (grip if k == "gripper.pos" else val) for k in ACTION_KEYS}


class TestConfigAndSafety(unittest.TestCase):
    def test_load_left_and_right_configs(self) -> None:
        left = load_config(arm="left")
        right = load_config(arm="right")
        self.assertEqual(left.arm.side, "left")
        self.assertEqual(right.arm.side, "right")
        self.assertEqual(left.fps, 30)
        self.assertIn("top", left.cameras)
        self.assertIn("left_wrist", left.cameras)
        self.assertIn("right_wrist", right.cameras)
        self.assertEqual(len(JOINTS), 7)
        self.assertIn(left.fsm.lift_sign, (-1, 1))
        for obj in ("can", "cup", "bowl"):
            self.assertIn(obj, left.recording.objects)
            self.assertIn(obj, right.recording.objects)
            self.assertIn("left", left.recording.preset_for(obj).task)
            self.assertIn("right", right.recording.preset_for(obj).task)
        self.assertLess(right.recording.preset_for("bowl").open_grip_check,
                        right.recording.preset_for("cup").open_grip_check)

    def test_update_section_preserves_comments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "arm_right.yaml"
            shutil.copy2(config_path_for_arm("right"), dst)
            pose = _pose(12.5, 5.0)
            update_section(dst, "poses", {"HOME": pose, "PICK_START": pose})
            text = dst.read_text(encoding="utf-8")
            self.assertIn("# VLA_Bot (household_bot)", text)
            cfg = load_config(dst)
            self.assertEqual(cfg.poses["HOME"], pose)
            self.assertEqual(cfg.poses["PICK_START"], pose)

    def test_safety_clamp_limits_and_watchdog(self) -> None:
        cfg = load_config(arm="right")
        clamp = SafetyClamp(cfg.safety)
        outside = clamp.reset(_pose(0.0, 0.0))
        self.assertEqual(outside, [])

        # Large step gets clamped in velocity/accel and position
        out, rep = clamp.step(_pose(200.0, 120.0))
        self.assertIn("shoulder_pan", rep.limited)
        self.assertLessEqual(out["shoulder_pan.pos"], cfg.safety.max_accel["shoulder_pan"] + 1e-6)
        self.assertLessEqual(out["gripper.pos"], cfg.safety.max_accel["gripper"] + 1e-6)

        # Watchdog trips after watchdog_ticks None commands
        for _ in range(cfg.safety.watchdog_ticks - 1):
            _, rep = clamp.step(None)
            self.assertFalse(rep.watchdog_tripped)
        _, rep = clamp.step(None)
        self.assertTrue(rep.watchdog_tripped)

    def test_moveto_and_leader_sync(self) -> None:
        start = _pose(0.0, 10.0)
        target = _pose(30.0, 10.0)
        mv = MoveTo(start, target, joint_speeds(30.0, 80.0), fps=30, accels=body_accels(400.0))
        self.assertGreater(mv.ticks, 0)
        last = start
        while not mv.done:
            last = mv.next()
        self.assertEqual(last, target)

        sync = LeaderSync(step_per_tick=2.0, tolerance=1.0)
        sync.reset(_pose(0.0, 0.0))
        leader = _pose(10.0, 0.0)
        for _ in range(10):
            cmd = sync(leader)
        self.assertTrue(sync.synced)
        self.assertEqual(cmd, leader)


if __name__ == "__main__":
    unittest.main()
