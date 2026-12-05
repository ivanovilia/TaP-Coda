"""Hardware-free unit tests for `lerobot_robot_vla_arms` plugin, config generation, and safety."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import draccus

from lerobot.motors import MotorCalibration, MotorNormMode
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.scripts.lerobot_calibrate import CalibrateConfig
from lerobot.teleoperators import TeleoperatorConfig, make_teleoperator_from_config
from lerobot.utils.import_utils import register_third_party_plugins

import lerobot_robot_vla_arms  # noqa: F401
from lerobot_robot_vla_arms import (
    BiExtendedSOFollower,
    BiExtendedSOFollowerConfig,
    BiExtendedSOLeader,
    BiExtendedSOLeaderConfig,
    ExtendedSOFollower,
    ExtendedSOFollowerBaseConfig,
    ExtendedSOFollowerConfig,
    ExtendedSOLeader,
    ExtendedSOLeaderBaseConfig,
    ExtendedSOLeaderConfig,
    MappedStockSOLeader,
    MappedStockSOLeaderConfig,
    build_motors_dict,
    run_configurable_calibration,
)
from lerobot_robot_vla_arms.bench_config import SafetySpec, load_bench_config
from lerobot_robot_vla_arms.safety import LeaderSync, SafetyClamp, limits_from_calibration_file
from scripts.make_lerobot_config import generate_lerobot_configs
from tmp_single_master.make_tmp_configs import generate_tmp_lerobot_configs
from tmp_single_master.test_mapped_teleop import map_master_to_follower_target


class TestPluginAndMotorConfiguration(unittest.TestCase):
    def test_third_party_plugin_discovery_and_factories(self):
        register_third_party_plugins()
        self.assertIn("extended_so101_follower", RobotConfig.get_known_choices())
        self.assertIn("bi_extended_so101_follower", RobotConfig.get_known_choices())
        self.assertIn("extended_so101_leader", TeleoperatorConfig.get_known_choices())
        self.assertIn("bi_extended_so101_leader", TeleoperatorConfig.get_known_choices())

        with tempfile.TemporaryDirectory() as tmp:
            cal_dir = Path(tmp)
            f_cfg = ExtendedSOFollowerConfig(port="/dev/null", id="test_f", calibration_dir=cal_dir)
            robot = make_robot_from_config(f_cfg)
            self.assertIsInstance(robot, ExtendedSOFollower)
            self.assertEqual(
                list(robot.bus.motors.keys()),
                [
                    "base_pan",
                    "shoulder_pan",
                    "shoulder_lift",
                    "elbow_flex",
                    "wrist_flex",
                    "wrist_roll",
                    "gripper",
                ],
            )
            self.assertEqual(robot.bus.motors["base_pan"].id, 7)
            self.assertEqual(robot.bus.motors["gripper"].norm_mode, MotorNormMode.RANGE_0_100)

            l_cfg = ExtendedSOLeaderConfig(port="/dev/null", id="test_l", calibration_dir=cal_dir)
            leader = make_teleoperator_from_config(l_cfg)
            self.assertIsInstance(leader, ExtendedSOLeader)
            self.assertEqual(list(leader.action_features.keys()), list(robot.action_features.keys()))

    def test_custom_motor_chain_modifications_via_draccus(self):
        # 1) Disable base_pan -> 6 DOF; 2) Add extra joint torso_yaw=8 + override base_pan_id=9 -> 8 DOF
        cfg_6 = draccus.parse(
            CalibrateConfig,
            args=[
                "--robot.type=extended_so101_follower",
                "--robot.port=/dev/null",
                "--robot.id=six_dof",
                "--robot.include_base_pan=false",
            ],
        )
        m6 = build_motors_dict(cfg_6.robot)
        self.assertEqual(len(m6), 6)
        self.assertNotIn("base_pan", m6)

        cfg_8 = draccus.parse(
            CalibrateConfig,
            args=[
                "--robot.type=extended_so101_follower",
                "--robot.port=/dev/null",
                "--robot.id=eight_dof",
                "--robot.base_pan_id=9",
                '--robot.extra_motors={"wrist_yaw": 8}',
                '--robot.inverted_motors=["base_pan"]',
            ],
        )
        m8 = build_motors_dict(cfg_8.robot)
        self.assertEqual(len(m8), 8)
        self.assertEqual(m8["base_pan"].id, 9)
        self.assertEqual(m8["wrist_yaw"].id, 8)
        self.assertEqual(cfg_8.robot.inverted_motors, ["base_pan"])

    def test_duplicate_motor_id_raises(self):
        bad = ExtendedSOFollowerBaseConfig(port="/dev/null", base_pan_id=1)
        with self.assertRaises(ValueError):
            build_motors_dict(bad)

    def test_bimanual_14_dof_features_and_shared_calibration_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal_root = Path(tmp)
            bi_f = BiExtendedSOFollower(
                BiExtendedSOFollowerConfig(
                    id="vla_follower",
                    calibration_dir=cal_root / "robots" / "extended_so101_follower",
                    left_arm_config=ExtendedSOFollowerBaseConfig(
                        port="/dev/null", arm_id="vla_follower_left"
                    ),
                    right_arm_config=ExtendedSOFollowerBaseConfig(
                        port="/dev/null", arm_id="vla_follower_right"
                    ),
                )
            )
            self.assertEqual(len(bi_f.action_features), 14)
            self.assertIn("left_base_pan.pos", bi_f.action_features)
            self.assertIn("right_base_pan.pos", bi_f.action_features)

            single_left = ExtendedSOFollower(
                ExtendedSOFollowerConfig(
                    port="/dev/null",
                    id="vla_follower_left",
                    calibration_dir=cal_root / "robots" / "extended_so101_follower",
                )
            )
            self.assertEqual(bi_f.left_arm.calibration_fpath, single_left.calibration_fpath)

            bi_l = BiExtendedSOLeader(
                BiExtendedSOLeaderConfig(
                    id="vla_leader",
                    calibration_dir=cal_root / "teleoperators" / "extended_so101_leader",
                    left_arm_config=ExtendedSOLeaderBaseConfig(port="/dev/null", arm_id="vla_leader_left"),
                    right_arm_config=ExtendedSOLeaderBaseConfig(port="/dev/null", arm_id="vla_leader_right"),
                )
            )
            self.assertEqual(list(bi_l.action_features.keys()), list(bi_f.action_features.keys()))

    def test_partial_calibration_merge_and_eeprom_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ExtendedSOFollowerConfig(
                port="/dev/null",
                id="partial_test",
                calibration_dir=Path(tmp),
                calibrate_motors=["base_pan"],
                inverted_motors=["base_pan"],
            )
            arm = ExtendedSOFollower(cfg)
            existing = {
                name: MotorCalibration(
                    id=m.id, drive_mode=0, homing_offset=100, range_min=500, range_max=3500
                )
                for name, m in arm.bus.motors.items()
            }
            arm.calibration = dict(existing)

            new_base = MotorCalibration(
                id=7, drive_mode=1, homing_offset=-420, range_min=900, range_max=2900
            )
            fake_bus = MagicMock()
            fake_bus.motors = arm.bus.motors
            fake_bus.record_calibration.return_value = {"base_pan": new_base}
            fake_bus._has_register.return_value = True

            expected_merged = dict(existing)
            expected_merged["base_pan"] = new_base
            fake_bus.read_calibration.return_value = expected_merged
            arm.bus = fake_bus

            run_configurable_calibration(arm, cfg)

            fake_bus.record_calibration.assert_called_once_with(
                "position",
                full_turn_motors=[],
                inverted_motors=["base_pan"],
                motors=["base_pan"],
            )
            fake_bus.write_calibration.assert_called_once()
            self.assertEqual(arm.calibration["base_pan"].homing_offset, -420)
            self.assertEqual(arm.calibration["shoulder_pan"].homing_offset, 100)
            self.assertTrue(arm.calibration_fpath.is_file())


class TestConfigGeneratorAndSafety(unittest.TestCase):
    def test_generate_all_lerobot_configs(self):
        cfg = load_bench_config()
        self.assertEqual(len(cfg.left_follower.joint_names()), 7)
        with tempfile.TemporaryDirectory() as tmp:
            written = generate_lerobot_configs(cfg.path, Path(tmp))
            self.assertEqual(len(written), 10)
        with tempfile.TemporaryDirectory() as tmp2:
            tmp_written = generate_tmp_lerobot_configs(out_dir=Path(tmp2))
            self.assertEqual(len(tmp_written), 6)

    def test_mapped_stock_leader_locks_shoulder_pan_and_drives_base_pan(self):
        self.assertIn("mapped_stock_so101_leader", TeleoperatorConfig.get_known_choices())
        with tempfile.TemporaryDirectory() as tmp:
            m_cfg = MappedStockSOLeaderConfig(
                port="/dev/null",
                id="my_leader",
                calibration_dir=Path(tmp),
                locked_joint_pos=-3.5,
                invert_base_pan=True,
                base_pan_scale=1.0,
            )
            leader = make_teleoperator_from_config(m_cfg)
            self.assertIsInstance(leader, MappedStockSOLeader)
            self.assertEqual(len(leader.bus.motors), 6)
            self.assertEqual(len(leader.action_features), 7)

            fake_bus = MagicMock()
            fake_bus.is_connected = True
            fake_bus.sync_read.return_value = {
                "shoulder_pan": 25.0,
                "shoulder_lift": -10.0,
                "elbow_flex": 30.0,
                "wrist_flex": 5.0,
                "wrist_roll": 0.0,
                "gripper": 42.0,
            }
            leader.bus = fake_bus
            act = leader.get_action()
            self.assertAlmostEqual(act["base_pan.pos"], -25.0)
            self.assertAlmostEqual(act["shoulder_pan.pos"], -3.5)
            self.assertAlmostEqual(act["gripper.pos"], 42.0)

            rel = map_master_to_follower_target(
                {f"{k}.pos": v for k, v in fake_bus.sync_read.return_value.items()},
                base_name="base_pan",
                locked_shoulder_pan_deg=2.0,
                sign=-1.0,
                scale=1.0,
                offset_deg=0.0,
                relative_base=True,
                start_master_pan=15.0,
                start_follower_base=10.0,
            )
            self.assertAlmostEqual(rel["base_pan.pos"], 0.0)  # 10 + (-1)*(25 - 15) = 0
            self.assertAlmostEqual(rel["shoulder_pan.pos"], 2.0)

    def test_safety_clamp_and_leader_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "f.json"
            cal_path.write_text(
                json.dumps(
                    {
                        "base_pan": {"id": 7, "drive_mode": 0, "homing_offset": 0, "range_min": 1024, "range_max": 3072},
                        "gripper": {"id": 6, "drive_mode": 0, "homing_offset": 0, "range_min": 1500, "range_max": 3000},
                    }
                ),
                encoding="utf-8",
            )
            lims = limits_from_calibration_file(cal_path, use_degrees=True)
            self.assertEqual(lims["gripper"], (0.0, 100.0))
            self.assertAlmostEqual(lims["base_pan"][1], 90.022, places=2)

            spec = SafetySpec(
                max_velocity={"base_pan": 5.0, "gripper": 15.0},
                max_accel={"base_pan": 3.0, "gripper": 10.0},
                watchdog_ticks=2,
                limits={"left_base_pan": lims["base_pan"], "left_gripper": lims["gripper"]},
            )
            clamp = SafetyClamp(spec)
            clamp.reset({"left_base_pan.pos": 0.0, "left_gripper.pos": 50.0})

            out, rep = clamp.step({"left_base_pan.pos": 40.0, "left_gripper.pos": 50.0})
            self.assertAlmostEqual(out["left_base_pan.pos"], 3.0)  # accel capped at 3.0 on first tick
            self.assertIn("left_base_pan", rep.limited)

            sync = LeaderSync(
                fps=30,
                sync_speed=60.0,
                tolerance=2.0,
                limits={"left_base_pan": (-50.0, 50.0), "left_shoulder_lift": (-105.0, 105.0)},
            )
            sync.reset({"left_base_pan.pos": -30.0, "left_shoulder_lift.pos": -104.5})
            # Even if measured follower_pos stays stuck at -104.5 due to gravity and master base_pan
            # commands +80.0 (beyond +50.0 limit), _cmd must integrate upward and reach synced=True!
            for _ in range(75):
                cmd, _ = sync.step(
                    {"left_base_pan.pos": -30.0, "left_shoulder_lift.pos": -104.5},
                    {"left_base_pan.pos": 80.0, "left_shoulder_lift.pos": 20.0},
                )
            self.assertTrue(sync.synced)
            self.assertAlmostEqual(cmd["left_shoulder_lift.pos"], 20.0)


if __name__ == "__main__":
    unittest.main()
