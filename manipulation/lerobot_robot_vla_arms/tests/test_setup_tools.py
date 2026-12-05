"""Hardware-free tests for the device scan, udev rules, cameras/depth config, teleop rate limits,
startup easing and the video mosaic."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import draccus
import numpy as np
import yaml

import lerobot_robot_vla_arms  # noqa: F401
from lerobot_robot_vla_arms import ExtendedSOFollower, ExtendedSOFollowerConfig
from lerobot_robot_vla_arms.bench_config import DEFAULT_CONFIG_PATH, SafetySpec, load_bench_config
from lerobot_robot_vla_arms.devices import (
    SerialPort,
    VideoCamera,
    build_udev_rules,
    classify_arm_voltage,
    discover_serial_ports,
    discover_v4l_cameras,
    parse_udev_properties,
    pick_covered_camera,
    pick_moved_device,
)
from lerobot_robot_vla_arms.safety import SafetyClamp, build_speed_scaled_safety
from lerobot_robot_vla_arms.viz import build_mosaic, grid_shape, image_items

REPO = Path(__file__).resolve().parent.parent


def _fake_dev_tree(root: Path, serial_nodes: dict[str, str], video_nodes: dict[str, tuple[str | None, str]]) -> None:
    """serial_nodes: {ttyACMx: by-id name}; video_nodes: {videoN: (by-id name or None, by-path name)}."""
    (root / "serial" / "by-id").mkdir(parents=True)
    (root / "serial" / "by-path").mkdir(parents=True)
    (root / "v4l" / "by-id").mkdir(parents=True)
    (root / "v4l" / "by-path").mkdir(parents=True)
    for node, by_id in serial_nodes.items():
        (root / node).touch()
        os.symlink(root / node, root / "serial" / "by-id" / by_id)
    for node, (by_id, by_path) in video_nodes.items():
        (root / node).touch()
        if by_id:
            link = root / "v4l" / "by-id" / by_id
            if not link.exists():
                os.symlink(root / node, link)
        os.symlink(root / node, root / "v4l" / "by-path" / by_path)


class TestDeviceDiscoveryAndUdev(unittest.TestCase):
    def test_parse_udev_properties(self):
        props = parse_udev_properties("ID_VENDOR_ID=1a86\nID_SERIAL_SHORT=5A7A015777\nID_PATH=pci-0000:00:14.0-usb-0:1:1.0\n")
        self.assertEqual(props["ID_VENDOR_ID"], "1a86")
        self.assertEqual(props["ID_PATH"], "pci-0000:00:14.0-usb-0:1:1.0")

    def test_serial_discovery_and_named_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_dev_tree(root, {"ttyACM0": "usb-1a86_USB_Single_Serial_AAA-if00", "ttyACM1": "usb-1a86_USB_Single_Serial_BBB-if00"}, {})
            props = {
                str(root / "ttyACM0"): {"ID_VENDOR_ID": "1a86", "ID_MODEL_ID": "55d3", "ID_SERIAL_SHORT": "AAA", "ID_PATH": "usb-0:1"},
                str(root / "ttyACM1"): {"ID_VENDOR_ID": "1a86", "ID_MODEL_ID": "55d3", "ID_SERIAL_SHORT": "BBB", "ID_PATH": "usb-0:2"},
            }
            ports = discover_serial_ports(dev_root=root, udev_props=lambda d: props.get(d, {}))
            self.assertEqual(len(ports), 2)
            self.assertTrue(ports[0].stable_path.endswith("AAA-if00"))
            rules = build_udev_rules({"left_follower": ports[0], "right_leader": ports[1]}, {}, all_serial_ports=ports)
            self.assertIn('ATTRS{serial}=="AAA", SYMLINK+="vla_bot/left_follower"', rules)
            self.assertIn('SYMLINK+="vla_bot/right_leader"', rules)
            self.assertIn('ENV{ID_MM_DEVICE_IGNORE}="1"', rules)
            self.assertIn('ATTRS{idVendor}=="8086"', rules)  # RealSense permissions

    def test_serial_without_unique_serial_uses_usb_port(self):
        a = SerialPort(dev="/dev/ttyUSB0", vendor_id="1a86", model_id="7523", serial="", id_path="usb-0:3:1.0")
        rules = build_udev_rules({"left_leader": a}, {}, all_serial_ports=[a])
        self.assertIn('ENV{ID_PATH}=="usb-0:3:1.0"', rules)
        self.assertNotIn("ATTRS{serial}", rules.split("--- Arms")[1].split("\n\n")[0])

    def test_identical_wrist_cameras_fall_back_to_physical_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sys_root = root / "sys"
            for n in ("video0", "video1", "video2", "video3"):
                (sys_root / n).mkdir(parents=True)
                (sys_root / n / "index").write_text("0" if n in ("video0", "video2") else "1")
            same_id = "usb-Arducam_OV9281_USB_Camera_UC762-video-index0"
            _fake_dev_tree(
                root,
                {},
                {
                    "video0": (same_id, "pci-0000:00:14.0-usb-0:1:1.0-video-index0"),
                    "video1": (None, "pci-0000:00:14.0-usb-0:1:1.0-video-index1"),
                    "video2": (same_id, "pci-0000:00:14.0-usb-0:2:1.0-video-index0"),
                    "video3": (None, "pci-0000:00:14.0-usb-0:2:1.0-video-index1"),
                },
            )
            common = {"ID_VENDOR_ID": "0c45", "ID_MODEL_ID": "6366", "ID_SERIAL_SHORT": "UC762", "ID_V4L_CAPABILITIES": ":capture:"}
            props = {
                str(root / "video0"): {**common, "ID_PATH": "pci-0000:00:14.0-usb-0:1:1.0"},
                str(root / "video2"): {**common, "ID_PATH": "pci-0000:00:14.0-usb-0:2:1.0"},
            }
            cams = discover_v4l_cameras(dev_root=root, sys_root=sys_root, udev_props=lambda d: props.get(d, {}))
            self.assertEqual([Path(c.dev).name for c in cams], ["video0", "video2"])
            self.assertTrue(all(c.duplicate_identity for c in cams))
            self.assertTrue(all("/v4l/by-path/" in c.stable_path for c in cams))
            rules = build_udev_rules({}, {"left_wrist": cams[0], "right_wrist": cams[1]}, include_generic=False, include_realsense=False)
            self.assertIn('ENV{ID_PATH}=="pci-0000:00:14.0-usb-0:1:1.0", SYMLINK+="vla_bot/cam_left_wrist"', rules)
            self.assertIn('ENV{ID_PATH}=="pci-0000:00:14.0-usb-0:2:1.0", SYMLINK+="vla_bot/cam_right_wrist"', rules)

    def test_realsense_v4l_nodes_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sys" / "video0").mkdir(parents=True)
            (root / "sys" / "video0" / "index").write_text("0")
            _fake_dev_tree(root, {}, {"video0": ("usb-Intel_R__RealSense_TM_Depth_Camera_435-video-index0", "p-video-index0")})
            cams = discover_v4l_cameras(
                dev_root=root,
                sys_root=root / "sys",
                udev_props=lambda d: {"ID_VENDOR_ID": "8086", "ID_V4L_CAPABILITIES": ":capture:"},
            )
            self.assertEqual(cams, [])

    def test_voltage_classification(self):
        self.assertEqual(classify_arm_voltage(121), "follower")
        self.assertEqual(classify_arm_voltage(50), "leader")
        self.assertEqual(classify_arm_voltage(None), "unknown")
        self.assertEqual(classify_arm_voltage(85), "unknown")

    def test_pick_moved_device(self):
        base = {"A": {"m1": 2048, "m2": 2000}, "B": {"m1": 1000, "m2": 3000}}
        samples = [{"A": {"m1": 2050, "m2": 2001}, "B": {"m1": 1400, "m2": 3000}}]
        self.assertEqual(pick_moved_device(base, samples)[0], "B")
        # nothing moved
        self.assertIsNone(pick_moved_device(base, [base])[0])
        # both moved a lot -> ambiguous
        both = [{"A": {"m1": 2448, "m2": 2000}, "B": {"m1": 1400, "m2": 3000}}]
        self.assertIsNone(pick_moved_device(base, both)[0])
        # encoder wrap-around (4095 -> 5) is a tiny motion, not a full turn
        wrap = pick_moved_device({"A": {"m1": 4095}}, [{"A": {"m1": 5}}])
        self.assertIsNone(wrap[0])
        self.assertLess(wrap[1]["A"], 20)

    def test_pick_covered_camera(self):
        self.assertEqual(pick_covered_camera({"a": 120, "b": 110}, {"a": 118, "b": 12})[0], "b")
        self.assertIsNone(pick_covered_camera({"a": 120, "b": 110}, {"a": 115, "b": 100})[0])


class TestCamerasDepthAndConfig(unittest.TestCase):
    def _tmp_cfg(self, tmp: Path, mutate) -> Path:
        raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        mutate(raw)
        p = tmp / "robot.yaml"
        p.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        return p

    def test_realsense_depth_optional_and_follower_easing_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            def mutate(raw):
                raw["cameras"]["feeds"]["top"].update({"enabled": True, "path_or_serial": "123456789", "use_depth": True, "exposure": 150})
                raw["motor_defaults"]["connect_sync_speed"] = 45.0

            cfg = load_bench_config(self._tmp_cfg(Path(tmp), mutate))
            top = cfg.cameras["top"].to_lerobot_config()
            self.assertEqual(type(top).__name__, "RealSenseCameraConfig")
            self.assertTrue(top.use_depth)
            self.assertEqual(top.exposure, 150)
            self.assertFalse(cfg.teleop_rate_limit)
            bi = cfg.to_bimanual_follower_config(include_cameras=True)
            self.assertIn("top", bi.cameras)
            self.assertEqual(bi.left_arm_config.connect_sync_speed, 45.0)

            cfg.cameras["top"].use_depth = False
            self.assertFalse(cfg.cameras["top"].to_lerobot_config().use_depth)

    def test_generated_record_config_and_depth_override(self):
        from lerobot.scripts.lerobot_record import RecordConfig

        from scripts.make_lerobot_config import generate_lerobot_configs

        with tempfile.TemporaryDirectory() as tmp:
            def mutate(raw):
                raw["cameras"]["feeds"]["top"].update({"enabled": True, "path_or_serial": "123456789"})
                raw["cameras"]["feeds"]["left_wrist"].update({"enabled": True, "path_or_serial": "/dev/vla_bot/cam_left_wrist"})

            cfg_path = self._tmp_cfg(Path(tmp), mutate)
            out = Path(tmp) / "lerobot"
            generate_lerobot_configs(cfg_path, out)
            rec = draccus.parse(RecordConfig, config_path=out / "record_bimanual.yaml", args=[])
            self.assertFalse(rec.robot.cameras["top"].use_depth)

            # Session depth override used by record_dataset.py --depth (robot.yaml untouched)
            session = Path(tmp) / "session"
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / "make_lerobot_config.py"), "--config", str(cfg_path),
                 "--out-dir", str(session), "--camera-depth", "top=on"],
                check=True, stdout=subprocess.DEVNULL,
            )
            rec = draccus.parse(RecordConfig, config_path=session / "record_bimanual.yaml", args=[])
            self.assertTrue(rec.robot.cameras["top"].use_depth)
            self.assertFalse(yaml.safe_load(cfg_path.read_text())["cameras"]["feeds"]["top"]["use_depth"])
            self.assertIn("left_wrist", rec.robot.left_arm_config.cameras)
            self.assertEqual(rec.robot.left_arm_config.connect_sync_speed, 60.0)

    def test_udev_generator_uses_identity_file(self):
        from scripts.make_udev_rules import resolve_devices

        ident = {
            "arms": {"left_follower": {"dev": "/dev/ttyACM0", "vendor_id": "1a86", "model_id": "55d3", "serial": "AAA", "id_path": "usb-0:1"}},
            "cameras": {"left_wrist": {"dev": "/dev/video0", "vendor_id": "0c45", "model_id": "6366", "serial": "X", "id_path": "usb-0:2", "duplicate_identity": True}},
        }
        raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        with patch("scripts.make_udev_rules.discover_serial_ports", return_value=[]), patch(
            "scripts.make_udev_rules.discover_v4l_cameras", return_value=[]
        ):
            arms, cams, _, notes = resolve_devices(raw, ident)
        self.assertEqual(arms["left_follower"].serial, "AAA")
        self.assertTrue(cams["left_wrist"].duplicate_identity)
        self.assertTrue(any("right_follower" in n for n in notes))
        rules = build_udev_rules(arms, cams, all_serial_ports=list(arms.values()))
        self.assertIn('ENV{ID_PATH}=="usb-0:2", SYMLINK+="vla_bot/cam_left_wrist"', rules)


class TestTeleopRatesAndEasing(unittest.TestCase):
    def test_rate_limit_off_passes_full_leader_speed_but_keeps_position_limits(self):
        spec = SafetySpec(
            max_velocity={"shoulder_pan": 1.0},
            max_accel={"shoulder_pan": 1.0},
            limits={"left_shoulder_pan": (-90.0, 90.0)},
            rate_limit=False,
        )
        clamp = SafetyClamp(spec)
        clamp.reset({"left_shoulder_pan.pos": 0.0})
        out, rep = clamp.step({"left_shoulder_pan.pos": 60.0})
        self.assertAlmostEqual(out["left_shoulder_pan.pos"], 60.0)
        out, rep = clamp.step({"left_shoulder_pan.pos": 150.0})
        self.assertAlmostEqual(out["left_shoulder_pan.pos"], 90.0)
        self.assertIn("left_shoulder_pan", rep.limited)

        spec.rate_limit = True
        clamp = SafetyClamp(spec)
        clamp.reset({"left_shoulder_pan.pos": 0.0})
        out, _ = clamp.step({"left_shoulder_pan.pos": 60.0})
        self.assertLessEqual(out["left_shoulder_pan.pos"], 1.0)

        # an explicit --speed always re-enables rate limiting
        self.assertTrue(build_speed_scaled_safety(SafetySpec({}, {}, rate_limit=False), hz=30, speed_deg_s=90).rate_limit)
        self.assertFalse(build_speed_scaled_safety(SafetySpec({}, {}, rate_limit=False), hz=30).rate_limit)

    def test_follower_startup_easing_then_passthrough(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ExtendedSOFollowerConfig(port="/dev/null", id="ease", calibration_dir=Path(tmp), connect_sync_speed=30.0)
            robot = ExtendedSOFollower(cfg)
            sent: list[dict] = []
            present = {m: 0.0 for m in robot.bus.motors}
            with patch.object(robot.bus, "sync_read", return_value=present), patch(
                "lerobot.robots.so_follower.SOFollower.send_action", side_effect=lambda self, a: sent.append(dict(a)) or a, autospec=True
            ), patch.object(type(robot), "is_connected", new=property(lambda self: True)):
                target = {f"{m}.pos": 40.0 for m in robot.bus.motors}
                robot.send_action(target)
                self.assertLess(sent[-1]["shoulder_pan.pos"], 5.0)  # eased, not a 40 deg jump
                for _ in range(400):
                    if robot.connect_synced:
                        break
                    robot._sync_last_t -= 0.05  # simulate 20 Hz ticks without sleeping
                    robot.send_action(target)
                self.assertTrue(robot.connect_synced)
                robot.send_action({f"{m}.pos": -40.0 for m in robot.bus.motors})
                self.assertEqual(sent[-1]["shoulder_pan.pos"], -40.0)  # full speed afterwards

    def test_easing_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            robot = ExtendedSOFollower(ExtendedSOFollowerConfig(port="/dev/null", id="x", calibration_dir=Path(tmp), connect_sync_speed=None))
            self.assertTrue(robot.connect_synced)


class TestMosaic(unittest.TestCase):
    def test_mosaic_with_rgb_mono_and_depth(self):
        obs = {
            "left_shoulder_pan.pos": 1.0,
            "top": np.zeros((480, 640, 3), dtype=np.uint8),
            "top_depth": np.full((480, 640, 1), 900, dtype=np.uint16),
            "left_wrist": np.zeros((800, 1280, 3), dtype=np.uint8),
        }
        items = image_items(obs)
        self.assertEqual([k for k, _ in items], ["top", "top_depth", "left_wrist"])
        img = build_mosaic(items, status_lines=["LIVE"], tile_size=(320, 240))
        self.assertEqual(img.shape[1], 3 * 320)
        self.assertEqual(img.shape[2], 3)
        self.assertEqual(grid_shape(4), (2, 3))


if __name__ == "__main__":
    unittest.main()
