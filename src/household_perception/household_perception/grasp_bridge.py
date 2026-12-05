"""Phase 3 manipulation bridge: on-demand D435+YOLO scan -> table object selection ->
optional lateral swerve strafe -> clean D435 handoff -> ACT+FSM grasp subprocess.

Ensures RealSense D435 is NEVER opened by ROS 2 and LeRobot simultaneously:
  1. Launches `realsense2_camera_node` + `yolo_detector` (TensorRT FP16, ~1 s cached startup)
     with `use_depth:=true`, collects multi-frame `/perception/detections_json`.
  2. Shuts down `realsense2_camera_node` + `yolo_detector` cleanly so D435 USB and Orin GPU
     are 100% free before ACT inference starts.
  3. Runs `table_planner.select_next_target(...)` to choose (object, arm, strafe_dy_m, policy, carry_pose).
  4. Optionally strafes laterally via `household_navigation.fine_align_node.FineAlignRunner`.
  5. Invokes `~/can_grasp_dataset/run.sh infer --one-shot` for the chosen arm/policy/carry pose.

CLI examples:
    ros2 run household_perception grasp_bridge --scan-only
    ros2 run household_perception grasp_bridge --dry-run
    ros2 run household_perception grasp_bridge --no-strafe
    ros2 run household_perception grasp_bridge --held-left can
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from std_msgs.msg import String

from household_perception.table_planner import (
    GraspPlan,
    TableObject,
    TablePlannerConfig,
    aggregate_frames,
    parse_detections_payload,
    select_next_target,
)


def _resolve_can_grasp_dir(configured: str) -> str:
    env_dir = os.environ.get("CAN_GRASP_DIR")
    if env_dir and Path(env_dir).expanduser().is_dir():
        return env_dir
    if Path(configured).expanduser().is_dir():
        return configured
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "manipulation" / "can_grasp_dataset"
        if candidate.is_dir():
            return str(candidate)
    return configured


@dataclass(frozen=True)
class ActRunnerConfig:
    can_grasp_dir: str = "~/can_grasp_dataset"
    num_steps: int = 30
    hz_rate: int = 30
    max_s: float = 8.0
    max_retries: int = 3
    device: str = "cuda"
    save_log: bool = False
    policy_overrides: dict[tuple[str, str], dict[str, int]] = field(
        default_factory=lambda: {
            ("right", "can"): {"num_steps": 60, "hz_rate": 30},
            ("right", "cup"): {"num_steps": 100, "hz_rate": 30},
            ("right", "bowl"): {"num_steps": 100, "hz_rate": 30},
            ("left", "can"): {"num_steps": 50, "hz_rate": 40},
            ("left", "cup"): {"num_steps": 100, "hz_rate": 30},
            ("left", "bowl"): {"num_steps": 100, "hz_rate": 30},
        }
    )

    def params_for(self, arm: str, obj_class: str) -> tuple[int, int]:
        ov = self.policy_overrides.get((arm, obj_class), {})
        return int(ov.get("num_steps", self.num_steps)), int(ov.get("hz_rate", self.hz_rate))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ActRunnerConfig":
        p = Path(path).expanduser()
        if not p.exists():
            return cls()
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        sec = raw.get("act_runner") or {}
        overrides: dict[tuple[str, str], dict[str, int]] = {}
        raw_ov = sec.get("policy_overrides")
        if isinstance(raw_ov, Mapping):
            for arm, cmap in raw_ov.items():
                if not isinstance(cmap, Mapping):
                    continue
                for cname, params in cmap.items():
                    if isinstance(params, Mapping):
                        overrides[(str(arm), str(cname))] = {
                            k: int(v) for k, v in params.items() if k in ("num_steps", "hz_rate") and v is not None
                        }
        else:
            overrides = cls().policy_overrides
        return cls(
            can_grasp_dir=_resolve_can_grasp_dir(str(sec.get("can_grasp_dir", cls.can_grasp_dir))),
            num_steps=int(sec.get("num_steps", cls.num_steps)),
            hz_rate=int(sec.get("hz_rate", cls.hz_rate)),
            max_s=float(sec.get("max_s", cls.max_s)),
            max_retries=int(sec.get("max_retries", cls.max_retries)),
            device=str(sec.get("device", cls.device)),
            save_log=bool(sec.get("save_log", cls.save_log)),
            policy_overrides=overrides,
        )


def _terminate_proc_groups(procs: Sequence[tuple[subprocess.Popen | None, str]], timeout_s: float = 4.0) -> None:
    """Terminate one or more process groups in parallel for fast clean shutdown."""
    alive = [(p, name) for p, name in procs if p is not None and p.poll() is None]
    if not alive:
        return
    for p, _ in alive:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGINT)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + timeout_s
    for p, _ in alive:
        rem = max(0.05, deadline - time.monotonic())
        try:
            p.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                p.wait(timeout=1.5)
            except Exception:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    pass


class OnDemandPerception:
    """Context manager that runs D435 + TensorRT YOLO only during the scan window, then releases USB+GPU."""

    def __init__(
        self,
        start_camera: bool = True,
        start_yolo: bool = True,
        workspace_mb: int = 512,
        conf_threshold: float | None = None,
        model_path: str | None = None,
    ) -> None:
        self._start_camera = start_camera
        self._start_yolo = start_yolo
        self._workspace_mb = workspace_mb
        self._conf = conf_threshold
        self._model = model_path
        self._cam_proc: subprocess.Popen | None = None
        self._yolo_proc: subprocess.Popen | None = None

    def __enter__(self) -> "OnDemandPerception":
        env = os.environ.copy()
        if self._start_camera:
            self._cam_proc = subprocess.Popen(
                [
                    "ros2", "run", "realsense2_camera", "realsense2_camera_node",
                    "--ros-args", "-r", "__node:=camera", "-r", "__ns:=/",
                    "-p", "camera_name:=camera",
                    "-p", "enable_color:=true", "-p", "enable_depth:=true",
                    "-p", "enable_sync:=true", "-p", "align_depth.enable:=true",
                    "-p", "rgb_camera.color_profile:=640,480,30",
                    "-p", "depth_module.depth_profile:=640,480,30",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                env=env,
            )

        # Launch YOLO immediately in parallel with D435 init (TRT engine load ~1.2s overlaps camera warmup)
        if self._start_yolo:
            cmd = [
                "ros2", "launch", "household_perception", "perception_tensorrt.launch.py",
                "image_topic:=/camera/color/image_raw",
                "depth_topic:=/camera/aligned_depth_to_color/image_raw",
                "camera_info_topic:=/camera/color/camera_info",
                "use_depth:=true",
                f"workspace_mb:={self._workspace_mb}",
            ]
            if self._conf is not None:
                cmd.append(f"conf:={self._conf}")
            if self._model:
                mp = Path(self._model).expanduser()
                if mp.is_file():
                    cmd.append(f"model:={mp}")
            self._yolo_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                env=env,
            )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        _terminate_proc_groups(
            [(self._yolo_proc, "yolo_detector"), (self._cam_proc, "realsense2_camera")]
        )
        self._yolo_proc = None
        self._cam_proc = None
        # Brief settle so USB driver releases D435 before LeRobot opens pyrealsense2
        if self._start_camera:
            time.sleep(0.35)


class GraspBridge:
    """Reusable table-scan -> strafe -> ACT+FSM grasp coordinator."""

    def __init__(
        self,
        node: Node,
        planner_cfg: TablePlannerConfig,
        act_cfg: ActRunnerConfig,
    ) -> None:
        self._node = node
        self.planner_cfg = planner_cfg
        self.act_cfg = act_cfg
        self._frames: list[list[TableObject]] = []
        self._image_size: tuple[int, int] = (640, 480)
        self._recording = False
        self._wait_for_base_tf = False
        self._first_raw_t: float | None = None
        self._warmup_until_t: float = 0.0
        node.create_subscription(String, "/perception/detections_json", self._on_json, 20)

    def _on_json(self, msg: String) -> None:
        if not self._recording:
            return
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        objs, sz = parse_detections_payload(payload)
        self._image_size = sz
        now = time.monotonic()
        if self._first_raw_t is None:
            self._first_raw_t = now
            if self._warmup_until_t < 0.0:
                self._warmup_until_t = now + abs(self._warmup_until_t)
        if now < self._warmup_until_t:
            # Discard early D435 auto-exposure & TF startup frames (often dark / empty)
            return
        if self._wait_for_base_tf and (now - self._first_raw_t) >= 3.0:
            self._wait_for_base_tf = False
        if self._wait_for_base_tf and objs and all(o.position_base_m is None for o in objs):
            # Ignore early frames published before /tf_static (base_footprint -> camera_color_optical_frame) arrives
            return
        self._frames.append(objs)

    def scan_objects(
        self,
        min_frames: int = 4,
        startup_timeout_s: float = 12.0,
        collect_timeout_s: float = 3.0,
        manage_perception: bool = True,
        conf_threshold: float | None = None,
        model_path: str | None = None,
        require_base_tf: bool = True,
        camera_warmup_s: float = 1.2,
    ) -> tuple[list[TableObject], tuple[int, int], int]:
        """Collect multi-frame YOLO+depth detections, then release D435 & GPU cleanly."""
        self._frames.clear()
        self._first_raw_t = None
        # Negative sentinel tells _on_json to start the warmup timer on the first received frame
        self._warmup_until_t = -abs(float(camera_warmup_s)) if (manage_perception and camera_warmup_s > 0.0) else 0.0
        self._wait_for_base_tf = bool(require_base_tf)
        ctx = (
            OnDemandPerception(
                start_camera=True,
                start_yolo=True,
                conf_threshold=conf_threshold,
                model_path=model_path,
            )
            if manage_perception
            else None
        )

        if ctx is not None:
            ctx.__enter__()
        try:
            self._recording = True
            # Wait for D435 auto-exposure warmup + first valid YOLO frame (with base_footprint 3D TF).
            # If TF is genuinely unavailable for >3.0 s after first raw frame, fall back to 2D frames.
            t0 = time.monotonic()
            while rclpy.ok() and not self._frames and (time.monotonic() - t0) < startup_timeout_s:
                rclpy.spin_once(self._node, timeout_sec=0.05)
                if (
                    self._wait_for_base_tf
                    and self._first_raw_t is not None
                    and (time.monotonic() - self._first_raw_t) >= 3.0
                ):
                    self._wait_for_base_tf = False

            if not self._frames:
                return [], self._image_size, 0

            # Collect additional frames for flicker filtering
            t1 = time.monotonic()
            while rclpy.ok() and len(self._frames) < min_frames and (time.monotonic() - t1) < collect_timeout_s:
                rclpy.spin_once(self._node, timeout_sec=0.05)
        finally:
            self._recording = False
            self._wait_for_base_tf = False
            self._warmup_until_t = 0.0
            if ctx is not None:
                ctx.__exit__(None, None, None)

        n_frames = len(self._frames)
        merged = aggregate_frames(self._frames, self.planner_cfg)
        return merged, self._image_size, n_frames

    def run_act_grasp(
        self,
        plan: GraspPlan,
        dry_run: bool = False,
        extra_args: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Run `can_grasp_dataset/run.sh infer --one-shot` for the selected arm/object/checkpoint."""
        can_dir = Path(self.act_cfg.can_grasp_dir).expanduser()
        run_sh = can_dir / "run.sh"
        if not run_sh.is_file():
            return {"grasped": False, "error": f"run.sh not found at {run_sh}"}

        with tempfile.NamedTemporaryFile(prefix="grasp_res_", suffix=".json", delete=False) as tf:
            res_path = Path(tf.name)

        num_steps, hz_rate = self.act_cfg.params_for(plan.arm, plan.target.class_name)
        cmd = [
            "bash",
            str(run_sh),
            "infer",
            "--arm", plan.arm,
            "--object", plan.target.class_name,
            "--model", str(Path(plan.policy_path).expanduser()),
            "--transport-pose", plan.carry_pose,
            "--num-steps", str(num_steps),
            "--hz-rate", str(hz_rate),
            "--max-s", str(self.act_cfg.max_s),
            "--max-retries", str(self.act_cfg.max_retries),
            "--device", self.act_cfg.device,
            "--auto-start",
            "--no-hud",
            "--one-shot",
            "--result-json", str(res_path),
            *([] if self.act_cfg.save_log else ["--no-log"]),
            *extra_args,
        ]
        if dry_run:
            cmd.append("--dry-run")

        self._node.get_logger().info(f"Launching ACT+FSM: {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=str(can_dir))

        outcome: dict[str, Any] = {
            "grasped": proc.returncode == 0 and not dry_run,
            "returncode": proc.returncode,
            "arm": plan.arm,
            "object": plan.target.class_name,
            "carry_pose": plan.carry_pose,
            "drop_poi": plan.drop_poi,
            "policy_path": plan.policy_path,
            "dry_run": dry_run,
        }
        if res_path.is_file():
            try:
                loaded = json.loads(res_path.read_text(encoding="utf-8"))
                outcome.update(loaded)
            except Exception:
                pass
            res_path.unlink(missing_ok=True)
        return outcome


def _default_config_path() -> str:
    try:
        return os.path.join(get_package_share_directory("household_perception"), "config", "table_demo.yaml")
    except Exception:
        return str(Path(__file__).resolve().parents[1] / "config" / "table_demo.yaml")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3: scan table -> select object & arm -> strafe -> ACT+FSM grasp.")
    ap.add_argument("--config", default=_default_config_path(), help="Path to table_demo.yaml")
    ap.add_argument("--scan-only", action="store_true", help="Only scan & print planned object/arm/strafe (no motion/ACT)")
    ap.add_argument("--dry-run", action="store_true", help="Scan live + run ACT --dry-run (no arm/base motion)")
    ap.add_argument("--no-strafe", action="store_true", help="Skip lateral swerve strafe before ACT")
    ap.add_argument("--use-existing-yolo", action="store_true", help="Subscribe to already-running YOLO instead of launching D435+YOLO")
    ap.add_argument("--conf", type=float, default=None, help="Optional YOLO confidence threshold override")
    ap.add_argument("--frames", type=int, default=4, help="Number of YOLO frames to aggregate (default: 4)")
    ap.add_argument("--held-left", default=None, help="Mark left arm as already holding an object class")
    ap.add_argument("--held-right", default=None, help="Mark right arm as already holding an object class")
    args, ros_args = ap.parse_known_args(argv)

    planner_cfg = TablePlannerConfig.from_yaml(args.config)
    act_cfg = ActRunnerConfig.from_yaml(args.config)
    held = {"left": args.held_left, "right": args.held_right}

    rclpy.init(args=ros_args)
    node = Node("grasp_bridge")
    bridge = GraspBridge(node, planner_cfg, act_cfg)
    raw_cfg = yaml.safe_load(Path(args.config).expanduser().read_text(encoding="utf-8")) if Path(args.config).expanduser().is_file() else {}
    yolo_model = ((raw_cfg or {}).get("mission") or {}).get("yolo_model")
    try:
        objs, img_sz, n_frames = bridge.scan_objects(
            min_frames=args.frames,
            manage_perception=not args.use_existing_yolo,
            conf_threshold=args.conf,
            model_path=yolo_model,
        )
        print(f"=== TABLE SCAN ({n_frames} frames, {img_sz[0]}x{img_sz[1]}) ===", flush=True)
        for o in objs:
            pos = f"base=({o.position_base_m[0]:+.2f},{o.position_base_m[1]:+.2f},{o.position_base_m[2]:+.2f})m" if o.position_base_m else "no-depth"
            print(f"  - {o.class_name:10s} score={o.score:.2f} area={o.area_px:6.0f}px {pos}", flush=True)

        plan = select_next_target(objs, image_width=img_sz[0], held_arms=held, cfg=planner_cfg)
        if plan is None:
            print("PLAN: no eligible graspable object found on table.", flush=True)
            return 0 if args.scan_only else 2

        print(
            f"PLAN: target={plan.target.class_name} ({plan.reason}) | total_table_objects={plan.total_table_objects} | "
            f"arm={plan.arm} | strafe_dy={plan.strafe_dy_m:+.3f}m | policy={plan.policy_path} | "
            f"carry={plan.carry_pose} -> drop={plan.drop_poi}",
            flush=True,
        )
        if args.scan_only:
            return 0

        if not args.no_strafe and not args.dry_run and abs(plan.strafe_dy_m) > 1e-3:
            from household_navigation.fine_align_node import FineAlignRunner

            align = FineAlignRunner(node)
            ok, msg = align.strafe(plan.strafe_dy_m)
            print(f"STRAFE: {'OK' if ok else 'FAIL'} — {msg}", flush=True)
            if not ok:
                return 3

        outcome = bridge.run_act_grasp(plan, dry_run=args.dry_run)
        print("ACT OUTCOME:", json.dumps(outcome, indent=2), flush=True)
        return 0 if (outcome.get("grasped") or (args.dry_run and outcome.get("returncode") == 0)) else 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
