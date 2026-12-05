#!/usr/bin/env python3
"""FSM-driven policy inference for single-arm object grasping (can, cup, bowl) on VLA_Bot.

Reuses RobotCell + SafetyClamp + GripMonitor + EndRule + InferenceFSM from
`vla_can_grasp`:
  - Runs the ACT policy at `--hz-rate` Hz with `--num-steps` (ACT n_action_steps).
  - Watches `GripMonitor` + `EndRule` for a confirmed grasp of the can.
  - On confirmed grasp: stops policy and smoothly moves to TRANSPORT (or HOME)
    while locking planar pitch (`shoulder_lift + elbow_flex + wrist_flex`) and
    `wrist_roll` so the can stays vertical, holding the gripper squeeze.
  - On timeout (`--max-s`) or dropped can during transport: opens gripper,
    returns to PICK_START, and auto-retries up to `--max-retries` times (default 3)
    before waiting for operator input.

Examples:
    ./run.sh infer --num-steps 50 --hz-rate 30
    ./run.sh infer --num-steps 40 --hz-rate 60 --max-retries 3 --max-s 20
    ./run.sh infer --model ~/outputs/act_vla_can_right_v1_best --num-steps 50 --hz-rate 60 --dry-run

Keys (HUD window, or letter + Enter with --no-hud):
    Space / Enter  start / pause / retry cycle after FAILED or HOLDING
    o              open gripper (release held can)
    s              smoothly move to PICK_START pose
    h              smoothly park to HOME pose
    q / Esc        stop and release torque (park to HOME first!)
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vla_can_grasp.config import ACTION_KEYS, JOINTS, OBJECT_TYPES, load_config, resolve_path
from vla_can_grasp.grip import GripMonitor, GripReading, GripState
from vla_can_grasp.infer_fsm import InferenceFSM, InferPhase, StuckLoopDetector
from vla_can_grasp.loop import Ticker, stdin_line
from vla_can_grasp.recording import EndRule

DEFAULT_MODEL = "~/outputs/act_vla_can_right_v1_best"
WINDOW = "vla-can-grasp-inference"


def _import_inference_helpers():
    try:
        from lerobot.common.control_utils import predict_action
    except ImportError:
        from lerobot.utils.control_utils import predict_action
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    return predict_action, get_policy_class, make_pre_post_processors


def resolve_pretrained_dir(model_arg: str, ckpt_step: str | None = None) -> Path:
    p = resolve_path(model_arg)
    if (p / "config.json").is_file() and (p / "model.safetensors").is_file():
        return p
    if (p / "pretrained_model" / "config.json").is_file():
        return p / "pretrained_model"
    step = ckpt_step or "last"
    cand = p / "checkpoints" / step / "pretrained_model"
    if (cand / "config.json").is_file():
        return cand
    raise FileNotFoundError(f"Could not locate pretrained model directory under {p}")


def _scale_config_for_hz(cfg, hz: int):
    """Scale tick-based SafetyClamp and GripMonitor parameters so physical rates stay constant."""
    if hz == cfg.fps:
        return cfg
    ratio = cfg.fps / float(hz)
    inv_ratio = float(hz) / cfg.fps
    new_safety = replace(
        cfg.safety,
        max_velocity={j: v * ratio for j, v in cfg.safety.max_velocity.items()},
        max_accel={j: a * (ratio * ratio) for j, a in cfg.safety.max_accel.items()},
        watchdog_ticks=max(2, round(cfg.safety.watchdog_ticks * inv_ratio)),
    )
    new_grip = replace(
        cfg.grip,
        hysteresis_ticks=max(1, round(cfg.grip.hysteresis_ticks * inv_ratio)),
        history_ticks=max(4, round(cfg.grip.history_ticks * inv_ratio)),
        settle_ticks=max(1, round(cfg.grip.settle_ticks * inv_ratio)),
    )
    return replace(cfg, fps=hz, safety=new_safety, grip=new_grip)


def _render_hud(
    obs: dict[str, Any],
    camera_map: dict[str, str],
    fsm: InferenceFSM,
    reading: GripReading,
    elapsed_s: float,
    hz_meas: float,
    infer_ms: float,
    arm: str,
    n_action_steps: int | None,
) -> int:
    import cv2

    tiles = []
    for ds_key, feed_key in camera_map.items():
        img = obs.get(feed_key)
        if img is None or img.ndim != 3:
            tile = np.zeros((360, 480, 3), dtype=np.uint8)
        else:
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            tile = cv2.resize(bgr, (480, 360))
        cv2.putText(tile, f"{ds_key} ({feed_key})", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(tile)
    top_row = np.hstack(tiles) if tiles else np.zeros((360, 960, 3), dtype=np.uint8)

    w = top_row.shape[1]
    panel = np.full((155, w, 3), 28, dtype=np.uint8)
    colours = {
        InferPhase.MOVING_TO_START: (175, 110, 30),
        InferPhase.READY: (40, 150, 200),
        InferPhase.RUNNING: (40, 170, 70),
        InferPhase.TRANSPORTING: (190, 130, 30),
        InferPhase.VERIFYING_HOLD: (160, 190, 40),
        InferPhase.HOLDING: (40, 190, 110),
        InferPhase.RETRY_RESET: (0, 140, 220),
        InferPhase.FAILED: (50, 50, 220),
        InferPhase.PARKING: (150, 110, 40),
        InferPhase.PARKED: (100, 100, 100),
    }
    col = colours.get(fsm.phase, (120, 120, 120))
    cv2.rectangle(panel, (0, 0), (w, 40), col, -1)

    att = f"att {fsm.attempt}/{fsm.total_attempts_allowed}"
    t_str = f"t={elapsed_s:4.1f}/{fsm.max_episode_s:g}s" if fsm.phase is InferPhase.RUNNING else f"ok={fsm.successes}"
    k_str = f"k={n_action_steps}" if n_action_steps is not None else ""
    cv2.putText(
        panel,
        f"{fsm.phase.value}  [{arm}]  {att}  {t_str}  {k_str}  {hz_meas:4.1f}Hz  {infer_ms:4.1f}ms",
        (12, 28),
        cv2.FONT_HERSHEY_DUPLEX,
        0.62,
        (245, 245, 245),
        1,
    )

    grip_colours = {
        GripState.HOLDING: (80, 220, 80),
        GripState.EMPTY: (80, 80, 235),
        GripState.SLIPPING: (0, 175, 255),
        GripState.MULTIPLE: (0, 175, 255),
        GripState.OPENING: (210, 170, 110),
        GripState.UNKNOWN: (150, 150, 150),
    }
    ap_s = "--" if reading.aperture is None else f"{reading.aperture:5.1f}"
    ld_s = "--" if reading.load is None else f"{reading.load:5.0f}"
    cv2.putText(
        panel,
        f"GRIP: {reading.state.value:<8s}  ap={ap_s}  load={ld_s}  ({reading.reason})",
        (12, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        grip_colours.get(reading.state, (200, 200, 200)),
        1,
    )
    msg_col = (225, 225, 225) if fsm.last_ok else (80, 120, 245)
    cv2.putText(panel, fsm.last_msg[:110], (12, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.54, msg_col, 1)
    cv2.putText(
        panel,
        "Keys: [Space]=start/pause/retry  [o]=open gripper  [s]=PICK_START  [h]=HOME  [q/Esc]=quit",
        (12, 138),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (165, 165, 165),
        1,
    )
    canvas = np.vstack([top_row, panel])
    cv2.imshow(WINDOW, canvas)
    return cv2.waitKey(1) & 0xFF


def _poll_key(use_hud: bool, cv_key: int) -> str | None:
    if use_hud and cv_key not in (-1, 255):
        if cv_key == 27:
            return "quit"
        ch = chr(cv_key).lower() if 0 <= cv_key < 128 else ""
        if ch == " ":
            return "toggle"
        if ch == "o":
            return "open_gripper"
        if ch == "s":
            return "pick_start"
        if ch == "h":
            return "home"
        if ch == "q":
            return "quit"
    line = stdin_line()
    if line is not None:
        s = line.strip().lower()
        if s in ("", " ", "go", "start", "pause", "r", "retry"):
            return "toggle"
        if s in ("o", "open", "release"):
            return "open_gripper"
        if s in ("s", "start_pose", "pick_start"):
            return "pick_start"
        if s in ("h", "home", "park"):
            return "home"
        if s in ("q", "quit", "esc", "exit"):
            return "quit"
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--arm", choices=["left", "right"], default="right", help="which arm to run (default: right)")
    p.add_argument(
        "--object",
        dest="target_object",
        choices=list(OBJECT_TYPES),
        help="target object preset: can, cup, or bowl (default from config: can)",
    )
    p.add_argument("--config", help="explicit YAML config path (overrides --arm default)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"checkpoint directory (default: {DEFAULT_MODEL})")
    p.add_argument("--ckpt", help="checkpoint step under checkpoints/ (e.g. last or 020000)")
    p.add_argument(
        "--num-steps",
        "--n-action-steps",
        dest="num_steps",
        type=int,
        default=None,
        help="ACT n_action_steps per chunk (default: 60 right can, 100 right cup/bowl, 50 left can)",
    )
    p.add_argument(
        "--hz-rate",
        "--hz",
        dest="hz_rate",
        type=int,
        help="control loop frequency in Hz (default: 40 for left can, else from arm config e.g. 30)",
    )
    p.add_argument("--max-s", type=float, default=8.0, help="timeout per grasp attempt in seconds (default: 8.0)")
    p.add_argument(
        "--temporal-ensemble-coeff",
        "--temporal-ensemble",
        "--te",
        dest="temporal_ensemble_coeff",
        type=float,
        default=None,
        help="enable ACT temporal ensembling with exponential decay coeff (e.g. 0.01; forces n_action_steps=1; default: off)",
    )
    p.add_argument("--tail-s", type=float, default=0.10, help="seconds kept after grasp+lift takeover before transport (default: 0.10s)")
    p.add_argument("--verify-hold-s", type=float, default=0.45, help="static presence-check duration at transport pose (0 disables; default: 0.45s)")
    p.add_argument("--max-retries", type=int, default=3, help="automatic retries on stuck/miss/drop before waiting for operator (default: 3)")
    p.add_argument("--max-empty-closes", type=int, default=2, help="trigger stuck-loop retry after N OPEN->CLOSE empty cycles (0 disables; default: 2)")
    p.add_argument("--empty-open-thr", type=float, default=20.0, help="gripper aperture threshold to count as opened for stuck-loop detection (default: 20.0)")
    p.add_argument("--empty-close-thr", type=float, default=10.0, help="gripper aperture threshold to count as empty close for stuck-loop detection (default: 10.0)")
    p.add_argument("--stall-s", type=float, default=4.0, help="trigger stuck retry if all body joints move <=4 deg for this many seconds (0 disables; default: 4.0)")
    p.add_argument("--retry-lift-deg", type=float, default=20.0, help="shoulder_lift clearance lift (deg) before returning to PICK_START on retry (default: 20.0)")
    p.add_argument("--transport-pose", help="pose name in config to move to after grasp (default: TRANSPORT if defined, else HOME)")
    p.add_argument(
        "--keep-vertical",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="preserve gripper pitch and wrist_roll during transport so the can stays vertical (default: --keep-vertical)",
    )
    p.add_argument(
        "--blend",
        type=float,
        default=1.0,
        help="EMA blend alpha with current state (0.05..1.0; default: 1.0 = full policy target, still SafetyClamped)",
    )
    p.add_argument("--task", help="override task prompt string (default from config)")
    p.add_argument("--device", default="cuda", help="torch device (default: cuda, falls back to cpu)")
    p.add_argument(
        "--go-start",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="smoothly move arm to PICK_START on connect (default: --go-start)",
    )
    p.add_argument("--auto-start", action="store_true", help="start inference immediately without waiting for Space/Enter")
    p.add_argument(
        "--one-shot",
        action="store_true",
        help="headless mission mode: exit 0 (keeping holding torque ON) once HOLDING is reached, or exit 1 on FAILED",
    )
    p.add_argument("--result-json", help="optional path to write structured JSON outcome in --one-shot mode")
    p.add_argument("--no-camera-lock", action="store_true", help="skip V4L2 camera exposure/WB lock script")
    p.add_argument("--no-hud", action="store_true", help="run without OpenCV GUI window (control via terminal)")
    p.add_argument("--hud-every", type=int, default=3, help="render HUD every N ticks (default: 3)")
    p.add_argument(
        "--log-dir",
        default="logs",
        help="directory for per-tick inference CSV logs (default: logs/ inside can_grasp_dataset)",
    )
    p.add_argument("--no-log", action="store_true", help="disable per-tick CSV logging")
    p.add_argument("--dry-run", action="store_true", help="validate config/FSM + run 1 dummy inference without hardware")
    args = p.parse_args()

    if args.max_s <= 0:
        raise SystemExit("--max-s must be > 0")
    if args.max_retries < 0:
        raise SystemExit("--max-retries must be >= 0")

    raw_cfg = load_config(args.config, arm=args.arm)
    obj_name = args.target_object or raw_cfg.recording.default_object

    # Tuned per-(arm, object) ACT defaults (explicit CLI flags always override)
    policy_defaults = {
        ("right", "can"): (60, raw_cfg.fps),
        ("right", "cup"): (100, raw_cfg.fps),
        ("right", "bowl"): (100, raw_cfg.fps),
        ("left", "can"): (50, 40),
        ("left", "cup"): (100, raw_cfg.fps),
        ("left", "bowl"): (100, raw_cfg.fps),
    }
    def_num_steps, def_hz = policy_defaults.get((args.arm, obj_name), (30, raw_cfg.fps))
    num_steps = args.num_steps if args.num_steps is not None else def_num_steps
    hz = args.hz_rate if args.hz_rate is not None else def_hz
    if hz <= 0:
        raise SystemExit("--hz-rate must be > 0")
    cfg = _scale_config_for_hz(raw_cfg, hz)

    task_text = args.task or cfg.recording.preset_for(obj_name).task
    alpha = max(0.05, min(1.0, float(args.blend)))

    # Validate GripMonitor calibration up front (same check as record_can_grasp.py).
    grip = GripMonitor(cfg.grip)
    if grip.thresholds is None:
        raise SystemExit(f"[FAIL] {grip.calibration_problem}")

    if "HOME" not in cfg.poses:
        raise SystemExit(f"[FAIL] HOME pose not recorded in {cfg.path}; run `scripts/record_pose.py --arm {args.arm} HOME PICK_START`")
    home_pose = cfg.poses["HOME"]
    pick_start_pose = cfg.poses.get("PICK_START")
    if args.go_start and pick_start_pose is None:
        raise SystemExit(f"[FAIL] PICK_START pose not recorded in {cfg.path} (or pass --no-go-start)")

    if args.transport_pose:
        if args.transport_pose in cfg.poses:
            transport_pose_name = args.transport_pose
        elif args.one_shot:
            # Graceful fallback in automated runs if per-object carry pose wasn't recorded yet
            transport_pose_name = "TRANSPORT" if "TRANSPORT" in cfg.poses else "HOME"
            print(
                f"[WARN] Requested carry pose {args.transport_pose!r} not in {cfg.path}; falling back to {transport_pose_name!r}"
            )
        else:
            raise SystemExit(
                f"[FAIL] Transport pose {args.transport_pose!r} not in {cfg.path} (available: {sorted(cfg.poses)})"
            )
    else:
        obj_pose = f"TRANSPORT_{obj_name.upper()}"
        if obj_pose in cfg.poses:
            transport_pose_name = obj_pose
        elif "TRANSPORT" in cfg.poses:
            transport_pose_name = "TRANSPORT"
        else:
            transport_pose_name = "HOME"
    transport_pose = cfg.poses[transport_pose_name]
    lock_wrist_roll = bool(args.keep_vertical)

    pretrained_dir = resolve_pretrained_dir(args.model, args.ckpt)
    pol_cfg = json.loads((pretrained_dir / "config.json").read_text(encoding="utf-8"))

    # Verify DOF and camera keys against arm config.
    in_feats = pol_cfg.get("input_features") or {}
    out_feats = pol_cfg.get("output_features") or {}
    state_dim = (in_feats.get("observation.state") or {}).get("shape", [None])[0]
    action_dim = (out_feats.get("action") or {}).get("shape", [None])[0]
    if state_dim is not None and state_dim != len(JOINTS):
        raise SystemExit(f"[FAIL] Checkpoint state dim {state_dim} != {len(JOINTS)} ({JOINTS})")
    if action_dim is not None and action_dim != len(JOINTS):
        raise SystemExit(f"[FAIL] Checkpoint action dim {action_dim} != {len(JOINTS)} ({JOINTS})")

    expected_cams = sorted(
        k.removeprefix("observation.images.") for k in in_feats if k.startswith("observation.images.")
    )
    missing_cams = [c for c in expected_cams if c not in cfg.recording.camera_map]
    if missing_cams:
        raise SystemExit(
            f"[FAIL] Policy expects cameras {expected_cams}, but {cfg.path} camera_map has {dict(cfg.recording.camera_map)} "
            f"(missing: {missing_cams})"
        )

    device_str = args.device
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA not available, falling back to CPU.", file=sys.stderr)
        device_str = "cpu"
    device = torch.device(device_str)

    predict_action, get_policy_class, make_pre_post_processors = _import_inference_helpers()
    policy_cls = get_policy_class(pol_cfg["type"])
    policy = policy_cls.from_pretrained(pretrained_dir)
    if args.temporal_ensemble_coeff is not None:
        import math
        from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

        te_coeff = float(args.temporal_ensemble_coeff)
        if not math.isfinite(te_coeff):
            raise SystemExit(f"[FAIL] --temporal-ensemble-coeff must be finite (got {args.temporal_ensemble_coeff})")
        if not hasattr(policy.config, "temporal_ensemble_coeff"):
            raise SystemExit(f"[FAIL] Policy type {pol_cfg.get('type')!r} does not support temporal ensembling")
        chunk_size = getattr(policy.config, "chunk_size", None)
        if chunk_size is None:
            raise SystemExit("[FAIL] Policy config missing chunk_size for temporal ensembling")
        policy.config.temporal_ensemble_coeff = te_coeff
        policy.config.n_action_steps = 1
        policy.temporal_ensembler = ACTTemporalEnsembler(te_coeff, chunk_size)
    elif num_steps is not None:
        chunk_size = getattr(policy.config, "chunk_size", None)
        if num_steps < 1 or (chunk_size is not None and num_steps > chunk_size):
            raise SystemExit(f"[FAIL] --num-steps must be in 1..{chunk_size} (got {num_steps})")
        policy.config.n_action_steps = num_steps
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=pretrained_dir
    )
    policy.to(device)
    policy.eval()
    policy.reset()

    n_action_steps = getattr(policy.config, "n_action_steps", None)
    chunk_size = getattr(policy.config, "chunk_size", None)

    print(f"Config:       {cfg.path} (arm={cfg.arm.side}, robot_type={cfg.arm.robot_type})")
    print(f"Checkpoint:   {pretrained_dir} (type={pol_cfg.get('type')}, device={device})")
    te_val = getattr(policy.config, "temporal_ensemble_coeff", None)
    print(f"Policy chunk: chunk_size={chunk_size}, n_action_steps={n_action_steps}, temporal_ensemble_coeff={te_val}")
    print(f"Control:      hz_rate={hz} Hz, max_s={args.max_s:g}s, tail_s={args.tail_s:g}s, max_retries={args.max_retries}, blend={alpha}")
    print(f"Stuck detect: max_empty_closes={args.max_empty_closes} (open>={args.empty_open_thr:g} -> close<={args.empty_close_thr:g}), stall_s={args.stall_s:g}s, retry_lift={args.retry_lift_deg:g}deg")
    print(f"Transport:    pose={transport_pose_name}, keep_vertical={args.keep_vertical}, lock_wrist_roll={lock_wrist_roll}")
    print(f"              target={ {k.removesuffix('.pos'): round(v, 1) for k, v in transport_pose.items() if k != 'gripper.pos'} }")
    print(f"Cameras:      { {k: cfg.recording.camera_map[k] for k in expected_cams} }")
    print(f"Gripper thr:  empty_one={grip.thresholds.empty_one:.2f} (closed_is_low={grip.thresholds.closed_is_low})")
    print(f"Task:         {task_text}")

    end_rule = EndRule(
        lift_deg=cfg.fsm.takeover_lift_deg,
        holding_s=cfg.fsm.takeover_after_holding_s,
        tail_s=args.tail_s,
        lift_sign=cfg.fsm.lift_sign,
    )
    stuck_detector = StuckLoopDetector(
        max_empty_closes=args.max_empty_closes,
        open_thr=args.empty_open_thr,
        close_thr=args.empty_close_thr,
        stall_s=args.stall_s,
    )
    fsm = InferenceFSM(
        fsm_cfg=cfg.fsm,
        fps=hz,
        pick_start_pose=pick_start_pose,
        transport_pose=transport_pose,
        home_pose=home_pose,
        wrist_flex_limits=cfg.safety.limits["wrist_flex"],
        shoulder_lift_limits=cfg.safety.limits["shoulder_lift"],
        end_rule=end_rule,
        stuck_detector=stuck_detector,
        max_episode_s=args.max_s,
        max_retries=args.max_retries,
        retry_lift_deg=args.retry_lift_deg,
        go_start=args.go_start,
        auto_start=args.auto_start,
        keep_vertical=args.keep_vertical,
        lock_wrist_roll=lock_wrist_roll,
        drop_confirm_ticks=max(3, round(5 * hz / raw_cfg.fps)),
        verify_hold_s=args.verify_hold_s,
        target_object=obj_name,
    )

    if args.dry_run:
        dummy_obs: dict[str, Any] = {"observation.state": np.zeros(len(JOINTS), dtype=np.float32)}
        for ds_key in expected_cams:
            spec = cfg.cameras[cfg.recording.camera_map[ds_key]]
            dummy_obs[f"observation.images.{ds_key}"] = np.zeros((spec.height, spec.width, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        act = predict_action(
            observation=dummy_obs,
            policy=policy,
            device=device,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            use_amp=getattr(policy.config, "use_amp", False),
            task=task_text,
            robot_type=cfg.arm.robot_type,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        vals = np.asarray(act.detach().cpu().numpy(), dtype=np.float32).squeeze()
        print(f"[OK] Dry-run inference succeeded in {dt_ms:.1f} ms -> action shape={vals.shape}")
        print("     sample action:", {k: round(float(v), 2) for k, v in zip(ACTION_KEYS, vals)})
        return

    use_hud = not args.no_hud
    if use_hud:
        from vla_can_grasp.viz import gui_problem

        problem = gui_problem()
        if problem:
            print(f"[WARN] {problem} Falling back to --no-hud.", file=sys.stderr)
            use_hud = False

    from vla_can_grasp.hardware import RobotCell

    cam_keys = [cfg.recording.camera_map[k] for k in expected_cams]
    log_fp = None
    log_writer = None
    log_path: Path | None = None
    if not args.no_log:
        log_dir = resolve_path(args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = log_dir / f"infer_{cfg.arm.side}_{stamp}.csv"
        log_fp = log_path.open("w", newline="", encoding="utf-8")
        log_writer = csv.writer(log_fp)
        log_writer.writerow(
            [
                "t_rel_s",
                "tick",
                "phase",
                "attempt",
                "retries_used",
                "grip_state",
                "grip_raw",
                "grip_reason",
                "aperture",
                "load",
                "slope",
                "infer_ms",
                "event",
                *[f"obs_{j}" for j in JOINTS],
                *[f"cmd_{j}" for j in JOINTS],
            ]
        )
        print(f"Logging to:   {log_path}")

    with RobotCell(
        cfg,
        follower=True,
        leader=False,
        cameras=cam_keys,
        lock_cameras=not args.no_camera_lock,
    ) as cell:
        obs = cell.get_observation()
        init_msg = fsm.initialize({k: float(obs[k]) for k in ACTION_KEYS})
        print(f"[{fsm.phase.value}] {init_msg}")

        ticker = Ticker(hz)
        tick = 0
        t_log0 = time.monotonic()
        infer_ms = 0.0
        last_sent = dict(cell.clamp.output or {k: float(obs[k]) for k in ACTION_KEYS})
        one_shot_outcome: dict[str, Any] = {
            "grasped": False,
            "arm": cfg.arm.side,
            "object": obj_name,
            "carry_pose": transport_pose_name,
            "attempts": 0,
            "phase": fsm.phase.value,
        }
        try:
            while True:
                now = time.monotonic()
                obs = cell.get_observation()
                reading = grip.update(
                    obs["gripper.pos"],
                    last_sent["gripper.pos"],
                    obs.get("gripper.load"),
                    now=now,
                )

                cv_key = -1
                if use_hud and (tick % max(1, args.hud_every) == 0):
                    elapsed = max(0.0, now - fsm.t0) if fsm.phase is InferPhase.RUNNING else 0.0
                    cv_key = _render_hud(
                        obs,
                        {k: cfg.recording.camera_map[k] for k in expected_cams},
                        fsm,
                        reading,
                        elapsed,
                        ticker.rate,
                        infer_ms,
                        cfg.arm.side,
                        n_action_steps,
                    )
                ev = _poll_key(use_hud, cv_key)

                status = fsm.step(
                    now=now,
                    obs=obs,
                    clamp_output=last_sent,
                    reading=reading,
                    key=ev,
                )
                if status.event_message:
                    print(f"[{status.phase.value}] {status.event_message}")
                if args.one_shot and status.phase is InferPhase.HOLDING:
                    # Keep holding torque ON across serial disconnect so the arm carries the object safely!
                    cell.keep_torque_on_disconnect = True
                    one_shot_outcome.update(
                        {"grasped": True, "attempts": fsm.attempt, "phase": status.phase.value}
                    )
                    print(f"[ONE_SHOT] Grasp confirmed in {transport_pose_name}; keeping torque ON and exiting.")
                    break
                if args.one_shot and status.phase is InferPhase.FAILED:
                    one_shot_outcome.update(
                        {"grasped": False, "attempts": fsm.attempt, "phase": status.phase.value}
                    )
                    print("[ONE_SHOT] Exhausted grasp retries; parking to HOME before exit.")
                    st2 = fsm.step(now=now, obs=obs, clamp_output=last_sent, reading=reading, key="home")
                    if st2.command:
                        last_sent = cell.send(st2.command)
                    if st2.phase is InferPhase.FAILED:
                        # Safety guard: never spin in FAILED if parking could not start
                        break
                    continue
                if args.one_shot and status.phase is InferPhase.PARKED and not one_shot_outcome["grasped"]:
                    break
                if status.should_exit:
                    break
                if status.need_policy_reset:
                    policy.reset()

                if status.run_policy:
                    state_vec = np.array([obs[k] for k in ACTION_KEYS], dtype=np.float32)
                    policy_obs: dict[str, Any] = {"observation.state": state_vec}
                    for ds_key in expected_cams:
                        policy_obs[f"observation.images.{ds_key}"] = np.asarray(obs[cfg.recording.camera_map[ds_key]])
                    t_inf = time.perf_counter()
                    act = predict_action(
                        observation=policy_obs,
                        policy=policy,
                        device=device,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        use_amp=getattr(policy.config, "use_amp", False),
                        task=task_text,
                        robot_type=cfg.arm.robot_type,
                    )
                    infer_ms = (time.perf_counter() - t_inf) * 1000.0
                    vals = np.asarray(act.detach().cpu().numpy(), dtype=np.float32).squeeze()
                    blended = (1.0 - alpha) * state_vec + alpha * vals
                    cmd = {k: float(v) for k, v in zip(ACTION_KEYS, blended)}
                    last_sent = cell.send(cmd)
                else:
                    last_sent = cell.send(status.command)

                if log_writer is not None:
                    log_writer.writerow(
                        [
                            f"{now - t_log0:.4f}",
                            tick,
                            fsm.phase.value,
                            fsm.attempt,
                            fsm.retries_used,
                            reading.state.value,
                            reading.raw.value,
                            reading.reason,
                            "" if reading.aperture is None else f"{reading.aperture:.3f}",
                            "" if reading.load is None else f"{reading.load:.1f}",
                            "" if reading.slope is None else f"{reading.slope:.3f}",
                            f"{infer_ms:.2f}",
                            status.event_message or "",
                            *[f"{float(obs[k]):.3f}" for k in ACTION_KEYS],
                            *[f"{float(last_sent[k]):.3f}" for k in ACTION_KEYS],
                        ]
                    )
                    if tick % hz == 0 and log_fp is not None:
                        log_fp.flush()

                tick += 1
                ticker.wait()
        except KeyboardInterrupt:
            print("\nStopped inference (Ctrl+C).")
        finally:
            if log_fp is not None:
                log_fp.flush()
                log_fp.close()
                print(f"Saved log:    {log_path} ({tick} ticks)")
            if use_hud:
                import cv2

                cv2.destroyAllWindows()
            if args.result_json:
                rpath = Path(args.result_json).expanduser()
                rpath.parent.mkdir(parents=True, exist_ok=True)
                rpath.write_text(json.dumps(one_shot_outcome, indent=2), encoding="utf-8")
                print(f"Saved result: {rpath}")
    if args.one_shot:
        sys.exit(0 if one_shot_outcome["grasped"] else 1)


if __name__ == "__main__":
    main()
