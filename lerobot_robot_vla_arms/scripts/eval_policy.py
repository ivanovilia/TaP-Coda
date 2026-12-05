#!/usr/bin/env python3
"""Evaluate / deploy a trained ACT or SmolVLA checkpoint on VLA_Bot (through SafetyClamp or lerobot-rollout).

Examples:
    # Inspect checkpoint features & verify they match our 14-DOF / 7-DOF config (no hardware needed):
    python scripts/eval_policy.py --model ~/outputs/act_vla_bimanual --dry-run

    # Run safe clamped live inference through BimanualCell + SafetyClamp:
    python scripts/eval_policy.py --model ~/outputs/act_vla_bimanual --task "Fold the cloth" --hz 30

    # Or delegate to standard `lerobot-rollout`:
    python scripts/eval_policy.py --standard --model ~/outputs/act_vla_bimanual --task "Fold the cloth"
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import lerobot_robot_vla_arms  # noqa: F401
from lerobot_robot_vla_arms.bench_config import DEFAULT_CONFIG_PATH, load_bench_config, resolve_path
from lerobot_robot_vla_arms.runtime import BimanualCell
from lerobot_robot_vla_arms.viz import MosaicWindow


def _import_inference_helpers():
    """predict_action / get_safe_torch_device moved between LeRobot releases; accept both layouts."""
    try:
        from lerobot.common.control_utils import predict_action
    except ImportError:
        from lerobot.utils.control_utils import predict_action
    try:
        from lerobot.utils.device_utils import get_safe_torch_device
    except ImportError:
        from lerobot.utils.utils import get_safe_torch_device
    return predict_action, get_safe_torch_device


def policy_image_keys(pol_cfg: dict) -> set[str] | None:
    """Camera keys the checkpoint expects (``observation.images.<key>``), or None if unknown."""
    feats = pol_cfg.get("input_features") or {}
    keys = {k.removeprefix("observation.images.") for k in feats if k.startswith("observation.images.")}
    return keys or None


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
    raise FileNotFoundError(f"Could not locate pretrained_model directory under {p}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--model", help="Path to checkpoint or training run directory")
    p.add_argument("--ckpt", help="Checkpoint step name (e.g. 020000 or last)")
    p.add_argument("--arms", choices=("both", "left", "right"), default="both")
    p.add_argument("--task", help="Task prompt for VLA / language-conditioned policies")
    p.add_argument("--hz", type=int, help="Control loop Hz (default: 30)")
    p.add_argument("--blend", type=float, default=0.35, help="EMA smoothing alpha (0..1, 1.0 = unblended; still clamped!)")
    p.add_argument("--duration", type=float, default=60.0, help="Rollout duration in seconds")
    p.add_argument("--no-window", action="store_true", help="Do not show the camera mosaic")
    p.add_argument("--no-rate-limit", action="store_true",
                   help="Position limits only (default for inference: vel/accel clamp from config stays ON)")
    p.add_argument("--dry-run", action="store_true", help="Inspect checkpoint config vs robot features without hardware")
    p.add_argument("--standard", action="store_true", help="Delegate to standard `lerobot-rollout` CLI")
    args, extra = p.parse_known_args()

    cfg = load_bench_config(args.config)
    model_str = args.model or str(cfg.policy.get("path", ""))
    if not model_str:
        raise SystemExit("Pass --model /path/to/checkpoint")
    pretrained_dir = resolve_pretrained_dir(model_str, args.ckpt)
    pol_cfg = json.loads((pretrained_dir / "config.json").read_text(encoding="utf-8"))

    robot_cfg = (
        cfg.to_bimanual_follower_config(include_cameras=True)
        if args.arms == "both"
        else cfg.to_single_follower_config(args.arms, include_cameras=True)
    )

    from lerobot.robots import make_robot_from_config

    dummy_robot = make_robot_from_config(robot_cfg)
    joint_keys = list(dummy_robot.action_features.keys())

    print(f"Checkpoint:   {pretrained_dir}")
    print(f"Policy type:  {pol_cfg.get('type')}")
    print(f"Robot type:   {dummy_robot.name} ({len(joint_keys)} DOF: {joint_keys})")

    out_shapes = (pol_cfg.get("output_features") or {}).get("action", {}).get("shape", [])
    if out_shapes and out_shapes[0] != len(joint_keys):
        raise SystemExit(
            f"[FAIL] Checkpoint action dim {out_shapes[0]} != robot DOF {len(joint_keys)}!"
        )

    if args.dry_run:
        print("[OK] Dry-run check passed (action dimensions match).")
        return

    task_text = args.task or str(cfg.dataset.get("single_task", "Manipulate the object"))
    hz = args.hz or cfg.fps

    if args.standard:
        bin_path = shutil.which("lerobot-rollout")
        cmd = [bin_path] if bin_path else [sys.executable, "-m", "lerobot.scripts.lerobot_rollout"]
        cmd.extend(
            [
                "--strategy.type=base",
                f"--policy.path={pretrained_dir}",
                f"--robot.type={dummy_robot.name}",
                f"--task={task_text}",
                f"--duration={args.duration}",
                *extra,
            ]
        )
        if args.arms == "both":
            cmd.extend(
                [
                    f"--robot.id={cfg.bimanual_follower_id}",
                    f"--robot.left_arm_config.port={cfg.left_follower.port}",
                    f"--robot.right_arm_config.port={cfg.right_follower.port}",
                ]
            )
        else:
            arm = cfg.get_arm(f"{args.arms}_follower")
            cmd.extend([f"--robot.id={arm.id}", f"--robot.port={arm.port}"])
        print(">>> Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        return

    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    predict_action, get_safe_torch_device = _import_inference_helpers()

    policy_cls = get_policy_class(pol_cfg["type"])
    policy = policy_cls.from_pretrained(pretrained_dir)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=pretrained_dir
    )
    device = get_safe_torch_device(str(cfg.policy.get("device", "cuda")))
    policy.to(device)
    policy.eval()

    alpha = max(0.05, min(1.0, float(args.blend)))
    period = 1.0 / max(1, hz)
    wanted_images = policy_image_keys(pol_cfg)
    if wanted_images is not None:
        print(f"Policy cameras: {sorted(wanted_images)}")
    if args.no_rate_limit:
        cfg.safety.rate_limit = False
    win = MosaicWindow("VLA_Bot policy", enabled=not args.no_window)

    with BimanualCell(cfg, arms=args.arms, followers=True, leaders=False, cameras=True) as cell:
        print(f"[LIVE] Running policy @ {hz} Hz for {args.duration:.0f}s (alpha={alpha}). Ctrl+C to stop.")
        t_start = time.monotonic()
        try:
            while time.monotonic() - t_start < args.duration:
                t0 = time.perf_counter()
                obs_raw = cell.get_observation()
                state = np.array([obs_raw[k] for k in joint_keys], dtype=np.float32)
                policy_obs: dict[str, object] = {"observation.state": state}
                for k, v in obs_raw.items():
                    if k.endswith(".pos"):
                        continue
                    if wanted_images is not None and k not in wanted_images:
                        continue  # e.g. depth recorded but the policy was trained RGB-only
                    policy_obs[f"observation.images.{k}"] = np.asarray(v)
                if wanted_images is not None:
                    missing = wanted_images - {k.removeprefix("observation.images.") for k in policy_obs}
                    if missing:
                        raise SystemExit(f"[FAIL] policy expects cameras {sorted(missing)} which are not enabled in robot.yaml")

                with torch.inference_mode():
                    act_tensor = predict_action(
                        observation=policy_obs,
                        policy=policy,
                        device=device,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        use_amp=getattr(policy.config, "use_amp", False),
                        task=task_text,
                        robot_type=cell.robot.robot_type,
                    )
                vals = np.asarray(act_tensor.detach().cpu().numpy(), dtype=np.float32).squeeze()
                blended = (1.0 - alpha) * state + alpha * vals
                cell.send({k: float(v) for k, v in zip(joint_keys, blended)})
                if win.enabled:
                    elapsed = time.monotonic() - t_start
                    key = win.show(obs_raw, status_lines=[f"POLICY {pol_cfg.get('type')}  t={elapsed:5.1f}/{args.duration:.0f}s  task: {task_text}", "q = stop"])
                    if key in ("q", "\x1b"):
                        break
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
        except KeyboardInterrupt:
            print("\nStopped policy rollout.")
        finally:
            win.close()


if __name__ == "__main__":
    main()
