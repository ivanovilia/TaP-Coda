"""FSM-driven dataset recorder for single-arm object grasping (can, cup, bowl) on VLA_Bot.

Examples:
    python scripts/record_can_grasp.py --arm right --object can  --name can-r-01  --scene table,upright,330ml --episodes 20
    python scripts/record_can_grasp.py --arm right --object cup  --name cup-r-01  --scene table,plastic       --episodes 20
    python scripts/record_can_grasp.py --arm left  --object bowl --name bowl-l-01 --scene table,rim-grasp     --episodes 20
    python scripts/record_can_grasp.py --arm right --object cup  --name rec-01 --kind recovery --scene slip   --episodes 10
    python scripts/record_can_grasp.py --arm right --object bowl --name val-01 --kind val --scene mixed       --episodes 10

One episode = one single-arm grasp of the chosen target object (`--object can|cup|bowl`):
  pick, val  Move the leader to PICK_START and hold still -> ARMED.
             Start reaching -> recording begins automatically on first movement
             (plus 0.2 s pre-roll). Grasp and lift -> GripMonitor detects HOLDING
             and EndRule detects lift/hold + tail_s, then auto-saves!
  recovery   Set up a failure state (e.g. missed/tipped object), hold still, press Space -> ARMED.

Keys (HUD window, or letter + Enter with --no-hud):
  Space / n / d  discard episode in progress and stay live on teleop (return to PICK_START)
  e              end now and save (manual override if GripMonitor didn't trigger)
  x              flag last saved episode as bad (build_dataset.py will drop it)
  Space          in free/recovery WAIT mode: arm next episode
  q              stop recording (arm stays live under teleop so you can rest it safely)
  Esc            end session and release torque (arm goes limp — rest it first!)
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from vla_can_grasp.config import ACTION_KEYS, OBJECT_TYPES, load_config
from vla_can_grasp.fsm import RecordingFSM, RecPhase
from vla_can_grasp.grip import GripMonitor
from vla_can_grasp.recording import (
    HELD,
    EndRule,
    EpisodeWriter,
    PreRoll,
    SessionInfo,
    StartGate,
)

WINDOW = "vla-can-grasp-recorder"
KEYS = {
    ord("n"): "discard",
    ord("d"): "discard",
    ord("g"): "retry",
    ord("e"): "end",
    ord("x"): "flag",
    ord(" "): "arm",
    ord("q"): "quit",
    27: "release",
}
KEYS.update({ord(chr(k).upper()): v for k, v in list(KEYS.items()) if chr(k).isalpha()})
TERMINAL_KEYS = {
    "n": "discard",
    "d": "discard",
    "g": "retry",
    "e": "end",
    "x": "flag",
    "": "arm",
    " ": "arm",
    "q": "quit",
    "esc": "release",
    "\x1b": "release",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--arm", choices=["left", "right"], default="right", help="which arm to record (default: right)")
    p.add_argument(
        "--object",
        dest="target_object",
        choices=list(OBJECT_TYPES),
        help="target object preset: can, cup, or bowl (default from config: can)",
    )
    p.add_argument("--config", help="explicit YAML config path (overrides --arm default)")
    p.add_argument("--name", required=True, help="session name, e.g. can-r-01")
    p.add_argument("--scene", required=True, help="comma-separated tags, e.g. table,upright,330ml")
    p.add_argument("--kind", choices=["pick", "recovery", "val"], default="pick")
    p.add_argument("--start", choices=["pick_start", "free"], help="default: free for recovery, else pick_start")
    p.add_argument("--episodes", type=int, help="stop after saving this many episodes (default: until q)")
    p.add_argument("--base", help="optional existing LeRobot dataset whose schema/encoder to match")
    p.add_argument("--out", help="parent folder for recorded sessions (default from config)")
    p.add_argument("--task", help="override task prompt string (default from config)")
    p.add_argument("--start-tolerance", type=float, default=8.0, help="deg from PICK_START (body joints)")
    p.add_argument("--tail-s", type=float, default=0.25, help="seconds kept after automatic grasp+lift takeover")
    p.add_argument("--max-s", type=float, default=20.0, help="auto-discard episode if no grasp within this time")
    p.add_argument("--no-camera-lock", action="store_true", help="skip V4L2 camera exposure/WB lock script")
    p.add_argument("--no-hud", action="store_true", help="run without OpenCV GUI window")
    p.add_argument("--hud-every", type=int, default=3, help="render HUD every N ticks")
    args = p.parse_args()

    cfg = load_config(args.config, arm=args.arm)
    start = args.start or ("free" if args.kind == "recovery" else "pick_start")
    pose = None
    if start == "pick_start":
        if "PICK_START" not in cfg.poses:
            sys.exit(
                f"PICK_START pose is not recorded. Run: python scripts/record_pose.py --arm {cfg.arm.side} PICK_START"
            )
        pose = dict(cfg.poses["PICK_START"])

    target_object = args.target_object or cfg.recording.default_object
    preset = cfg.recording.preset_for(target_object)
    monitor = GripMonitor(cfg.grip)
    if monitor.thresholds is None:
        sys.exit(
            f"Grip monitor unusable (episodes auto-end on HOLDING): {monitor.calibration_problem}\n"
            f"Run: python scripts/calibrate_gripper.py --arm {cfg.arm.side} --object {target_object}"
        )

    task = args.task or preset.task
    scene = [s.strip() for s in args.scene.split(",") if s.strip()]
    out_parent = Path(args.out).expanduser() if args.out else cfg.recording.out_dir
    root = out_parent / f"{args.name}_{datetime.now():%Y%m%d_%H%M%S}"
    repo_id = f"{cfg.recording.repo_owner}/{target_object}-grasp-{cfg.arm.side}-{args.name}"

    session = SessionInfo(
        name=args.name,
        arm=cfg.arm.side,
        kind=args.kind,
        start=start,
        scene=scene,
        policy_task=task,
        target_object=target_object,
        base=str(Path(args.base).expanduser()) if args.base else None,
    )

    # Probe GUI before PyAV / LeRobotDataset imports (av can interfere with cv2 Qt init on Linux).
    hud = _hud_ok(args)
    cam_map = dict(cfg.recording.camera_map)
    writer = EpisodeWriter(
        root=root,
        repo_id=repo_id,
        fps=cfg.fps,
        robot_type=cfg.arm.robot_type,
        camera_map=cam_map,
        cameras=cfg.cameras,
        session=session,
        base_root=args.base,
    )

    print(f"Arm: {cfg.arm.side} ({cfg.arm.robot_type})   Object: {target_object}")
    print(f"Cameras: {', '.join(f'{k}->{v}' for k, v in cam_map.items())}")
    print(f"Recording into: {root}")
    print(f"Task: {task!r}   Start: {start}   Scene: {scene}")

    gate = StartGate(pose, tolerance=args.start_tolerance)
    end_rule = EndRule(
        lift_deg=cfg.fsm.takeover_lift_deg,
        holding_s=cfg.fsm.takeover_after_holding_s,
        tail_s=args.tail_s,
        lift_sign=cfg.fsm.lift_sign,
    )
    pre_roll = PreRoll(max(1, round(0.2 * cfg.fps)))
    fsm = RecordingFSM(
        fsm_cfg=cfg.fsm,
        fps=cfg.fps,
        home_pose=cfg.poses.get("HOME", {}),
        camera_map=cam_map,
        task=task,
        start_mode=start,
        scene=scene,
        gate=gate,
        end_rule=end_rule,
        pre_roll=pre_roll,
        writer=writer,
        target_episodes=args.episodes,
        max_episode_s=args.max_s,
        target_object=target_object,
    )

    try:
        _run_loop(cfg, args, fsm, monitor, hud)
    finally:
        problems = writer.finalize()
        print(
            f"\nSaved {fsm.good_saved} good episode(s) "
            f"({writer.saved} total, {fsm.flagged} flagged) in {root}"
        )
        if problems:
            print("WARNING, this session may not merge cleanly with --base:\n  " + "\n  ".join(problems))


def _run_loop(cfg, args, fsm: RecordingFSM, monitor: GripMonitor, hud: bool) -> None:
    import cv2

    from vla_can_grasp.hardware import RobotCell
    from vla_can_grasp.loop import Teleop, TeleopTick, Ticker, stdin_line
    from vla_can_grasp.viz import RecView, rec_panel, render

    frames_img = None
    i = 0

    with RobotCell(cfg, lock_cameras=not args.no_camera_lock) as cell:
        teleop, ticker = Teleop(cell), Ticker(cfg.fps)
        if hud:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

        def show_saving() -> None:
            if hud and frames_img is not None:
                v = RecView(
                    phase="SAVING",
                    hint="encoding... press Space / X to mark bad & re-record",
                    session=args.name,
                    arm=cfg.arm.side,
                    scene=",".join(fsm.scene),
                    saved=fsm.good_saved,
                    target=args.episodes,
                    discarded=fsm.discarded,
                    flagged=fsm.flagged,
                    target_object=fsm.target_object,
                    last=fsm.last_msg,
                    last_ok=fsm.last_ok,
                )
                cv2.imshow(WINDOW, np.vstack([rec_panel(frames_img.shape[1], v), frames_img]))
                cv2.waitKey(1)

        try:
            while True:
                if fsm.is_parked:
                    obs = cell.get_observation()
                    sent = cell.send(fsm.next_park_command())
                    tick = TeleopTick(obs, None, sent, cell.last_report, False)
                else:
                    tick = teleop.step()

                now = time.monotonic()
                obs = tick.obs
                reading = monitor.update(obs["gripper.pos"], tick.sent["gripper.pos"], obs["gripper.load"], now=now)
                measured = {k: obs[k] for k in ACTION_KEYS}

                key = None
                if hud:
                    if i % args.hud_every == 0:
                        view = _build_view(fsm, cfg.arm.side, args, measured, now, reading.state in HELD)
                        frames_img = render(
                            {k: obs[k] for k in cell.cameras},
                            reading,
                            monitor.thresholds,
                            tick.sent["gripper.pos"],
                            ticker.rate,
                            cfg.fps,
                            list(monitor.transitions),
                            fsm.phase.value,
                            True,
                        )
                        cv2.imshow(WINDOW, np.vstack([rec_panel(frames_img.shape[1], view), frames_img]))
                    key = KEYS.get(cv2.waitKey(1) & 0xFF)
                else:
                    line = stdin_line()
                    key = TERMINAL_KEYS.get(line.lower()) if line is not None else None
                    sys.stdout.write(
                        f"\r[{cfg.arm.side}] {fsm.phase.value:11s} good {fsm.good_saved} "
                        f"(flagged {fsm.flagged})  grip {reading.state.value:8s}  {ticker.rate:4.1f} Hz "
                    )
                    sys.stdout.flush()

                if hud and key is None:
                    line = stdin_line()
                    key = TERMINAL_KEYS.get(line.lower()) if line is not None else None

                st = fsm.step(
                    now=now,
                    obs=obs,
                    leader=tick.leader,
                    synced=tick.synced,
                    clamp_output=cell.clamp.output,
                    reading=reading,
                    key=key,
                    overruns=ticker.overruns,
                    on_before_save=show_saving,
                )
                if st.event_message:
                    print(f"\n{st.event_message}", flush=True)
                if st.saving_now:
                    # Drain Space / N / D / X pressed while save_episode() was blocking.
                    cancel_during_save = False
                    if hud:
                        for _ in range(32):
                            code = cv2.waitKey(1)
                            if code == -1:
                                break
                            if KEYS.get(code & 0xFF) in ("arm", "discard", "flag"):
                                cancel_during_save = True
                    while True:
                        extra = stdin_line()
                        if extra is None:
                            break
                        if TERMINAL_KEYS.get(extra.lower()) in ("arm", "discard", "flag"):
                            cancel_during_save = True
                    if cancel_during_save:
                        msg = fsm.flag_last("cancelled during saving")
                        if msg:
                            print(f"\n{msg}", flush=True)
                if st.need_sync_reset:
                    teleop.sync.reset(cell.clamp.output)
                if st.should_exit:
                    break

                i += 1
                ticker.wait()
        except KeyboardInterrupt:
            print("\nCtrl-C: releasing arm torque (it goes limp).")
        finally:
            if hud:
                cv2.destroyAllWindows()


def _build_view(fsm: RecordingFSM, arm_side: str, args, measured: dict[str, float], now: float, holding: bool):
    from vla_can_grasp.viz import RecView

    phase = fsm.phase
    obj = fsm.target_object
    shown, hint = phase.value, ""
    if phase is RecPhase.DONE:
        hint = f"not recording. Put the {obj} away, rest the arm, then Esc (torque off)"
    elif phase is RecPhase.PARKING:
        hint = "cancelled: parking at HOME, gripper held; leader suspended"
    elif phase is RecPhase.RETRY:
        hint = "parked at HOME: press G to resume teleop / Q to stop"
    elif phase in (RecPhase.PARK_FAILED, RecPhase.PARKED_DONE):
        hint = "holding position; rest the arm, then Esc to release"
    elif phase is RecPhase.SYNC:
        hint = "hold leader still while follower eases onto it"
    elif phase is RecPhase.WAIT:
        if fsm.gate.armed:
            shown, hint = "ARMED", "go: recording starts automatically when you move"
        elif fsm.start_mode == "pick_start" and holding:
            shown, hint = "PUT IT AWAY", f"{obj} still in gripper: put it down, then return to PICK_START"
        elif fsm.start_mode == "pick_start" and fsm.gate.gap(measured) > fsm.gate.tolerance:
            worst = max(
                (k for k in measured if not k.startswith("gripper")),
                key=lambda k: abs(measured[k] - fsm.gate.pose[k]),
            )
            shown = "GO TO START"
            hint = f"PICK_START: {fsm.gate.gap(measured):.0f} deg off ({worst.removesuffix('.pos')})"
        elif fsm.start_mode == "pick_start" and fsm.gate.grip_gap(measured) > fsm.gate.grip_tolerance:
            shown = "GO TO START"
            hint = f"gripper as at PICK_START ({fsm.gate.pose['gripper.pos']:.0f}): {fsm.gate.grip_gap(measured):.0f} off"
        elif fsm.start_mode == "free":
            shown, hint = "HOLD STILL", "set up the scene, hold still, press Space to arm"
        else:
            shown, hint = "HOLD STILL", "at PICK_START: hold still to arm"
    elif phase is RecPhase.RECORDING:
        hint = f"grasp & lift {obj}: Space/N/D discard (stay live); E save now"

    return RecView(
        phase=shown,
        hint=hint,
        session=args.name,
        arm=arm_side,
        scene=",".join(fsm.scene),
        saved=fsm.good_saved,
        target=args.episodes,
        discarded=fsm.discarded,
        flagged=fsm.flagged,
        target_object=obj,
        rec_s=now - fsm.t0 if phase is RecPhase.RECORDING else None,
        last=fsm.last_msg,
        last_ok=fsm.last_ok,
    )


def _hud_ok(args) -> bool:
    if args.no_hud:
        return False
    from vla_can_grasp.viz import gui_problem

    problem = gui_problem()
    if problem:
        sys.exit(problem + "\nOr run with --no-hud.")
    return True


if __name__ == "__main__":
    main()
