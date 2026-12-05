"""Finite State Machine (FSM) for autonomous single-arm can grasping inference.

Mirrors `RecordingFSM` (`vla_can_grasp/fsm.py`), reusing `GripMonitor`,
`EndRule`, and `MoveTo` to detect when the can is securely grasped, transport
it smoothly to TRANSPORT / HOME while keeping the can vertical, detect stuck
"regrasping air" loops early, and auto-retry from PICK_START.

States (`InferPhase`):
  - MOVING_TO_START: Smoothly moving to PICK_START (exact pose incl. gripper).
  - READY:           Holding pose; waiting for Space/Enter (or auto-starting).
  - RUNNING:         Policy active while GripMonitor + EndRule watch for grasp,
                     StuckLoopDetector watches for air-regrasping loops / stalls,
                     and max_s bounds total attempt time.
  - TRANSPORTING:    Can confirmed grasped; smoothly moving to TRANSPORT/HOME
                     with vertical pitch lock + wrist_roll lock + gripper squeeze
                     while watching for a drop (EMPTY).
  - HOLDING:         Arrived at TRANSPORT/HOME with object held upright; waiting
                     for operator (o=open, s=PICK_START, Space=new trial, q=quit).
  - RETRY_RESET:     Attempt failed (stuck loop, timeout, or drop):
                     Stage 1 lifts clear of the table (+ opens gripper),
                     Stage 2 moves to exact PICK_START (incl. closed gripper),
                     then auto-restarts RUNNING.
  - FAILED:          All retries exhausted; holding pose and waiting for
                     operator (Space=retry cycle, s=PICK_START, h=HOME, q=quit).
  - PARKING:         Operator-requested smooth move to HOME.
  - PARKED:          Holding at HOME; waiting for Space/s/q.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any

from vla_can_grasp.config import ACTION_KEYS, FsmConfig
from vla_can_grasp.grip import GripReading, GripState
from vla_can_grasp.motion import MoveTo, body_accels, body_error, joint_speeds
from vla_can_grasp.recording import BODY, ELBOW, HELD, LIFT, EndRule

SH_LIFT = "shoulder_lift.pos"
ELBOW = "elbow_flex.pos"
W_FLEX = "wrist_flex.pos"
W_ROLL = "wrist_roll.pos"
GRIPPER = "gripper.pos"


class InferPhase(Enum):
    MOVING_TO_START = "MOVING_TO_START"
    READY = "READY"
    RUNNING = "RUNNING"
    TRANSPORTING = "TRANSPORTING"
    VERIFYING_HOLD = "VERIFYING_HOLD"
    HOLDING = "HOLDING"
    HOLDING_CAN = "HOLDING"  # backwards-compatible alias
    RETRY_RESET = "RETRY_RESET"
    FAILED = "FAILED"
    PARKING = "PARKING"
    PARKED = "PARKED"


class StuckLoopDetector:
    """Detects when a policy gets stuck regrasping empty air or stalls in place.

    Two complementary triggers (both suppressed once EndRule has taken over):
      1. Repeated empty-close loop: counts completed OPEN (>= open_thr) -> CLOSE
         (<= close_thr) gripper cycles without a confirmed grasp. Validated on
         93 real training episodes (0/93 had >= 2 cycles) vs failed inference logs
         (all failed runs hit cycle #2 in 4.6-5.2 s and repeated every ~1-2 s).
      2. Body-joint stall: all 6 body joints stay within `stall_deg` over `stall_s`
         seconds without HOLDING.
    """

    def __init__(
        self,
        *,
        max_empty_closes: int = 2,
        open_thr: float = 20.0,
        close_thr: float = 10.0,
        stall_s: float = 4.0,
        stall_deg: float = 4.0,
    ):
        self.max_empty_closes = max(0, int(max_empty_closes))
        self.open_thr = float(open_thr)
        self.close_thr = float(close_thr)
        self.stall_s = float(stall_s)
        self.stall_deg = float(stall_deg)
        self.reset()

    def reset(self) -> None:
        self._was_open: bool = False
        self.empty_closes: int = 0
        self._body_hist: deque[tuple[float, tuple[float, ...]]] = deque()

    def update(self, now: float, measured: dict[str, float], grip_state: GripState) -> str | None:
        """Return a reason string if stuck, else None."""
        ap = float(measured[GRIPPER])

        # 1. Open -> close empty-air cycle counter
        if self.max_empty_closes > 0:
            if ap >= self.open_thr:
                self._was_open = True
            elif self._was_open and ap <= self.close_thr:
                self._was_open = False
                self.empty_closes += 1
                if self.empty_closes >= self.max_empty_closes:
                    return f"stuck regrasping air ({self.empty_closes} empty close cycles)"

        # 2. Body-joint stall detector (reset while HOLDING)
        if self.stall_s > 0.0:
            if grip_state in HELD:
                self._body_hist.clear()
            else:
                vec = tuple(float(measured[k]) for k in BODY)
                self._body_hist.append((now, vec))
                cutoff = now - self.stall_s
                while len(self._body_hist) > 2 and self._body_hist[0][0] < cutoff:
                    self._body_hist.popleft()
                if len(self._body_hist) >= 2 and (now - self._body_hist[0][0]) >= self.stall_s * 0.95:
                    max_span = max(
                        max(v[i] for _, v in self._body_hist) - min(v[i] for _, v in self._body_hist)
                        for i in range(len(BODY))
                    )
                    if max_span <= self.stall_deg:
                        return f"arm stalled ({max_span:.1f} deg over {self.stall_s:g}s)"

        return None


class VerticalMoveTo:
    """Cosine-eased joint interpolation that keeps the grasped can vertical.

    On SO-101 / extended_so101, shoulder_lift + elbow_flex + wrist_flex share the
    same planar pitch sign, so keeping their sum constant preserves the gripper's
    world pitch angle throughout the lift and transport trajectory. Also locks
    wrist_roll (when requested) and keeps the gripper squeezing.
    """

    def __init__(
        self,
        start: dict[str, float],
        target: dict[str, float],
        speeds: dict[str, float],
        fps: int,
        accels: dict[str, float] | None = None,
        *,
        wrist_flex_limits: tuple[float, float] = (-102.0, 102.0),
        keep_vertical: bool = True,
        lock_wrist_roll: bool = True,
        hold_gripper: float | None = None,
    ):
        self.start = {k: float(start[k]) for k in ACTION_KEYS}
        self.wf_lo, self.wf_hi = float(wrist_flex_limits[0]), float(wrist_flex_limits[1])
        self.keep_vertical = keep_vertical
        self.lock_wrist_roll = lock_wrist_roll
        self.hold_gripper = None if hold_gripper is None else float(hold_gripper)
        self.pitch_hold = self.start[SH_LIFT] + self.start[ELBOW] + self.start[W_FLEX]

        eff_target = {k: float(target[k]) for k in ACTION_KEYS}
        if self.keep_vertical:
            eff_target[W_FLEX] = self._clamped_wrist_flex(eff_target[SH_LIFT], eff_target[ELBOW])
            if self.lock_wrist_roll:
                eff_target[W_ROLL] = self.start[W_ROLL]
        if self.hold_gripper is not None:
            eff_target[GRIPPER] = self.hold_gripper

        self._base = MoveTo(self.start, eff_target, speeds, fps, accels)
        self.target = dict(eff_target)
        self.ticks = self._base.ticks
        self.duration_s = self._base.duration_s

    def _clamped_wrist_flex(self, sh_lift: float, elbow: float) -> float:
        want = self.pitch_hold - sh_lift - elbow
        return min(self.wf_hi, max(self.wf_lo, want))

    @property
    def done(self) -> bool:
        return self._base.done

    def next(self) -> dict[str, float]:
        cmd = self._base.next()
        if self.keep_vertical:
            cmd[W_FLEX] = self._clamped_wrist_flex(cmd[SH_LIFT], cmd[ELBOW])
            if self.lock_wrist_roll:
                cmd[W_ROLL] = self.start[W_ROLL]
        if self.hold_gripper is not None:
            cmd[GRIPPER] = self.hold_gripper
        return cmd


@dataclass
class InferStatus:
    """Summary returned by `InferenceFSM.step()` for the runner / HUD."""

    phase: InferPhase
    command: dict[str, float] | None = None  # Non-None when FSM generates the command (moves / hold)
    run_policy: bool = False                 # True only in RUNNING phase
    need_policy_reset: bool = False          # True on transition into RUNNING
    should_exit: bool = False
    event_message: str | None = None
    event_ok: bool = True


class InferenceFSM:
    """Autonomous grasp-verify-transport-retry state machine for inference."""

    def __init__(
        self,
        *,
        fsm_cfg: FsmConfig,
        fps: int,
        pick_start_pose: dict[str, float] | None,
        transport_pose: dict[str, float],
        home_pose: dict[str, float],
        wrist_flex_limits: tuple[float, float],
        shoulder_lift_limits: tuple[float, float] = (-105.0, 105.0),
        end_rule: EndRule,
        stuck_detector: StuckLoopDetector | None = None,
        max_episode_s: float = 20.0,
        max_retries: int = 3,
        retry_lift_deg: float = 20.0,
        go_start: bool = True,
        auto_start: bool = False,
        keep_vertical: bool = True,
        lock_wrist_roll: bool = True,
        drop_confirm_ticks: int = 5,
        verify_hold_s: float = 0.6,
        target_object: str = "can",
    ):
        self.fsm_cfg = fsm_cfg
        self.fps = max(1, int(fps))
        self.pick_start_pose = dict(pick_start_pose) if pick_start_pose is not None else None
        self.transport_pose = dict(transport_pose)
        self.home_pose = dict(home_pose)
        self.wrist_flex_limits = (float(wrist_flex_limits[0]), float(wrist_flex_limits[1]))
        self.shoulder_lift_limits = (float(shoulder_lift_limits[0]), float(shoulder_lift_limits[1]))
        self.end_rule = end_rule
        self.stuck_detector = stuck_detector if stuck_detector is not None else StuckLoopDetector()
        self.max_episode_s = float(max_episode_s)
        self.max_retries = max(0, int(max_retries))
        self.retry_lift_deg = max(0.0, float(retry_lift_deg))
        self.go_start = bool(go_start)
        self.auto_start = bool(auto_start)
        self.keep_vertical = bool(keep_vertical)
        self.lock_wrist_roll = bool(lock_wrist_roll)
        self.drop_confirm_ticks = max(1, int(drop_confirm_ticks))
        self.verify_hold_s = max(0.0, float(verify_hold_s))
        self.target_object = target_object

        self.phase: InferPhase = InferPhase.READY
        self.attempt: int = 0
        self.retries_used: int = 0
        self.successes: int = 0
        self.t0: float = 0.0
        self.last_msg: str = ""
        self.last_ok: bool = True

        self._move: MoveTo | VerticalMoveTo | None = None
        self._move_done_at: float | None = None
        self._move_queue: list[dict[str, float]] = []
        self._hold_pose: dict[str, float] | None = None
        self._after_start_move_run: bool = False
        self._empty_ticks: int = 0
        self._verify_t0: float = 0.0
        self._verify_residual: str = ""

    def initialize(self, present: dict[str, float]) -> str:
        """Initialize starting phase from current measured joint pose."""
        self._hold_pose = {k: float(present[k]) for k in ACTION_KEYS}
        if self.go_start and self.pick_start_pose is not None:
            self._start_move_to(self._hold_pose, self.pick_start_pose)
            self.phase = InferPhase.MOVING_TO_START
            self._after_start_move_run = self.auto_start
            self.last_msg = f"Moving to PICK_START ({self._move.duration_s:.1f}s)..."
            return self.last_msg
        if self.auto_start:
            self._enter_running(now=0.0, reset_retries=True)
            self.last_msg = f"Auto-starting attempt 1/{1 + self.max_retries}"
            return self.last_msg
        self.phase = InferPhase.READY
        self.last_msg = "Holding pose. Press Space / Enter to start."
        return self.last_msg

    @property
    def total_attempts_allowed(self) -> int:
        return 1 + self.max_retries

    def step(
        self,
        *,
        now: float,
        obs: dict[str, Any],
        clamp_output: dict[str, float],
        reading: GripReading,
        key: str | None,
    ) -> InferStatus:
        """Advance the inference FSM by one control tick."""
        measured = {k: float(obs[k]) for k in ACTION_KEYS}
        if self._hold_pose is None:
            self._hold_pose = dict(clamp_output)

        status = InferStatus(phase=self.phase)

        # 1. Global quit / release
        if key == "quit":
            status.should_exit = True
            status.event_message = "Stopped by operator."
            return status

        # 2. Global operator navigation keys: h = park to HOME, s = move to PICK_START, o = open gripper
        if key == "home":
            self._start_park_move(clamp_output)
            status.phase = self.phase
            status.command = self._move.next() if self._move is not None else dict(self._hold_pose)
            status.event_message = self.last_msg
            return status

        if key == "pick_start" and self.pick_start_pose is not None:
            self._move_queue.clear()
            self._start_move_to(clamp_output, self.pick_start_pose)
            self.phase = InferPhase.MOVING_TO_START
            self._after_start_move_run = False
            self.last_msg = f"Moving to PICK_START ({self._move.duration_s:.1f}s)..."
            status.phase = self.phase
            status.command = self._move.next()
            status.event_message = self.last_msg
            return status

        if key == "open_gripper" and self.phase in (
            InferPhase.HOLDING,
            InferPhase.READY,
            InferPhase.FAILED,
            InferPhase.PARKED,
        ):
            self._hold_pose = dict(clamp_output)
            self._hold_pose[GRIPPER] = float(self.fsm_cfg.grip_open)
            self.last_msg = f"Opened gripper to {self.fsm_cfg.grip_open:.0f}."
            self.last_ok = True
            status.phase = self.phase
            status.command = dict(self._hold_pose)
            status.event_message = self.last_msg
            return status

        # 3. Space / toggle key
        if key == "toggle":
            if self.phase is InferPhase.RUNNING:
                self._hold_pose = dict(clamp_output)
                self.phase = InferPhase.READY
                self.last_msg = "Paused by operator (holding pose)."
                self.last_ok = True
                status.phase = self.phase
                status.command = dict(self._hold_pose)
                status.event_message = self.last_msg
                return status
            if self.phase in (InferPhase.READY, InferPhase.HOLDING, InferPhase.FAILED, InferPhase.PARKED):
                # Always return to exact PICK_START (incl. closed gripper) when starting from HOME/FAILED/HOLDING
                if self.phase in (InferPhase.HOLDING, InferPhase.FAILED, InferPhase.PARKED) and self.pick_start_pose is not None:
                    self.retries_used = 0
                    self.attempt = 0
                    self._start_staged_reset(clamp_output, lift_first=(self.phase is InferPhase.FAILED))
                    self.phase = InferPhase.MOVING_TO_START
                    self._after_start_move_run = True
                    self.last_msg = f"Returning to PICK_START for new cycle ({self._move.duration_s:.1f}s)..."
                    self.last_ok = True
                    status.phase = self.phase
                    status.command = self._move.next()
                    status.event_message = self.last_msg
                    return status
                self._enter_running(now=now, reset_retries=True)
                status.phase = self.phase
                status.run_policy = True
                status.need_policy_reset = True
                status.event_message = self.last_msg
                return status

        # 4. Phase-specific logic
        if self.phase is InferPhase.MOVING_TO_START:
            return self._step_move_to_start(now, measured, clamp_output)

        if self.phase is InferPhase.RETRY_RESET:
            return self._step_retry_reset(now, measured, clamp_output)

        if self.phase is InferPhase.PARKING:
            return self._step_parking(now, measured, clamp_output)

        if self.phase is InferPhase.TRANSPORTING:
            return self._step_transporting(now, measured, clamp_output, reading)

        if self.phase is InferPhase.VERIFYING_HOLD:
            return self._step_verifying_hold(now, clamp_output, reading)

        if self.phase is InferPhase.RUNNING:
            if self.t0 == 0.0:
                self.t0 = now
            self._hold_pose = dict(clamp_output)
            grasped = self.end_rule.update(
                now, reading.state, obs[LIFT], reading.part, elbow=obs.get(ELBOW)
            )
            if grasped:
                self._start_transport(clamp_output, reading)
                status.phase = self.phase
                status.command = self._move.next() if self._move is not None else dict(self._hold_pose)
                status.event_message = self.last_msg
                status.event_ok = True
                return status
            # Check stuck air-regrasping loop / stall (only before EndRule has triggered takeover)
            if self.end_rule.takeover_t is None:
                stuck_reason = self.stuck_detector.update(now, measured, reading.state)
                if stuck_reason is not None:
                    return self._handle_failure(stuck_reason, clamp_output)
            if now - self.t0 > self.max_episode_s:
                return self._handle_failure(
                    f"no {self.target_object} grasped in {self.max_episode_s:g}s",
                    clamp_output,
                )
            status.phase = self.phase
            status.run_policy = True
            return status

        # READY, HOLDING_CAN, FAILED, PARKED: hold pose
        status.phase = self.phase
        status.command = dict(self._hold_pose)
        return status

    def _enter_running(self, *, now: float, reset_retries: bool) -> None:
        if reset_retries:
            self.retries_used = 0
            self.attempt = 1
        else:
            self.attempt += 1
        self.phase = InferPhase.RUNNING
        self.t0 = now
        self.end_rule.reset()
        self.stuck_detector.reset()
        self._empty_ticks = 0
        self.last_msg = f"Attempt {self.attempt}/{self.total_attempts_allowed}: running policy..."
        self.last_ok = True

    def _empty_motion_profile(self) -> tuple[dict[str, float], dict[str, float]]:
        """Fast ACT-like speed/accel profile for classical moves when NOT holding an object."""
        body_speed = max(float(self.fsm_cfg.move_speed), float(self.fsm_cfg.max_move_speed))
        body_accel = max(float(self.fsm_cfg.move_accel), 1500.0)
        grip_speed = max(float(self.fsm_cfg.gripper_speed), 240.0)
        return joint_speeds(body_speed, grip_speed), body_accels(body_accel)

    def _start_move_to(self, start: dict[str, float], target: dict[str, float]) -> None:
        speeds, accels = self._empty_motion_profile()
        self._move = MoveTo(start, dict(target), speeds, self.fps, accels)
        self._move_done_at = None

    def _start_staged_reset(self, clamp_output: dict[str, float], *, lift_first: bool) -> None:
        """Optional lift+open clearance waypoint, followed by exact PICK_START (incl. closed gripper)."""
        assert self.pick_start_pose is not None
        self._move_queue.clear()
        if lift_first and self.retry_lift_deg > 0.0:
            lo, hi = self.shoulder_lift_limits
            lifted = dict(clamp_output)
            lifted[SH_LIFT] = min(hi, max(lo, clamp_output[SH_LIFT] + self.retry_lift_deg * self.fsm_cfg.lift_sign))
            lifted[GRIPPER] = float(self.fsm_cfg.grip_open)
            # Only prepend clearance stage if the arm is actually away from PICK_START's lifted height
            if abs(lifted[SH_LIFT] - clamp_output[SH_LIFT]) > 2.0:
                self._move_queue.append(dict(self.pick_start_pose))
                self._start_move_to(clamp_output, lifted)
                return
        self._start_move_to(clamp_output, self.pick_start_pose)

    def _start_park_move(self, clamp_output: dict[str, float]) -> None:
        self._move_queue.clear()
        target = dict(self.home_pose)
        # Keep current gripper command during manual park so a held object is not dropped.
        target[GRIPPER] = float(clamp_output[GRIPPER])
        if self.phase in (InferPhase.HOLDING, InferPhase.TRANSPORTING, InferPhase.VERIFYING_HOLD):
            speeds = joint_speeds(self.fsm_cfg.move_speed, self.fsm_cfg.gripper_speed)
            accels = body_accels(self.fsm_cfg.move_accel)
        else:
            speeds, accels = self._empty_motion_profile()
        self._move = MoveTo(clamp_output, target, speeds, self.fps, accels)
        self._move_done_at = None
        self.phase = InferPhase.PARKING
        self.last_msg = f"Parking to HOME ({self._move.duration_s:.1f}s)..."
        self.last_ok = True

    def _start_transport(self, clamp_output: dict[str, float], reading: GripReading) -> None:
        self._move_queue.clear()
        speeds = joint_speeds(self.fsm_cfg.move_speed, self.fsm_cfg.gripper_speed)
        accels = body_accels(self.fsm_cfg.move_accel)
        grip_cmd = float(clamp_output[GRIPPER])
        self._move = VerticalMoveTo(
            clamp_output,
            self.transport_pose,
            speeds,
            self.fps,
            accels,
            wrist_flex_limits=self.wrist_flex_limits,
            keep_vertical=self.keep_vertical,
            lock_wrist_roll=self.lock_wrist_roll,
            hold_gripper=grip_cmd,
        )
        self._move_done_at = None
        self._empty_ticks = 0
        self.phase = InferPhase.TRANSPORTING
        part = reading.part or self.end_rule.part or self.target_object
        by = self.end_rule.takeover_by or "grip"
        self.last_msg = (
            f"Grasped {part} ({by})! Transporting upright ({self._move.duration_s:.1f}s)..."
        )
        self.last_ok = True

    def _handle_failure(self, reason: str, clamp_output: dict[str, float]) -> InferStatus:
        self._move = None
        self._move_done_at = None
        self._move_queue.clear()
        if self.retries_used < self.max_retries and self.pick_start_pose is not None:
            self.retries_used += 1
            self._start_staged_reset(clamp_output, lift_first=True)
            self.phase = InferPhase.RETRY_RESET
            self.last_msg = (
                f"{reason} — auto-retry {self.retries_used}/{self.max_retries}: lifting & returning to PICK_START..."
            )
            self.last_ok = False
            return InferStatus(
                phase=self.phase,
                command=self._move.next(),
                event_message=self.last_msg,
                event_ok=False,
            )
        self._hold_pose = dict(clamp_output)
        self.phase = InferPhase.FAILED
        self.last_msg = (
            f"FAILED after {self.attempt} attempt(s) ({reason}). "
            "Waiting for operator: Space=retry, s=PICK_START, h=HOME, q=quit."
        )
        self.last_ok = False
        return InferStatus(
            phase=self.phase,
            command=dict(self._hold_pose),
            event_message=self.last_msg,
            event_ok=False,
        )

    def _check_move_arrival(
        self, now: float, measured: dict[str, float], *, check_gripper: bool = False
    ) -> tuple[bool, bool, str]:
        """Returns (arrived, timed_out, detail)."""
        assert self._move is not None
        if not self._move.done:
            return False, False, ""
        self._move_done_at = now if self._move_done_at is None else self._move_done_at
        joint, err = body_error(measured, self._move.target)
        if check_gripper:
            g_err = abs(measured[GRIPPER] - self._move.target[GRIPPER])
            if g_err > err:
                joint, err = GRIPPER, g_err
        if err <= self.fsm_cfg.arrive_tolerance:
            return True, False, ""
        if now - self._move_done_at > self.fsm_cfg.arrive_timeout_s:
            return False, True, f"{joint} off by {err:.1f} deg"
        return False, False, ""

    def _advance_queued_move(self, clamp_output: dict[str, float]) -> bool:
        if not self._move_queue:
            return False
        nxt = self._move_queue.pop(0)
        self._start_move_to(clamp_output, nxt)
        return True

    def _step_move_to_start(
        self, now: float, measured: dict[str, float], clamp_output: dict[str, float]
    ) -> InferStatus:
        assert self._move is not None
        cmd = self._move.next()
        self._hold_pose = cmd
        arrived, timed_out, detail = self._check_move_arrival(
            now, measured, check_gripper=(len(self._move_queue) == 0)
        )
        if arrived:
            if self._advance_queued_move(cmd):
                return InferStatus(phase=self.phase, command=self._move.next())
            self._move = None
            if self._after_start_move_run:
                self._after_start_move_run = False
                self._enter_running(now=now, reset_retries=True)
                return InferStatus(
                    phase=self.phase,
                    run_policy=True,
                    need_policy_reset=True,
                    event_message=self.last_msg,
                )
            self.phase = InferPhase.READY
            self.last_msg = "At PICK_START. Press Space / Enter to start."
            self.last_ok = True
            return InferStatus(phase=self.phase, command=dict(self._hold_pose), event_message=self.last_msg)
        if timed_out:
            self._move = None
            self._move_queue.clear()
            self._hold_pose = dict(clamp_output)
            self.phase = InferPhase.FAILED
            self.last_msg = f"Failed to reach PICK_START ({detail}); holding pose."
            self.last_ok = False
            return InferStatus(
                phase=self.phase,
                command=dict(self._hold_pose),
                event_message=self.last_msg,
                event_ok=False,
            )
        return InferStatus(phase=self.phase, command=cmd)

    def _step_retry_reset(
        self, now: float, measured: dict[str, float], clamp_output: dict[str, float]
    ) -> InferStatus:
        assert self._move is not None
        cmd = self._move.next()
        self._hold_pose = cmd
        # Stage 1 (clearance lift) only checks body joints; Stage 2 (PICK_START) also ensures gripper closed to PICK_START.
        arrived, timed_out, detail = self._check_move_arrival(
            now, measured, check_gripper=(len(self._move_queue) == 0)
        )
        if arrived:
            if self._advance_queued_move(cmd):
                return InferStatus(phase=self.phase, command=self._move.next())
            self._move = None
            self._enter_running(now=now, reset_retries=False)
            return InferStatus(
                phase=self.phase,
                run_policy=True,
                need_policy_reset=True,
                event_message=self.last_msg,
            )
        if timed_out:
            self._move = None
            self._move_queue.clear()
            self._hold_pose = dict(clamp_output)
            self.phase = InferPhase.FAILED
            self.last_msg = f"Retry reset failed to reach PICK_START ({detail}); holding pose."
            self.last_ok = False
            return InferStatus(
                phase=self.phase,
                command=dict(self._hold_pose),
                event_message=self.last_msg,
                event_ok=False,
            )
        return InferStatus(phase=self.phase, command=cmd)

    def _step_transporting(
        self,
        now: float,
        measured: dict[str, float],
        clamp_output: dict[str, float],
        reading: GripReading,
    ) -> InferStatus:
        assert self._move is not None
        if reading.state is GripState.EMPTY:
            self._empty_ticks += 1
            if self._empty_ticks >= self.drop_confirm_ticks:
                return self._handle_failure(f"dropped {self.target_object} during transport", clamp_output)
        else:
            self._empty_ticks = 0

        cmd = self._move.next()
        self._hold_pose = cmd
        arrived, timed_out, detail = self._check_move_arrival(now, measured)
        if arrived or timed_out:
            self._move = None
            if timed_out:
                self._hold_pose = dict(clamp_output)
            self._verify_residual = detail if timed_out else ""
            if self.verify_hold_s > 0.0:
                self._verify_t0 = now
                self._empty_ticks = 0
                self.phase = InferPhase.VERIFYING_HOLD
                self.last_msg = (
                    f"At transport pose; verifying {self.target_object} presence ({self.verify_hold_s:.1f}s)..."
                )
                self.last_ok = True
                return InferStatus(phase=self.phase, command=dict(self._hold_pose), event_message=self.last_msg)
            return self._complete_holding()
        return InferStatus(phase=self.phase, command=cmd)

    def _complete_holding(self) -> InferStatus:
        self.successes += 1
        self.phase = InferPhase.HOLDING
        if self._verify_residual:
            self.last_msg = (
                f"Transport settled ({self._verify_residual}); verified holding {self.target_object} upright (#{self.successes})!"
            )
        else:
            self.last_msg = (
                f"SUCCESS (#{self.successes}): verified holding {self.target_object} upright! "
                "o=open gripper, s=PICK_START, Space=new trial, q=quit."
            )
        self.last_ok = True
        return InferStatus(phase=self.phase, command=dict(self._hold_pose), event_message=self.last_msg)

    def _step_verifying_hold(
        self,
        now: float,
        clamp_output: dict[str, float],
        reading: GripReading,
    ) -> InferStatus:
        """Static post-transport hold check: confirm object is still firmly inside gripper."""
        if reading.state is GripState.EMPTY:
            self._empty_ticks += 1
            if self._empty_ticks >= self.drop_confirm_ticks:
                return self._handle_failure(
                    f"{self.target_object} missing at transport pose (gripper empty)",
                    clamp_output,
                )
        else:
            self._empty_ticks = 0

        if now - self._verify_t0 >= self.verify_hold_s:
            if reading.state is not GripState.HOLDING:
                return self._handle_failure(
                    f"{self.target_object} not confirmed in gripper at transport pose (state={reading.state.value})",
                    clamp_output,
                )
            return self._complete_holding()
        return InferStatus(phase=self.phase, command=dict(self._hold_pose))

    def _step_parking(
        self, now: float, measured: dict[str, float], clamp_output: dict[str, float]
    ) -> InferStatus:
        assert self._move is not None
        cmd = self._move.next()
        self._hold_pose = cmd
        arrived, timed_out, detail = self._check_move_arrival(now, measured)
        if arrived:
            self._move = None
            self.phase = InferPhase.PARKED
            self.last_msg = "Parked at HOME. Press s=PICK_START, Space=new cycle, q=quit."
            self.last_ok = True
            return InferStatus(phase=self.phase, command=dict(self._hold_pose), event_message=self.last_msg)
        if timed_out:
            self._move = None
            self._hold_pose = dict(clamp_output)
            self.phase = InferPhase.PARKED
            self.last_msg = f"Park move timed out ({detail}); holding pose."
            self.last_ok = False
            return InferStatus(
                phase=self.phase,
                command=dict(self._hold_pose),
                event_message=self.last_msg,
                event_ok=False,
            )
        return InferStatus(phase=self.phase, command=cmd)
