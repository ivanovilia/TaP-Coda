"""Tick-driven manipulation skills, ported from the so101-cell CellFSM
(so101_cell/fsm.py) for the bimanual household robot.

What is kept from CellFSM:
  - the FSM is pure: no ROS, no clock, no hardware. Each tick the runner
    passes a Tick (time, status of the running arm action, grip reading) and
    gets back a Command, which the runner executes (here: ROS actions);
  - a policy phase whose grasp is verified by the grip monitor before the
    skill continues; attempts with a reason / outcome log (Attempt);
  - retries up to max_attempts, then ESCALATE with a human readable reason;
  - pause / go / park requests from the operator (voice or UI);
  - a move that does not finish within its timeout escalates.
What changed:
  - commands are action-level (run the VLA policy with a task text, move to a
    named pose, open/close the grippers) instead of per-tick joint targets:
    the policy server and the arm stack stream the joints themselves;
  - the skill ends in DONE (BT SUCCESS) or ESCALATE (BT FAILURE), so a
    behavior tree decides what happens next (retry elsewhere, ask for help).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class ActionStatus(Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class Grip(Enum):
    """Mirrors so101_cell.grip.GripState names."""

    UNKNOWN = "UNKNOWN"
    EMPTY = "EMPTY"
    HOLDING = "HOLDING"
    SLIPPING = "SLIPPING"
    MULTIPLE = "MULTIPLE"


HELD = (Grip.HOLDING, Grip.SLIPPING, Grip.MULTIPLE)


@dataclass
class Tick:
    t: float  # s, monotonic
    action: ActionStatus = ActionStatus.IDLE  # status of the command issued last
    action_message: str = ""
    grip: Grip = Grip.UNKNOWN  # UNKNOWN when no grip monitor is running


@dataclass
class Command:
    kind: str  # "none" | "policy" | "pose" | "gripper" | "cancel"
    arg: str = ""  # task text / pose name / "open" | "close"
    arm: str = "both"
    timeout: float = 0.0


NONE = Command("none")


@dataclass
class Attempt:
    attempt: int
    started: float
    ended: float | None = None
    outcome: str | None = None  # done | verify_failed | policy_failed | timeout | move_failed | aborted
    failed_in: str | None = None
    reason: str = ""


@dataclass
class SkillConfig:
    max_attempts: int = 3
    policy_timeout_s: float = 60.0
    move_timeout_s: float = 15.0
    verify_hold_s: float = 0.5  # grip must read HELD this long
    verify_timeout_s: float = 3.0
    require_grip: bool = False  # without a grip monitor, trust the policy result
    release_wait_s: float = 0.5
    handover_timeout_s: float = 20.0
    ready_pose: str = "READY"
    carry_pose: str = "CARRY"
    handover_pose: str = "HANDOVER"
    home_pose: str = "HOME"


class SkillFSM:
    """Base: state bookkeeping, attempts, requests, action-level moves."""

    DONE = "DONE"
    ESCALATE = "ESCALATE"
    PAUSED = "PAUSED"
    PARK = "PARK"

    def __init__(self, cfg: SkillConfig | None = None):
        self.cfg = cfg or SkillConfig()
        self.state: str | None = None
        self.since = 0.0
        self.attempt = 1
        self.current: Attempt | None = None
        self.finished: list[Attempt] = []
        self.events: deque[tuple[float, str]] = deque(maxlen=50)
        self.escalation = ""
        self._requests: list[str] = []
        self._fresh = False
        self._issued = False
        self._paused_from: str | None = None
        self._verify_since: float | None = None

    # ---- operator ------------------------------------------------------
    def pause(self) -> None:
        self._requests.append("pause")

    def go(self) -> None:
        self._requests.append("go")

    def park(self) -> None:
        self._requests.append("park")

    @property
    def finished_ok(self) -> bool:
        return self.state == self.DONE

    @property
    def failed(self) -> bool:
        return self.state == self.ESCALATE

    # ---- running -------------------------------------------------------
    def begin(self, tick: Tick) -> None:
        self.attempt = 1
        self.current = Attempt(1, tick.t)
        self._enter(self.first_state(), tick.t)

    def first_state(self) -> str:
        raise NotImplementedError

    def step(self, tick: Tick) -> Command:
        if self.state is None:
            raise RuntimeError("step() before begin()")
        cancel = self._handle_requests(tick)
        if cancel is not None:
            return cancel
        fresh, self._fresh = self._fresh, False
        if self.state in (self.DONE, self.ESCALATE, self.PAUSED):
            return NONE
        handler = getattr(self, f"_on_{self.state.lower()}")
        return handler(tick, fresh)

    def _handle_requests(self, tick: Tick) -> Command | None:
        reqs, self._requests = self._requests, []
        out = None
        for r in reqs:
            if r == "pause" and self.state not in (self.PAUSED, self.DONE, self.ESCALATE):
                self._paused_from = self.state
                self._enter(self.PAUSED, tick.t)
                out = Command("cancel")
            elif r == "go" and self.state == self.PAUSED:
                self._enter(self._paused_from, tick.t)  # re-issues the state's command
            elif r == "go" and self.state == self.ESCALATE:
                self.attempt = 1
                self.current = Attempt(1, tick.t)
                self._enter(self.first_state(), tick.t)
            elif r == "go" and self.state == "WAIT_TAKE":
                self._enter("RELEASE", tick.t)
            elif r == "park" and self.state not in (self.PARK, self.DONE):
                self._fail("aborted", "operator parked", tick.t)
                self._close(tick.t)
                self._enter(self.PARK, tick.t)
                out = Command("cancel")
        return out

    # ---- building blocks -----------------------------------------------
    def _run(self, tick: Tick, fresh: bool, cmd: Command, nxt: str | None, *, fail_outcome: str,
             on_fail: str | None = None) -> Command:
        """Issue `cmd` once on entry, wait for its action to finish, then go to
        `nxt` (None: end the attempt as done). A failure or timeout fails the
        attempt and goes to `on_fail` (None: retry from the first state)."""
        if fresh:
            self._issued = True
            return cmd
        if tick.action == ActionStatus.SUCCEEDED:
            if nxt is None:
                self._succeed(tick.t)
            else:
                self._enter(nxt, tick.t)
            return NONE
        timed_out = cmd.timeout > 0 and tick.t - self.since > cmd.timeout
        if tick.action == ActionStatus.FAILED or timed_out:
            why = f"{self.state}: " + (f"no result after {cmd.timeout:g} s" if timed_out
                                       else (tick.action_message or f"{cmd.kind} failed"))
            self._fail("timeout" if timed_out else fail_outcome, why, tick.t)
            self._retry_or_escalate(tick.t, on_fail)
            return Command("cancel") if timed_out else NONE
        return NONE

    def _on_park(self, tick: Tick, fresh: bool) -> Command:
        if fresh:
            return Command("pose", self.cfg.home_pose, timeout=self.cfg.move_timeout_s)
        if tick.action in (ActionStatus.SUCCEEDED, ActionStatus.FAILED) or tick.t - self.since > self.cfg.move_timeout_s:
            self.escalation = self.escalation or "parked by operator"
            self._enter(self.ESCALATE, tick.t)
        return NONE

    def _verify(self, tick: Tick, fresh: bool, nxt: str) -> Command:
        if fresh:
            self._verify_since = None
        if tick.grip == Grip.UNKNOWN and not self.cfg.require_grip:
            self._enter(nxt, tick.t)  # no grip monitor: trust the policy
            return NONE
        if tick.grip in HELD:
            self._verify_since = self._verify_since if self._verify_since is not None else tick.t
            if tick.t - self._verify_since >= self.cfg.verify_hold_s:
                self._enter(nxt, tick.t)
            return NONE
        self._verify_since = None
        if tick.t - self.since >= self.cfg.verify_timeout_s:
            self._fail("verify_failed", f"grip reads {tick.grip.value} after the policy", tick.t)
            self._retry_or_escalate(tick.t, None)
        return NONE

    # ---- bookkeeping (same shape as CellFSM) -----------------------------
    def _enter(self, state: str, t: float) -> None:
        self.events.append((t, f"{self.state or '-'} -> {state}"))
        self.state, self.since, self._fresh = state, t, True

    def _fail(self, outcome: str, reason: str, t: float) -> None:
        a = self.current
        if a is not None and a.outcome is None:
            a.outcome, a.reason, a.failed_in = outcome, reason, self.state
            self.events.append((t, f"FAIL {outcome}: {reason}"))

    def _close(self, t: float) -> None:
        if self.current is not None:
            self.current.ended = t
            self.finished.append(self.current)
            self.current = None

    def _succeed(self, t: float) -> None:
        if self.current is not None and self.current.outcome is None:
            self.current.outcome = "done"
        self._close(t)
        self._enter(self.DONE, t)

    def _retry_or_escalate(self, t: float, on_fail: str | None) -> None:
        reason = self.current.reason if self.current else ""
        self._close(t)
        self.attempt += 1
        if self.attempt > self.cfg.max_attempts:
            self.escalation = f"{self.cfg.max_attempts} attempts failed; last: {reason}"
            self._enter(self.ESCALATE, t)
            return
        self.current = Attempt(self.attempt, t)
        self._enter(on_fail or self.recover_state(), t)

    def recover_state(self) -> str:
        return self.first_state()


class PickSkill(SkillFSM):
    """READY pose -> open grippers -> VLA policy "pick ..." -> verify grasp -> CARRY pose.

    A failed verify (or policy) opens the grippers over the same spot and retries,
    like CellFSM's VERIFY fail -> MOVE_BOX_OVER -> OPEN -> next attempt.
    """

    def __init__(self, task_text: str, cfg: SkillConfig | None = None):
        super().__init__(cfg)
        self.task_text = task_text

    def first_state(self) -> str:
        return "MOVE_READY"

    def recover_state(self) -> str:
        return "OPEN_RETRY"

    def _on_move_ready(self, tick, fresh):
        return self._run(tick, fresh, Command("pose", self.cfg.ready_pose, timeout=self.cfg.move_timeout_s),
                         "OPEN", fail_outcome="move_failed", on_fail="MOVE_READY")

    def _on_open(self, tick, fresh):
        return self._run(tick, fresh, Command("gripper", "open", timeout=self.cfg.move_timeout_s),
                         "POLICY", fail_outcome="move_failed")

    def _on_policy(self, tick, fresh):
        return self._run(tick, fresh, Command("policy", self.task_text, timeout=self.cfg.policy_timeout_s),
                         "VERIFY", fail_outcome="policy_failed")

    def _on_verify(self, tick, fresh):
        return self._verify(tick, fresh, "MOVE_CARRY")

    def _on_move_carry(self, tick, fresh):
        return self._run(tick, fresh, Command("pose", self.cfg.carry_pose, timeout=self.cfg.move_timeout_s),
                         None, fail_outcome="move_failed")

    def _on_open_retry(self, tick, fresh):
        return self._run(tick, fresh, Command("gripper", "open", timeout=self.cfg.move_timeout_s),
                         "MOVE_READY", fail_outcome="move_failed", on_fail="MOVE_READY")


class HandoverSkill(SkillFSM):
    """HANDOVER pose -> wait until the person takes the object (grip goes EMPTY,
    or operator says go, or timeout) -> open -> HOME pose."""

    def first_state(self) -> str:
        return "MOVE_HANDOVER"

    def _on_move_handover(self, tick, fresh):
        return self._run(tick, fresh, Command("pose", self.cfg.handover_pose, timeout=self.cfg.move_timeout_s),
                         "WAIT_TAKE", fail_outcome="move_failed")

    def _on_wait_take(self, tick, fresh):
        if tick.grip == Grip.EMPTY or tick.t - self.since >= self.cfg.handover_timeout_s:
            self._enter("RELEASE", tick.t)
        return NONE

    def _on_release(self, tick, fresh):
        return self._run(tick, fresh, Command("gripper", "open", timeout=self.cfg.move_timeout_s),
                         "MOVE_HOME", fail_outcome="move_failed", on_fail="RELEASE")

    def _on_move_home(self, tick, fresh):
        return self._run(tick, fresh, Command("pose", self.cfg.home_pose, timeout=self.cfg.move_timeout_s),
                         None, fail_outcome="move_failed", on_fail="MOVE_HOME")


class PolicySkill(SkillFSM):
    """Just run the VLA policy with a free-text task (FREE_COMMAND, WAVE_HAND...)."""

    def __init__(self, task_text: str, cfg: SkillConfig | None = None):
        super().__init__(cfg)
        self.task_text = task_text

    def first_state(self) -> str:
        return "POLICY"

    def _on_policy(self, tick, fresh):
        return self._run(tick, fresh, Command("policy", self.task_text, timeout=self.cfg.policy_timeout_s),
                         None, fail_outcome="policy_failed")


class PoseSkill(SkillFSM):
    """One named pose or gripper command (OPEN_GRIPPER, CLOSE_GRIPPER, ...)."""

    def __init__(self, kind: str, arg: str, cfg: SkillConfig | None = None):
        super().__init__(cfg)
        self.cmd = Command(kind, arg, timeout=(cfg or SkillConfig()).move_timeout_s)

    def first_state(self) -> str:
        return "MOVE"

    def _on_move(self, tick, fresh):
        return self._run(tick, fresh, self.cmd, None, fail_outcome="move_failed")
