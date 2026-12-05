"""py_trees leaves for the mission tree. They act only through ctx.backend."""

from __future__ import annotations

import math
from typing import Callable

import py_trees
from py_trees.common import Status

from household_bt.context import Job, MissionContext
from household_bt.skills.fsm import ActionStatus, SkillFSM, Tick


class CtxBehaviour(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, ctx: MissionContext):
        super().__init__(name)
        self.ctx = ctx

    def fail(self, why: str) -> Status:
        self.ctx.detail = why
        self.feedback_message = why
        return Status.FAILURE


# ------------------------------------------------------------------ conditions
class IntentIs(CtxBehaviour):
    def __init__(self, ctx, *intents: str):
        super().__init__(f"Intent? {'|'.join(intents)}", ctx)
        self.intents = intents

    def update(self) -> Status:
        t = self.ctx.task
        return Status.SUCCESS if t is not None and t.intent in self.intents else Status.FAILURE


class HasTask(CtxBehaviour):
    def __init__(self, ctx):
        super().__init__("Has task?", ctx)

    def update(self) -> Status:
        return Status.SUCCESS if self.ctx.task is not None else Status.FAILURE


class StopRequested(CtxBehaviour):
    def __init__(self, ctx):
        super().__init__("Stop requested?", ctx)

    def update(self) -> Status:
        return Status.SUCCESS if self.ctx.stop_requested else Status.FAILURE


class EStopActive(CtxBehaviour):
    def __init__(self, ctx):
        super().__init__("E-stop?", ctx)

    def update(self) -> Status:
        return Status.SUCCESS if self.ctx.estop else Status.FAILURE


class KnownPlace(CtxBehaviour):
    """Fails with a helpful message when the task's place is not in the map's POIs."""

    def __init__(self, ctx, place_name: Callable[[MissionContext], str], optional: bool = False):
        super().__init__("Known place?", ctx)
        self.place_name = place_name
        self.optional = optional

    def update(self) -> Status:
        name = self.place_name(self.ctx)
        if not name and self.optional:
            return Status.SUCCESS
        if name and self.ctx.place(name) is not None:
            return Status.SUCCESS
        return self.fail(f"I do not know where '{(name or '?').replace('_', ' ')}' is. Tag it in the map editor")


# ------------------------------------------------------------------ actions
class StopAll(CtxBehaviour):
    """Stop the base; the selector above has already preempted (and cancelled) the task branch."""

    def __init__(self, ctx, hold: bool = False):
        super().__init__("Hold (e-stop)" if hold else "Stop everything", ctx)
        self.hold = hold

    def update(self) -> Status:
        self.ctx.backend.stop_base()
        if self.hold:
            if self.ctx.task is not None:  # an e-stop drops the task: no surprise restart on release
                self.ctx.history.append((self.ctx.task.describe(), "ESTOP", ""))
                self.ctx.task = None
            return Status.RUNNING
        if self.ctx.task is not None:
            self.ctx.history.append((self.ctx.task.describe(), "STOPPED", "voice stop"))
        self.ctx.task = None
        self.ctx.stop_requested = False
        self.ctx.backend.say("Stopped.")
        return Status.SUCCESS


class Say(CtxBehaviour):
    def __init__(self, ctx, text: Callable[[MissionContext], str] | str):
        super().__init__("Say", ctx)
        self.text = text

    def update(self) -> Status:
        self.ctx.backend.say(self.text(self.ctx) if callable(self.text) else self.text)
        return Status.SUCCESS


class FinishTask(CtxBehaviour):
    def __init__(self, ctx, ok: bool):
        super().__init__("Task done" if ok else "Task failed", ctx)
        self.ok = ok

    def update(self) -> Status:
        t = self.ctx.task
        if t is not None:
            self.ctx.history.append((t.describe(), "SUCCESS" if self.ok else "FAILURE", self.ctx.detail))
            self.ctx.status = "SUCCESS" if self.ok else "FAILURE"
            if not self.ok:
                self.ctx.backend.say(f"I could not do that: {self.ctx.detail or 'unknown reason'}")
        self.ctx.task = None
        return Status.SUCCESS


class Idle(CtxBehaviour):
    def __init__(self, ctx):
        super().__init__("Idle", ctx)

    def update(self) -> Status:
        return Status.RUNNING


class JobBehaviour(CtxBehaviour):
    """Starts a backend job on initialise, polls it, cancels it when preempted."""

    def __init__(self, name: str, ctx, start: Callable[[MissionContext], Job | str | None]):
        super().__init__(name, ctx)
        self.start = start
        self.job: Job | None = None
        self._skip = False
        self._error = ""

    def initialise(self) -> None:
        self.job, self._skip, self._error = None, False, ""
        r = self.start(self.ctx)
        if r is None:
            self._skip = True  # nothing to do (e.g. no source place given)
        elif isinstance(r, str):
            self._error = r
        else:
            self.job = r

    def update(self) -> Status:
        if self._skip:
            return Status.SUCCESS
        if self._error:
            return self.fail(self._error)
        s = self.job.status
        if s == ActionStatus.SUCCEEDED:
            return Status.SUCCESS
        if s == ActionStatus.FAILED:
            return self.fail(f"{self.name}: {self.job.message or 'failed'}")
        self.feedback_message = f"{self.job.kind} {self.job.arg} {s.value}"
        return Status.RUNNING

    def terminate(self, new_status: Status) -> None:
        if new_status == Status.INVALID and self.job is not None and not self.job.done:
            self.ctx.backend.cancel(self.job)


def navigate(ctx: MissionContext, place_name: Callable[[MissionContext], str] | str, optional=False):
    def start(c: MissionContext):
        name = place_name(c) if callable(place_name) else place_name
        if not name:
            return None if optional else "no destination given"
        p = c.place(name)
        if p is None:
            return f"I do not know where '{name.replace('_', ' ')}' is (tag it in the map editor)"
        return c.backend.navigate(p)

    label = place_name if isinstance(place_name, str) else "task place"
    return JobBehaviour(f"Navigate to {label}", ctx, start)


def drive(ctx, distance: float, speed: float = 0.15):
    return JobBehaviour(f"Drive {distance:+.2f} m", ctx, lambda c: c.backend.drive(distance, speed))


def spin(ctx, angle: float):
    return JobBehaviour(f"Spin {math.degrees(angle):+.0f} deg", ctx, lambda c: c.backend.spin(angle))


def lift(ctx, preset: str):
    return JobBehaviour(f"Lift {preset}", ctx, lambda c: c.backend.lift(preset))


class RunSkill(CtxBehaviour):
    """Adapter: steps a pure SkillFSM (ported from so101-cell's CellFSM) every
    BT tick and executes the Commands it returns through the backend.
    DONE -> SUCCESS, ESCALATE -> FAILURE (reason in ctx.detail)."""

    def __init__(self, name: str, ctx, factory: Callable[[MissionContext], SkillFSM]):
        super().__init__(name, ctx)
        self.factory = factory
        self.fsm: SkillFSM | None = None
        self.job: Job | None = None

    def initialise(self) -> None:
        self.job = None
        self.fsm = self.factory(self.ctx)
        self.fsm.begin(Tick(self.ctx.backend.now()))

    def update(self) -> Status:
        b = self.ctx.backend
        job = self.job
        tick = Tick(b.now(), job.status if job else ActionStatus.IDLE, job.message if job else "", b.grip())
        cmd = self.fsm.step(tick)
        if cmd.kind == "cancel":
            if job is not None and not job.done:
                b.cancel(job)
            self.job = None
        elif cmd.kind == "policy":
            self.job = b.policy(cmd.arg)
        elif cmd.kind == "pose":
            self.job = b.pose(cmd.arg, cmd.arm)
        elif cmd.kind == "gripper":
            self.job = b.gripper(cmd.arg, cmd.arm)
        self.feedback_message = f"{self.fsm.state} (attempt {self.fsm.attempt})"
        if self.fsm.finished_ok:
            return Status.SUCCESS
        if self.fsm.failed:
            return self.fail(f"{self.name}: {self.fsm.escalation}")
        return Status.RUNNING

    def terminate(self, new_status: Status) -> None:
        if new_status == Status.INVALID and self.job is not None and not self.job.done:
            self.ctx.backend.cancel(self.job)
