"""The mission behavior tree of the household robot.

Koda (Selector, reactive)
 |- E-stop        : E-stop? -> Hold                        (while /base/estop is latched)
 |- Stop          : Stop requested? -> Stop everything     ("Koda, stop")
 |- Task          : Has task? -> Outcome
 |                    |- Execute: Dispatch -> Task done
 |                    `- Task failed
 `- Idle
Dispatch (Selector) picks the branch whose Intent? guard matches the task:
  GO_HOME, NAVIGATE, COME_HERE/FOLLOW_ME, FETCH_OBJECT (navigate - pick skill
  - navigate back - handover skill), MOVE_*/TURN_*, LIFT_*, grippers,
  WAVE_HAND and FREE_COMMAND (sent to the VLA policy as a language task).
Higher branches preempt lower ones every tick; a preempted leaf cancels its
ROS action. Navigation itself is Nav2's own BT (bt_navigator).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import py_trees
from py_trees.common import Status
from py_trees.composites import Selector, Sequence

from household_bt import behaviours as bh
from household_bt.context import MissionContext
from household_bt.intents import Task
from household_bt.skills.fsm import HandoverSkill, PickSkill, PolicySkill, PoseSkill, SkillConfig


@dataclass
class TreeConfig:
    operator_place: str = "operator"  # where "come here" / deliveries go (until person tracking exists)
    home_place: str = "home"
    step_distance: float = 0.3
    back_distance: float = 0.2  # the rear is blind: short and slow
    turn_angle: float = math.pi / 2
    free_text_to_policy: bool = True
    preempt_on_new_task: bool = True


def seq(name, *children, memory=True):
    return Sequence(name=name, memory=memory, children=list(children))


def sel(name, *children, memory=False):
    return Selector(name=name, memory=memory, children=list(children))


def build(ctx: MissionContext, cfg: TreeConfig | None = None, skill_cfg: SkillConfig | None = None):
    cfg = cfg or TreeConfig()
    sk = skill_cfg or SkillConfig()

    def deliver_place(c: MissionContext) -> str:
        t = c.task
        if t and t.target:
            return t.target
        return cfg.operator_place if cfg.operator_place in c.places else cfg.home_place

    branches = [
        seq("Go home", bh.IntentIs(ctx, "GO_HOME"), bh.Say(ctx, "Going home."),
            bh.navigate(ctx, cfg.home_place)),
        seq("Go to place", bh.IntentIs(ctx, "NAVIGATE"), bh.KnownPlace(ctx, lambda c: c.task.target),
            bh.Say(ctx, lambda c: f"Going to the {c.task.target.replace('_', ' ')}."),
            bh.navigate(ctx, lambda c: c.task.target)),
        seq("Come here", bh.IntentIs(ctx, "COME_HERE", "FOLLOW_ME"), bh.Say(ctx, "Coming."),
            bh.navigate(ctx, cfg.operator_place)),
        seq("Fetch", bh.IntentIs(ctx, "FETCH_OBJECT"),
            bh.KnownPlace(ctx, lambda c: c.task.source, optional=True),
            bh.Say(ctx, lambda c: f"Fetching the {c.task.obj or 'object'}."),
            bh.navigate(ctx, lambda c: c.task.source, optional=True),
            bh.RunSkill("Pick", ctx, lambda c: PickSkill(f"pick up the {c.task.obj or 'object'}", sk)),
            bh.navigate(ctx, deliver_place),
            bh.RunSkill("Hand over", ctx, lambda c: HandoverSkill(sk)),
            bh.Say(ctx, "Here you go.")),
        seq("Step forward", bh.IntentIs(ctx, "MOVE_FORWARD"), bh.drive(ctx, cfg.step_distance)),
        seq("Step back", bh.IntentIs(ctx, "MOVE_BACKWARD"), bh.drive(ctx, -cfg.back_distance, 0.08)),
        seq("Turn left", bh.IntentIs(ctx, "TURN_LEFT"), bh.spin(ctx, cfg.turn_angle)),
        seq("Turn right", bh.IntentIs(ctx, "TURN_RIGHT"), bh.spin(ctx, -cfg.turn_angle)),
        seq("Lift up", bh.IntentIs(ctx, "LIFT_UP"), bh.lift(ctx, "top")),
        seq("Lift down", bh.IntentIs(ctx, "LIFT_DOWN"), bh.lift(ctx, "bottom")),
        seq("Open gripper", bh.IntentIs(ctx, "OPEN_GRIPPER"),
            bh.RunSkill("Open", ctx, lambda c: PoseSkill("gripper", "open", sk))),
        seq("Close gripper", bh.IntentIs(ctx, "CLOSE_GRIPPER"),
            bh.RunSkill("Close", ctx, lambda c: PoseSkill("gripper", "close", sk))),
        seq("Wave", bh.IntentIs(ctx, "WAVE_HAND"),
            bh.RunSkill("Wave", ctx, lambda c: PolicySkill("wave hello with the right hand", sk))),
    ]
    if cfg.free_text_to_policy:
        branches.append(seq("Language task", bh.IntentIs(ctx, "FREE_COMMAND"),
                            bh.RunSkill("VLA policy", ctx, lambda c: PolicySkill(c.task.text, sk))))

    dispatch = sel("Dispatch", *branches)
    task = seq("Task", bh.HasTask(ctx),
               sel("Outcome", seq("Execute", dispatch, bh.FinishTask(ctx, True)), bh.FinishTask(ctx, False),
                   memory=True),
               memory=False)
    root = sel("Koda",
               seq("E-stop", bh.EStopActive(ctx), bh.StopAll(ctx, hold=True), memory=False),
               seq("Stop", bh.StopRequested(ctx), bh.StopAll(ctx), memory=False),
               task,
               bh.Idle(ctx))
    return root


class MissionRunner:
    """Owns the tree; the ROS node (or a test) submits tasks and ticks it."""

    def __init__(self, ctx: MissionContext, cfg: TreeConfig | None = None, skill_cfg: SkillConfig | None = None):
        self.ctx = ctx
        self.cfg = cfg or TreeConfig()
        self.root = build(ctx, self.cfg, skill_cfg)
        self.tree = py_trees.trees.BehaviourTree(self.root)
        self.tree.setup(timeout=5.0)

    def submit(self, task: Task) -> None:
        if task.intent == "STOP":
            self.ctx.stop_requested = True
            return
        if self.ctx.task is not None:
            if not self.cfg.preempt_on_new_task:
                self.ctx.backend.say("I am busy. Say stop first.")
                return
            self.ctx.history.append((self.ctx.task.describe(), "PREEMPTED", task.describe()))
            self.root.stop(Status.INVALID)  # cancels whatever is running
        self.ctx.task = task
        self.ctx.detail = ""
        self.ctx.status = "RUNNING"

    def tick(self) -> None:
        self.tree.tick()
        if self.ctx.task is None and self.ctx.status == "RUNNING":
            self.ctx.status = "IDLE"

    def active_node(self) -> str:
        tip = self.root.tip()
        return tip.name if tip is not None else ""

    def ascii(self) -> str:
        return py_trees.display.unicode_tree(self.root, show_status=True)
