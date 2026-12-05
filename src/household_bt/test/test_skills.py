from household_bt.skills.fsm import ActionStatus, Grip, HandoverSkill, PickSkill, SkillConfig, Tick


class Sim:
    """Executes FSM commands: every issued action finishes after `n` ticks."""

    def __init__(self, fsm, n=2, results=None, grip_after_pick=Grip.HOLDING):
        self.fsm, self.n, self.t = fsm, n, 0.0
        self.status, self.left, self.cmds = ActionStatus.IDLE, 0, []
        self.results = list(results or [])  # per issued command: True/False, default True
        self.grip = Grip.UNKNOWN
        self.grip_after_pick = grip_after_pick
        fsm.begin(Tick(0.0))

    def run(self, ticks=200):
        for _ in range(ticks):
            self.t += 0.1
            if self.status == ActionStatus.RUNNING:
                self.left -= 1
                if self.left <= 0:
                    ok = self.results.pop(0) if self.results else True
                    self.status = ActionStatus.SUCCEEDED if ok else ActionStatus.FAILED
                    if ok and self.cmds[-1].kind == "policy":
                        self.grip = self.grip_after_pick
            cmd = self.fsm.step(Tick(self.t, self.status, "", self.grip))
            if cmd.kind in ("policy", "pose", "gripper"):
                self.cmds.append(cmd)
                self.status, self.left = ActionStatus.RUNNING, self.n
            elif cmd.kind == "cancel":
                self.status = ActionStatus.IDLE
            if self.fsm.state in ("DONE", "ESCALATE"):
                break
        return self.fsm.state


def kinds(sim):
    return [f"{c.kind}:{c.arg}" for c in sim.cmds]


def test_pick_happy_path_with_grip_verify():
    s = Sim(PickSkill("pick up the cup", SkillConfig(require_grip=True)))
    assert s.run() == "DONE"
    assert kinds(s) == ["pose:READY", "gripper:open", "policy:pick up the cup", "pose:CARRY"]
    assert [a.outcome for a in s.fsm.finished] == ["done"]


def test_pick_verify_fails_then_retries_then_escalates():
    s = Sim(PickSkill("pick up the cup", SkillConfig(require_grip=True, max_attempts=2)),
            grip_after_pick=Grip.EMPTY)
    assert s.run(500) == "ESCALATE"
    assert [a.outcome for a in s.fsm.finished] == ["verify_failed", "verify_failed"]
    assert "2 attempts failed" in s.fsm.escalation
    assert kinds(s).count("policy:pick up the cup") == 2
    assert "gripper:open" in kinds(s)[3:]  # opened before retrying


def test_policy_failure_recovers_without_grip_monitor():
    s = Sim(PickSkill("pick up the cup"), results=[True, True, False])  # policy fails once
    assert s.run(500) == "DONE"
    assert [a.outcome for a in s.fsm.finished] == ["policy_failed", "done"]


def test_policy_timeout_cancels():
    fsm = PickSkill("x", SkillConfig(policy_timeout_s=1.0, max_attempts=1))
    s = Sim(fsm, n=1000)
    s.n = 2  # pose/gripper finish quickly ...
    fsm.begin(Tick(0.0))
    for _ in range(100):
        s.t += 0.1
        if s.status == ActionStatus.RUNNING and s.cmds[-1].kind != "policy":
            s.left -= 1
            if s.left <= 0:
                s.status = ActionStatus.SUCCEEDED
        cmd = fsm.step(Tick(s.t, s.status))
        if cmd.kind in ("policy", "pose", "gripper"):
            s.cmds.append(cmd)
            s.status, s.left = ActionStatus.RUNNING, 2
        if fsm.state == "ESCALATE":
            break
    assert fsm.state == "ESCALATE"
    assert fsm.finished[-1].outcome == "timeout"


def test_pause_and_go_reissue_command():
    fsm = PickSkill("pick")
    fsm.begin(Tick(0.0))
    assert fsm.step(Tick(0.1)).kind == "pose"
    fsm.pause()
    assert fsm.step(Tick(0.2, ActionStatus.RUNNING)).kind == "cancel"
    assert fsm.state == "PAUSED"
    fsm.go()
    assert fsm.step(Tick(0.3)).kind == "pose"


def test_handover_waits_for_take_or_go():
    s = Sim(HandoverSkill(SkillConfig(handover_timeout_s=1000)))
    s.grip = Grip.HOLDING
    s.run(20)
    assert s.fsm.state == "WAIT_TAKE"
    s.fsm.go()
    assert s.run() == "DONE"
    assert kinds(s) == ["pose:HANDOVER", "gripper:open", "pose:HOME"]
