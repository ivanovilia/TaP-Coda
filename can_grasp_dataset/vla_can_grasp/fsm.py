"""Finite State Machine (FSM) for single-arm aluminum can grasping dataset recording.

States (`RecPhase`):
  - SYNC:        Follower eases smoothly onto the leader (`LeaderSync`).
  - WAIT:        Waiting for `StartGate` to arm at PICK_START (or Space in free mode),
                 then automatically starting recording on first motion onset (with pre-roll).
  - RECORDING:   Appending frames at 30 Hz while `EndRule` + `GripMonitor` watch for
                 automatic grasp + lift takeover + tail, or operator keys (E/N/D/Q/Esc).
  - PARKING:     After operator cancel (N/D), leader control is suspended and the follower
                 moves smoothly to HOME with its gripper held as-is.
  - RETRY:       Parked at HOME; waiting for G (resume gentle sync) or Q (stop recording).
  - PARK_FAILED: Follower failed to reach HOME within arrive_timeout_s; holds position.
  - DONE:        Target episodes reached or operator pressed Q; teleop stays live until Esc.
  - PARKED_DONE: Recording stopped while parked; follower holds position until Esc.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from vla_can_grasp.config import ACTION_KEYS, FsmConfig
from vla_can_grasp.grip import GripReading
from vla_can_grasp.motion import MoveTo, body_accels, body_error, joint_speeds
from vla_can_grasp.recording import ELBOW, HELD, LIFT, EndRule, PreRoll, StartGate, dataset_frame


class RecPhase(Enum):
    SYNC = "SYNC"
    WAIT = "WAIT"
    RECORDING = "RECORDING"
    PARKING = "PARKING"
    RETRY = "RETRY"
    PARK_FAILED = "PARK_FAILED"
    DONE = "DONE"
    PARKED_DONE = "PARKED_DONE"


PARKED_PHASES = frozenset({
    RecPhase.PARKING,
    RecPhase.RETRY,
    RecPhase.PARK_FAILED,
    RecPhase.PARKED_DONE,
})


@dataclass
class FsmStatus:
    """Summary returned by `RecordingFSM.step()` for the runner / HUD."""

    phase: RecPhase
    should_exit: bool = False
    need_sync_reset: bool = False
    saving_now: bool = False
    event_message: str | None = None
    event_ok: bool = True


class RecordingFSM:
    """State machine driving automatic episode start/end detection and cancel-and-park."""

    def __init__(
        self,
        *,
        fsm_cfg: FsmConfig,
        fps: int,
        home_pose: dict[str, float],
        camera_map: dict[str, str],
        task: str,
        start_mode: str,
        scene: list[str],
        gate: StartGate,
        end_rule: EndRule,
        pre_roll: PreRoll,
        writer: Any,
        target_episodes: int | None = None,
        max_episode_s: float = 20.0,
        target_object: str = "can",
    ):
        self.fsm_cfg = fsm_cfg
        self.fps = fps
        self.home_pose = dict(home_pose)
        self.camera_map = dict(camera_map)
        self.task = task
        self.start_mode = start_mode
        self.scene = list(scene)
        self.gate = gate
        self.end_rule = end_rule
        self.pre_roll = pre_roll
        self.writer = writer
        self.target_episodes = target_episodes
        self.max_episode_s = max_episode_s
        self.target_object = target_object

        self.phase: RecPhase = RecPhase.SYNC
        self.t0: float = 0.0
        self.overruns0: int = 0
        self.discarded: int = 0
        self.flagged: int = 0
        self._flagged_ids: set[int] = set()
        self._stopped_by_user: bool = False
        self.last_saved: int | None = None
        self.last_msg: str = ""
        self.last_ok: bool = True

        self._park_move: MoveTo | None = None
        self._park_done_at: float | None = None

    @property
    def good_saved(self) -> int:
        return max(0, self.writer.saved - self.flagged)

    def flag_last(self, reason: str = "flagged by operator") -> str | None:
        """Mark the most recently saved episode as bad (idempotent).

        If flagging drops `good_saved` below `target_episodes` after automatic
        completion, resumes recording back to SYNC so a replacement episode is collected.
        """
        if self.last_saved is None or self.last_saved in self._flagged_ids:
            return None
        self.writer.flag(self.last_saved, reason=reason)
        self._flagged_ids.add(self.last_saved)
        self.flagged = len(self._flagged_ids)
        msg = f"flagged #{self.last_saved} as bad ({reason})"
        if (
            self.phase is RecPhase.DONE
            and not self._stopped_by_user
            and self.target_episodes
            and self.good_saved < self.target_episodes
        ):
            self.phase = RecPhase.SYNC
            self.gate.reset()
            self.pre_roll.clear()
            self.end_rule.reset()
            msg += f" — resuming ({self.good_saved}/{self.target_episodes} good)"
        self.last_msg = msg
        self.last_ok = False
        return msg

    @property
    def is_parked(self) -> bool:
        return self.phase in PARKED_PHASES

    def next_park_command(self) -> dict[str, float] | None:
        """Command to send to follower when `is_parked` is True (None = hold)."""
        if self.phase is RecPhase.PARKING and self._park_move is not None:
            return self._park_move.next()
        return None

    def step(
        self,
        *,
        now: float,
        obs: dict[str, Any],
        leader: dict[str, float] | None,
        synced: bool,
        clamp_output: dict[str, float],
        reading: GripReading,
        key: str | None,
        overruns: int = 0,
        on_before_save=None,
    ) -> FsmStatus:
        """Advance the recording FSM by one control tick."""
        measured = {k: obs[k] for k in ACTION_KEYS}
        status = FsmStatus(phase=self.phase)

        # 1. Check parking arrival
        if self.phase is RecPhase.PARKING and self._park_move is not None and self._park_move.done:
            self._park_done_at = now if self._park_done_at is None else self._park_done_at
            joint, err = body_error(measured, self._park_move.target)
            if err <= self.fsm_cfg.arrive_tolerance:
                self.phase = RecPhase.RETRY
                status.event_message = (
                    f"Parked at HOME; episode discarded. Set up the {self.target_object}, "
                    "then press G to resume teleop (Q to stop)."
                )
            elif now - self._park_done_at > self.fsm_cfg.arrive_timeout_s:
                self.phase = RecPhase.PARK_FAILED
                self.last_msg = f"Parking incomplete: {joint} is {err:.1f} deg from HOME"
                self.last_ok = False
                status.event_message = f"{self.last_msg}. Holding position; rest the arm before Esc."
                status.event_ok = False

        # 2. Esc = end session and release arm
        if key == "release":
            if self.phase is RecPhase.RECORDING:
                self._finish("session ended", False, now, overruns)
            status.phase = self.phase
            status.should_exit = True
            return status

        # 3. Parked phases: leader suspended until G or Q
        if self.phase in PARKED_PHASES:
            if key == "retry" and self.phase is RecPhase.RETRY:
                self.phase = RecPhase.SYNC
                self.gate.reset()
                self.pre_roll.clear()
                self.end_rule.reset()
                status.need_sync_reset = True
                status.event_message = "Resuming teleop: hold the leader still while the follower synchronizes."
            elif key == "quit" and self.phase is not RecPhase.PARKING:
                self.phase = RecPhase.PARKED_DONE
                status.event_message = "Recording stopped; follower holds position. Rest the arm, then Esc."
            status.phase = self.phase
            return status

        # 4. Q = stop recording, stay live under teleop
        if key == "quit" and self.phase is not RecPhase.DONE:
            if self.phase is RecPhase.RECORDING:
                self._finish("session ended", False, now, overruns)
            self._stopped_by_user = True
            self.phase = RecPhase.DONE
            status.event_message = "Recording stopped. Rest the arm, then press Esc to release torque."

        # 5. X = flag last saved episode as bad (does not count toward target; resumes if at target)
        if key == "flag":
            was_done = self.phase is RecPhase.DONE
            msg = self.flag_last("flagged by operator")
            if msg is not None:
                status.event_message = msg
                status.event_ok = False
                if was_done and self.phase is RecPhase.SYNC:
                    status.need_sync_reset = True

        # 6. Space / N / D:
        #    - during RECORDING: instant discard while staying live on teleop (back to WAIT)
        #    - right after SAVING (in SYNC or auto-DONE): flag the just-saved episode as bad & re-record
        if key in ("discard", "arm") and self.phase is RecPhase.RECORDING:
            self._finish("discarded by operator", False, now, overruns)
            self.phase = RecPhase.WAIT
            status.phase = self.phase
            status.event_message = "Discarded; teleop stays live — return to start pose to record again."
            return status
        if (
            key in ("discard", "arm")
            and self.phase in (RecPhase.SYNC, RecPhase.DONE)
            and not self._stopped_by_user
            and self.last_saved is not None
            and self.last_saved not in self._flagged_ids
        ):
            was_done = self.phase is RecPhase.DONE
            msg = self.flag_last("discarded right after save")
            if msg is not None:
                status.event_message = msg
                status.event_ok = False
                if was_done and self.phase is RecPhase.SYNC:
                    status.need_sync_reset = True
                status.phase = self.phase
                return status

        # 7. Active teleop phases
        if self.phase is RecPhase.DONE:
            pass
        elif not synced:
            if self.phase is RecPhase.RECORDING:
                self._finish("leader out of sync", False, now, overruns)
            self.phase = RecPhase.SYNC
            self.gate.reset()
            self.pre_roll.clear()
        elif self.phase in (RecPhase.SYNC, RecPhase.WAIT):
            self.phase = RecPhase.WAIT
            if key == "arm":
                self.gate.arm()
            if leader is not None:
                self.pre_roll.add(dataset_frame(obs, leader, self.camera_map, self.task))
            if self.start_mode == "pick_start" and reading.state in HELD:
                # Carrying the previous can past PICK_START must not arm a new episode.
                self.gate.reset()
            elif self.gate.update(measured):
                self.phase = RecPhase.RECORDING
                self.t0 = now
                self.overruns0 = overruns
                self.end_rule.reset()
                for f in self.pre_roll.take():
                    self.writer.add(f)
        elif self.phase is RecPhase.RECORDING:
            if leader is None:
                self._finish("leader read failed", False, now, overruns)
                status.event_message = self.last_msg
                status.event_ok = False
            else:
                self.writer.add(dataset_frame(obs, leader, self.camera_map, self.task))
                done = self.end_rule.update(
                    now, reading.state, obs[LIFT], reading.part, elbow=obs.get(ELBOW)
                )
                if key == "end":
                    self._finish("ended by operator", True, now, overruns, on_before_save=on_before_save)
                    status.need_sync_reset = True
                    status.saving_now = True
                    status.event_message = self.last_msg
                elif done:
                    self._finish("takeover+tail", True, now, overruns, on_before_save=on_before_save)
                    status.need_sync_reset = True
                    status.saving_now = True
                    status.event_message = self.last_msg
                elif now - self.t0 > self.max_episode_s:
                    self._finish(f"no grasp in {self.max_episode_s:g} s", False, now, overruns)
                    status.event_message = self.last_msg
                    status.event_ok = False

        # 8. Target good episodes reached (flagged episodes do not count toward target)
        if self.phase is not RecPhase.DONE and self.target_episodes and self.good_saved >= self.target_episodes:
            self.phase = RecPhase.DONE
            status.event_message = (
                f"{self.good_saved} good episode(s) saved ({self.flagged} flagged): "
                "target reached. Rest the arm, then press Esc."
            )

        status.phase = self.phase
        return status

    def _finish(self, reason: str, keep: bool, now: float, overruns: int, on_before_save=None) -> None:
        dur = now - self.t0
        row = dict(
            end_reason=reason,
            duration_s=round(dur, 2),
            takeover_by=self.end_rule.takeover_by,
            takeover_s=None if self.end_rule.takeover_t is None else round(self.end_rule.takeover_t - self.t0, 2),
            part=self.end_rule.part,
            target_object=self.target_object,
            overruns=overruns - self.overruns0,
            scene=self.scene,
        )
        if keep:
            if on_before_save is not None:
                on_before_save()
            self.last_saved = self.writer.save(**row)
            self.last_msg = (
                f"saved #{self.last_saved}: {self.end_rule.part or self.target_object} {reason} {dur:.1f} s"
            )
            self.last_ok = True
        else:
            self.writer.discard(**row)
            self.discarded += 1
            self.last_msg = f"discarded: {reason}"
            self.last_ok = False
        self.phase = RecPhase.SYNC
        self.gate.reset()
        self.pre_roll.clear()
