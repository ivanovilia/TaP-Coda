"""Shared state of the mission tree and the interfaces it acts through.

The behaviours never touch ROS directly: they call a Backend. The ROS node
provides RosBackend; tests use FakeBackend. Every long-running operation is a
Job with a status that the behaviour polls each tick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

from household_bt.intents import Task
from household_bt.skills.fsm import ActionStatus, Grip


@dataclass
class Job:
    kind: str
    arg: str = ""
    status: ActionStatus = ActionStatus.IDLE
    message: str = ""

    @property
    def done(self) -> bool:
        return self.status in (ActionStatus.SUCCEEDED, ActionStatus.FAILED)


@dataclass
class Place:
    x: float
    y: float
    yaw: float = 0.0
    frame: str = "map"


class Backend(Protocol):
    def now(self) -> float: ...
    def navigate(self, place: Place) -> Job: ...
    def drive(self, distance: float, speed: float) -> Job: ...  # straight, + forward
    def spin(self, angle: float) -> Job: ...
    def lift(self, preset: str) -> Job: ...
    def policy(self, task_text: str) -> Job: ...
    def pose(self, name: str, arm: str = "both") -> Job: ...
    def gripper(self, action: str, arm: str = "both") -> Job: ...
    def cancel(self, job: Job) -> None: ...
    def stop_base(self) -> None: ...
    def say(self, text: str) -> None: ...
    def grip(self) -> Grip: ...


@dataclass
class MissionContext:
    backend: "Backend"
    places: dict[str, Place] = field(default_factory=dict)
    task: Task | None = None
    stop_requested: bool = False
    estop: bool = False
    status: str = "IDLE"
    detail: str = ""
    history: list[tuple[str, str, str]] = field(default_factory=list)  # (task, status, detail)

    def place(self, name: str) -> Place | None:
        return self.places.get(name)

    @staticmethod
    def places_from_locations(locs) -> dict[str, Place]:
        """POIs by name and by every alias (normalised: 'sorting table' -> sorting_table)."""
        from household_navigation.locations import lookup_table

        by_name = {n: Place(l.x, l.y, l.yaw, l.frame) for n, l in locs.items()}
        return {k: by_name[n] for k, n in lookup_table(locs).items()} | by_name


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)
