"""In-memory backend: jobs finish after a fixed number of ticks. For tests and
for dry runs of the tree without ROS."""

from __future__ import annotations

from household_bt.context import Job, Place
from household_bt.skills.fsm import ActionStatus, Grip


class FakeBackend:
    def __init__(self, ticks_per_job: int = 3, dt: float = 0.1):
        self.t = 0.0
        self.dt = dt
        self.ticks_per_job = ticks_per_job
        self.jobs: list[tuple[Job, int]] = []
        self.log: list[str] = []
        self.said: list[str] = []
        self.grip_state = Grip.UNKNOWN
        self.fail_next: dict[str, int] = {}  # kind -> how many upcoming jobs of that kind fail
        self.cancelled: list[Job] = []
        self.base_stops = 0
        self.hold_policy = False  # policy jobs never finish (for preemption tests)

    # time / jobs
    def now(self) -> float:
        return self.t

    def advance(self) -> None:
        self.t += self.dt
        keep = []
        for job, left in self.jobs:
            if job.done:
                continue
            job.status = ActionStatus.RUNNING
            if job.kind == "policy" and self.hold_policy:
                keep.append((job, left))
                continue
            left -= 1
            if left <= 0:
                if self.fail_next.get(job.kind, 0) > 0:
                    self.fail_next[job.kind] -= 1
                    job.status, job.message = ActionStatus.FAILED, "fake failure"
                else:
                    job.status = ActionStatus.SUCCEEDED
                    if job.kind == "policy" and job.arg.startswith("pick"):
                        self.grip_state = Grip.HOLDING
                    if job.kind == "gripper" and job.arg == "open":
                        self.grip_state = Grip.EMPTY if self.grip_state != Grip.UNKNOWN else Grip.UNKNOWN
            else:
                keep.append((job, left))
        self.jobs = keep

    def _job(self, kind: str, arg: str) -> Job:
        j = Job(kind, arg)
        self.jobs.append((j, self.ticks_per_job))
        self.log.append(f"{kind}:{arg}")
        return j

    def navigate(self, place: Place) -> Job:
        return self._job("navigate", f"{place.x:.1f},{place.y:.1f}")

    def drive(self, distance, speed):
        return self._job("drive", f"{distance:+.2f}")

    def spin(self, angle):
        return self._job("spin", f"{angle:+.2f}")

    def lift(self, preset):
        return self._job("lift", preset)

    def policy(self, task_text):
        return self._job("policy", task_text)

    def pose(self, name, arm="both"):
        return self._job("pose", name)

    def gripper(self, action, arm="both"):
        return self._job("gripper", action)

    def cancel(self, job):
        job.status, job.message = ActionStatus.FAILED, "cancelled"
        self.cancelled.append(job)

    def stop_base(self):
        self.base_stops += 1

    def say(self, text):
        self.said.append(text)

    def grip(self):
        return self.grip_state
