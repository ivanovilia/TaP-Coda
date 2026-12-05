"""Which point of interest is the robot (or the handheld lidar) at? Pure python.

PoiWatcher.update(x, y, yaw) returns enter/leave events with hysteresis
(enter inside `enter_radius`, leave outside `exit_radius`) and keeps the
nearest POI with its distance and bearing, for the console and RViz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from household_navigation.locations import Location


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Near:
    name: str
    dist: float
    bearing: float  # rad, direction to the POI relative to the current heading (+ = left)
    heading_err: float  # rad, POI yaw minus current yaw (how much to turn to face like the POI)


@dataclass
class Event:
    kind: str  # "enter" | "leave"
    name: str
    dist: float
    heading_err: float


class PoiWatcher:
    def __init__(self, locations: dict[str, Location], enter_radius: float = 0.6, exit_radius: float = 0.9):
        if exit_radius < enter_radius:
            raise ValueError("exit_radius must be >= enter_radius")
        self.enter_r, self.exit_r = enter_radius, exit_radius
        self.inside: set[str] = set()
        self.nearest: Near | None = None
        self.set_locations(locations)

    def set_locations(self, locations: dict[str, Location]) -> None:
        self.locs = dict(locations)
        self.inside &= set(self.locs)

    def measure(self, x: float, y: float, yaw: float) -> list[Near]:
        out = []
        for n, l in self.locs.items():
            dx, dy = l.x - x, l.y - y
            out.append(Near(n, math.hypot(dx, dy), wrap(math.atan2(dy, dx) - yaw), wrap(l.yaw - yaw)))
        return sorted(out, key=lambda m: m.dist)

    def update(self, x: float, y: float, yaw: float) -> list[Event]:
        ms = self.measure(x, y, yaw)
        self.nearest = ms[0] if ms else None
        events = []
        for m in ms:
            if m.name not in self.inside and m.dist <= self.enter_r:
                self.inside.add(m.name)
                events.append(Event("enter", m.name, m.dist, m.heading_err))
            elif m.name in self.inside and m.dist > self.exit_r:
                self.inside.discard(m.name)
                events.append(Event("leave", m.name, m.dist, m.heading_err))
        return events
