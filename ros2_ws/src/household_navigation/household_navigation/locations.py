"""Points of interest (POIs) in the map: home, kitchen, sorting table...

File format (~/household_maps/<map>.locations.yaml or locations.yaml):

  locations:
    sorting_table:
      x: 2.10                # map frame, where the robot should stand
      y: -0.85
      yaw_deg: 90            # which way the robot faces when it arrives
      frame: map
      type: table            # place | table | shelf | door | dock | person
      aliases: [sorting table, sort table, the table]
      description: blue table by the window, sort items here
      images: [poi_images/sorting_table_1.jpg]   # relative to the file; for later (camera)
Pure python (+ PyYAML).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

TYPES = ("place", "table", "shelf", "door", "dock", "person")


@dataclass
class Location:
    name: str
    x: float
    y: float
    yaw: float  # rad
    frame: str = "map"
    type: str = "place"
    aliases: list[str] = field(default_factory=list)
    description: str = ""
    images: list[str] = field(default_factory=list)
    xy_tol: float | None = None        # optional per-POI fine-dock XY tolerance (m)
    yaw_tol_deg: float | None = None   # optional per-POI fine-dock yaw tolerance (deg)

    @property
    def needs_fine_dock(self) -> bool:
        return self.xy_tol is not None or self.yaw_tol_deg is not None


def key(text: str) -> str:
    """'The Sorting Table' -> 'sorting_table' (how voice text is matched to names)."""
    s = re.sub(r"[^a-z0-9 _]", "", text.lower()).strip()
    s = re.sub(r"^(the|a|an|my) ", "", s)
    return re.sub(r"[ _]+", "_", s)


def load(path: str | Path) -> dict[str, Location]:
    p = Path(path).expanduser()
    if not p.exists():
        return {}
    data = yaml.safe_load(p.read_text()) or {}
    out = {}
    for name, v in (data.get("locations") or {}).items():
        xy_tol = float(v["xy_tol"]) if v.get("xy_tol") is not None else None
        yaw_tol_deg = float(v["yaw_tol_deg"]) if v.get("yaw_tol_deg") is not None else None
        out[name] = Location(
            name, float(v["x"]), float(v["y"]), math.radians(float(v.get("yaw_deg", 0.0))),
            v.get("frame", "map"), v.get("type", "place"), list(v.get("aliases") or []),
            v.get("description", ""), list(v.get("images") or []),
            xy_tol=xy_tol, yaw_tol_deg=yaw_tol_deg,
        )
    return out


def save(path: str | Path, locs: dict[str, Location], map_yaml: str = "") -> None:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    if map_yaml:
        data["map"] = map_yaml
    data["locations"] = {}
    for n, l in sorted(locs.items()):
        d = {"x": round(l.x, 3), "y": round(l.y, 3), "yaw_deg": round(math.degrees(l.yaw), 1),
             "frame": l.frame, "type": l.type}
        if l.aliases:
            d["aliases"] = list(l.aliases)
        if l.description:
            d["description"] = l.description
        if l.images:
            d["images"] = list(l.images)
        if l.xy_tol is not None:
            d["xy_tol"] = round(float(l.xy_tol), 3)
        if l.yaw_tol_deg is not None:
            d["yaw_tol_deg"] = round(float(l.yaw_tol_deg), 2)
        data["locations"][n] = d
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def lookup_table(locs: dict[str, Location]) -> dict[str, str]:
    """normalised name or alias -> POI name."""
    out = {}
    for n, l in locs.items():
        out[key(n)] = n
        for a in l.aliases:
            out[key(a)] = n
    return out
