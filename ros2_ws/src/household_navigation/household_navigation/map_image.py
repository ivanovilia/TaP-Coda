"""Nav2 map (.yaml + .pgm) loading and pixel <-> map-frame conversion. Pure."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class MapImage:
    yaml_path: Path
    image_path: Path
    resolution: float
    origin: tuple[float, float, float]
    width: int
    height: int
    trajectory: list[tuple[float, float]] = field(default_factory=list)
    keyframes: list[tuple[str, float, float, float]] = field(default_factory=list)  # image, x, y, yaw_deg

    # pixel (col, row) of the full-resolution image, row 0 at the top
    def to_world(self, col: float, row: float) -> tuple[float, float]:
        x = self.origin[0] + (col + 0.5) * self.resolution
        y = self.origin[1] + (self.height - row - 0.5) * self.resolution
        return x, y

    def to_pixel(self, x: float, y: float) -> tuple[float, float]:
        col = (x - self.origin[0]) / self.resolution - 0.5
        row = self.height - (y - self.origin[1]) / self.resolution - 0.5
        return col, row

    def nearest_keyframe(self, x: float, y: float, max_dist: float = 2.0):
        best = None
        for kf in self.keyframes:
            d = math.hypot(kf[1] - x, kf[2] - y)
            if d <= max_dist and (best is None or d < best[0]):
                best = (d, kf)
        return best[1] if best else None


def pgm_size(path: Path) -> tuple[int, int]:
    with open(path, "rb") as f:
        tokens: list[bytes] = []
        while len(tokens) < 3:
            line = f.readline()
            if not line:
                break
            line = line.split(b"#")[0]
            tokens += line.split()
    if not tokens or tokens[0] not in (b"P5", b"P2"):
        raise ValueError(f"{path} is not a PGM")
    return int(tokens[1]), int(tokens[2])


def load_map(yaml_path: str | Path) -> MapImage:
    yp = Path(yaml_path).expanduser().resolve()
    meta = yaml.safe_load(yp.read_text())
    img = (yp.parent / meta["image"]).resolve()
    w, h = pgm_size(img)
    m = MapImage(yp, img, float(meta["resolution"]), tuple(meta.get("origin", [0, 0, 0])), w, h)
    stem = yp.with_suffix("")
    tr = Path(f"{stem}_trajectory.csv")
    if tr.exists():
        with open(tr) as f:
            m.trajectory = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]
    kf = Path(f"{stem}_keyframes.csv")
    if kf.exists():
        with open(kf) as f:
            m.keyframes = [(r["image"], float(r["x"]), float(r["y"]), float(r.get("yaw_deg", 0))) for r in csv.DictReader(f)]
    return m


def default_locations_path(m: MapImage) -> Path:
    return m.yaml_path.parent / "locations.yaml"
