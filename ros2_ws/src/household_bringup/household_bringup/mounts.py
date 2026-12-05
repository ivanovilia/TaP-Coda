"""Static transforms of the chassis-mounted sensors from config/robot.yaml."""
from __future__ import annotations

import math

import yaml

PARENTS = {
    "base_link": "base_footprint",
    "unilidar_lidar": "base_footprint",
    "unilidar_imu": "unilidar_lidar",
    "camera_link": "base_footprint",
}


def load(path: str) -> list[tuple[str, str, list[str]]]:
    """[(parent, child, static_transform_publisher args)]"""
    with open(path) as f:
        mounts = yaml.safe_load(f)["mounts"]
    out = []
    for child, m in mounts.items():
        parent = m.get("parent", PARENTS.get(child, "base_footprint"))
        args = [
            "--x", str(m.get("x", 0.0)), "--y", str(m.get("y", 0.0)), "--z", str(m.get("z", 0.0)),
            "--roll", str(math.radians(m.get("roll", 0.0))),
            "--pitch", str(math.radians(m.get("pitch", 0.0))),
            "--yaw", str(math.radians(m.get("yaw", 0.0))),
            "--frame-id", parent, "--child-frame-id", child,
        ]
        out.append((parent, child, args))
    return out
