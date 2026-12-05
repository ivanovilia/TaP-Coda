import math
import os

from household_bringup import mounts


def test_default_mounts_parse():
    cfg = os.path.join(os.path.dirname(__file__), "..", "config", "robot.yaml")
    got = {child: (parent, args) for parent, child, args in mounts.load(cfg)}
    assert got["unilidar_lidar"][0] == "base_footprint"
    args = got["unilidar_lidar"][1]
    roll, pitch, yaw = [float(args[args.index(key) + 1]) for key in ("--roll", "--pitch", "--yaw")]
    up = (-math.sin(pitch), math.cos(pitch) * math.sin(roll), math.cos(pitch) * math.cos(roll))
    assert math.dist(up, (-0.91721, 0.39696, -0.03386)) < 0.001
    dome_forward = math.cos(yaw) * math.sin(pitch) * math.cos(roll) + math.sin(yaw) * math.sin(roll)
    assert dome_forward > 0.999
    assert float(args[args.index("--z") + 1]) == 0.147
    assert got["unilidar_imu"][0] == "unilidar_lidar"
