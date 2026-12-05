"""Point-LIO 3D map (.pcd) -> Nav2 2D occupancy map (.pgm + .yaml).

Point-LIO saves its map (pcd_save_en: true -> PCD/scans.pcd) in its world
frame, which for the L2 mounted dome-forward is the lidar frame at start,
i.e. pitched by ~90 deg. This tool levels the cloud (from the given
base->lidar extrinsic and/or a RANSAC floor fit), keeps the points between
--min-z and --max-z above the floor and rasterises them.

  ros2 run household_navigation pcd_to_map --session ~/household_maps/session -o ~/household_maps/flat
      (a map_recorder session: levelled with the recorded gravity, map origin =
       where the recording started, facing the L2's dome direction)
  ros2 run household_navigation pcd_to_map scans.pcd -o ~/maps/flat --pitch 90
  ros2 run household_navigation pcd_to_map scans.pcd -o flat --auto-floor

Prefer slam_toolbox mapping (mapping.launch.py) for the first map; this is
for re-using a good Point-LIO run. Needs numpy (and Pillow for .pgm is NOT
needed: the PGM is written by hand).
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np


def read_pcd(path: str) -> np.ndarray:
    """x, y, z of an ASCII or binary (uncompressed) PCD as an (N, 3) float array."""
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            if not line or line.startswith("#"):
                continue
            key, *vals = line.split()
            header[key.upper()] = vals
            if key.upper() == "DATA":
                break
        fields = header["FIELDS"]
        sizes = [int(s) for s in header["SIZE"]]
        types = header["TYPE"]
        counts = [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
        n = int(header["POINTS"][0])
        mode = header["DATA"][0]
        idx = [fields.index(k) for k in ("x", "y", "z")]
        if mode == "ascii":
            data = np.loadtxt(f, dtype=np.float64, ndmin=2)
            cols = np.cumsum([0] + counts)[:-1]
            return data[:, [cols[i] for i in idx]]
        if mode != "binary":
            raise SystemExit(f"PCD DATA {mode} not supported (save as binary or ascii)")
        np_types = {("F", 4): "f4", ("F", 8): "f8", ("U", 1): "u1", ("U", 2): "u2", ("U", 4): "u4",
                    ("I", 1): "i1", ("I", 2): "i2", ("I", 4): "i4"}
        dt = np.dtype([(name, np_types[(t, s)], (c,)) if c > 1 else (name, np_types[(t, s)])
                       for name, t, s, c in zip(fields, types, sizes, counts)])
        arr = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
        return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)


def write_pcd(path: Path, pts: np.ndarray) -> None:
    pts = pts.astype("<f4")
    with open(path, "wb") as f:
        f.write((f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                 f"WIDTH {len(pts)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(pts)}\nDATA binary\n").encode())
        f.write(pts.tobytes())


def rot_rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def fit_floor(pts: np.ndarray, iters: int = 300, tol: float = 0.03, seed: int = 0) -> tuple[np.ndarray, float]:
    """RANSAC plane among the lowest 30 % of points (after rough levelling)."""
    rng = np.random.default_rng(seed)
    low = pts[pts[:, 2] <= np.percentile(pts[:, 2], 30)]
    best, best_n = (np.array([0, 0, 1.0]), -float(np.percentile(pts[:, 2], 2)) if len(pts) else 0.0), -1
    if len(low) < 3:
        return best
    for _ in range(iters):
        a, b, c = low[rng.choice(len(low), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        if n[2] < 0.8:  # must be roughly horizontal already
            continue
        d = -n @ a
        cnt = int(np.sum(np.abs(low @ n + d) < tol))
        if cnt > best_n:
            best, best_n = (n, d), cnt
    return best


def level_rotation(n: np.ndarray) -> np.ndarray:
    """Rotation taking unit vector n to +z."""
    z = np.array([0, 0, 1.0])
    v = np.cross(n, z)
    s, c = np.linalg.norm(v), float(n @ z)
    if s < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def rasterise(pts: np.ndarray, res: float, min_z: float, max_z: float, min_hits: int, pad: float = 1.0):
    band = pts[(pts[:, 2] > min_z) & (pts[:, 2] < max_z)]
    floor = pts[np.abs(pts[:, 2]) <= min_z]
    lo = np.minimum(band[:, :2].min(0), floor[:, :2].min(0) if len(floor) else band[:, :2].min(0)) - pad
    hi = np.maximum(band[:, :2].max(0), floor[:, :2].max(0) if len(floor) else band[:, :2].max(0)) + pad
    w, h = (np.ceil((hi - lo) / res)).astype(int)
    occ = np.zeros((h, w), np.int32)
    ij = ((band[:, :2] - lo) / res).astype(int)
    np.add.at(occ, (ij[:, 1], ij[:, 0]), 1)
    free = np.zeros((h, w), bool)
    if len(floor):
        fij = ((floor[:, :2] - lo) / res).astype(int)
        fij = fij[(fij[:, 0] >= 0) & (fij[:, 0] < w) & (fij[:, 1] >= 0) & (fij[:, 1] < h)]
        free[fij[:, 1], fij[:, 0]] = True
    img = np.full((h, w), 205, np.uint8)  # unknown
    img[free] = 254
    img[occ >= min_hits] = 0
    return np.flipud(img), lo


def mark_free_disc(img: np.ndarray, lo, res: float, xy: np.ndarray, radius: float) -> None:
    """Cells the sensor was carried through are free (unless occupied)."""
    h = img.shape[0]
    r = int(radius / res)
    for x, y in xy:
        c, rr = int((x - lo[0]) / res), int((y - lo[1]) / res)
        for dc in range(-r, r + 1):
            for dr in range(-r, r + 1):
                if dc * dc + dr * dr <= r * r:
                    cc, row = c + dc, h - 1 - (rr + dr)
                    if 0 <= cc < img.shape[1] and 0 <= row < h and img[row, cc] != 0:
                        img[row, cc] = 254


def session_transform(up, start_t, start_q, forward_axis=(0.0, 0.0, 1.0)):
    """Rotation + translation taking LIO-world points to a map frame that is
    level (from the recorded gravity), has its origin under the start
    position and its +x along the sensor's forward axis at the start."""
    from household_navigation.se3 import qrot

    Rl = level_rotation(np.asarray(up, float) / np.linalg.norm(up))
    fwd = Rl @ np.asarray(qrot(tuple(start_q), forward_axis))
    yaw = math.atan2(fwd[1], fwd[0])
    c, s_ = math.cos(-yaw), math.sin(-yaw)
    Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
    R = Rz @ Rl
    t = -(R @ np.asarray(start_t, float))
    return R, t


def write_map(img: np.ndarray, origin, res: float, out: str) -> None:
    out_p = Path(out)
    pgm = out_p.with_suffix(".pgm")
    with open(pgm, "wb") as f:
        f.write(f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode())
        f.write(img.tobytes())
    out_p.with_suffix(".yaml").write_text(
        f"image: {pgm.name}\nmode: trinary\nresolution: {res}\n"
        f"origin: [{origin[0]:.3f}, {origin[1]:.3f}, 0.0]\nnegate: 0\n"
        # Trinary mode must put 205 (occupancy 50/255) above the free threshold.
        "occupied_thresh: 0.65\nfree_thresh: 0.196\n"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pcd", nargs="?", help="PCD file (or use --session)")
    ap.add_argument("--session", help="map_recorder output directory")
    ap.add_argument("--forward-axis", default="0,0,1", help="sensor axis that points forward (L2 dome = z)")
    ap.add_argument("-o", "--out", default="map")
    ap.add_argument("--roll", type=float, default=0.0, help="deg, base->lidar extrinsic")
    ap.add_argument("--pitch", type=float, default=90.0, help="deg (dome forward = 90)")
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--auto-floor", action="store_true", help="refine levelling and height with a floor fit")
    ap.add_argument("--resolution", type=float, default=0.05)
    ap.add_argument("--min-z", type=float, default=0.08, help="m above floor")
    ap.add_argument("--max-z", type=float, default=1.6)
    ap.add_argument("--min-hits", type=int, default=3)
    a = ap.parse_args(argv)

    if a.session:
        return _session(a)
    if not a.pcd:
        ap.error("give a PCD file or --session DIR")
    pts = read_pcd(a.pcd)
    pts = pts[np.isfinite(pts).all(1)]
    # LIO world = lidar frame at start; express in the base frame at start (rotation only)
    R = rot_rpy(*(math.radians(v) for v in (a.roll, a.pitch, a.yaw)))
    pts = pts @ R.T
    if a.auto_floor:
        n, d = fit_floor(pts)
        Rl = level_rotation(n)
        pts = pts @ Rl.T
        pts[:, 2] += d  # plane n.x + d = 0 -> after levelling z = -d on the floor
        print(f"floor normal {n.round(3)}, lidar height {-d:.3f} m")
    else:
        pts[:, 2] -= np.percentile(pts[:, 2], 2)  # crude: lowest points = floor
    img, lo = rasterise(pts, a.resolution, a.min_z, a.max_z, a.min_hits)
    write_map(img, lo, a.resolution, a.out)
    print(f"wrote {a.out}.pgm/.yaml ({img.shape[1]}x{img.shape[0]} @ {a.resolution} m)")
    return 0


def _read_csv(path: Path) -> list[list[str]]:
    if not path.exists():
        return []
    lines = path.read_text().strip().splitlines()[1:]
    return [ln.split(",") for ln in lines if ln]


def _session(a) -> int:
    import yaml

    from household_navigation.se3 import Pose, yaw_of, qmul

    d = Path(a.session).expanduser()
    meta = yaml.safe_load((d / "session.yaml").read_text())
    if not meta.get("start_pose"):
        raise SystemExit("session has no poses (was Point-LIO running?)")
    st, sq = meta["start_pose"]["t"], meta["start_pose"]["q"]
    up = meta.get("up")
    fwd = tuple(float(v) for v in a.forward_axis.split(","))
    if up is None:
        print("no gravity recorded: assuming the LIO world is gravity aligned (z up)")
        up = (0.0, 0.0, 1.0)
    R, t = session_transform(up, st, sq, fwd)
    pts = read_pcd(str(d / "map3d.pcd")) @ R.T + t
    traj = np.array([[float(v) for v in r[1:4]] for r in _read_csv(d / "trajectory.csv")]).reshape(-1, 3) @ R.T + t
    # floor: fit, or (sensor carried) the sensor height above the lowest dense layer
    n, dd = fit_floor(pts)
    Rl = level_rotation(n)
    pts, traj = pts @ Rl.T, traj @ Rl.T
    pts[:, 2] += dd
    traj[:, 2] += dd
    print(f"floor residual tilt {math.degrees(math.acos(min(1, n[2]))):.2f} deg, sensor start height {traj[0, 2] if len(traj) else float('nan'):.2f} m")
    img, lo = rasterise(pts, a.resolution, a.min_z, a.max_z, a.min_hits)
    if len(traj):
        mark_free_disc(img, lo, a.resolution, traj[:, :2], 0.15)
    write_map(img, lo, a.resolution, a.out)
    out = Path(a.out)
    with open(out.with_name(out.name + "_trajectory.csv"), "w") as f:
        f.write("x,y\n" + "".join(f"{x:.3f},{y:.3f}\n" for x, y in traj[::5, :2]))
    kfs = _read_csv(d / "keyframes.csv")
    if kfs:
        qR = _rot_to_quat(Rl @ R)
        with open(out.with_name(out.name + "_keyframes.csv"), "w") as f:
            f.write("image,x,y,yaw_deg\n")
            for r in kfs:
                p = (Rl @ (R @ np.array([float(v) for v in r[2:5]]) + t))
                q = qmul(qR, tuple(float(v) for v in r[5:9]))
                f.write(f"{(d / r[0]).as_posix()},{p[0]:.3f},{p[1]:.3f},{math.degrees(yaw_of(q)):.1f}\n")
    print(f"wrote {a.out}.pgm/.yaml ({img.shape[1]}x{img.shape[0]} @ {a.resolution} m); start pose = map (0, 0, 0)")
    return 0


def _rot_to_quat(R: np.ndarray):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return (x, y, z, w)


if __name__ == "__main__":
    sys.exit(main())
