import math

import numpy as np

from household_navigation import locations, pcd_to_map as pm


def _room(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    floor = np.c_[rng.uniform(-2, 2, n), rng.uniform(-2, 2, n), np.zeros(n)]
    wall = np.c_[np.full(n // 4, 2.0), rng.uniform(-2, 2, n // 4), rng.uniform(0, 2, n // 4)]
    return np.r_[floor, wall]


def test_roundtrip_binary_pcd_and_levelling(tmp_path):
    base_pts = _room()
    base_pts[:, 2] -= 0.2  # lidar 0.2 m above floor
    # express in a lidar frame pitched +90 deg (dome forward): p_lidar = R^T p_base
    R = pm.rot_rpy(0, math.radians(90), 0)
    lidar = base_pts @ R
    path = tmp_path / "m.pcd"
    with open(path, "wb") as f:
        f.write(f"VERSION .7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
                f"WIDTH {len(lidar)}\nHEIGHT 1\nPOINTS {len(lidar)}\nDATA binary\n".encode())
        f.write(np.c_[lidar, np.zeros(len(lidar))].astype("f4").tobytes())
    got = pm.read_pcd(str(path))
    assert got.shape == lidar.shape
    out = tmp_path / "flat"
    assert pm.main([str(path), "-o", str(out), "--pitch", "90", "--auto-floor"]) == 0
    text = (tmp_path / "flat.yaml").read_text()
    assert "resolution: 0.05" in text
    img = (tmp_path / "flat.pgm").read_bytes()
    assert img.startswith(b"P5")


def test_locations_roundtrip(tmp_path):
    f = tmp_path / "loc.yaml"
    locations.save(f, {"home": locations.Location("home", 1.0, -2.0, math.radians(90))})
    back = locations.load(f)
    assert back["home"].x == 1.0 and math.degrees(back["home"].yaw) == 90.0


def test_session_mode_levels_and_anchors(tmp_path):
    import yaml
    from household_navigation.pcd_to_map import write_pcd
    from household_navigation.se3 import Pose, q_from_rpy, qrot

    # Room in a level frame; sensor held 1.0 m high at (1, 2), dome (z) pointing along +y (yaw 90).
    room = _room()
    room = room + np.array([1.0, 2.0, 0.0])
    T_room_sensor = Pose((1.0, 2.0, 1.0), q_from_rpy(0, 0, math.pi / 2)) * Pose((0, 0, 0), q_from_rpy(0, math.pi / 2, 0))
    W = T_room_sensor.inv()  # LIO world = sensor at start
    R = np.array([qrot(W.q, e) for e in np.eye(3)]).T
    lio = room @ R.T + np.array(W.t)
    sess = tmp_path / "s"
    sess.mkdir()
    write_pcd(sess / "map3d.pcd", lio)
    up = qrot(W.q, (0, 0, 1))
    (sess / "session.yaml").write_text(yaml.safe_dump({"up": list(up), "start_pose": {"t": [0, 0, 0], "q": [0, 0, 0, 1]}}))
    (sess / "trajectory.csv").write_text("t,x,y,z,qx,qy,qz,qw\n0,0,0,0,0,0,0,1\n")
    out = tmp_path / "flat"
    assert pm.main(["--session", str(sess), "-o", str(out)]) == 0
    meta = yaml.safe_load((tmp_path / "flat.yaml").read_text())
    assert 1 / 255 < meta["free_thresh"] < 50 / 255 < meta["occupied_thresh"] < 1
    # The wall at room x=2+1=3 is 1 m in front-left... in map frame: start at origin facing +x (= room +y)
    # so the wall (room x = 3, i.e. 2 m to the right of the sensor) must be at map y = -2.
    img = (tmp_path / "flat.pgm").read_bytes()
    header_end = img.index(b"255\n") + 4
    w, h = map(int, img[3:header_end - 4].split())
    pix = np.frombuffer(img[header_end:], np.uint8).reshape(h, w)
    rows, cols = np.nonzero(pix == 0)
    ox, oy = meta["origin"][:2]
    ys = oy + (h - 1 - rows) * 0.05
    assert abs(np.median(ys) - (-2.0)) < 0.1


def test_map_image_pixel_world_roundtrip(tmp_path):
    from household_navigation.map_image import load_map
    (tmp_path / "m.pgm").write_bytes(b"P5\n# c\n40 20\n255\n" + bytes(800))
    (tmp_path / "m.yaml").write_text("image: m.pgm\nresolution: 0.05\norigin: [-1.0, -0.5, 0.0]\n")
    (tmp_path / "m_keyframes.csv").write_text("image,x,y,yaw_deg\n/a.jpg,0.2,0.1,0\n/b.jpg,1.0,0.0,0\n")
    m = load_map(tmp_path / "m.yaml")
    assert (m.width, m.height) == (40, 20)
    x, y = m.to_world(0, 19)  # bottom-left pixel
    assert (round(x, 3), round(y, 3)) == (-0.975, -0.475)
    col, row = m.to_pixel(x, y)
    assert (round(col, 6), round(row, 6)) == (0, 19)
    assert m.nearest_keyframe(0.0, 0.0)[0] == "/a.jpg"
