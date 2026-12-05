"""Offline QA check and sped-up review video / contact sheet generator for recorded sessions.

Examples:
    python scripts/review_sessions.py --arm right ~/datasets/vla-bot-can-grasp-raw/can-r-*
    python scripts/review_sessions.py --arm right ~/datasets/vla-bot-can-grasp-raw/can-r-* --flag
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from vla_can_grasp.config import OBJECT_TYPES, load_config
from vla_can_grasp.recording import SIDECAR, episode_checks, read_sidecar

TILE = (480, 360)
HEADER = 56
COLOUR_SPREAD = 0.05
RED, GREEN, GREY, WHITE = (40, 40, 210), (40, 140, 40), (70, 70, 70), (255, 255, 255)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("sessions", nargs="+", help="recorded session folders")
    p.add_argument("--arm", choices=["left", "right"], default="right")
    p.add_argument("--object", dest="target_object", choices=list(OBJECT_TYPES),
                   help="override target object preset (default: read from session sidecar)")
    p.add_argument("--config", help="explicit YAML config path (overrides --arm)")
    p.add_argument("--out", help="review output folder (default: <first_session_parent>/_review)")
    p.add_argument("--speed", type=int, default=3, help="video speed-up factor (default: 3x)")
    p.add_argument("--no-video", action="store_true", help="skip video decoding/rendering (motion checks only)")
    p.add_argument("--flag", action="store_true", help="append auto-flag entries to cell_episodes.jsonl")
    args = p.parse_args()

    cfg = load_config(args.config, arm=args.arm)
    out = Path(args.out).expanduser() if args.out else Path(args.sessions[0]).expanduser().parent / "_review"
    out.mkdir(parents=True, exist_ok=True)

    rows, colours = [], {}
    for s in args.sessions:
        root = Path(s).expanduser()
        if not (root / "meta" / "info.json").is_file() or root.name.startswith("_"):
            continue
        if json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))["total_episodes"] == 0:
            print(f"{root.name:36s} no episodes")
            continue
        r, colour = _review(root, cfg, out, args)
        rows += r
        if colour:
            colours[root.name] = colour

    if rows:
        with open(out / "report.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=_order))
            w.writeheader()
            w.writerows(rows)

    bad = [r for r in rows if r["problems"]]
    print(f"\n{len(rows)} episodes, {sum(r['flagged'] for r in rows)} flagged, {len(bad)} with problems:")
    for r in bad:
        print(f"  {r['session']:36s} #{r['episode']:<3d} {r['problems']}" + ("  (already flagged)" if r["flagged"] else ""))
    if args.flag:
        print(f"Newly flagged: {sum(r.get('newly_flagged', False) for r in rows)}")
    elif any(not r["flagged"] for r in bad):
        print("Rerun with --flag to automatically mark these bad so build_dataset.py drops them.")

    for cam in sorted({c for v in colours.values() for c in v}):
        bal = np.array([v[cam] for v in colours.values() if cam in v])
        spread = bal.max(0) - bal.min(0)
        if len(bal) > 1 and spread.max() > COLOUR_SPREAD:
            print(
                f"WARNING: camera {cam} colour balance drifted across sessions by {spread.max():.2f} "
                "(check room lighting / V4L2 white balance lock)."
            )
    print(f"Review artifacts written to: {out}")


def _order(k: str) -> tuple:
    first = ["session", "episode", "flagged", "problems", "end_reason", "seconds", "grasps", "longest_still_s"]
    return (first.index(k), k) if k in first else (len(first), k)


def _review(root: Path, cfg, out: Path, args):
    import pandas as pd

    session, sidecar_rows, flagged = read_sidecar(root)
    kind = (session or {}).get("kind", "pick")
    start = (session or {}).get("start", "pick_start")
    target_obj = args.target_object or (session or {}).get("target_object") or cfg.recording.default_object
    open_grip = cfg.recording.objects[target_obj].open_grip_check if target_obj in cfg.recording.objects else 15.0
    pick_start = dict(cfg.poses["PICK_START"]) if start == "pick_start" and "PICK_START" in cfg.poses else None
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = info["fps"]
    data = pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))])
    eps = pd.concat([pd.read_parquet(f) for f in sorted((root / "meta" / "episodes").rglob("*.parquet"))])
    eps = eps.sort_values("episode_index")
    side = {r["episode_index"]: r for r in sidecar_rows}

    rows = []
    for e in eps.episode_index:
        g = data[data.episode_index == e].sort_values("frame_index")
        m, problems = episode_checks(
            np.stack(g["action"].values),
            np.stack(g["observation.state"].values),
            fps,
            pick_start,
            open_grip=open_grip,
        )
        rows.append({
            "session": root.name,
            "episode": int(e),
            "object": target_obj,
            "kind": kind,
            "flagged": int(e) in flagged,
            "end_reason": side.get(int(e), {}).get("end_reason"),
            **{k: round(v, 2) for k, v in m.items()},
            "problems": problems,
        })

    colour = {}
    if not args.no_video:
        cams = sorted(
            k.removeprefix("observation.images.")
            for k in info["features"]
            if k.startswith("observation.images.") and info["features"][k].get("dtype") == "video"
        )
        if cams:
            video_problems, colour = _render(root, cams, eps, rows, fps, out, args.speed)
            for r in rows:
                r["problems"] += video_problems.get(r["episode"], [])

    for r in rows:
        r["problems"] = "; ".join(r["problems"])
    if args.flag:
        with open(root / SIDECAR, "a", encoding="utf-8") as f:
            for r in rows:
                if r["problems"] and not r["flagged"]:
                    f.write(json.dumps({"flag_bad": r["episode"], "reason": "auto: " + r["problems"]}) + "\n")
                    r["newly_flagged"] = True

    n_bad = sum(bool(r["problems"]) for r in rows)
    print(
        f"{root.name:36s} {kind:8s} {len(rows):3d} episodes, {len(flagged)} flagged, {n_bad} with problems"
        + "".join(f"  {c} rgb {v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}" for c, v in colour.items())
    )
    return rows, colour


def _render(root: Path, cams: list[str], eps, rows: list[dict], fps: int, out: Path, speed: int):
    import av
    import cv2

    problems: dict[int, list[str]] = {}
    rgb_sum = {c: np.zeros(3) for c in cams}
    files = {}
    for c in cams:
        idx = eps[[f"videos/observation.images.{c}/chunk_index", f"videos/observation.images.{c}/file_index"]]
        if len(idx.drop_duplicates()) != 1:
            sys.exit(f"{root.name}: camera {c} spans multiple video files; unsupported in review")
        ch, fi = idx.iloc[0]
        files[c] = root / "videos" / f"observation.images.{c}" / f"chunk-{ch:03d}" / f"file-{fi:03d}.mp4"

    lengths = list(eps["length"])
    by_ep = {r["episode"]: r for r in rows}
    containers = {c: av.open(str(f)) for c, f in files.items()}
    streams = {c: containers[c].decode(video=0) for c in cams}
    w, h = TILE[0] * len(cams), TILE[1] + HEADER
    vout = av.open(str(out / f"{root.name}.mp4"), "w")
    vs = vout.add_stream("libx264", rate=fps)
    vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
    vs.options = {"crf": "26", "preset": "veryfast"}
    sheet = []
    try:
        for e, n in zip(eps.episode_index, lengths):
            r = by_ep[int(e)]
            bad = r["flagged"] or bool(r["problems"])
            first = last = None
            prev, frozen, frozen_max, dark = None, 0, 0, 0
            for i in range(n):
                tiles = []
                for c in cams:
                    try:
                        frame = next(streams[c]).to_ndarray(format="bgr24")
                    except StopIteration:
                        problems.setdefault(int(e), []).append(f"video {c} ends early")
                        raise _VideoEnded
                    tiles.append(cv2.resize(frame, TILE, interpolation=cv2.INTER_AREA))
                    if i % 10 == 0:
                        rgb_sum[c] += tiles[-1].reshape(-1, 3).mean(0)[::-1]
                small = cv2.resize(tiles[-1], (64, 48)).astype(np.int16)
                if prev is not None and np.abs(small - prev).mean() < 0.3:
                    frozen += 1
                    frozen_max = max(frozen_max, frozen)
                else:
                    frozen = 0
                prev = small
                dark += int(min(t.mean() for t in tiles) < 12)
                if i == 0:
                    first = tiles[0]
                last = tiles[-1]
                if i % speed == 0:
                    img = np.zeros((h, w, 3), np.uint8)
                    img[HEADER:] = np.hstack(tiles)
                    _header(cv2, img, root.name, r, i / fps, bad)
                    vout.mux(vs.encode(av.VideoFrame.from_ndarray(img, format="bgr24")))
            if frozen_max >= fps // 2:
                problems.setdefault(int(e), []).append(f"video frozen {frozen_max / fps:.1f} s")
            if dark > fps // 3:
                problems.setdefault(int(e), []).append("dark/black frames")
            sheet.append(_sheet_cell(cv2, first, last, r, bad))
        for c in cams:
            if next(streams[c], None) is not None:
                problems.setdefault(int(eps.episode_index.iloc[-1]), []).append(f"video {c} has extra frames")
    except _VideoEnded:
        pass
    finally:
        vout.mux(vs.encode())
        vout.close()
        for ct in containers.values():
            ct.close()
    if sheet:
        cols = 5
        while len(sheet) % cols:
            sheet.append(np.zeros_like(sheet[0]))
        grid = np.vstack([np.hstack(sheet[i:i + cols]) for i in range(0, len(sheet), cols)])
        cv2.imwrite(str(out / f"{root.name}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return problems, {c: tuple(v / v.sum() * 3) for c, v in rgb_sum.items() if v.sum()}


class _VideoEnded(Exception):
    pass


def _header(cv2, img, session, r, t, bad):
    cv2.rectangle(img, (0, 0), (img.shape[1], HEADER), RED if bad else GREY, -1)
    title = f"{session}  #{r['episode']}   {t:4.1f} / {r['seconds']:.1f} s"
    cv2.putText(img, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    note = ("FLAGGED (x)  " if r["flagged"] else "") + "; ".join(r["problems"])
    cv2.putText(img, note or "ok", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)


def _sheet_cell(cv2, first, last, r, bad):
    a = cv2.resize(first, (240, 180))
    b = cv2.resize(last, (240, 180))
    cell = np.zeros((180 + 30, 480, 3), np.uint8)
    cell[30:] = np.hstack([a, b])
    cv2.rectangle(cell, (0, 0), (480, 30), RED if bad else GREEN, -1)
    label = (
        f"#{r['episode']} {r['seconds']:.1f}s"
        + (" FLAGGED" if r["flagged"] else "")
        + (" " + "; ".join(r["problems"]) if r["problems"] else "")
    )
    cv2.putText(cell, label[:60], (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    cv2.rectangle(cell, (0, 0), (479, 209), (0, 0, 0), 1)
    return cell


if __name__ == "__main__":
    main()
