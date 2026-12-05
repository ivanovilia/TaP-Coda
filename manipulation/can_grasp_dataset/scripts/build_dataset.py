"""Build a clean LeRobot training dataset from recorded aluminum can grasping sessions.

Drops flagged episodes (`x` key or `review_sessions.py --flag`), merges sessions
(+ optional `--base` + `--val` held out at the end), recomputes stats, and prints
the exact `lerobot-train` flags.

Examples:
    # Dry-run plan (no base dataset required):
    python scripts/build_dataset.py --out ~/datasets/vla-bot-can-right-v1 \\
        --sessions ~/datasets/vla-bot-can-grasp-raw/can-r-* \\
        --val ~/datasets/vla-bot-can-grasp-raw/val-r-*

    # Execute build:
    python scripts/build_dataset.py --out ~/datasets/vla-bot-can-right-v1 \\
        --sessions ~/datasets/vla-bot-can-grasp-raw/can-r-* \\
        --val ~/datasets/vla-bot-can-grasp-raw/val-r-* --run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from vla_can_grasp.recording import merge_problems, read_info, read_sidecar

REPO_OWNER = os.environ.get("VLA_REPO_OWNER", "robocup")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", required=True, help="new merged dataset folder (must not exist)")
    p.add_argument("--repo-id", help=f"default: {REPO_OWNER}/<out folder name>")
    p.add_argument("--base", help="optional existing base dataset to prepend")
    p.add_argument("--sessions", nargs="*", default=[], help="recorded training session folders")
    p.add_argument("--val", nargs="*", default=[], help="validation session folders (merged last)")
    p.add_argument("--run", action="store_true", help="actually build the dataset (default: print plan only)")
    args = p.parse_args()

    out = Path(args.out).expanduser()
    repo_id = args.repo_id or f"{REPO_OWNER}/{out.name}"
    if out.exists():
        sys.exit(f"{out} already exists; pick a new --out folder.")
    if not args.sessions and not args.val:
        sys.exit("Nothing to merge: provide --sessions and/or --val.")

    sources = []
    ref_info = None
    if args.base:
        base = Path(args.base).expanduser()
        ref_info = read_info(base)
        base_session, base_rows, base_flagged = read_sidecar(base)
        sources.append(("base", base, base_session, base_rows, base_flagged))

    for kind, roots in (("train", args.sessions), ("val", args.val)):
        for r in roots:
            root = Path(r).expanduser()
            info = read_info(root)
            if ref_info is None:
                ref_info = info
            else:
                problems = merge_problems(ref_info, info)
                if problems:
                    sys.exit(f"{root} is incompatible for merge:\n  " + "\n  ".join(problems))
            session, rows, flagged = read_sidecar(root)
            sources.append((kind, root, session, rows, flagged))

    names = [s[1].name for s in sources]
    if len(set(names)) != len(names):
        sys.exit("Two source sessions share the same folder name; rename one first.")

    total = n_val = 0
    plan = []
    for kind, root, session, rows, flagged in sources:
        n = read_info(root)["total_episodes"]
        bad = sorted(i for i in flagged if i < n)
        keep = n - len(bad)
        scene = ",".join(session["scene"]) if session else ""
        what = session["kind"] if session else kind
        obj = (session or {}).get("target_object", "-")
        print(
            f"  + {kind:5s} {root.name:40s} {obj:5s} {what:9s} [{scene}]  {keep} episodes"
            + (f" (dropping flagged {bad})" if bad else "")
        )
        plan.append((kind, root, session, rows, bad, total, keep))
        total += keep
        n_val += keep if kind == "val" else 0

    eval_split = (n_val - 0.5) / total if n_val else 0.0
    print(f"\nMerged total: {total} episodes ({n_val} validation held out) -> {out}")
    if not args.run:
        print("Dry-run plan only. Pass --run to build.")
        return

    from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets, recompute_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    target_timescale = _detect_timescale([root for _, root, *_ in plan])
    work = out.with_name(out.name + ".work")
    datasets = []
    for kind, root, session, rows, bad, start, keep in plan:
        ds = LeRobotDataset(f"{REPO_OWNER}/{root.name}", root=root)
        if bad:
            clean = work / f"{root.name}-clean"
            if clean.exists():
                shutil.rmtree(clean)
            print(f"Dropping {bad} from {root.name} -> {clean}")
            ds = delete_episodes(ds, bad, output_dir=clean, repo_id=f"{REPO_OWNER}/{root.name}-clean")
            if target_timescale is not None:
                _normalize_video_timescale(clean, target_timescale)
                ds = LeRobotDataset(f"{REPO_OWNER}/{root.name}-clean", root=clean)
        datasets.append(ds)

    print(f"Merging {len(datasets)} dataset(s) into {out} ...")
    merged = merge_datasets(datasets, output_repo_id=repo_id, output_dir=out)
    if merged.meta.total_episodes != total:
        sys.exit(f"Merged dataset has {merged.meta.total_episodes} episodes; expected {total}")
    print("Recomputing dataset stats ...")
    recompute_stats(merged)

    manifest = {
        "repo_id": repo_id,
        "root": str(out),
        "base": str(Path(args.base).expanduser()) if args.base else None,
        "total_episodes": total,
        "val_episodes": n_val,
        "eval_split": eval_split,
        "sources": [],
    }
    for kind, root, session, rows, bad, start, keep in plan:
        kept = [r for r in rows if r["episode_index"] not in bad]
        manifest["sources"].append({
            "kind": kind,
            "root": str(root),
            "session": session,
            "first": start,
            "count": keep,
            "dropped": bad,
            "episodes": {str(start + j): r for j, r in enumerate(kept)},
        })
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    if work.exists():
        shutil.rmtree(work)

    print(f"\nBuilt {out}: {total} episodes; manifest saved to dataset_manifest.json")
    print("lerobot-train flags:")
    print(f"  --dataset.repo_id={repo_id} --dataset.root={out}")
    if n_val:
        print(f"  --dataset.eval_split={eval_split:.6f}  # holds out last {n_val} validation episodes")


def _detect_timescale(roots: list[Path]) -> int | None:
    import av

    for root in roots:
        for mp4 in sorted((root / "videos").rglob("*.mp4")):
            with av.open(str(mp4)) as c:
                return int(c.streams.video[0].time_base.denominator)
    return None


def _normalize_video_timescale(dataset_root: Path, timescale: int) -> None:
    """Lossless remux so delete_episodes outputs (1/90000) match raw MP4 time_base (e.g. 1/15360)."""
    import av

    for mp4 in sorted((dataset_root / "videos").rglob("*.mp4")):
        with av.open(str(mp4)) as c:
            cur = int(c.streams.video[0].time_base.denominator)
        if cur == timescale:
            continue
        tmp = mp4.with_suffix(".remux.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-c", "copy",
             "-video_track_timescale", str(timescale), str(tmp)],
            check=True,
        )
        os.replace(tmp, mp4)


if __name__ == "__main__":
    main()
