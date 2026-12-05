#!/usr/bin/env python3
"""Offline-safe wrapper around `lerobot-train` with optional state noise & camera dropout.

Works seamlessly with 14-DOF (`bi_extended_so101_follower`) and 7-DOF (`extended_so101_follower`)
datasets recorded by LeRobot.

Usage:
    python scripts/train_policy.py [--state-noise 0.2] [--drop-camera top=0.2] -- <lerobot-train args...>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import lerobot_robot_vla_arms  # noqa: F401


class AugmentedDataset(torch.utils.data.Dataset):
    """Lightweight training wrapper adding Gaussian joint-state noise and camera frame dropout."""

    def __init__(self, base_ds, *, state_noise: float = 0.0, drop_cameras: dict[str, float] | None = None):
        self.base_ds = base_ds
        self.state_noise = float(state_noise)
        self.drop_cameras = {
            (k if k.startswith("observation.images.") else f"observation.images.{k}"): float(p)
            for k, p in (drop_cameras or {}).items()
            if float(p) > 0.0
        }

    def __getattr__(self, name: str):
        return getattr(self.base_ds, name)

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int):
        item = dict(self.base_ds[idx])
        if self.state_noise > 0.0 and "observation.state" in item:
            s = item["observation.state"]
            item["observation.state"] = s + torch.randn_like(s) * self.state_noise
        for cam_key, prob in self.drop_cameras.items():
            if cam_key in item and torch.rand(()) < prob:
                item[cam_key] = torch.zeros_like(item[cam_key])
        return item


def _patch_offline_dataset_version() -> None:
    import lerobot.datasets.utils as lutils

    patched = lambda repo_id, version=None, *a, **k: version
    lutils.get_safe_version = patched
    for name, mod in list(sys.modules.items()):
        if name.startswith("lerobot") and hasattr(mod, "get_safe_version"):
            mod.get_safe_version = patched


def main() -> None:
    argv = sys.argv[1:]
    if "--" in argv:
        sep = argv.index("--")
        own_args, train_args = argv[:sep], argv[sep + 1 :]
    else:
        own_args, train_args = [], argv

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--state-noise", type=float, default=0.0, help="Std of Gaussian noise added to observation.state")
    p.add_argument("--drop-camera", action="append", default=[], metavar="CAM=PROB", help="Zero out camera with prob")
    p.add_argument("--online", action="store_true", help="Do not patch offline dataset version check")
    args = p.parse_args(own_args)

    drops: dict[str, float] = {}
    for spec in args.drop_camera:
        k, v = spec.split("=", 1)
        drops[k.strip()] = float(v.strip())

    if not args.online:
        _patch_offline_dataset_version()

    import lerobot.scripts.lerobot_train as lt

    if args.state_noise > 0.0 or drops:
        orig_make_dataset = lt.make_dataset

        def wrapped_make_dataset(cfg):
            ds = orig_make_dataset(cfg)
            if isinstance(ds, tuple) and len(ds) == 2:
                train_ds, eval_ds = ds
                return AugmentedDataset(train_ds, state_noise=args.state_noise, drop_cameras=drops), eval_ds
            return AugmentedDataset(ds, state_noise=args.state_noise, drop_cameras=drops)

        lt.make_dataset = wrapped_make_dataset

    sys.argv = ["lerobot-train", *train_args]
    lt.main()


if __name__ == "__main__":
    main()
