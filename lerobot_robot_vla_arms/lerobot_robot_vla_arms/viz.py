"""Small OpenCV helpers to show several camera streams (RGB + optional depth) in one window.

Used by ``scripts/camera_test.py``, ``scripts/teleop_test.py`` and ``scripts/eval_policy.py``.
Only ``numpy`` is needed to build the mosaic; ``cv2`` is imported lazily for drawing/showing,
so the module imports fine in headless test environments.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import numpy as np

TILE_W = 480
TILE_H = 360


def is_image(value: Any) -> bool:
    return isinstance(value, np.ndarray) and value.ndim in (2, 3) and value.shape[0] > 8 and value.shape[1] > 8


def is_depth_key(key: str) -> bool:
    return key.endswith("_depth")


def image_items(obs: Mapping[str, Any]) -> list[tuple[str, np.ndarray]]:
    """Return ``(key, frame)`` for every image-like value in a LeRobot observation dict."""
    return [(k, v) for k, v in obs.items() if is_image(v)]


def colorize_depth(depth: np.ndarray, *, near_mm: float = 200.0, far_mm: float = 3000.0) -> np.ndarray:
    """uint16 depth in millimetres -> BGR uint8 visualization (0 = invalid -> black)."""
    import cv2

    d = np.asarray(depth)
    if d.ndim == 3:
        d = d[..., 0]
    d = d.astype(np.float32)
    valid = d > 0
    norm = np.clip((d - near_mm) / max(1.0, far_mm - near_mm), 0.0, 1.0)
    vis = cv2.applyColorMap((255 - norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    vis[~valid] = 0
    return vis


def to_bgr_tile(key: str, frame: np.ndarray, *, rgb_input: bool = True, size: tuple[int, int] = (TILE_W, TILE_H)) -> np.ndarray:
    """Convert any camera frame (RGB, mono, depth) to a fixed-size, letterboxed BGR tile."""
    import cv2

    if is_depth_key(key) or frame.dtype == np.uint16:
        img = colorize_depth(frame)
    elif frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 1):
        img = cv2.cvtColor(frame.reshape(frame.shape[0], frame.shape[1]).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if rgb_input else frame
    tw, th = size
    h, w = img.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    tile = np.zeros((th, tw, 3), dtype=np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    tile[y0 : y0 + nh, x0 : x0 + nw] = resized
    label = f"{key}  {w}x{h}"
    cv2.rectangle(tile, (0, 0), (tw, 22), (0, 0, 0), -1)
    cv2.putText(tile, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def grid_shape(n: int) -> tuple[int, int]:
    """(rows, cols) for ``n`` tiles; at most 3 columns."""
    if n <= 0:
        return (0, 0)
    cols = min(3, n)
    return (math.ceil(n / cols), cols)


def build_mosaic(
    items: Iterable[tuple[str, np.ndarray]],
    *,
    status_lines: Iterable[str] = (),
    rgb_input: bool = True,
    tile_size: tuple[int, int] = (TILE_W, TILE_H),
) -> np.ndarray:
    """Tile all frames into one BGR image with an optional status bar on top."""
    import cv2

    tiles = [to_bgr_tile(k, f, rgb_input=rgb_input, size=tile_size) for k, f in items]
    tw, th = tile_size
    rows, cols = grid_shape(len(tiles))
    if not tiles:
        rows, cols = 1, 1
        tiles = [np.zeros((th, tw, 3), dtype=np.uint8)]
        cv2.putText(tiles[0], "no camera frames", (20, th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])

    lines = [s for s in status_lines if s]
    if lines:
        bar = np.zeros((22 * len(lines) + 6, grid.shape[1], 3), dtype=np.uint8)
        for i, line in enumerate(lines):
            cv2.putText(bar, line, (8, 18 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        grid = np.vstack([bar, grid])
    return grid


class MosaicWindow:
    """Lazy OpenCV window. ``show()`` returns the pressed key (lower-case char) or ``""``."""

    def __init__(self, title: str = "VLA_Bot", *, enabled: bool = True):
        self.title = title
        self.enabled = enabled
        self._cv2 = None
        if enabled:
            try:
                import cv2

                self._cv2 = cv2
            except ImportError:
                self.enabled = False

    def show(self, obs_or_items: Mapping[str, Any] | Iterable[tuple[str, np.ndarray]], *, status_lines: Iterable[str] = ()) -> str:
        if not self.enabled or self._cv2 is None:
            return ""
        items = image_items(obs_or_items) if isinstance(obs_or_items, Mapping) else list(obs_or_items)
        try:
            self._cv2.imshow(self.title, build_mosaic(items, status_lines=status_lines))
            key = self._cv2.waitKey(1) & 0xFF
        except self._cv2.error:
            # No display (SSH without X forwarding) -> silently disable the window.
            self.enabled = False
            return ""
        return chr(key).lower() if key != 255 else ""

    def close(self) -> None:
        if self._cv2 is not None and self.enabled:
            try:
                self._cv2.destroyWindow(self.title)
            except self._cv2.error:
                pass
