"""OpenCV HUD rendering for the aluminum can grasping dataset recorder."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]
import numpy as np

from vla_can_grasp.grip import GripReading, GripState, Thresholds, Transition

if cv2 is not None and os.name != "nt":
    current = os.environ.get("QT_QPA_FONTDIR")
    for _dir in ([Path(current)] if current else []) + [
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation2"),
        Path("/usr/share/fonts/truetype/liberation"),
    ]:
        if _dir.is_dir() and (any(_dir.glob("*.ttf")) or any(_dir.glob("*.otf"))):
            os.environ["QT_QPA_FONTDIR"] = str(_dir)
            break

STATE_COLOURS = {
    GripState.UNKNOWN: (150, 150, 150),
    GripState.EMPTY: (60, 60, 230),
    GripState.HOLDING: (80, 200, 80),
    GripState.MULTIPLE: (0, 170, 255),
    GripState.SLIPPING: (0, 170, 255),
    GripState.OPENING: (200, 160, 110),
}
PANEL_H = 210
REC_PANEL_H = 200
FONT = cv2.FONT_HERSHEY_SIMPLEX if cv2 is not None else 0
BIG = cv2.FONT_HERSHEY_DUPLEX if cv2 is not None else 0
WHITE, GREY, RED, GREEN = (235, 235, 235), (140, 140, 140), (60, 60, 230), (70, 190, 70)

REC_COLOURS = {
    "SYNC": (110, 110, 110),
    "GO TO START": (150, 110, 40),
    "PUT IT AWAY": (150, 110, 40),
    "HOLD STILL": (150, 110, 40),
    "ARMED": (40, 150, 200),
    "RECORDING": (40, 40, 200),
    "SAVING": (110, 110, 110),
    "DONE": (40, 130, 40),
    "PARKING": (175, 110, 30),
    "RETRY": (90, 90, 90),
    "PARK_FAILED": (40, 40, 200),
    "PARKED_DONE": (40, 130, 40),
}


@dataclass
class RecView:
    phase: str
    hint: str
    session: str
    arm: str
    scene: str
    saved: int
    target: int | None
    discarded: int
    flagged: int
    target_object: str = "can"
    rec_s: float | None = None
    last: str = ""
    last_ok: bool = True


def gui_problem() -> str | None:
    if cv2 is None:
        return "OpenCV (cv2) is not installed. Fix: pip install opencv-python"
    try:
        headless = metadata.version("opencv-python-headless")
    except metadata.PackageNotFoundError:
        headless = None
    try:
        cv2.namedWindow("__probe__", cv2.WINDOW_AUTOSIZE)
        cv2.destroyWindow("__probe__")
        return None
    except cv2.error:
        pass
    msg = "OpenCV has no GUI support (cv2.imshow unavailable)."
    if headless:
        msg += (
            f"\nopencv-python-headless {headless} is installed. Fix:\n"
            "    pip uninstall -y opencv-python-headless && pip install opencv-python"
        )
    else:
        msg += "\nCheck DISPLAY / WAYLAND_DISPLAY or run with --no-hud."
    return msg


def render(
    frames: dict[str, np.ndarray],
    reading: GripReading,
    thresholds: Thresholds | None,
    command: float,
    rate: float,
    target_rate: float,
    transitions: list[Transition],
    status: str,
    status_ok: bool,
) -> np.ndarray:
    """Render camera tiles + grip monitor bar panel. Returns BGR image."""
    tiles = []
    for key in sorted(frames):
        tile = cv2.cvtColor(frames[key], cv2.COLOR_RGB2BGR)
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 36), (22, 22, 22), -1)
        cv2.putText(tile, key, (10, 28), FONT, 0.8, WHITE, 2, cv2.LINE_AA)
        tiles.append(tile)
    h = max(t.shape[0] for t in tiles) if tiles else 480
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    top = np.hstack(tiles) if tiles else np.zeros((h, 640, 3), np.uint8)
    w = top.shape[1]
    panel = np.full((PANEL_H, w, 3), 30, np.uint8)

    colour = STATE_COLOURS[reading.state]
    cv2.rectangle(panel, (10, 10), (330, 80), colour, -1)
    cv2.putText(panel, reading.state.value, (22, 62), FONT, 1.4, (20, 20, 20), 3, cv2.LINE_AA)
    raw = f"raw {reading.raw.value}: {reading.reason}"
    if reading.part:
        raw = f"[{reading.part}] {raw}"
    cv2.putText(panel, raw[:70], (10, 102), FONT, 0.5, GREY, 1, cv2.LINE_AA)

    _aperture_bar(panel, (350, 18, max(500, w - 260), 58), reading.aperture, command, thresholds)
    ap = "n/a" if reading.aperture is None else f"{reading.aperture:6.2f}"
    load = "n/a" if reading.load is None else f"{reading.load:5.0f}"
    slope = "" if reading.slope is None else f"   trend {reading.slope:+5.2f}/s"
    cv2.putText(
        panel, f"aperture {ap}   cmd {command:6.2f}   load {load}{slope}", (350, 98), FONT, 0.55, WHITE, 1, cv2.LINE_AA
    )

    rate_colour = WHITE if rate >= 0.93 * target_rate else RED
    cv2.putText(panel, f"{rate:4.1f} Hz", (w - 240, 50), FONT, 1.0, rate_colour, 2, cv2.LINE_AA)
    cv2.putText(panel, status[:40], (w - 240, 82), FONT, 0.5, WHITE if status_ok else RED, 1, cv2.LINE_AA)

    cv2.putText(panel, "transitions", (10, 128), FONT, 0.5, GREY, 1, cv2.LINE_AA)
    wall_offset = time.time() - time.monotonic()
    for i, tr in enumerate(reversed(transitions[-5:])):
        stamp = time.strftime("%H:%M:%S", time.localtime(tr.t + wall_offset))
        stamp += f".{int(((tr.t + wall_offset) % 1) * 1000):03d}"
        text = f"{stamp}  {tr.old.value} -> {tr.new.value}"
        cv2.putText(panel, text, (10, 150 + 15 * i), FONT, 0.45, STATE_COLOURS[tr.new], 1, cv2.LINE_AA)
    return np.vstack([top, panel])


def rec_panel(width: int, v: RecView) -> np.ndarray:
    """Top FSM status banner for the recorder HUD."""
    img = np.full((REC_PANEL_H, width, 3), 22, np.uint8)
    split = int(width * 0.6)
    cv2.rectangle(img, (10, 10), (split, REC_PANEL_H - 10), REC_COLOURS.get(v.phase, (110, 110, 110)), -1)
    title = v.phase + (f"  {v.rec_s:4.1f} s" if v.rec_s is not None else "")
    _fit_text(img, title, (26, 90), split - 40, 2.2, 4, WHITE)
    _fit_text(img, v.hint, (26, 150), split - 40, 0.8, 2, WHITE)

    x = split + 24
    cv2.putText(
        img, f"GOOD EPISODES  ({v.arm.upper()} | {v.target_object.upper()})", (x, 36), FONT, 0.52, GREY, 1, cv2.LINE_AA
    )
    _fit_text(img, f"{v.saved}" + (f" / {v.target}" if v.target else ""), (x, 92), width - x - 10, 1.8, 4, WHITE)
    cv2.putText(
        img, f"discarded {v.discarded}   flagged {v.flagged}", (x, 122), FONT, 0.6, WHITE, 1, cv2.LINE_AA
    )
    _fit_text(img, f"{v.session}  [{v.scene}]", (x, 150), width - x - 10, 0.55, 1, GREY)
    if v.last:
        _fit_text(img, v.last, (x, 180), width - x - 10, 0.6, 1, GREEN if v.last_ok else RED)
    return img


def _fit_text(img, text, org, max_w, scale, thick, colour) -> None:
    while scale > 0.3 and cv2.getTextSize(text, BIG, scale, thick)[0][0] > max_w:
        scale *= 0.9
        thick = max(1, thick - (1 if scale < 1.2 else 0))
    cv2.putText(img, text, org, BIG, scale, colour, thick, cv2.LINE_AA)


def _aperture_bar(img, box, aperture, command, th: Thresholds | None) -> None:
    x0, y0, x1, y1 = box

    def x(v: float) -> int:
        return int(x0 + (x1 - x0) * min(100.0, max(0.0, v)) / 100.0)

    cv2.rectangle(img, (x0, y0), (x1, y1), (70, 70, 70), -1)
    if th is not None:
        markers = [(th.empty_one, "empty|can")]
        if th.one_two is not None:
            markers.append((th.one_two, "one|two"))
        for v, label in markers:
            cv2.line(img, (x(v), y0 - 4), (x(v), y1 + 4), (0, 200, 255), 2)
            cv2.putText(img, label, (x(v) + 3, y0 + 12), FONT, 0.4, (0, 200, 255), 1, cv2.LINE_AA)
        closed = "0" if th.closed_is_low else "100"
        cv2.putText(img, f"closed={closed}", (x0, y1 + 14), FONT, 0.4, GREY, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, "uncalibrated", (x0 + 5, y1 - 8), FONT, 0.5, GREY, 1, cv2.LINE_AA)
    cv2.line(img, (x(command), y0), (x(command), y1), (200, 160, 110), 2)
    if aperture is not None:
        cv2.rectangle(img, (x(aperture) - 3, y0), (x(aperture) + 3, y1), WHITE, -1)
