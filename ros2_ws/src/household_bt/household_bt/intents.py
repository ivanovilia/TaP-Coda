"""Voice intents (koda_wakeword /koda/voice_intent JSON) -> mission tasks. Pure."""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field

_ids = itertools.count(1)

# Intents produced by koda_wakeword (test_wakeword.INTENT_RULES) + NAVIGATE (ours)
KNOWN = {
    "STOP", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT", "COME_HERE", "FOLLOW_ME",
    "GO_HOME", "OPEN_GRIPPER", "CLOSE_GRIPPER", "LIFT_UP", "LIFT_DOWN", "WAVE_HAND", "FETCH_OBJECT",
    "FREE_COMMAND", "NAVIGATE",
}

_ARTICLES = r"(?:the |a |an |my |some )?"
_FETCH = re.compile(
    rf"\b(?:bring|fetch|get|give|take)\b(?: me| us)?\s+{_ARTICLES}(?P<obj>.+?)"
    rf"(?:\s+(?:from|in|on|at)\s+{_ARTICLES}(?P<src>.+?))?"
    rf"(?:\s+(?:to)\s+{_ARTICLES}(?P<dst>.+?))?\s*$"
)
# "go back to X" is a destination, not a reverse command (the rear of the base is blind).
_GOTO = re.compile(rf"\b(?:go|drive|move|navigate|head|return)(?:\s+back)?\s+(?:to|into)\s+{_ARTICLES}(?P<place>.+?)\s*$")


# Same rules as koda_wakeword/test_wakeword.py INTENT_RULES (keep in sync), used for
# typed commands on /mission/command; voice commands arrive already classified.
INTENT_RULES = [
    ("STOP", r"\b(stop|halt|freeze|wait|cancel)\b"),
    ("MOVE_FORWARD", r"\b(move forward|go forward|go ahead|step forward|forward)\b"),
    ("MOVE_BACKWARD", r"\b(move backward|go back|step back|backward|back up)\b"),
    ("TURN_LEFT", r"\b(turn left|rotate left|go left)\b"),
    ("TURN_RIGHT", r"\b(turn right|rotate right|go right)\b"),
    ("COME_HERE", r"\b(come here|come to me)\b"),
    ("FOLLOW_ME", r"\b(follow me)\b"),
    ("GO_HOME", r"\b(go home|return home|base)\b"),
    ("OPEN_GRIPPER", r"\b(open gripper|open hand|release|drop)\b"),
    ("CLOSE_GRIPPER", r"\b(close gripper|close hand|grab|grasp|take)\b"),
    # koda_wakeword also matches a bare "up"/"down"; typed commands need the lift words
    ("LIFT_UP", r"\b(lift up|raise|go up)\b"),
    ("LIFT_DOWN", r"\b(lift down|lower|go down)\b"),
    ("WAVE_HAND", r"\b(wave|hello|hi)\b"),
    ("FETCH_OBJECT", r"\b(bring|fetch|get|give)\b"),
]


def _is_delivery(clean: str) -> bool:
    m = _FETCH.search(clean)
    return bool(m and (m.group("src") or m.group("dst")))


def guess_intent(text: str) -> str:
    clean = text.strip().lower()
    if _GOTO.search(clean):
        return "NAVIGATE"
    if _is_delivery(clean):  # "take the cup to the kitchen" before the bare "take" gripper rule
        return "FETCH_OBJECT"
    for intent, pattern in INTENT_RULES:
        if re.search(pattern, clean):
            return intent
    return "FREE_COMMAND"


@dataclass
class Task:
    intent: str
    text: str = ""
    obj: str = ""  # FETCH_OBJECT: what
    source: str = ""  # location name to fetch from ("" = here)
    target: str = ""  # location name to go to / deliver to
    id: int = field(default_factory=lambda: next(_ids))

    def describe(self) -> str:
        bits = [self.intent]
        if self.obj:
            bits.append(f"obj={self.obj}")
        if self.source:
            bits.append(f"from={self.source}")
        if self.target:
            bits.append(f"to={self.target}")
        return " ".join(bits)


def _norm_place(s: str, known: set[str]) -> str:
    """'the kitchen table' -> 'kitchen_table' if known, else the best partial match."""
    s = re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
    s = re.sub(r"^(the|a|an|my) ", "", s)
    key = s.replace(" ", "_")
    if key in known or not known:
        return key
    for k in sorted(known, key=len, reverse=True):
        if k.replace("_", " ") in s:
            return k
    return key


def parse(text: str, intent: str, known_places: set[str] | None = None) -> Task:
    known = known_places or set()
    clean = text.strip().lower()
    intent = intent if intent in KNOWN else "FREE_COMMAND"
    if intent in ("NAVIGATE", "FREE_COMMAND", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "MOVE_BACKWARD"):
        m = _GOTO.search(clean)
        if m:
            return Task("NAVIGATE", text, target=_norm_place(m.group("place"), known))
    if intent in ("CLOSE_GRIPPER", "FREE_COMMAND") and _is_delivery(clean):
        intent = "FETCH_OBJECT"
    if intent == "FETCH_OBJECT":
        m = _FETCH.search(clean)
        if m:
            return Task(intent, text, obj=m.group("obj").strip(),
                        source=_norm_place(m.group("src"), known) if m.group("src") else "",
                        target=_norm_place(m.group("dst"), known) if m.group("dst") else "")
    return Task(intent, text)


def from_voice_json(payload: str, known_places: set[str] | None = None) -> Task | None:
    """Parse a /koda/voice_intent message ({"text", "intent", "timestamp"})."""
    try:
        d = json.loads(payload)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(d, dict):
        return None
    text = str(d.get("text") or d.get("command") or "")
    intent = str(d.get("intent") or "FREE_COMMAND").upper()
    return parse(text, intent, known_places)
