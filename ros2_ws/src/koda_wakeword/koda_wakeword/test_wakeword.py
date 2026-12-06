#!/usr/bin/env python3
"""
Standalone CLI utility for testing Coda's offline voice pipeline on PC:
  1. Wake word detection ("Coda") via openWakeWord (koda.onnx)
  2. Offline English command recognition via Vosk (vosk-model-small-en-us-0.15)
  3. Deterministic intent mapping and Kokoro-82M TTS playback

Works on Linux / Jetson Orin and Windows without requiring ROS 2 (rclpy) or internet access.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io.wavfile
import scipy.signal
from openwakeword.model import Model as OpenWakeWordModel
from vosk import KaldiRecognizer, Model as VoskModel, SetLogLevel

SetLogLevel(-1)

# Default robot command vocabulary for optional --grammar mode (high noise robustness)
ROBOT_GRAMMAR_PHRASES = [
    # Safety & flow control
    "stop", "halt", "freeze", "cancel",
    "pause", "wait", "hold on",
    "continue", "resume", "go on",

    # Table-clearing & domestic task commands
    "clean the table", "clean table", "clear the table", "clear table",
    "clean the kitchen table", "clean kitchen table", "tidy the table", "clear tableware",
    "give it", "give it here", "hand over", "hand it over",
    "what are you doing", "report status", "status", "what is your status",

    # Navigation & POIs
    "go to kitchen table", "go to the kitchen table",
    "go to table", "go to the table",
    "go to sink", "go to the sink",
    "go to trash bin", "go to the trash bin", "go to bin",
    "go to kitchen", "go to the kitchen",
    "go home", "return home",
    "come here", "follow me",

    # Micro motions & manipulation
    "move forward", "go forward", "go ahead", "step forward",
    "move backward", "go back", "step back",
    "turn left", "rotate left", "go left",
    "turn right", "rotate right", "go right",
    "open gripper", "close gripper", "grab object", "release object",
    "lift up", "lift down", "wave hand", "say hello",
    "bring me the can", "bring me the cup", "bring me the bowl", "take this",
    "[unk]",
]

# Wake word prefixes that Vosk may capture at the tail end of saying "Coda, ..."
WAKEWORD_PREFIX_RE = re.compile(
    r"^(?:hey\s+|ok\s+|okay\s+)?(?:coda|koda|coder|code\s+a|code|quarter|called\s+a|holder)\b[\s,]*",
    re.IGNORECASE,
)

# Priority-ordered deterministic intent matching rules
INTENT_RULES = [
    # 1. Flow control and safety (PAUSE and STOP separated)
    ("STOP",          r"\b(stop|halt|freeze|cancel)\b"),
    ("PAUSE",         r"\b(pause|wait|hold on)\b"),
    ("RESUME",        r"\b(continue|resume|go on)\b"),

    # 2. Primary table-clearing & HRI commands
    ("CLEAN_TABLE",   r"\b(?:clean|clear|tidy)\s+(?:up\s+)?(?:the\s+)?(?:kitchen\s+)?(?:table|tableware|dishes)\b"),
    ("HANDOVER",      r"\b(give\s+it(?:\s+here)?|give\s+me(?:\s+the\s+object)?|hand\s*over|hand\s+it\s+over)\b"),
    ("STATUS_QUERY",  r"\b(what\s+are\s+you\s+doing|report\s+status|current\s+status|what\s+is\s+your\s+status|status)\b"),

    # 3. Navigation to POI
    ("NAVIGATE",      r"\b(?:go|drive|move|navigate)\s+(?:to\s+(?:the\s+)?|into\s+(?:the\s+)?)(?P<place>[a-z0-9_ ]+?)\s*$|\b(?:go\s+home|return\s+home)\b"),

    # 4. Micro motions & manipulation
    ("MOVE_FORWARD",  r"\b(move forward|go forward|go ahead|step forward|forward)\b"),
    ("MOVE_BACKWARD", r"\b(move backward|go back|step back|backward|back up)\b"),
    ("TURN_LEFT",     r"\b(turn left|rotate left|go left)\b"),
    ("TURN_RIGHT",    r"\b(turn right|rotate right|go right)\b"),
    ("COME_HERE",     r"\b(come here|come to me)\b"),
    ("FOLLOW_ME",     r"\b(follow me)\b"),
    ("GO_HOME",       r"\b(go home|return home|base)\b"),
    ("OPEN_GRIPPER",  r"\b(open gripper|open hand|release|drop)\b"),
    ("CLOSE_GRIPPER", r"\b(close gripper|close hand|grab|grasp|take)\b"),
    ("LIFT_UP",       r"\b(lift up|raise|go up)\b"),
    ("LIFT_DOWN",     r"\b(lift down|lower|go down)\b"),
    ("WAVE_HAND",     r"\b(wave|hello|hi)\b"),
    ("FETCH_OBJECT",  r"\b(bring|fetch|get)\b"),
]

_GOTO_REGEX = re.compile(
    r"\b(?:go|drive|move|navigate)\s+(?:to\s+(?:the\s+)?|into\s+(?:the\s+)?)(?P<place>[a-z0-9_]+(?:\s+[a-z0-9_]+)?)\b",
    re.IGNORECASE,
)

_PLACE_ALIASES = {
    "bin": "trash_bin",
    "trash": "trash_bin",
    "trash can": "trash_bin",
    "trash bin": "trash_bin",
    "kitchen table": "kitchen_table",
    "dining table": "kitchen_table",
}


def _normalize_place(raw_place: str) -> str:
    clean = " ".join(raw_place.strip().lower().split())
    if clean in _PLACE_ALIASES:
        return _PLACE_ALIASES[clean]
    return clean.replace(" ", "_")


@dataclass
class IntentResult:
    intent: str
    reply: str
    action: str
    params: dict = field(default_factory=dict)
    text: str = ""


@dataclass
class RobotMockState:
    status: str = "idle"
    has_object: bool = True
    interrupted_status: str = ""
    known_places: set[str] = field(
        default_factory=lambda: {"kitchen_table", "table", "trash_bin", "sink", "home", "kitchen"}
    )

    def handle_intent(self, intent: str, text: str, params: dict | None = None) -> tuple[str, str]:
        params = params or {}

        if intent == "STOP":
            self.interrupted_status = ""
            self.status = "idle"
            return "Stopping.", "Zeroed cmd_vel, cancelled active Nav2 goal and policy"

        if intent == "PAUSE":
            self.interrupted_status = self.status if self.status != "waiting" else self.interrupted_status
            self.status = "waiting"
            return "Waiting.", "Paused active skill FSM, holding base position"

        if intent == "RESUME":
            prev = self.interrupted_status or "idle"
            self.status = prev
            self.interrupted_status = ""
            return "Continuing.", f"Resumed interrupted task (restored state: {prev})"

        if intent == "CLEAN_TABLE":
            self.status = "clearing table"
            return (
                "Okay, clearing the table.",
                "Starting clean_kitchen_table pipeline: Nav2 -> kitchen_table -> YOLO11m-seg + ACT (30 Hz) -> trash_bin/sink",
            )

        if intent == "HANDOVER":
            if self.has_object:
                self.has_object = False
                self.status = "idle"
                return "Here you go.", "Gripper opened, object released to user, retracting arm"
            return "Nothing here.", "Handover rejected: grippers are empty (has_object=False)"

        if intent == "NAVIGATE":
            target = _normalize_place(params.get("place", ""))
            if target == "home" or not target:
                target = "home"
            if target in self.known_places:
                label = target.replace("_", " ")
                self.status = f"moving to {label}"
                reply = "Going home." if target == "home" else f"Moving to {label}."
                return reply, f"Verified POI '{target}' in locations.yaml -> Nav2 navigate_to_pose dispatched"
            return "Unknown place.", f"Navigation rejected: POI '{target}' not found in locations.yaml"

        if intent == "STATUS_QUERY":
            reply = "Ready." if self.status == "idle" else f"Currently {self.status}."
            return reply, f"Reported status: '{self.status}' (has_object={self.has_object})"

        if intent == "MOVE_FORWARD":
            return "Stepping forward.", "Base moved forward 0.3 m"
        if intent == "MOVE_BACKWARD":
            return "Stepping back.", "Base moved backward 0.2 m"
        if intent == "TURN_LEFT":
            return "Turning left.", "Base rotated left 90 deg"
        if intent == "TURN_RIGHT":
            return "Turning right.", "Base rotated right 90 deg"
        if intent == "LIFT_UP":
            return "Going up.", "Stepper lift commanded upward"
        if intent == "LIFT_DOWN":
            return "Going down.", "Stepper lift commanded downward"
        if intent == "OPEN_GRIPPER":
            self.has_object = False
            return "Opening.", "STS3215 gripper opened"
        if intent == "CLOSE_GRIPPER":
            self.has_object = True
            return "Closing.", "STS3215 gripper closed"
        if intent == "WAVE_HAND":
            return "Hello!", "Right arm wave gesture with greeting audio cue"
        if intent == "GO_HOME":
            self.status = "moving to home"
            return "Going home.", "Nav2 navigate_to_pose -> home"

        return "Got it.", f"Forwarded free command to mission BT: '{text}'"


def parse_robot_intent_detailed(text: str, state: RobotMockState | None = None) -> IntentResult:
    state = state or RobotMockState()
    clean = text.strip().lower()
    params: dict = {}

    if "go home" in clean or "return home" in clean:
        intent = "NAVIGATE"
        params["place"] = "home"
    else:
        m_goto = _GOTO_REGEX.search(clean)
        if m_goto:
            intent = "NAVIGATE"
            params["place"] = _normalize_place(m_goto.group("place"))
        else:
            intent = "FREE_COMMAND"
            for rule_intent, pattern in INTENT_RULES:
                if rule_intent == "NAVIGATE":
                    continue
                if re.search(pattern, clean):
                    intent = rule_intent
                    break

    reply, action = state.handle_intent(intent, text, params)
    return IntentResult(
        intent=intent,
        reply=reply,
        action=action,
        params=params,
        text=text,
    )


def parse_robot_intent(text: str) -> str:
    """Backwards-compatible helper returning only the classified intent string."""
    return parse_robot_intent_detailed(text).intent


def strip_wakeword_prefix(text: str) -> str:
    return WAKEWORD_PREFIX_RE.sub("", text.strip()).strip()


def speak_text_async(text: str) -> None:
    """Non-blocking speech synthesis via CodaTTS (Kokoro-82M int8 + procedural audio cues)."""
    try:
        from koda_wakeword.koda_tts import speak_text_async as _coda_speak
    except ImportError:
        from koda_tts import speak_text_async as _coda_speak
    _coda_speak(text)


def resolve_default_model_path() -> str:
    """Locate bundled koda.onnx model across ROS 2 share or repository paths."""
    try:
        from ament_index_python.packages import get_package_share_directory
        share_dir = get_package_share_directory('koda_wakeword')
        candidate = os.path.join(share_dir, 'models', 'koda.onnx')
        if os.path.exists(candidate):
            return candidate
    except Exception:
        pass

    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / 'models' / 'koda.onnx',
        here / 'my_custom_model' / 'koda.onnx',
        here.parents[3] / 'wakeword' / 'my_custom_model' / 'koda.onnx',
        Path.cwd() / 'my_custom_model' / 'koda.onnx',
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return 'koda.onnx'


def resolve_default_vosk_path() -> str:
    """Locate bundled vosk-model-small-en-us-0.15 directory."""
    try:
        from ament_index_python.packages import get_package_share_directory
        share_dir = get_package_share_directory('koda_wakeword')
        candidate = os.path.join(share_dir, 'models', 'vosk-model-small-en-us-0.15')
        if os.path.exists(candidate):
            return candidate
    except Exception:
        pass

    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / 'models' / 'vosk-model-small-en-us-0.15',
        here.parents[3] / 'ros2_ws' / 'src' / 'koda_wakeword' / 'models' / 'vosk-model-small-en-us-0.15',
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return 'vosk-model-small-en-us-0.15'


def load_oww_model(model_path: str) -> tuple[OpenWakeWordModel, str]:
    try:
        oww = OpenWakeWordModel(wakeword_models=[model_path], inference_framework='onnx')
    except TypeError:
        oww = OpenWakeWordModel(wakeword_model_paths=[model_path], inference_framework='onnx')
    model_key = list(oww.models.keys())[0]
    return oww, model_key


def create_vosk_recognizer(vosk_model: VoskModel, sample_rate: int = 16000, use_grammar: bool = False) -> KaldiRecognizer:
    if use_grammar:
        return KaldiRecognizer(vosk_model, sample_rate, json.dumps(ROBOT_GRAMMAR_PHRASES))
    return KaldiRecognizer(vosk_model, sample_rate)


def evaluate_wav(oww_model: OpenWakeWordModel, model_key: str, wav_path: str) -> float:
    sr, audio = scipy.io.wavfile.read(wav_path)
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != 16000:
        audio = scipy.signal.resample(audio, int(len(audio) * 16000 / sr)).astype(np.int16)
    elif audio.dtype != np.int16:
        audio = (audio * 32767).astype(np.int16)

    oww_model.reset()
    padded = np.concatenate([np.zeros(16000, dtype=np.int16), audio, np.zeros(16000, dtype=np.int16)])
    max_score = 0.0
    for idx in range(0, len(padded) - 1280, 1280):
        preds = oww_model.predict(padded[idx:idx + 1280])
        score = float(preds.get(model_key, 0.0))
        if score > max_score:
            max_score = score
    return max_score


def select_best_input_device(sd, requested_device: int | None) -> int:
    if requested_device is not None:
        return requested_device
    devices = sd.query_devices()
    default_in = sd.default.device[0]
    if default_in is not None and default_in >= 0:
        default_name = devices[default_in]['name'].lower()
        if 'steam streaming' in default_name:
            for idx, dev in enumerate(devices):
                if dev['max_input_channels'] > 0 and dev['hostapi'] == 0:
                    name_low = dev['name'].lower()
                    if 'steam streaming' not in name_low and 'mapper' not in name_low:
                        return idx
        return default_in
    return 0


def run_microphone_loop(
    oww: OpenWakeWordModel,
    model_key: str,
    vosk_model: VoskModel | None,
    threshold: float,
    device: int | None,
    command_timeout: float = 3.0,
    use_grammar: bool = False,
    speak_feedback: bool = True,
):
    import sounddevice as sd

    robot_state = RobotMockState()

    print("\n=== Available Microphones (Input Devices) ===")
    devices = sd.query_devices()
    active_dev = select_best_input_device(sd, device)
    for idx, dev in enumerate(devices):
        if dev['max_input_channels'] > 0 and dev['hostapi'] == 0:
            marker = " <-- [SELECTED]" if idx == active_dev else ""
            print(f"  [{idx}] {dev['name']} (ch={dev['max_input_channels']}, rate={int(dev['default_samplerate'])}){marker}")

    active_info = sd.query_devices(active_dev, kind='input')
    vosk_rec = create_vosk_recognizer(vosk_model, 16000, use_grammar) if vosk_model is not None else None

    print("=" * 76)
    print(f"Wake Word    : 'Coda' (model='{model_key}', threshold={threshold:.2f}, timeout={command_timeout:.1f}s)")
    print(f"ASR Engine   : {'Vosk EN (vosk-model-small-en-us-0.15)' if vosk_rec else 'Disabled'}"
          f"{' [GRAMMAR MODE]' if use_grammar else ' [FREE SPEECH + INTENTS]'}")
    print(f"Microphone   : [{active_dev}] {active_info['name']}")
    print(f"TTS Feedback : {'Enabled (Kokoro-82M)' if speak_feedback else 'Text only'}")
    print("=" * 76)
    print('Interactive test workflow:')
    print('  1) Say "Coda" -> robot opens a 3.0 s command listening window.')
    print('  2) Say a command: stop | pause | continue | clean the table | give it | go to sink | what are you doing')
    print('  (Ctrl+C to exit)\n')

    state = "WAIT_WAKEWORD"
    listen_start_time = 0.0
    last_partial_change_time = 0.0
    last_partial_text = ""
    triggers_count = 0

    with sd.RawInputStream(
        samplerate=16000,
        blocksize=1280,
        device=active_dev,
        dtype='int16',
        channels=1,
    ) as stream:
        try:
            while True:
                data, _ = stream.read(1280)
                pcm16 = np.frombuffer(data, dtype=np.int16)
                rms = int(np.sqrt(np.mean(pcm16.astype(np.float32) ** 2)))
                now = time.time()

                if state == "WAIT_WAKEWORD":
                    preds = oww.predict(pcm16)
                    score = float(preds.get(model_key, 0.0))

                    bar_len = 20
                    filled = int(min(1.0, score) * bar_len)
                    bar = "#" * filled + "-" * (bar_len - filled)
                    sys.stdout.write(f"\r[WAITING 'Coda'] Score: [{bar}] {score:.4f} | Mic RMS: {rms:4d}   ")
                    sys.stdout.flush()

                    if score >= threshold:
                        triggers_count += 1
                        sys.stdout.write(
                            f"\r>>> [{time.strftime('%H:%M:%S')}] 'CODA' DETECTED (#{triggers_count}, score={score:.3f})! "
                            f"Listening for {command_timeout:.1f}s... <<<\a\n"
                        )
                        sys.stdout.flush()

                        if vosk_rec is not None:
                            vosk_rec.Reset()
                            state = "LISTEN_COMMAND"
                            listen_start_time = now
                            last_partial_change_time = now
                            last_partial_text = ""
                        else:
                            oww.reset()

                elif state == "LISTEN_COMMAND":
                    remaining = max(0.0, command_timeout - (now - listen_start_time))
                    is_final = vosk_rec.AcceptWaveform(bytes(data))

                    cmd_found = None
                    if is_final:
                        res = json.loads(vosk_rec.Result())
                        cmd_text = strip_wakeword_prefix(res.get("text", ""))
                        if cmd_text and cmd_text != "[unk]":
                            cmd_found = cmd_text
                    else:
                        partial_res = json.loads(vosk_rec.PartialResult())
                        partial = strip_wakeword_prefix(partial_res.get("partial", ""))
                        if partial != last_partial_text:
                            last_partial_text = partial
                            last_partial_change_time = now

                        sys.stdout.write(
                            f"\r[LISTENING {remaining:3.1f}s] Mic RMS: {rms:4d} | Hearing: \"{partial}\"" + " " * 15
                        )
                        sys.stdout.flush()

                        if last_partial_text and (now - last_partial_change_time) >= 0.8:
                            final_res = json.loads(vosk_rec.FinalResult())
                            cmd_text = strip_wakeword_prefix(final_res.get("text", "")) or last_partial_text
                            if cmd_text and cmd_text != "[unk]":
                                cmd_found = cmd_text

                    if cmd_found:
                        res = parse_robot_intent_detailed(cmd_found, robot_state)
                        sys.stdout.write("\n" + "=" * 60 + "\n")
                        sys.stdout.write(f"  Recognized Command : \"{cmd_found}\"\n")
                        sys.stdout.write(f"  Determined Intent  : [{res.intent}]\n")
                        sys.stdout.write(f"  Robot Voice Reply  : \"{res.reply}\"\n")
                        sys.stdout.write(f"  Mock Action Exec   : {res.action}\n")
                        sys.stdout.write(f"  Robot Status Now   : '{robot_state.status}' (has_object={robot_state.has_object})\n")
                        sys.stdout.write("=" * 60 + "\n\n")
                        sys.stdout.flush()

                        if speak_feedback and res.reply:
                            speak_text_async(res.reply)

                        oww.reset()
                        state = "WAIT_WAKEWORD"
                        continue

                    if (now - listen_start_time) >= command_timeout:
                        final_res = json.loads(vosk_rec.FinalResult())
                        cmd_text = strip_wakeword_prefix(final_res.get("text", "")) or last_partial_text
                        if cmd_text and cmd_text != "[unk]":
                            res = parse_robot_intent_detailed(cmd_text, robot_state)
                            sys.stdout.write("\n" + "=" * 60 + "\n")
                            sys.stdout.write(f"  Recognized Command : \"{cmd_text}\"\n")
                            sys.stdout.write(f"  Determined Intent  : [{res.intent}]\n")
                            sys.stdout.write(f"  Robot Voice Reply  : \"{res.reply}\"\n")
                            sys.stdout.write(f"  Mock Action Exec   : {res.action}\n")
                            sys.stdout.write(f"  Robot Status Now   : '{robot_state.status}' (has_object={robot_state.has_object})\n")
                            sys.stdout.write("=" * 60 + "\n\n")
                            sys.stdout.flush()
                            if speak_feedback and res.reply:
                                speak_text_async(res.reply)
                        else:
                            sys.stdout.write(
                                f"\r>>> [TIMEOUT {command_timeout:.1f}s] No command after 'Coda'. Returning to wake-word standby. <<<\n\n"
                            )
                            sys.stdout.flush()

                        oww.reset()
                        state = "WAIT_WAKEWORD"

        except KeyboardInterrupt:
            print("\nStopped by user.")


def run_interactive_cli(speak_feedback: bool = True):
    """Interactive text console for testing Coda's voice intents without a microphone."""
    state = RobotMockState()
    print("=" * 72)
    print("  Coda Voice Command Interactive Terminal (Mock Robot)")
    print("=" * 72)
    print("Enter English voice phrases or utility commands:")
    print("  stop | pause | continue | clean the table | give it | go to sink | what are you doing")
    print("Utility commands:")
    print("  object 1 / object 0  - toggle gripper holding state")
    print("  auto                 - run built-in intent verification suite")
    print("  exit / quit          - exit")
    print("=" * 72 + "\n")

    while True:
        try:
            line = input("Voice Input > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not line:
            continue
        if line.lower() in ("exit", "quit", "q"):
            break

        if line.lower() in ("object 1", "obj 1"):
            state.has_object = True
            print("[*] Gripper state: has_object = True\n")
            continue
        if line.lower() in ("object 0", "obj 0"):
            state.has_object = False
            print("[*] Gripper state: has_object = False\n")
            continue
        if line.lower() == "auto":
            run_automated_tests(speak_feedback=speak_feedback)
            continue

        clean_text = strip_wakeword_prefix(line) or line
        res = parse_robot_intent_detailed(clean_text, state)

        print("-" * 55)
        print(f"  Input Text  : \"{line}\" -> \"{clean_text}\"")
        print(f"  Intent      : [{res.intent}]")
        print(f"  Voice Reply : \"{res.reply}\"")
        print(f"  Mock Action : {res.action}")
        print(f"  State Now   : status='{state.status}', has_object={state.has_object}")
        print("-" * 55 + "\n")

        if speak_feedback and res.reply:
            speak_text_async(res.reply)


def run_automated_tests(speak_feedback: bool = False):
    """Run built-in verification suite over all Coda voice intents."""
    print("\n" + "=" * 70)
    print("  CODA VOICE INTENT & REPLY VERIFICATION SUITE")
    print("=" * 70)

    test_cases = [
        ("stop", "STOP", "Stopping.", True),
        ("halt", "STOP", "Stopping.", True),
        ("pause", "PAUSE", "Waiting.", True),
        ("wait", "PAUSE", "Waiting.", True),
        ("continue", "RESUME", "Continuing.", True),
        ("resume", "RESUME", "Continuing.", True),
        ("go on", "RESUME", "Continuing.", True),
        ("clean the table", "CLEAN_TABLE", "Okay, clearing the table.", True),
        ("clear the kitchen table", "CLEAN_TABLE", "Okay, clearing the table.", True),
        ("tidy the table", "CLEAN_TABLE", "Okay, clearing the table.", True),
        ("give it", "HANDOVER", "Here you go.", True),
        ("give it here", "HANDOVER", "Nothing here.", False),
        ("go to kitchen table", "NAVIGATE", "Moving to kitchen table.", True),
        ("go to the sink", "NAVIGATE", "Moving to sink.", True),
        ("go to trash bin", "NAVIGATE", "Moving to trash bin.", True),
        ("go home", "NAVIGATE", "Going home.", True),
        ("go to the garage", "NAVIGATE", "Unknown place.", True),
        ("what are you doing", "STATUS_QUERY", "Currently", True),
        ("report status", "STATUS_QUERY", "Currently", True),
        ("wave hand", "WAVE_HAND", "Hello!", True),
    ]

    passed = 0
    state = RobotMockState()

    for phrase, exp_intent, exp_reply, has_obj in test_cases:
        state.has_object = has_obj
        res = parse_robot_intent_detailed(phrase, state)
        intent_ok = (res.intent == exp_intent)
        reply_ok = (exp_reply.lower() in res.reply.lower())

        if intent_ok and reply_ok:
            passed += 1
            mark = "PASS [OK]"
        else:
            mark = "FAIL [X]"

        print(f"  {mark:9s} \"{phrase:24s}\" -> Intent: {res.intent:14s} | Voice: \"{res.reply}\"")
        if not (intent_ok and reply_ok):
            print(f"             EXPECTED: Intent={exp_intent}, Reply contains '{exp_reply}'")

    print("-" * 70)
    print(f"Result: {passed} / {len(test_cases)} tests passed\n")


def main():
    parser = argparse.ArgumentParser(description='Coda wake word ("Coda") + Vosk offline English ASR tester')
    parser.add_argument('--model', default=resolve_default_model_path(), help='Path to koda.onnx model file')
    parser.add_argument('--vosk-model', default=resolve_default_vosk_path(), help='Path to Vosk English model directory')
    parser.add_argument('--no-asr', action='store_true', help='Disable command recognition (wake word only)')
    parser.add_argument('--grammar', action='store_true', help='Restrict Vosk to robot command grammar')
    parser.add_argument('--timeout', type=float, default=3.0, help='Listening timeout after wake word in seconds (default: 3.0)')
    parser.add_argument('--wav', nargs='*', help='Evaluate one or more WAV files instead of live microphone')
    parser.add_argument('--threshold', type=float, default=0.5, help='Wake word threshold [0.0..1.0] (default: 0.5)')
    parser.add_argument('--device', type=int, default=None, help='Audio input device index (default: auto)')
    parser.add_argument('--cli', action='store_true', help='Run interactive text CLI without microphone')
    parser.add_argument('--test', action='store_true', help='Run built-in voice intent test suite')
    parser.add_argument('--no-tts', action='store_true', help='Disable Kokoro-82M TTS playback (text logs only)')
    args = parser.parse_args()

    if args.test:
        run_automated_tests(speak_feedback=not args.no_tts)
        return

    if args.cli:
        run_interactive_cli(speak_feedback=not args.no_tts)
        return

    if args.wav:
        oww, model_key = load_oww_model(args.model)
        for wav_file in args.wav:
            score = evaluate_wav(oww, model_key, wav_file)
            status = 'DETECTED' if score >= args.threshold else 'not detected'
            print(f'{os.path.basename(wav_file):35s} -> max_score={score:.4f} [{status}]')
        return

    if not os.path.exists(args.model):
        print(f'[WARN] Wake word model not found: {args.model}. Falling back to interactive CLI.')
        run_interactive_cli(speak_feedback=not args.no_tts)
        return

    oww, model_key = load_oww_model(args.model)
    vosk_model = None
    if not args.no_asr and os.path.exists(args.vosk_model):
        vosk_model = VoskModel(args.vosk_model)

    run_microphone_loop(
        oww=oww,
        model_key=model_key,
        vosk_model=vosk_model,
        threshold=args.threshold,
        device=args.device,
        command_timeout=args.timeout,
        use_grammar=args.grammar,
        speak_feedback=not args.no_tts,
    )


if __name__ == '__main__':
    main()
