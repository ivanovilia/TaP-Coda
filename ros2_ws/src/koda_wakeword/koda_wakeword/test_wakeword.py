#!/usr/bin/env python3
"""
Standalone CLI utility for testing the full autonomous voice pipeline on PC:
  1. Wake Word Detection ("Koda") via openWakeWord (koda.onnx)
  2. Offline English Command Recognition via Vosk (vosk-model-small-en-us-0.15)
  3. Robot Command / Intent Mapping

Works directly on Windows and Linux without requiring ROS 2 (rclpy) or internet connection.
"""

import argparse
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

# Suppress verbose Kaldi C++ logs
SetLogLevel(-1)

# Default robot command vocabulary for optional --grammar mode (high noise robustness)
ROBOT_GRAMMAR_PHRASES = [
    "stop", "halt", "freeze", "wait",
    "move forward", "go forward", "go ahead", "step forward",
    "move backward", "go back", "step back",
    "turn left", "rotate left", "go left",
    "turn right", "rotate right", "go right",
    "come here", "follow me", "go home",
    "raise arms", "lower arms", "wave hand", "say hello",
    "open gripper", "close gripper", "grab object", "release object",
    "lift up", "lift down", "look up", "look down", "look left", "look right",
    "bring me the bottle", "bring me the cup", "clean the table", "take this",
    "[unk]",
]

# Wake word prefixes that Vosk might catch at the tail end of saying "Koda, ..."
WAKEWORD_PREFIX_RE = re.compile(
    r"^(?:hey\s+|ok\s+|okay\s+)?(?:koda|coda|coder|code\s+a|code|quarter|called\s+a|holder)\b[\s,]*",
    re.IGNORECASE,
)

# Simple deterministic intent rules for embedded robot control
INTENT_RULES = [
    ("STOP",          r"\b(stop|halt|freeze|wait|cancel)\b"),
    ("MOVE_FORWARD",  r"\b(move forward|go forward|go ahead|step forward|forward)\b"),
    ("MOVE_BACKWARD", r"\b(move backward|go back|step back|backward|back up)\b"),
    ("TURN_LEFT",     r"\b(turn left|rotate left|go left)\b"),
    ("TURN_RIGHT",    r"\b(turn right|rotate right|go right)\b"),
    ("COME_HERE",     r"\b(come here|come to me)\b"),
    ("FOLLOW_ME",     r"\b(follow me)\b"),
    ("GO_HOME",       r"\b(go home|return home|base)\b"),
    ("OPEN_GRIPPER",  r"\b(open gripper|open hand|release|drop)\b"),
    ("CLOSE_GRIPPER", r"\b(close gripper|close hand|grab|grasp|take)\b"),
    ("LIFT_UP",       r"\b(lift up|raise|go up|up)\b"),
    ("LIFT_DOWN",     r"\b(lift down|lower|go down|down)\b"),
    ("WAVE_HAND",     r"\b(wave|hello|hi)\b"),
    ("FETCH_OBJECT",  r"\b(bring|fetch|get|give)\b"),
]


def parse_robot_intent(text: str) -> str:
    clean = text.strip().lower()
    for intent, pattern in INTENT_RULES:
        if re.search(pattern, clean):
            return intent
    return "FREE_COMMAND"


def strip_wakeword_prefix(text: str) -> str:
    return WAKEWORD_PREFIX_RE.sub("", text.strip()).strip()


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
        Path.cwd() / 'robot' / 'wakeword' / 'my_custom_model' / 'koda.onnx',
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
        Path.cwd() / 'robot' / 'ros2_ws' / 'src' / 'koda_wakeword' / 'models' / 'vosk-model-small-en-us-0.15',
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
                    if 'steam streaming' not in name_low and 'переназначение' not in name_low and 'mapper' not in name_low:
                        return idx
        return default_in
    return 0


def run_microphone_loop(
    oww: OpenWakeWordModel,
    model_key: str,
    vosk_model: VoskModel | None,
    threshold: float,
    device: int | None,
    command_timeout: float = 5.0,
    use_grammar: bool = False,
):
    import sounddevice as sd

    print("\n=== Доступные микрофоны (Input Devices) ===")
    devices = sd.query_devices()
    active_dev = select_best_input_device(sd, device)
    for idx, dev in enumerate(devices):
        if dev['max_input_channels'] > 0 and dev['hostapi'] == 0:
            marker = " <-- [ВЫБРАН]" if idx == active_dev else ""
            print(f"  [{idx}] {dev['name']} (ch={dev['max_input_channels']}, rate={int(dev['default_samplerate'])}){marker}")

    active_info = sd.query_devices(active_dev, kind='input')
    vosk_rec = create_vosk_recognizer(vosk_model, 16000, use_grammar) if vosk_model is not None else None

    print("=" * 72)
    print(f"Wake Word    : {model_key} (threshold={threshold:.2f})")
    print(f"ASR Engine   : {'Vosk EN (vosk-model-small-en-us-0.15)' if vosk_rec else 'Disabled (wakeword only)'}"
          f"{' [GRAMMAR MODE]' if use_grammar else ' [FREE SPEECH + INTENTS]'}")
    print(f"Микрофон     : [{active_dev}] {active_info['name']}")
    print("=" * 72)
    print('1) Скажите "Koda" ("Кода")')
    print('2) После срабатывания скажите команду по-английски (например: "move forward", "turn left", "stop", "bring me the bottle")')
    print('   (Нажмите Ctrl+C для выхода)\n')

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
                    bar = "█" * filled + "░" * (bar_len - filled)
                    sys.stdout.write(f"\r[WAITING 'Koda'] Score: [{bar}] {score:.4f} | Mic RMS: {rms:4d}   ")
                    sys.stdout.flush()

                    if score >= threshold:
                        triggers_count += 1
                        sys.stdout.write(
                            f"\r>>> [{time.strftime('%H:%M:%S')}] 'KODA' DETECTED! "
                            f"(score={score:.4f}, #{triggers_count}) -> Listening for English command... <<<\a\n"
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

                    if is_final:
                        res = json.loads(vosk_rec.Result())
                        cmd_text = strip_wakeword_prefix(res.get("text", ""))
                        if cmd_text and cmd_text != "[unk]":
                            intent = parse_robot_intent(cmd_text)
                            sys.stdout.write(
                                f"\r>>> [COMMAND] \"{cmd_text}\"  |  INTENT: [{intent}]" + " " * 25 + "\n\n"
                            )
                            sys.stdout.flush()
                            oww.reset()
                            state = "WAIT_WAKEWORD"
                            continue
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

                        # If user finished speaking and remained silent for 1.0s, finalize immediately
                        if last_partial_text and (now - last_partial_change_time) >= 1.0:
                            final_res = json.loads(vosk_rec.FinalResult())
                            cmd_text = strip_wakeword_prefix(final_res.get("text", "")) or last_partial_text
                            if cmd_text and cmd_text != "[unk]":
                                intent = parse_robot_intent(cmd_text)
                                sys.stdout.write(
                                    f"\r>>> [COMMAND] \"{cmd_text}\"  |  INTENT: [{intent}]" + " " * 25 + "\n\n"
                                )
                                sys.stdout.flush()
                                oww.reset()
                                state = "WAIT_WAKEWORD"
                                continue

                    # Timeout check
                    if (now - listen_start_time) >= command_timeout:
                        final_res = json.loads(vosk_rec.FinalResult())
                        cmd_text = strip_wakeword_prefix(final_res.get("text", "")) or last_partial_text
                        if cmd_text and cmd_text != "[unk]":
                            intent = parse_robot_intent(cmd_text)
                            sys.stdout.write(
                                f"\r>>> [COMMAND] \"{cmd_text}\"  |  INTENT: [{intent}]" + " " * 25 + "\n\n"
                            )
                        else:
                            sys.stdout.write("\r>>> [TIMEOUT] Команда не распознана (тишина). Возврат в режим ожидания 'Koda'.\n\n")
                        sys.stdout.flush()
                        oww.reset()
                        state = "WAIT_WAKEWORD"

        except KeyboardInterrupt:
            print("\nОстановлено пользователем.")


def main():
    parser = argparse.ArgumentParser(description='Тестер Wake Word "Koda" + распознавание английских команд (Vosk)')
    parser.add_argument('--model', default=resolve_default_model_path(), help='Путь к файлу koda.onnx')
    parser.add_argument('--vosk-model', default=resolve_default_vosk_path(), help='Путь к папке модели Vosk EN')
    parser.add_argument('--no-asr', action='store_true', help='Отключить распознавание команд (только проверка слова Koda)')
    parser.add_argument('--grammar', action='store_true', help='Включить режим строгого словаря команд робота (высокая точность в шуме)')
    parser.add_argument('--timeout', type=float, default=5.0, help='Таймаут ожидания голосовой команды после слова Koda (сек)')
    parser.add_argument('--wav', nargs='*', help='Проверить на одном или нескольких WAV-файлах вместо микрофона')
    parser.add_argument('--threshold', type=float, default=0.5, help='Порог срабатывания [0.0..1.0] (по умолчанию 0.5)')
    parser.add_argument('--device', type=int, default=None, help='Индекс микрофона (по умолчанию выбирается автоматически)')
    parser.add_argument('--mic', action='store_true', help='Запустить прослушивание с микрофона (включено по умолчанию)')
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(f'Модель не найдена: {args.model}')

    oww, model_key = load_oww_model(args.model)

    if args.wav:
        for wav_file in args.wav:
            score = evaluate_wav(oww, model_key, wav_file)
            status = 'DETECTED' if score >= args.threshold else 'not detected'
            print(f'{os.path.basename(wav_file):35s} -> max_score={score:.4f} [{status}]')
        return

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
    )


if __name__ == '__main__':
    main()
