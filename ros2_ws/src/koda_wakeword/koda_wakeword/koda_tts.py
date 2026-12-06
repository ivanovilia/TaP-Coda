#!/usr/bin/env python3
"""
Offline TTS engine for the Coda domestic service robot.

Uses quantized Kokoro-82M (Apache-2.0, int8 ONNX via kokoro-onnx) with a warm
voice blend (50% af_bella + 50% af_alloy, speed=1.04, +2.2 semitones), gentle
de-essing (4.2-7.0 kHz), and procedural audio cues (ok, move, stop, error,
status, laugh) played over the onboard Bluetooth speaker.

Runs fully offline on Ubuntu / Jetson Orin and Windows once models are cached
in ~/.cache/koda_tts (or bundled under models/kokoro).
"""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np
from scipy import signal

KOKORO_RELEASE_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
KOKORO_MODEL_NAME = "kokoro-v1.0.int8.onnx"
KOKORO_VOICES_NAME = "voices-v1.0.bin"


def _normalize(audio: np.ndarray, peak: float = 0.82) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    m = float(np.max(np.abs(audio))) if audio.size else 0.0
    if m > 1e-6:
        audio = audio * (peak / m)
    return audio


def _pitch_shift_clean(audio: np.ndarray, semitones: float) -> np.ndarray:
    if abs(semitones) < 1e-3:
        return audio.astype(np.float32)
    factor = 2.0 ** (semitones / 12.0)
    new_len = max(1, int(round(len(audio) / factor)))
    return signal.resample(audio, new_len).astype(np.float32)


def _highpass(audio: np.ndarray, sr: int, cutoff_hz: float = 110.0) -> np.ndarray:
    sos = signal.butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return signal.sosfilt(sos, audio).astype(np.float32)


def _soften_harshness(audio: np.ndarray, sr: int, harsh_cut: float = 0.22, lp_hz: float = 7600.0) -> np.ndarray:
    """Soften sibilance in 4.2-7.0 kHz and gently roll off high frequencies."""
    bp = signal.butter(2, [4200.0, 7000.0], btype="bandpass", fs=sr, output="sos")
    harsh = signal.sosfilt(bp, audio).astype(np.float32)
    y = audio - harsh_cut * harsh
    lp = signal.butter(2, lp_hz, btype="lowpass", fs=sr, output="sos")
    return signal.sosfilt(lp, y).astype(np.float32)


def _soft_wave(phase: np.ndarray, timbre: str = "bubble") -> np.ndarray:
    if timbre == "bubble":
        return 0.88 * np.sin(phase) + 0.12 * np.sin(2.0 * phase)
    if timbre == "marimba":
        return 0.72 * np.sin(phase) + 0.20 * np.sin(2.0 * phase) + 0.08 * np.sin(3.0 * phase)
    tri = (2.0 / np.pi) * np.arcsin(np.sin(phase))
    return 0.65 * np.sin(phase) + 0.35 * tri


def _synth_chirp(
    f_start: float,
    f_end: float,
    dur_ms: float,
    sr: int,
    volume: float = 0.17,
    curve: float = 1.0,
    timbre: str = "bubble",
    vibrato_hz: float = 0.0,
    vibrato_depth: float = 0.0,
) -> np.ndarray:
    n = max(1, int(sr * dur_ms / 1000.0))
    u = np.linspace(0.0, 1.0, n, dtype=np.float32)
    freqs = f_start * ((f_end / f_start) ** (u ** curve))
    if vibrato_hz > 0.0 and vibrato_depth > 0.0:
        t = np.arange(n, dtype=np.float32) / sr
        freqs = freqs * (1.0 + vibrato_depth * np.sin(2.0 * np.pi * vibrato_hz * t))

    phase = 2.0 * np.pi * np.cumsum(freqs) / sr
    wave = _soft_wave(phase, timbre=timbre)

    env = np.ones(n, dtype=np.float32)
    att = min(n // 3, max(1, int(sr * 0.005)))
    rel = max(1, int(n * 0.55))
    env[:att] = np.sin(np.linspace(0.0, np.pi / 2.0, att))
    env[-rel:] = np.linspace(1.0, 0.0, rel) ** 1.8
    return (wave * env * volume).astype(np.float32)


def _silence(ms: float, sr: int) -> np.ndarray:
    return np.zeros(max(1, int(sr * ms / 1000.0)), dtype=np.float32)


def make_plush_beep(emotion: str, sr: int = 24000) -> np.ndarray:
    """Synthesize a procedural audio cue matching Coda's reply category."""
    v = 0.17
    if emotion == "ok":
        return np.concatenate([
            _synth_chirp(500, 640, 55, sr, v, curve=0.8, timbre="bubble"),
            _silence(18, sr),
            _synth_chirp(740, 990, 85, sr, v, curve=0.7, timbre="bubble"),
        ])
    if emotion == "move":
        return np.concatenate([
            _synth_chirp(450, 540, 45, sr, v * 0.95, timbre="marimba"),
            _silence(15, sr),
            _synth_chirp(590, 700, 45, sr, v, timbre="marimba"),
            _silence(15, sr),
            _synth_chirp(780, 1040, 80, sr, v, curve=0.75, timbre="bubble"),
        ])
    if emotion == "stop":
        return np.concatenate([
            _synth_chirp(740, 560, 65, sr, v, curve=1.2, timbre="bubble"),
            _silence(15, sr),
            _synth_chirp(520, 360, 105, sr, v * 0.95, curve=1.3, timbre="bubble"),
        ])
    if emotion == "error":
        return np.concatenate([
            _synth_chirp(530, 440, 70, sr, v, timbre="bubble", vibrato_hz=15, vibrato_depth=0.015),
            _silence(22, sr),
            _synth_chirp(450, 340, 115, sr, v, curve=1.1, timbre="bubble", vibrato_hz=12, vibrato_depth=0.02),
        ])
    if emotion == "status":
        return np.concatenate([
            _synth_chirp(560, 670, 50, sr, v, timbre="marimba"),
            _silence(18, sr),
            _synth_chirp(750, 950, 75, sr, v, curve=0.6, timbre="bubble"),
        ])
    if emotion == "laugh":
        return np.concatenate([
            _synth_chirp(560, 760, 55, sr, v, curve=0.7, timbre="bubble"),
            _silence(24, sr),
            _synth_chirp(600, 820, 52, sr, v, curve=0.7, timbre="bubble"),
            _silence(22, sr),
            _synth_chirp(660, 900, 52, sr, v, curve=0.7, timbre="bubble"),
            _silence(22, sr),
            _synth_chirp(720, 1020, 75, sr, v * 0.95, curve=0.65, timbre="plush"),
        ])
    return _synth_chirp(640, 840, 65, sr, v, timbre="bubble")


def infer_emotion(text: str) -> str:
    """Automatically select the matching audio cue category from the reply text."""
    low = text.strip().lower()
    if low.startswith("currently") or low.rstrip(".!") == "ready":
        return "status"
    if any(w in low for w in ("hello", "haha", "hehe", "giggle", "laugh")):
        return "laugh"
    if any(w in low for w in ("don't", "do not", "cannot", "can't", "unknown", "nothing", "empty", "blocked", "error", "sorry", "busy")):
        return "error"
    if any(w in low for w in ("stopping", "waiting", "paused", "stop")):
        return "stop"
    if any(w in low for w in ("moving", "going", "coming", "stepping", "turning", "raising", "lowering")):
        return "move"
    return "ok"


def apply_koda_dsp(
    audio: np.ndarray,
    sr: int,
    preset: str = "coda_voice",
    with_chime: bool = True,
    emotion: str = "ok",
) -> np.ndarray:
    """Apply Coda voice DSP (bella+alloy blend, +2.2 st, de-essing) and optional audio cue."""
    audio = np.asarray(audio, dtype=np.float32)
    y = _pitch_shift_clean(audio, semitones=2.2)
    y = _highpass(y, sr, cutoff_hz=110.0)
    y = _soften_harshness(y, sr, harsh_cut=0.22, lp_hz=7600.0)
    y = _normalize(y, peak=0.80)

    if with_chime:
        beep = make_plush_beep(emotion, sr)
        return np.concatenate([beep, _silence(55, sr), y]).astype(np.float32)
    return y


apply_coda_dsp = apply_koda_dsp


def _download_if_missing(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
    return dest


def resolve_kokoro_paths(models_dir: str | Path | None = None, auto_download: bool = True) -> tuple[Path, Path]:
    """Locate Kokoro ONNX model and voices binary, caching into ~/.cache/koda_tts if needed."""
    candidates: list[Path] = []
    if models_dir:
        candidates.append(Path(models_dir))

    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.append(Path(get_package_share_directory("koda_wakeword")) / "models" / "kokoro")
    except Exception:
        pass

    here = Path(__file__).resolve().parent
    candidates.extend([
        here.parent / "models" / "kokoro",
        Path.home() / ".cache" / "koda_tts",
    ])

    for folder in candidates:
        m = folder / KOKORO_MODEL_NAME
        v = folder / KOKORO_VOICES_NAME
        if m.exists() and v.exists():
            return m, v

    cache_dir = Path(models_dir) if models_dir else (Path.home() / ".cache" / "koda_tts")
    m = cache_dir / KOKORO_MODEL_NAME
    v = cache_dir / KOKORO_VOICES_NAME
    if auto_download:
        _download_if_missing(f"{KOKORO_RELEASE_BASE}/{KOKORO_MODEL_NAME}", m)
        _download_if_missing(f"{KOKORO_RELEASE_BASE}/{KOKORO_VOICES_NAME}", v)
    return m, v


class KodaTTS:
    """Thread-safe offline TTS synthesizer and non-blocking audio player for Coda."""

    def __init__(
        self,
        preset: str = "coda_voice",
        with_chime: bool = True,
        models_dir: str | Path | None = None,
        output_device: int | None = None,
        auto_download: bool = True,
    ):
        self.preset = preset
        self.with_chime = with_chime
        self.models_dir = models_dir
        self.output_device = output_device
        self.auto_download = auto_download

        self._kokoro = None
        self._voice_vec = None
        self._base_speed = 1.04
        self._init_error: Exception | None = None
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], tuple[np.ndarray, int]] = {}

        self._queue: queue.Queue[tuple[str, str | None]] = queue.Queue()
        self._worker = threading.Thread(target=self._playback_loop, daemon=True)
        self._worker.start()

    def _ensure_loaded(self) -> bool:
        if self._kokoro is not None:
            return True
        if self._init_error is not None:
            return False
        with self._lock:
            if self._kokoro is not None:
                return True
            try:
                from kokoro_onnx import Kokoro
                model_path, voices_path = resolve_kokoro_paths(self.models_dir, self.auto_download)
                kokoro = Kokoro(str(model_path), str(voices_path))
                self._voice_vec = 0.50 * kokoro.get_voice_style("af_bella") + 0.50 * kokoro.get_voice_style("af_alloy")
                self._base_speed = 1.04
                self._kokoro = kokoro
                return True
            except Exception as err:
                self._init_error = err
                return False

    def play_beep(self, emotion: str = "laugh") -> None:
        """Play a pure procedural audio cue without speech."""
        try:
            import sounddevice as sd
            audio = make_plush_beep(emotion, 24000)
            sd.play(audio, 24000, device=self.output_device)
            sd.wait()
        except Exception:
            pass

    def laugh(self) -> None:
        """Enqueue Coda's procedural greeting audio cue."""
        self.speak_async("[laugh]")

    def synthesize(self, text: str, emotion: str | None = None) -> tuple[np.ndarray, int]:
        """Synthesize text to (float32_audio, sample_rate) with in-memory caching.
        Special cue-only tokens like '[laugh]' or '[beep:ok]' return pure cues.
        """
        clean = text.strip()
        low = clean.lower()
        if low in ("[laugh]", "*laugh*", "[giggle]", "*giggle*"):
            return make_plush_beep("laugh", 24000), 24000
        if low.startswith("[beep:") and low.endswith("]"):
            emo_tag = low[6:-1].strip() or "ok"
            return make_plush_beep(emo_tag, 24000), 24000

        emo = emotion or infer_emotion(clean)
        key = (clean, emo)
        if key in self._cache:
            return self._cache[key]
        if not self._ensure_loaded():
            raise RuntimeError(f"Kokoro TTS unavailable: {self._init_error}")
        with self._lock:
            audio, sr = self._kokoro.create(clean, voice=self._voice_vec, speed=self._base_speed, lang="en-us")
        processed = apply_koda_dsp(audio, sr, preset=self.preset, with_chime=self.with_chime, emotion=emo)
        if len(self._cache) < 128:
            self._cache[key] = (processed, sr)
        return processed, sr

    def speak(self, text: str, emotion: str | None = None) -> None:
        """Synthesize and play audio synchronously."""
        clean = text.strip()
        if not clean:
            return
        low = clean.lower()
        if low in ("[laugh]", "*laugh*", "[giggle]", "*giggle*"):
            self.play_beep("laugh")
            return
        if low.startswith("[beep:") and low.endswith("]"):
            self.play_beep(low[6:-1].strip() or "ok")
            return
        if self._ensure_loaded():
            try:
                import sounddevice as sd
                audio, sr = self.synthesize(clean, emotion=emotion)
                sd.play(audio, sr, device=self.output_device)
                sd.wait()
                return
            except Exception:
                pass
        self._fallback_speak(clean)

    def speak_async(self, text: str, emotion: str | None = None) -> None:
        """Enqueue text for non-blocking sequential playback."""
        clean = text.strip()
        if clean:
            self._queue.put((clean, emotion))

    def wait_until_done(self) -> None:
        self._queue.join()

    def _playback_loop(self) -> None:
        while True:
            text, emotion = self._queue.get()
            try:
                self.speak(text, emotion=emotion)
            finally:
                self._queue.task_done()

    @staticmethod
    def _fallback_speak(text: str) -> None:
        try:
            if sys.platform == "win32":
                safe = text.replace("'", "").replace('"', "")
                ps_cmd = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$s.Speak('{safe}');"
                )
                subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                subprocess.run(["espeak", "-s", "160", text],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass


CodaTTS = KodaTTS

_DEFAULT_TTS: KodaTTS | None = None
_DEFAULT_LOCK = threading.Lock()


def get_default_tts(preset: str = "coda_voice", with_chime: bool = True) -> KodaTTS:
    global _DEFAULT_TTS
    with _DEFAULT_LOCK:
        if _DEFAULT_TTS is None:
            _DEFAULT_TTS = KodaTTS(preset=preset, with_chime=with_chime)
        return _DEFAULT_TTS


def speak_text_async(text: str, emotion: str | None = None) -> None:
    """Enqueue text for asynchronous playback on the default CodaTTS instance."""
    get_default_tts().speak_async(text, emotion=emotion)
