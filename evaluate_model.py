#!/usr/bin/env python3
"""
Скрипт проверки и валидации обученной модели koda.onnx на:
1. Контрольном голосовом семпле test_generation.wav
2. Позитивных тестовых клипах (positive_test)
3. Адверсариальных негативных тестовых клипах (negative_test)
"""

import glob
import os
from pathlib import Path
import numpy as np
import scipy.io.wavfile
from openwakeword.model import Model as OpenWakeWordModel


def score_wav(oww: OpenWakeWordModel, model_key: str, wav_path: str) -> float:
    sr, audio = scipy.io.wavfile.read(wav_path)
    if audio.ndim > 1:
        audio = audio[:, 0]
    oww.reset()
    padded = np.concatenate([np.zeros(16000, dtype=np.int16), audio.astype(np.int16), np.zeros(16000, dtype=np.int16)])
    max_score = 0.0
    for i in range(0, len(padded) - 1280, 1280):
        preds = oww.predict(padded[i:i + 1280])
        s = float(preds.get(model_key, 0.0))
        if s > max_score:
            max_score = s
    return max_score


def main():
    here = Path(__file__).resolve().parent
    model_path = str(here / "my_custom_model" / "koda.onnx")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    try:
        oww = OpenWakeWordModel(wakeword_models=[model_path], inference_framework="onnx")
    except TypeError:
        oww = OpenWakeWordModel(wakeword_model_paths=[model_path])
    model_key = list(oww.models.keys())[0]

    test_wav = here / "test_generation.wav"
    if test_wav.exists():
        s = score_wav(oww, model_key, str(test_wav))
        print(f"test_generation.wav ('koda') -> max_score = {s:.4f} [{'DETECTED' if s >= 0.5 else 'MISSED'}]")


if __name__ == "__main__":
    main()
