#!/usr/bin/env python3
"""
Локальный скрипт обучения модели openWakeWord для стартового слова "koda".
Выполняет все 3 шага из ноутбука задания:
1. Генерация проверочного голосового семпла (test_generation.wav) с помощью Piper TTS.
2. Загрузка и конвертация фоновых шумов (AudioSet 16 кГц), импульсных откликов (MIT RIR) и предвычисленных признаков ACAV100M.
3. Генерация синтетических клипов (--generate_clips), аугментация (--augment_clips) и обучение модели (--train_model) с экспортом в my_custom_model/koda.onnx.
"""

import glob
import os
import subprocess
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.io.wavfile
import scipy.signal
import soundfile as sf
import yaml
from huggingface_hub import snapshot_download
from tqdm import tqdm


def convert_rir_file(args):
    wav_path_str, out_dir_str = args
    wav_path = Path(wav_path_str)
    out_path = Path(out_dir_str) / wav_path.name
    if out_path.exists():
        return
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = data[:, 0]
    if sr != 16000:
        data = scipy.signal.resample_poly(data, 16000, sr)
    pcm16 = np.clip(data * 32767, -32768, 32767).astype(np.int16)
    scipy.io.wavfile.write(str(out_path), 16000, pcm16)


def convert_flac_file(args):
    flac_path_str, out_dir_str = args
    flac_path = Path(flac_path_str)
    out_path = Path(out_dir_str) / flac_path.name.replace(".flac", ".wav")
    if out_path.exists():
        return
    try:
        data, sr = sf.read(str(flac_path), dtype="float32")
        if data.ndim > 1:
            data = data[:, 0]
        if sr != 16000:
            from math import gcd
            g = gcd(16000, sr)
            data = scipy.signal.resample_poly(data, 16000 // g, sr // g)
        pcm16 = np.clip(data * 32767, -32768, 32767).astype(np.int16)
        scipy.io.wavfile.write(str(out_path), 16000, pcm16)
    except Exception:
        pass


def main():
    workdir = Path.cwd()
    if "piper-sample-generator/" not in sys.path:
        sys.path.append("piper-sample-generator/")
    from generate_samples import generate_samples

    # Шаг 1: Генерация голосового семпла для стартового слова "koda"
    target_word = "koda"
    generate_samples(
        text=target_word,
        max_samples=1,
        length_scales=[1.1],
        noise_scales=[0.7],
        noise_scale_ws=[0.7],
        output_dir="./",
        batch_size=1,
        auto_reduce_batch_size=True,
        file_names=["test_generation.wav"],
    )

    # Шаг 2: Подготовка импульсных откликов MIT RIR и фонового шума AudioSet 16 кГц
    mit_rirs_dir = workdir / "mit_rirs"
    mit_rirs_dir.mkdir(exist_ok=True)
    if len(list(mit_rirs_dir.glob("*.wav"))) < 200:
        snapshot_download(
            repo_id="davidscripka/MIT_environmental_impulse_responses",
            repo_type="dataset",
            local_dir=str(workdir / "MIT_environmental_impulse_responses"),
        )
        rir_files = [(str(p), str(mit_rirs_dir)) for p in (workdir / "MIT_environmental_impulse_responses" / "16khz").glob("*.wav")]
        with ProcessPoolExecutor() as ex:
            list(tqdm(ex.map(convert_rir_file, rir_files), total=len(rir_files)))

    audioset_16k_dir = workdir / "audioset_16k"
    audioset_16k_dir.mkdir(exist_ok=True)
    if len(list(audioset_16k_dir.glob("*.wav"))) < 500:
        audioset_audio_dir = workdir / "audioset" / "audio"
        if not audioset_audio_dir.exists():
            with tarfile.open(workdir / "audioset" / "bal_train09.tar") as tf:
                tf.extractall(workdir / "audioset")
        flac_files = [(str(p), str(audioset_16k_dir)) for p in audioset_audio_dir.glob("**/*.flac")]
        with ProcessPoolExecutor() as ex:
            list(tqdm(ex.map(convert_flac_file, flac_files), total=len(flac_files)))

    # Шаг 3: Формирование конфигурации и обучение модели
    with open("openwakeword/examples/custom_model.yml", "r", encoding="utf-8") as f:
        config = yaml.load(f.read(), yaml.Loader)

    number_of_examples = 1000
    number_of_training_steps = 10000
    false_activation_penalty = 1500

    config["target_phrase"] = [target_word]
    config["model_name"] = config["target_phrase"][0].replace(" ", "_")
    config["n_samples"] = number_of_examples
    config["n_samples_val"] = max(500, number_of_examples // 10)
    config["steps"] = number_of_training_steps
    config["target_accuracy"] = 0.5
    config["target_recall"] = 0.25
    config["output_dir"] = "./my_custom_model"
    config["max_negative_weight"] = false_activation_penalty
    config["background_paths"] = ["./audioset_16k"]
    config["false_positive_validation_data_path"] = "validation_set_features.npy"
    config["feature_data_files"] = {"ACAV100M_sample": "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"}

    with open("my_model.yaml", "w", encoding="utf-8") as f:
        yaml.dump(config, f)

    for flag in ["--generate_clips", "--augment_clips", "--train_model"]:
        subprocess.run(
            [sys.executable, "openwakeword/openwakeword/train.py", "--training_config", "my_model.yaml", flag],
            check=True,
        )


if __name__ == "__main__":
    main()
