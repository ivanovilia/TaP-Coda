# TaP-Coda — `wakeword` Branch

Training and validation pipeline for the `"Koda"` wakeword model based on [openWakeWord](https://github.com/dscripka/openWakeWord). This branch is not required on the Jetson Orin at runtime: the trained `koda.onnx` model is already checked into `main` at `ros2_ws/src/koda_wakeword/models/koda.onnx`.

## Contents

| File | Description |
| :--- | :--- |
| `my_custom_model/koda.onnx` | Trained ONNX wakeword model for `"Koda"` |
| `my_model.yaml` | openWakeWord training config (`n_samples: 1000`, `n_samples_val: 500`, `steps: 10000`, `max_negative_weight: 1500`) |
| `train_local.py` | Local synthetic clip generation, augmentation, and GPU training script |
| `evaluate_model.py` | Evaluates `koda.onnx` on reference/test audio clips |
| `openWakeWord_Koda.ipynb` | Training notebook with stage logs |
| `test_generation.wav` | Reference Piper TTS pronunciation sample for `"koda"` |
| `test_mic.py`, `run_mic_test.sh`, `run_mic_test.bat` | Standalone microphone test without ROS 2 |

## Local Verification

```bash
# Live microphone test (Linux / macOS)
./run_mic_test.sh

# Evaluate model on reference audio
python3 evaluate_model.py
```

After retraining, copy the updated `my_custom_model/koda.onnx` to `ros2_ws/src/koda_wakeword/models/koda.onnx` on `main` (and `src/koda_wakeword/models/koda.onnx` on `ros2`).

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) for details.
