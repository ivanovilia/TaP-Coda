# TaP-Coda — ветка `wakeword`

Обучение и валидация модели стартового слова `Koda` на базе [openWakeWord](https://github.com/dscripka/openWakeWord). На Jetson Orin эта ветка не нужна: готовая модель `koda.onnx` уже лежит в ветке `main` (`ros2_ws/src/koda_wakeword/models/koda.onnx`).

## Состав ветки

| Файл | Назначение |
| :--- | :--- |
| `my_custom_model/koda.onnx` | Обученная ONNX-модель детектора слова `Koda` |
| `my_model.yaml` | Параметры обучения openWakeWord (`n_samples: 1000`, `n_samples_val: 500`, `steps: 10000`, `max_negative_weight: 1500`) |
| `train_local.py` | Локальная генерация синтетических клипов, аугментация и обучение модели на GPU |
| `evaluate_model.py` | Проверка `koda.onnx` на позитивных и негативных примерах |
| `openWakeWord_Koda.ipynb` | Блокнот обучения с логами этапов |
| `test_generation.wav` | Контрольный аудиосемпл произношения `koda` (Piper TTS) |
| `test_mic.py`, `run_mic_test.sh`, `run_mic_test.bat` | Локальная проверка срабатывания модели с микрофона без ROS 2 |

## Проверка модели локально

```bash
# Проверка с микрофона (Linux / macOS)
./run_mic_test.sh

# Валидация модели на тестовой выборке
python3 evaluate_model.py
```

После переобучения скопируйте обновлённый `my_custom_model/koda.onnx` в ветку `main` по пути `ros2_ws/src/koda_wakeword/models/koda.onnx` (и в `src/koda_wakeword/models/koda.onnx` ветки `ros2`).
