# Временный стенд: 1 неполный Master (6 DOF) + 2 руки Follower (7 DOF, по очереди)

Эта папка (`tmp_single_master/`) — временная обвязка для проверки и калибровки **двух 7-DOF рук робота** от **одного стандартного 6-DOF мастера SO-101** (без нижней степени `base_pan`):

- **Master `shoulder_pan` (ID 1, поворот основания мастера)** → крутит **Follower `base_pan` (ID 7, добавленная степень поворота всей руки)**.
- **Follower `shoulder_pan` (ID 1, первая степень самого SO-101)** → **ЛОЧИТСЯ** (момент включён, сустав жёстко держит стартовый угол `hold` либо заданный угол, например `--lock-shoulder-pan 0`).
- **Остальные 5 суставов (`shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`, ID 2..6)** → передаются 1-в-1 через `LeaderSync` + `SafetyClamp`.

> Калибровки обеих рук сохраняются сразу в **штатный постоянный кэш LeRobot** (`~/.cache/huggingface/lerobot/calibration/robots/extended_so101_follower/vla_follower_left.json` и `vla_follower_right.json`) и дублируются в `config/calibration/`. Когда появятся два 7-DOF мастера, папку `tmp_single_master/` можно просто удалить — перекалибровывать руки не придётся.

---

## Пошаговый запуск

### 1. Привязка 3 USB-портов (`left_follower`, `right_follower`, `master`)
```bash
cd ~/Projects/robocup-lerobot
./run.sh tmp-ports --interactive
```
*(Попутно порты `left_follower` и `right_follower` автоматически синхронизируются и в основной `config/robot.yaml`.)*

### 2. Калибровка ТОЛЬКО рук (`left`, затем `right`)
```bash
# Обе руки по очереди (сначала left, потом right):
./run.sh tmp-calibrate both

# Либо по отдельности:
./run.sh tmp-calibrate left
./run.sh tmp-calibrate right

# Если вдруг нужно откалибровать и сам 6-DOF мастер (по умолчанию берётся существующий my_leader.json):
./run.sh tmp-calibrate master
```

### 3. Проверка углов без момента (`--read-only`)
Выставьте `shoulder_pan` на руке ровно вперёд и проверьте чтение всех 7 энкодеров и расчёт маппинга (моторы расслаблены):
```bash
./run.sh tmp-test left --read-only
./run.sh tmp-test right --read-only
```

### 4. Тест телеопа рук по очереди от одного мастера
Поставьте `shoulder_pan` (ID 1) тестируемой руки в нужное прямое положение (оно залочится при старте!) и запустите:
```bash
# По очереди: сначала левая рука (до Ctrl+C), затем правая рука:
./run.sh tmp-test both

# Или по одной руке:
./run.sh tmp-test left
./run.sh tmp-test right
```

Полезные флаги:
- `--invert-base` — развернуть направление вращения `base_pan` от мастера (или прописать `invert_base_from_master: true` в `tmp_single_master/config_single_master.yaml`).
- `--lock-shoulder-pan 0` — залочить `shoulder_pan` фолловера строго в калиброванном `0.0°` вместо текущего положения `hold`.
- `--relative-base` — крутить `base_pan` относительно стартовой позы (нулевое движение при старте, даже если мастер повёрнут).
- `--standard` — запустить через штатный CLI `lerobot-teleoperate` с адаптером `mapped_stock_so101_leader`.
