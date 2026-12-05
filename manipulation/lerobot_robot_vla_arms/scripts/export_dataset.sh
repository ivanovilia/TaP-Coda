#!/usr/bin/env bash
# Copy recorded LeRobot datasets to the training PC (rsync over SSH) or pack them for a USB drive.
#
#   ./scripts/export_dataset.sh ~/datasets/vla_bimanual_tasks user@train-pc:~/datasets/
#   ./scripts/export_dataset.sh ~/datasets/vla_bimanual_tasks_2026* user@train-pc:~/datasets/
#   ./scripts/export_dataset.sh ~/datasets/vla_bimanual_tasks /media/$USER/USB        # tar.zst/tar.gz
#
# rsync is resumable: re-run the same command after a network drop. Only finished datasets
# (meta/info.json present) are exported; an interrupted recording is skipped with a warning.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
fi

DEST="${@: -1}"
SOURCES=("${@:1:$#-1}")

for src in "${SOURCES[@]}"; do
    src="${src%/}"
    if [[ ! -f "$src/meta/info.json" ]]; then
        echo "[WARN] $src has no meta/info.json (not a finished LeRobot dataset) - skipped"
        continue
    fi
    episodes=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('total_episodes','?'))" "$src/meta/info.json" 2>/dev/null || echo "?")
    size=$(du -sh "$src" | cut -f1)
    echo ">>> $src ($episodes episodes, $size) -> $DEST"
    if [[ "$DEST" == *:* ]]; then
        rsync -a --partial --info=progress2 "$src" "$DEST"
    else
        mkdir -p "$DEST"
        name="$(basename "$src")"
        if command -v zstd >/dev/null 2>&1; then
            tar -C "$(dirname "$src")" -I "zstd -T0" -cf "$DEST/$name.tar.zst" "$name"
            echo "    wrote $DEST/$name.tar.zst (unpack: tar -I zstd -xf $name.tar.zst -C ~/datasets)"
        else
            tar -C "$(dirname "$src")" -czf "$DEST/$name.tar.gz" "$name"
            echo "    wrote $DEST/$name.tar.gz (unpack: tar -xzf $name.tar.gz -C ~/datasets)"
        fi
    fi
done
echo "[OK] done. On the training PC: DATASET=~/datasets/<name> REPO_ID=local/<name> ./run.sh train"
