#!/usr/bin/env bash
# Configure exposure and white balance on enabled OpenCV V4L2 cameras.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CFG_PATH="${1:-$REPO_ROOT/config/robot.yaml}"

command -v v4l2-ctl >/dev/null 2>&1 || exit 0

mapfile -t CAM_SETTINGS < <(python - "$CFG_PATH" <<'PY'
import sys, yaml
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file():
    sys.exit(0)
raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
feeds = (raw.get("cameras") or {}).get("feeds") or {}
for spec in feeds.values():
    if spec.get("enabled", True) and spec.get("backend", "opencv") == "opencv":
        dev = str(spec.get("path_or_serial", spec.get("path", "")))
        if dev and not dev.isdigit():
            mode = "auto" if spec.get("auto_exposure", False) else "manual"
            print(f"{mode}\t{dev}")
PY
)

for setting in "${CAM_SETTINGS[@]}"; do
    IFS=$'\t' read -r mode dev <<< "$setting"
    [[ -e "$dev" ]] || continue
    if [[ "$mode" == auto ]]; then
        # UVC cameras commonly expose aperture priority (3) or full auto (0).
        if ! v4l2-ctl -d "$dev" --set-ctrl=auto_exposure=3 >/dev/null 2>&1; then
            v4l2-ctl -d "$dev" --set-ctrl=auto_exposure=0 || echo "[WARN] Could not enable auto exposure on $dev" >&2
        fi
    else
        v4l2-ctl -d "$dev" --set-ctrl=auto_exposure=1 >/dev/null 2>&1 || true
    fi
    v4l2-ctl -d "$dev" --set-ctrl=exposure_dynamic_framerate=0 >/dev/null 2>&1 || true
    v4l2-ctl -d "$dev" --set-ctrl=white_balance_automatic=0 >/dev/null 2>&1 || true
done
