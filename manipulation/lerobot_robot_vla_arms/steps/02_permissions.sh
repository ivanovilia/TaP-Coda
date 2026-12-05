#!/usr/bin/env bash
# Step 2 (once, re-run after re-binding): persistent /dev/vla_bot/* names + permissions via udev (sudo).
#   ./steps/02_permissions.sh                  # rules + groups (dialout, video, plugdev)
#   ./steps/02_permissions.sh --remove-brltty  # Ubuntu 22.04: if a CH340 arm port keeps disappearing
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec ./run.sh permissions --use-symlinks "$@"
