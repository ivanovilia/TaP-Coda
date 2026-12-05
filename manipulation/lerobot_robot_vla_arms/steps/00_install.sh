#!/usr/bin/env bash
# Step 0 (once per laptop): system packages, conda env "lerobot", LeRobot + this plugin, tests.
# Extra args are passed to install.sh (e.g. LEROBOT_PIP_SPEC="lerobot[...]==X" ./steps/00_install.sh).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if conda env list 2>/dev/null | awk '{print $1}' | grep -qx "${LEROBOT_CONDA_ENV:-lerobot}"; then
    exec ./install.sh --apt "$@"
fi
exec ./install.sh --apt --create-env "$@"
