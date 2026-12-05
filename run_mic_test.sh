#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"${PYTHON_EXE:-python3}" "$SCRIPT_DIR/../ros2_ws/src/koda_wakeword/koda_wakeword/test_wakeword.py" "$@"
