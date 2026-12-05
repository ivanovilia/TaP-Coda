#!/usr/bin/env bash
# Plug in the swerve controller (e.g. NUCLEO-F767ZI ST-LINK) and optional lift (F411),
# then run this once: it finds them and creates /dev/swerve_base and /dev/lift.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$(cd "$HERE/.." && pwd)"
export PYTHONPATH="$PKG:$PKG/../household_base:${PYTHONPATH:-}"
python3 -m household_bringup.probe_devices
read -r -p "Write udev rules for these devices? [y/N] " ok
if [[ "$ok" == "y" ]]; then
  sudo -E env "PYTHONPATH=$PYTHONPATH" python3 -m household_bringup.probe_devices --write
  ls -l /dev/swerve_base /dev/lift 2>/dev/null || true
fi
