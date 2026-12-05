#!/usr/bin/env bash
# Check steering and drive direction of each swerve module, straight from the laptop (no ROS nodes).
# Works with the current firmware (F401 master + 4 x F103, protocol v1) and the single-STM
# swerve_base_f401 (v2); the protocol is detected by a PING.
#   ./test_swerve_directions.sh                    guided test, 30 deg / 15 rpm
#   ./test_swerve_directions.sh --angle 20 --rpm 10
#   PORT=/dev/ttyACM0 ./test_swerve_directions.sh  if udev rules are not installed yet
# PUT THE ROBOT ON BLOCKS FIRST. Ctrl+C or 'q' stops every wheel.
set -eo pipefail

ARCH=$(uname -m)
. /etc/os-release 2>/dev/null || true
echo "Platform: ${PRETTY_NAME:-unknown} on $ARCH"
case "$ARCH" in
  x86_64)  echo "  laptop / PC" ;;
  aarch64) [[ -f /etc/nv_tegra_release ]] && echo "  Jetson ($(head -c 40 /etc/nv_tegra_release))" || echo "  ARM board" ;;
  *)       echo "  untested architecture" ;;
esac
[[ "${VERSION_ID:-}" == "22.04" ]] || echo "WARNING: tested on Ubuntu 22.04 only"

if [[ -f /opt/ros/humble/setup.bash ]]; then
  source /opt/ros/humble/setup.bash
  if [[ -z "${WS:-}" ]]; then
    script_dir="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
    WS="$(cd "$script_dir/../../.." && pwd)"
    [[ -f "$WS/install/setup.bash" ]] || WS="$HOME/TaP-Coda/ros2_ws"
fi
[[ -f "$WS/install/setup.bash" ]] && source "$WS/install/setup.bash"
fi

if ! python3 -c "import serial" 2>/dev/null; then
  echo "pyserial missing: sudo apt install python3-serial"; exit 1
fi
if ! id -nG | grep -qw dialout; then
  echo "WARNING: $USER is not in 'dialout'; run: sudo usermod -aG dialout $USER  (then log out/in)"
fi

PORT="${PORT:-}"
if [[ -z "$PORT" ]]; then
  if [[ -e /dev/swerve_base ]]; then PORT=/dev/swerve_base
  else
    mapfile -t CANDS < <(ls /dev/serial/by-id/*STM* /dev/serial/by-id/*STLink* 2>/dev/null || true)
    if [[ ${#CANDS[@]} -eq 1 ]]; then PORT="${CANDS[0]}"
    else
      echo "Could not pick the base port automatically. Found:"; ls -l /dev/serial/by-id/ 2>/dev/null || ls /dev/ttyACM* 2>/dev/null
      echo "Run again with PORT=/dev/serial/by-id/<swerve master> (or ./setup_base_devices.sh once)."; exit 1
    fi
  fi
fi
if pgrep -f swerve_driver >/dev/null; then
  echo "swerve_driver is running and owns the port; stop it first (./stop_base.sh, Ctrl+C the launch)"; exit 1
fi
echo "Port: $PORT"

if ros2 pkg prefix household_base >/dev/null 2>&1; then
  exec ros2 run household_base wheel_test --port "$PORT" directions "$@"
fi
# not built yet: run straight from the source tree
SRC="$(cd "$(dirname "$0")/../.." && pwd)/household_base"
cd "$SRC" && exec python3 -m household_base.wheel_test --port "$PORT" directions "$@"
