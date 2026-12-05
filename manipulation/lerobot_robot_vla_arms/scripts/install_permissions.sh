#!/usr/bin/env bash
# Install persistent device names + permissions for VLA_Bot (run once per laptop, re-run after re-binding).
#
#   ./scripts/install_permissions.sh                 # asks for sudo when needed
#   ./scripts/install_permissions.sh --use-symlinks  # also switch config/robot.yaml to /dev/vla_bot/* paths
#   ./scripts/install_permissions.sh --remove-brltty # Ubuntu 22.04: brltty steals CH340 serial adapters
#   ./scripts/install_permissions.sh --dry-run       # only print the generated rules
#
# What it does:
#   1. generates /etc/udev/rules.d/99-vla-bot.rules from config/robot.yaml + config/device_identity.yaml
#      (named symlinks /dev/vla_bot/<role>, MODE 0666 for Feetech buses, UVC cameras and RealSense,
#      ModemManager ignore flag on the serial adapters);
#   2. adds the user to dialout, video and plugdev (log out/in once afterwards);
#   3. reloads udev and re-triggers already connected devices (no replug needed).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RULES_PATH="${VLA_UDEV_RULES:-/etc/udev/rules.d/99-vla-bot.rules}"

USE_SYMLINKS=0
REMOVE_BRLTTY=0
DRY_RUN=0
INSTALL_FILE=""
TARGET_USER="${SUDO_USER:-${USER:-}}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --use-symlinks) USE_SYMLINKS=1; shift ;;
        --remove-brltty) REMOVE_BRLTTY=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --user) TARGET_USER="$2"; shift 2 ;;
        --install-file) INSTALL_FILE="$2"; shift 2 ;;   # internal (root stage)
        -h|--help) sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[FAIL] unknown option $1" >&2; exit 1 ;;
    esac
done

# ------------------------------------------------------------------ root stage
if [[ -n "$INSTALL_FILE" ]]; then
    [[ $EUID -eq 0 ]] || { echo "[FAIL] --install-file stage must run as root" >&2; exit 1; }
    install -m 0644 "$INSTALL_FILE" "$RULES_PATH"
    echo "[OK] installed $RULES_PATH"
    if [[ -n "$TARGET_USER" && "$TARGET_USER" != root ]]; then
        for grp in dialout video plugdev; do
            getent group "$grp" >/dev/null || groupadd "$grp"
            if ! id -nG "$TARGET_USER" | tr ' ' '\n' | grep -qx "$grp"; then
                usermod -aG "$grp" "$TARGET_USER"
                echo "[OK] added $TARGET_USER to $grp (log out/in once for new terminals)"
            fi
        done
    fi
    if dpkg -s brltty >/dev/null 2>&1; then
        if [[ "$REMOVE_BRLTTY" -eq 1 ]]; then
            apt-get remove -y brltty
            echo "[OK] removed brltty"
        elif grep -qi "^1a86" /sys/bus/usb/devices/*/idVendor 2>/dev/null; then
            echo "[WARN] brltty is installed; on Ubuntu 22.04 it grabs CH340 (1a86:7523) adapters and the"
            echo "       /dev/ttyUSB* node disappears. If an arm port vanishes, re-run with --remove-brltty."
        fi
    fi
    udevadm control --reload-rules
    udevadm trigger --action=change --subsystem-match=tty
    udevadm trigger --action=change --subsystem-match=video4linux
    udevadm trigger --action=change --subsystem-match=usb --attr-match=idVendor=8086 || true
    udevadm settle --timeout=10 || true
    exit 0
fi

# ------------------------------------------------------------------ user stage
PY="${VLA_PYTHON:-python3}"
if ! "$PY" -c "import yaml" >/dev/null 2>&1; then
    for cand in "$HOME/miniforge3/envs/lerobot/bin/python" "$HOME/miniconda3/envs/lerobot/bin/python" python; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import yaml" >/dev/null 2>&1; then PY="$cand"; break; fi
    done
fi

TMP_RULES="$(mktemp /tmp/99-vla-bot.XXXXXX.rules)"
trap 'rm -f "$TMP_RULES"' EXIT
"$PY" "$SCRIPT_DIR/make_udev_rules.py" --out "$TMP_RULES"
echo "------------------------------------------------------------------"
cat "$TMP_RULES"
echo "------------------------------------------------------------------"
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[INFO] dry run: nothing installed"
    exit 0
fi

ROOT_ARGS=(--install-file "$TMP_RULES" --user "$TARGET_USER")
[[ "$REMOVE_BRLTTY" -eq 1 ]] && ROOT_ARGS+=(--remove-brltty)
if [[ $EUID -eq 0 ]]; then
    bash "${BASH_SOURCE[0]}" "${ROOT_ARGS[@]}"
else
    sudo bash "${BASH_SOURCE[0]}" "${ROOT_ARGS[@]}"
fi

echo
echo "=== /dev/vla_bot ==="
ls -l /dev/vla_bot/ 2>/dev/null || echo "(no named devices yet - plug in the devices or run ./run.sh scan --assign first)"

if [[ "$USE_SYMLINKS" -eq 1 ]]; then
    if [[ -d /dev/vla_bot ]]; then
        "$PY" "$SCRIPT_DIR/make_udev_rules.py" --use-symlinks
        "$REPO_ROOT/run.sh" config >/dev/null && echo "[OK] regenerated config/lerobot/*.yaml" \
            || echo "[WARN] could not regenerate config/lerobot/*.yaml; run ./run.sh config"
    else
        echo "[WARN] /dev/vla_bot does not exist; kept the /dev/serial/by-id paths in robot.yaml"
    fi
fi
echo "[OK] permissions installed. Check with: ./run.sh check"
