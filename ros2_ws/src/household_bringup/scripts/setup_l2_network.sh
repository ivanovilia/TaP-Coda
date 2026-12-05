#!/usr/bin/env bash
# Unitree L2 over Ethernet: give the laptop/RPi port the address the lidar sends to.
# Factory defaults (check your unitree_lidar_ros2 config): lidar 192.168.1.62, host 192.168.1.2.
# usage: ./setup_l2_network.sh <ethernet-interface> [host-ip]
set -euo pipefail
IFACE="${1:?usage: $0 <iface, e.g. enp3s0> [host ip]}"
HOST_IP="${2:-192.168.1.2}"
sudo nmcli con delete unitree-l2 2>/dev/null || true
sudo nmcli con add type ethernet ifname "$IFACE" con-name unitree-l2 ipv4.method manual \
  ipv4.addresses "$HOST_IP/24" ipv6.method ignore
sudo nmcli con up unitree-l2
ping -c 2 192.168.1.62 || echo "no reply from 192.168.1.62 - check the lidar's IP / power"
