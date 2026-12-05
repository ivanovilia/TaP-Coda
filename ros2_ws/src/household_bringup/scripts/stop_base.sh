#!/usr/bin/env bash
# Latch the software e-stop (base + lift). Release with: ./stop_base.sh release
source /opt/ros/humble/setup.bash
VAL=true; [[ "${1:-}" == "release" ]] && VAL=false
ros2 topic pub --once --qos-durability transient_local /base/estop std_msgs/msg/Bool "{data: $VAL}"
