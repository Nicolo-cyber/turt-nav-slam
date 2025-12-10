#!/bin/bash
set -e

# Source ROS2 Humble
source /opt/ros/humble/setup.bash

# También source de tu workspace si existe
if [ -f /workspace/install/setup.bash ]; then
  source /workspace/install/setup.bash
fi

exec "$@"

