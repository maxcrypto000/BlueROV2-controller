#!/usr/bin/env bash
set -e

# Source base ROS 2 Humble environment
source /opt/ros/humble/setup.bash

# Source compiled ROS 2 workspace
if [ -f /ros2_ws/install/setup.bash ]; then
    source /ros2_ws/install/setup.bash
fi

# If sviluppo2 is bind-mounted but missing from install, build it with symlink-install
if [ -d "/ros2_ws/src/sviluppo2" ] && [ ! -d "/ros2_ws/install/sviluppo2" ]; then
    echo "[Docker Entrypoint] Building sviluppo2 package with symlink-install..."
    cd /ros2_ws
    colcon build --symlink-install --packages-select sviluppo2
    source /ros2_ws/install/setup.bash
    cd /ros2_ws/src/sviluppo2
fi

exec "$@"

