#!/usr/bin/env bash
set -e

# Carica l'ambiente ROS 2 Humble base
source /opt/ros/humble/setup.bash

# Carica il workspace ROS 2 compilato
if [ -f /ros2_ws/install/setup.bash ]; then
    source /ros2_ws/install/setup.bash
fi

# Se sviluppo2 e montato via volume ma non presente in install, compilalo con symlink-install
if [ -d "/ros2_ws/src/sviluppo2" ] && [ ! -d "/ros2_ws/install/sviluppo2" ]; then
    echo "[Docker Entrypoint] Compilazione pacchetto sviluppo2 con symlink-install..."
    cd /ros2_ws
    colcon build --symlink-install --packages-select sviluppo2
    source /ros2_ws/install/setup.bash
    cd /ros2_ws/src/sviluppo2
fi

exec "$@"

