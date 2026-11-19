#!/usr/bin/env bash
# ==============================================================================
# Avvio di Gazebo in modalita Headless (Open Ocean, Target Only, zero ostacoli)
# ==============================================================================

set -e

# Pulisce processi e lock residui
pkill -9 -f "open_ocean.launch.py" 2>/dev/null || true
pkill -9 -f "ign gazebo" 2>/dev/null || true
pkill -9 -f "ros_gz" 2>/dev/null || true
pkill -9 -f "parameter_bridge" 2>/dev/null || true
pkill -9 -f "robot_state_publisher" 2>/dev/null || true
pkill -9 -f "thruster_manager_node" 2>/dev/null || true
pkill -9 -f "pose_to_tf" 2>/dev/null || true
killall -9 ruby ign 2>/dev/null || true
rm -rf /tmp/ign* /tmp/open_ocean* ~/.ignition/transport* 2>/dev/null || true
sleep 1

if [ -f "/opt/ros/humble/setup.bash" ]; then
    source /opt/ros/humble/setup.bash
fi

if [ -f "$HOME/ros2_ws/install/setup.bash" ]; then
    source "$HOME/ros2_ws/install/setup.bash"
elif [ -f "/ros2_ws/install/setup.bash" ]; then
    source "/ros2_ws/install/setup.bash"
fi

export LIBGL_ALWAYS_SOFTWARE=1

echo "======================================================================"
echo "   Avvio Gazebo Open Ocean (Headless, gui:=false)..."
echo "======================================================================"

if command -v xvfb-run >/dev/null 2>&1; then
    exec xvfb-run -a ros2 launch sviluppo2 open_ocean.launch.py gui:=false "$@"
else
    exec ros2 launch sviluppo2 open_ocean.launch.py gui:=false "$@"
fi

