#!/usr/bin/env bash
# ==============================================================================
# Avvio di Gazebo in modalita Headless (Open Ocean, Target Only, zero ostacoli)
# ==============================================================================

set -e

# Pulisce processi e lock residui
pkill -9 -f "ign|gazebo|ruby|parameter_bridge" 2>/dev/null || true
rm -rf /tmp/ign* /tmp/open_ocean* ~/.ignition/transport* 2>/dev/null || true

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
echo "   Avvio Gazebo Open Ocean (Headless, xvfb-run)..."
echo "======================================================================"

exec xvfb-run -a ros2 launch sviluppo2 open_ocean.launch.py gui:=false "$@"
