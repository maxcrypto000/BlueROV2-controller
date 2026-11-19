#!/usr/bin/env bash
# ==============================================================================
# Script di pulizia completa processi Gazebo e ROS 2
# ==============================================================================

echo "Arresto di tutti i processi Gazebo, bridge e nodi ROS 2..."

pkill -9 -f "open_ocean.launch.py" 2>/dev/null || true
pkill -9 -f "ign gazebo" 2>/dev/null || true
pkill -9 -f "ros_gz" 2>/dev/null || true
pkill -9 -f "parameter_bridge" 2>/dev/null || true
pkill -9 -f "robot_state_publisher" 2>/dev/null || true
pkill -9 -f "thruster_manager_node" 2>/dev/null || true
pkill -9 -f "pose_to_tf" 2>/dev/null || true
pkill -9 -f "episode_runner" 2>/dev/null || true
pkill -9 -f "evolution" 2>/dev/null || true
pkill -9 -f "evaluate_model" 2>/dev/null || true
killall -9 ruby ign 2>/dev/null || true

# Pulizia socket e file temporanei di trasporto Ignition
rm -rf /tmp/ign* /tmp/open_ocean* ~/.ignition/transport* /tmp/launch_params_* 2>/dev/null || true

echo "Pulizia completata con successo. Nessun processo residuo attivo."

