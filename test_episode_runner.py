#!/usr/bin/env python3
"""
Unit test for EpisodeRunner node.
Validates:
1. Quaternion rotation mathematics: World -> Body coordinate transformation.
2. Observation construction: exactly 820 elements (45 Sonar + 768 Camera + 3 Target + 4 Kinematics).
3. Neural network forward inference integration and action generation.
"""

from geometry_msgs.msg import Point, Pose, Quaternion, Twist, Vector3
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from sensor_msgs.msg import LaserScan
from sviluppo2.episode_runner import EpisodeRunner
from sviluppo2.sensor_node import quat_to_rot_matrix


def test_episode_runner():
    print('\n================ EPISODE RUNNER TEST ================')
    rclpy.init()
    node = EpisodeRunner()

    # Test 1: Quaternion rotation matrix math
    # Test with 90 degree yaw rotation: q = [0, 0, sin(45 deg), cos(45 deg)] = [0, 0, 0.7071, 0.7071]
    R = quat_to_rot_matrix(0.0, 0.0, np.sin(np.pi / 4.0), np.cos(np.pi / 4.0))
    # Vector along world X [1, 0, 0] rotated into body frame should point along body Y or -Y
    vec_world = np.array([1.0, 0.0, 0.0])
    vec_body = R.T @ vec_world
    assert abs(vec_body[0]) < 1e-4 and abs(abs(vec_body[1]) - 1.0) < 1e-4
    print('[PASS] Quaternion to 3x3 Body Frame rotation matrix mathematics verified')

    # Test 2: Simulate sensory message injection
    # Ingest synthetic odometry
    odom_msg = Odometry()
    odom_msg.pose.pose.position = Point(x=0.0, y=0.0, z=-1.5)
    odom_msg.pose.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
    odom_msg.twist.twist.linear = Vector3(x=0.5, y=-0.1, z=0.0)
    odom_msg.twist.twist.angular = Vector3(x=0.0, y=0.0, z=0.2)
    node.odom_callback(odom_msg)

    # Ingest synthetic 360-ray sonar scan
    scan_msg = LaserScan()
    scan_msg.range_min = 0.2
    scan_msg.range_max = 20.0
    scan_msg.ranges = [8.0] * 360
    node.sonar_callback(scan_msg)

    # Ingest synthetic image frame (16x16 dummy via empty buffer)
    # Target is set at [4.0, 1.0, -2.0]
    obs_820 = node.get_observation(node.target_world)
    obs_8 = node.get_nav_observation(node.target_world)
    obs_53 = node.get_sonar_nav_observation(node.target_world)

    # Test 3: Input dimension verification
    assert len(obs_820) == 820, f"Full observation vector error: expected 820, got {len(obs_820)}"
    assert len(obs_8) == 8, f"Navigation observation vector error: expected 8, got {len(obs_8)}"
    assert len(obs_53) == 53, f"Sonar+Nav observation vector error: expected 53, got {len(obs_53)}"
    print(f'[PASS] Full observation vector preserved with exactly {len(obs_820)} dimensions (Sonar: 45, Camera: 768, Target: 3, Kinematics: 4)')
    print(f'[PASS] Compact navigation vector verified with exactly {len(obs_8)} dimensions')
    print(f'[PASS] Sonar + Navigation vector verified with exactly {len(obs_53)} dimensions (Sonar: 45, Versor: 3, Dist: 1, Kin: 4)')

    # Test 4: Default 80-dim 3D synthetic perception & inference (2724 weights)
    assert node.use_synthetic_perception is True, "Default EpisodeRunner should enable 3D synthetic perception"
    assert node.nn.input_size == 80, f"NN input size error: expected 80, got {node.nn.input_size}"
    assert node.nn.param_count == 2724, f"NN param count error: expected 2724, got {node.nn.param_count}"
    obs_80 = node.get_synthetic_3d_observation(node.target_world)
    assert obs_80.shape == (80,), f"3D synthetic obs error: expected (80,), got {obs_80.shape}"
    actions_80 = node.nn.forward(obs_80)
    assert actions_80.shape == (4,), f"Action output shape error: {actions_80.shape}"
    assert np.all(actions_80 >= -1.0) and np.all(actions_80 <= 1.0), "Actions outside [-1.0, 1.0]"
    print(f'[PASS] 3D Synthetic MLP ({node.nn.input_size} in, {node.nn.param_count} weights) forward inference output: {actions_80.round(3)}')

    # Test 4b: Legacy 53-dim Sonar mode backward compatibility (1860 weights)
    legacy_node = EpisodeRunner(node_name='legacy_sonar_check', input_size=53)
    assert legacy_node.use_synthetic_perception is False
    assert legacy_node.nn.input_size == 53, f"NN input size error: expected 53, got {legacy_node.nn.input_size}"
    assert legacy_node.nn.param_count == 1860, f"NN param count error: expected 1860, got {legacy_node.nn.param_count}"
    legacy_node.odom_callback(odom_msg)
    legacy_node.sonar_callback(scan_msg)
    actions = legacy_node.nn.forward(obs_53)
    assert actions.shape == (4,), f"Action output shape error: {actions.shape}"
    assert np.all(actions >= -1.0) and np.all(actions <= 1.0), "Actions outside [-1.0, 1.0]"
    print(f'[PASS] Legacy Sonar-Avoidance MLP ({legacy_node.nn.param_count} weights) forward inference output: {actions.round(3)}')

    # Test 5: Collision detection logic & Proximity semantics on legacy sonar node
    # Clean open water scan -> collision_detected should be False and proximity should be 0.0
    scan_open = LaserScan()
    scan_open.range_min = 0.2
    scan_open.range_max = 20.0
    scan_open.ranges = [20.0] * 360
    legacy_node.sonar_callback(scan_open)
    assert not legacy_node.collision_detected, "Collision falsely flagged on 20.0m scan"
    assert np.allclose(legacy_node.sonar_normalized, 0.0), f"Open water proximity not zero: {legacy_node.sonar_normalized}"
    print('[PASS] Sonar open water baseline verified: all 45 proximity features are exactly 0.0')

    # Crash scan -> 1 beam at 0.25m (< 0.26m collision threshold)
    scan_crash = LaserScan()
    scan_crash.range_min = 0.2
    scan_crash.range_max = 20.0
    scan_crash.ranges = [20.0] * 359 + [0.25]
    legacy_node.sonar_callback(scan_crash)
    assert legacy_node.collision_detected, "Collision not flagged when sonar beam < 0.26m"
    assert np.max(legacy_node.sonar_normalized) > 0.80, f"Crash proximity too low: {np.max(legacy_node.sonar_normalized)}"
    print('[PASS] Sonar obstacle collision detection (<0.26m threshold, hyperbolic max proximity > 0.80) verified')
    legacy_node.destroy_node()

    # Test 6: Fitness computation with collision and proximity penalty
    fit_clean = node.compute_fitness(initial_dist=4.0, final_dist=0.2, reached_target=True, steps_taken=30, max_steps=100, collision=False)
    fit_crash = node.compute_fitness(initial_dist=4.0, final_dist=2.5, reached_target=False, steps_taken=30, max_steps=100, collision=True)
    fit_prox = node.compute_fitness(initial_dist=4.0, final_dist=0.2, reached_target=True, steps_taken=30, max_steps=100, collision=False, proximity_penalty=45.0)
    assert fit_clean['total_fitness'] > 200.0, f"Clean fitness too low: {fit_clean['total_fitness']}"
    assert fit_crash['total_fitness'] < 0.0, f"Crash fitness not penalized: {fit_crash['total_fitness']}"
    assert fit_crash['collision_penalty'] <= -300.0, f"Collision penalty insufficient: {fit_crash['collision_penalty']}"
    assert fit_prox['proximity_penalty'] == -45.0, f"Proximity penalty mismatch: {fit_prox['proximity_penalty']}"
    assert np.isclose(fit_prox['total_fitness'], fit_clean['total_fitness'] - 45.0), "Proximity penalty not subtracted correctly"
    print(f'[PASS] Fitness penalty logic verified: Clean = {fit_clean["total_fitness"]:+.1f}, Crash = {fit_crash["total_fitness"]:+.1f}, ProximityPen = {fit_prox["proximity_penalty"]:+.1f}')

    # Test 7: Surface breach handling
    fit_breach = node.compute_fitness(initial_dist=4.0, final_dist=0.2, reached_target=True, steps_taken=30, max_steps=100, surface_breach=True)
    assert fit_breach['surface_breach'] is True, "Surface breach not flagged"
    assert fit_breach['collision'] is True, "Surface breach should be flagged as collision"
    assert fit_breach['collision_penalty'] <= -300.0, "Surface breach collision penalty not applied"
    assert not fit_breach['reached_target'], "Target bonus should not be awarded on surface breach"
    print('[PASS] Surface breach penalty (-500) and target bonus denial validated')

    print('================ ALL EPISODE RUNNER TESTS PASSED! ================\n')

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    test_episode_runner()

