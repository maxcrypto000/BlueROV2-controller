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
    obs = node.get_observation(node.target_world)
    nav_obs = node.get_nav_observation(node.target_world)

    # Test 3: Input dimension verification
    assert len(obs) == 820, f"Full observation vector error: expected 820, got {len(obs)}"
    assert len(nav_obs) == 8, f"Navigation observation vector error: expected 8, got {len(nav_obs)}"
    print(f'[PASS] Full observation vector preserved with exactly {len(obs)} dimensions (Sonar: 45, Camera: 768, Target: 3, Kinematics: 4)')
    print(f'[PASS] Compact navigation observation vector verified with exactly {len(nav_obs)} dimensions:')
    print(f'       - Target Direction Versor: 3 features (ux, uy, uz) in body frame: {nav_obs[:3].round(3)}')
    print(f'       - Normalized Distance:     1 feature: {nav_obs[3]:.3f}')
    print(f'       - Kinematics (Velocities): 4 features (vx, vy, vz, yaw_rate): {nav_obs[4:].round(3)}')

    # Test 4: Neural network forward inference with 8-dim navigation input
    assert node.nn.input_size == 8, f"NN input size error: expected 8, got {node.nn.input_size}"
    assert node.nn.param_count == 212, f"NN param count error: expected 212, got {node.nn.param_count}"
    actions = node.nn.forward(nav_obs)
    assert actions.shape == (4,), f"Action output shape error: {actions.shape}"
    assert np.all(actions >= -1.0) and np.all(actions <= 1.0), "Actions outside [-1.0, 1.0]"
    print(f'[PASS] Lightweight MLP ({node.nn.param_count} weights) inference output: {actions.round(3)}')
    print('================ ALL EPISODE RUNNER TESTS PASSED! ================\n')

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    test_episode_runner()

