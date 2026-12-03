#!/usr/bin/env python3
"""
Unit tests for EpisodeRunner (80-dim 3D synthetic perception & fitness metrics).
"""

from geometry_msgs.msg import Point, Quaternion, Vector3
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from sviluppo2.episode_runner import EpisodeRunner
from sviluppo2.sensor_node import quat_to_rot_matrix


def test_episode_runner():
    print('\n================ EPISODE RUNNER TEST ================')
    rclpy.init()
    node = EpisodeRunner()
    try:
        # 1. Quaternion world -> body rotation math (90 deg yaw)
        R = quat_to_rot_matrix(0.0, 0.0, np.sin(np.pi / 4.0), np.cos(np.pi / 4.0))
        vec_body = R.T @ np.array([1.0, 0.0, 0.0])
        assert abs(vec_body[0]) < 1e-4 and abs(abs(vec_body[1]) - 1.0) < 1e-4
        print('[PASS] Quaternion world -> body rotation matrix verified')

        # 2. Odometry callback & observation construction
        odom_msg = Odometry()
        odom_msg.pose.pose.position = Point(x=0.0, y=0.0, z=-1.5)
        odom_msg.pose.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        odom_msg.twist.twist.linear = Vector3(x=0.5, y=-0.1, z=0.0)
        odom_msg.twist.twist.angular = Vector3(x=0.0, y=0.0, z=0.2)
        node.odom_callback(odom_msg)

        obs_8 = node.get_nav_observation(node.target_world)
        obs_80 = node.get_synthetic_3d_observation(node.target_world)
        assert obs_8.shape == (8,), f'Expected 8-dim nav obs, got {obs_8.shape}'
        assert obs_80.shape == (80,), f'Expected 80-dim 3D obs, got {obs_80.shape}'
        print('[PASS] Navigation (8-dim) and 3D synthetic (80-dim) observations verified')

        # 3. 80 -> 32 -> 4 MLP inference (2,724 weights)
        assert node.nn.input_size == 80 and node.nn.param_count == 2724
        actions = node.nn.forward(obs_80)
        assert actions.shape == (4,) and np.all(actions >= -1.0) and np.all(actions <= 1.0)
        print(f'[PASS] 3D Synthetic MLP (80->32->4, {node.nn.param_count} weights) inference: {actions.round(3)}')

        # 4. Fitness penalty & surface breach semantics
        fit_clean = node.compute_fitness(initial_dist=4.0, final_dist=0.2, reached_target=True, steps_taken=30, max_steps=100, collision=False)
        fit_crash = node.compute_fitness(initial_dist=4.0, final_dist=2.5, reached_target=False, steps_taken=30, max_steps=100, collision=True)
        fit_prox = node.compute_fitness(initial_dist=4.0, final_dist=0.2, reached_target=True, steps_taken=30, max_steps=100, collision=False, proximity_penalty=45.0)
        assert fit_clean['total_fitness'] > 200.0
        assert fit_crash['total_fitness'] < 0.0 and fit_crash['collision_penalty'] == -500.0
        assert np.isclose(fit_prox['total_fitness'], fit_clean['total_fitness'] - 45.0)

        fit_breach = node.compute_fitness(initial_dist=4.0, final_dist=0.2, reached_target=True, steps_taken=30, max_steps=100, surface_breach=True)
        assert fit_breach['surface_breach'] is True and fit_breach['collision'] is True
        assert not fit_breach['reached_target'] and fit_breach['collision_penalty'] == -500.0
        print('[PASS] Fitness, proximity penalty, collision, and surface breach logic verified')
        print('================ ALL EPISODE RUNNER TESTS PASSED! ================\n')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    test_episode_runner()
