#!/usr/bin/env python3
"""
Closed-loop episode rollout runner for BlueROV2.
Clean architectural composition:
- Inherits full 820-dim perception from SensorNode.
- Leverages MotionController for 4-DOF Wrench dispatching.
- Evaluates NeuralNetwork policy at 10 Hz without any duplicated callback logic.
"""

import time
import numpy as np
import rclpy
from sviluppo2.motion_controller import MotionController
from sviluppo2.neural_network import NeuralNetwork
from sviluppo2.sensor_node import SensorNode


class EpisodeRunner(SensorNode):
    """
    Orchestrates closed-loop neural network evaluation episodes.
    Inherits all sensor subscriptions and feature construction from SensorNode.
    """

    def __init__(self):
        # Initialize base SensorNode with the episode_runner node name
        super().__init__(node_name='episode_runner')

        # Neural Network policy (820 -> 64 -> 4)
        self.nn = NeuralNetwork(input_size=820, hidden_size=64, output_size=4)

        # Actuation controller attached to this node
        self.motion = MotionController(node=self)

        # Target coordinates in world space [X, Y, Z]
        self.target_world = np.array([4.0, 1.0, -2.0], dtype=np.float64)

        self.get_logger().info('=== [EpisodeRunner] Modular Closed-Loop Node Ready ===')


def run_10s_test_episode(node: EpisodeRunner, duration: float = 10.0, control_freq: float = 10.0):
    """
    Executes a 10-second closed-loop episode rollout:
    Sensors -> 820 Observation -> NN Forward -> MotionController Wrench.
    """
    node.get_logger().info('>>> Waiting for sensory streams (Sonar, Camera, Odom)...')
    while rclpy.ok() and not (node.has_sonar and node.has_image and node.has_odom):
        rclpy.spin_once(node, timeout_sec=0.1)

    node.get_logger().info('>>> All sensor streams active! Starting 10-second rollout...')

    start_pos = node.pos_world.copy()
    initial_dist = np.linalg.norm(node.target_world - start_pos)
    node.get_logger().info(f'Initial Distance to Target: {initial_dist:.2f} meters')

    dt = 1.0 / control_freq
    total_steps = int(duration * control_freq)
    start_time = time.time()
    step = 0

    while step < total_steps and rclpy.ok():
        step_start = time.time()

        # 1. Pump ROS 2 callbacks to receive fresh sensor readings
        rclpy.spin_once(node, timeout_sec=0.01)

        # 2. Get full 820-dim observation directly from inherited SensorNode method
        obs = node.get_observation(node.target_world)

        # 3. Neural network forward inference
        actions = node.nn.forward(obs)
        surge, sway, heave, yaw = actions[0], actions[1], actions[2], actions[3]

        # 4. Dispatch commands through MotionController
        node.motion.send_cmd(surge, sway, heave, yaw)

        # 5. Diagnostic telemetry logged every second
        if step % int(control_freq) == 0:
            curr_dist = np.linalg.norm(node.target_world - node.pos_world)
            elapsed = time.time() - start_time
            status = 'COLLISION' if node.collision_detected else 'CLEAR'
            node.get_logger().info(
                f't={elapsed:4.1f}s | Step {step:3d}/{total_steps} | '
                f'Target Dist: {curr_dist:.2f}m | Status: {status} | '
                f'Actions -> Surge: {surge:+.2f}, Sway: {sway:+.2f}, Heave: {heave:+.2f}, Yaw: {yaw:+.2f}'
            )

        step += 1
        elapsed_step = time.time() - step_start
        time.sleep(max(0.0, dt - elapsed_step))

    # Stop thrusters
    node.motion.stop()
    final_pos = node.pos_world.copy()
    final_dist = np.linalg.norm(node.target_world - final_pos)
    delta_progress = initial_dist - final_dist

    node.get_logger().info('================ EPISODE SUMMARY ================')
    node.get_logger().info(f'Duration: {duration:.1f}s ({step} steps executed)')
    node.get_logger().info(f'Start Position: X={start_pos[0]:.2f}, Y={start_pos[1]:.2f}, Z={start_pos[2]:.2f}')
    node.get_logger().info(f'Final Position: X={final_pos[0]:.2f}, Y={final_pos[1]:.2f}, Z={final_pos[2]:.2f}')
    node.get_logger().info(f'Initial Distance: {initial_dist:.2f}m | Final Distance: {final_dist:.2f}m')
    node.get_logger().info(f'Net Progress towards Target: {delta_progress:+.2f} meters')
    node.get_logger().info(f'Collision Encountered: {node.collision_detected}')
    node.get_logger().info('=================================================')


def main(args=None):
    rclpy.init(args=args)
    node = EpisodeRunner()

    try:
        run_10s_test_episode(node, duration=10.0, control_freq=10.0)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.motion.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
