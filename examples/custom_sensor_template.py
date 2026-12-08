#!/usr/bin/env python3
"""
Template for connecting ANY custom real or simulated sensor to the trained BlueROV2 policy.

Copy this file and implement `get_point_cloud()` with your sensor driver (3D sonar,
stereo/depth camera, underwater LiDAR, or multi-sensor fusion). Everything else
(3x24 spherical grid encoding, hyperbolic proximity mapping, 8-dim odometry, MLP
inference, 10 Hz control loop, RViz target marker, and CSV logging) is handled
automatically by `RealEpisodeRunner`.
"""

import argparse
import numpy as np
import rclpy

from sviluppo2.real_runner import RealEpisodeRunner


class CustomSensorRunner(RealEpisodeRunner):
    """Minimal template showing how to plug a custom sensor into RealEpisodeRunner."""

    def __init__(self, model_path: str, use_sim_time: bool = True, namespace: str = 'bluerov2'):
        super().__init__(
            model_path=model_path,
            node_name='custom_sensor_runner',
            use_sim_time=use_sim_time,
            namespace=namespace,
        )
        # ------------------------------------------------------------------
        # 1. Subscribe to your sensor topic(s) or initialize your driver here
        # ------------------------------------------------------------------
        # Example:
        #   self._latest_points = np.empty((0, 3), dtype=np.float32)
        #   self._has_sensor = False
        #   self.create_subscription(MySensorMsg, '/my_sensor/topic', self._sensor_cb, 10)
        self._latest_points = np.empty((0, 3), dtype=np.float32)
        self._has_sensor = True  # Set to False until your first real scan arrives

    def is_sensor_ready(self) -> bool:
        """Return True once at least one valid reading has arrived from your sensor."""
        return self._has_sensor

    def get_point_cloud(self) -> np.ndarray:
        """
        Return obstacle points as an (K, 3) float32 array in the robot's `base_link` frame:
          - +X: forward
          - +Y: left
          - +Z: up
          - units: meters
          - filter out NaN/Inf, max-range returns, and ROV hull self-reflections!

        Return `np.empty((0, 3), dtype=np.float32)` when water is clear.
        """
        return self._latest_points

    # Optional: if you prefer to build the entire 80-dim input vector yourself
    # (72 spherical proximity cells + 8 nav features), override `get_real_observation()`
    # instead of `get_point_cloud()`.


def main():
    parser = argparse.ArgumentParser(description='Template for deploying BlueROV2 policy with a custom sensor')
    parser.add_argument('--model', type=str, default='best_model.npy', help='Trained weights (.npy)')
    parser.add_argument('--target', type=float, nargs=3, default=[4.0, 1.5, -1.5], metavar=('X', 'Y', 'Z'))
    parser.add_argument('--duration', type=float, default=45.0, help='Max run duration in seconds')
    parser.add_argument('--namespace', type=str, default='bluerov2', help='Robot ROS namespace')
    parser.add_argument('--real-hardware', action='store_true', help='Disable use_sim_time for physical ROV')
    parser.add_argument('--save-csv', type=str, default=None, help='Optional CSV trajectory output path')
    args = parser.parse_args()

    rclpy.init()
    runner = CustomSensorRunner(
        model_path=args.model,
        use_sim_time=not args.real_hardware,
        namespace=args.namespace,
    )
    try:
        runner.run_real_episode(
            target_pos=args.target,
            max_duration=args.duration,
            save_csv=args.save_csv,
            verbose=True,
        )
    finally:
        runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
