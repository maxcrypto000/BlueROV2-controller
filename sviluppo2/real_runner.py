#!/usr/bin/env python3
"""
Sensor-agnostic deployment runner for BlueROV2 real-sensor navigation.

Completely decoupled from training, Gazebo teleportation, and synthetic obstacle
ground truth. To integrate any real or simulated sensor (3D sonar, depth camera,
LiDAR, or multi-sensor fusion), subclass `RealEpisodeRunner` and implement:
  - `get_point_cloud()` -> np.ndarray of shape (K, 3) in robot `base_link` frame
    (recommended: spherical 3x24 encoding and 8-dim odometry are handled automatically), OR
  - `get_real_observation(target_world)` -> np.ndarray of shape (80,) for full custom control.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import rclpy
from visualization_msgs.msg import Marker

from sviluppo2.motion_controller import MotionController
from sviluppo2.neural_network import NeuralNetwork, load_policy_weights
from sviluppo2.point_cloud import encode_point_cloud_spherical
from sviluppo2.sensor_node import SensorNode


def save_trajectory_csv(
    csv_path: str,
    trajectory: np.ndarray,
    commands: np.ndarray,
    target_world: np.ndarray,
    obstacles: Optional[np.ndarray] = None,
    boxes: Optional[np.ndarray] = None,
    box_types: Optional[List[str]] = None,
    floor_z: Optional[float] = None,
    scene_3d_path: Optional[str] = None,
) -> None:
    """
    Saves trajectory and thruster commands in CSV format compatible with `visualize_trajectory.py`,
    and optionally writes/cleans the companion `eval_scene_3d.json` metadata file.
    """
    if len(trajectory) == 0:
        return
    parent = os.path.dirname(os.path.abspath(csv_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    target_cols = np.tile(np.asarray(target_world, dtype=np.float64).reshape(1, 3), (len(trajectory), 1))
    if obstacles is not None:
        obs_arr = np.asarray(obstacles, dtype=np.float64).reshape(-1, 3) if len(obstacles) > 0 else np.empty((0, 3), dtype=np.float64)
        n_obs_slots = max(6, len(obs_arr))
        padded_obs = np.full((n_obs_slots, 3), -100.0, dtype=np.float64)
        if len(obs_arr) > 0:
            padded_obs[:len(obs_arr)] = obs_arr
        obs_cols = np.tile(padded_obs.flatten(), (len(trajectory), 1))
        legacy_obs = np.tile(padded_obs[0], (len(trajectory), 1))
        combined = np.hstack([trajectory, commands, target_cols, obs_cols, legacy_obs])
        obs_hdr = ",".join(f"obs{i}_x,obs{i}_y,obs{i}_z" for i in range(1, n_obs_slots + 1))
        header = f"time,x,y,z,dist,surge,sway,heave,yaw,target_x,target_y,target_z,{obs_hdr},obs_x,obs_y,obs_z"
    else:
        # Hidden placeholder obstacle column so legacy parsers in visualize_trajectory.py skip drawing fake pillars
        hidden_obs = np.tile(np.array([[100.0, 100.0, -100.0]], dtype=np.float64), (len(trajectory), 1))
        combined = np.hstack([trajectory, commands, target_cols, hidden_obs])
        header = "time,x,y,z,dist,surge,sway,heave,yaw,target_x,target_y,target_z,obs_x,obs_y,obs_z"
    np.savetxt(csv_path, combined, delimiter=",", header=header, comments="", fmt="%.4f")

    if scene_3d_path is not None:
        has_boxes = boxes is not None and len(boxes) > 0
        if has_boxes or floor_z is not None:
            with open(scene_3d_path, 'w', encoding='utf-8') as f3d:
                json.dump(
                    {
                        'boxes': np.asarray(boxes, dtype=np.float64).tolist() if has_boxes else [],
                        'box_types': list(box_types) if box_types else [],
                        'floor_z': floor_z,
                    },
                    f3d,
                    indent=2,
                )
        elif os.path.exists(scene_3d_path):
            os.remove(scene_3d_path)


save_real_trajectory_csv = save_trajectory_csv


class RealEpisodeRunner(SensorNode):
    """
    Closed-loop 10 Hz policy controller for real or simulated sensor deployment.

    Unlike `EpisodeRunner`, this class performs no Gazebo teleportation, requires no
    ground-truth obstacle list, and computes no training fitness/penalties.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        node_name: str = 'real_episode_runner',
        use_sim_time: bool = True,
        namespace: str = 'bluerov2',
        input_size: int = 80,
        hidden_size: int = 32,
        range_max: float = 20.0,
    ):
        super().__init__(
            node_name=node_name,
            use_sim_time=use_sim_time,
            namespace=namespace,
            arena_origin=(0.0, 0.0),
        )
        self.default_range_max = float(range_max)
        self.nn = NeuralNetwork(input_size=input_size, hidden_size=hidden_size, output_size=4)
        self.motion = MotionController(node=self, namespace=self.namespace)
        self.marker_pub = self.create_publisher(Marker, f'/{self.namespace}/target_marker', 10)

        if model_path is not None:
            self.load_model(model_path)

    def load_model(self, model_path: str) -> None:
        """Loads trained weights into the policy MLP and validates parameter count."""
        weights = load_policy_weights(model_path)
        if weights.shape[0] != self.nn.total_params:
            raise ValueError(
                f"Weight count mismatch in '{model_path}': expected {self.nn.total_params}, got {weights.shape[0]}"
            )
        self.nn.set_weights_flat(weights)
        self.get_logger().info(f"[RealEpisodeRunner:{self.namespace}] Loaded policy '{model_path}' ({weights.shape[0]:,} params)")

    # --------------------------------------------------------------------------
    # User-Extensible Sensor Hooks
    # --------------------------------------------------------------------------

    def is_sensor_ready(self) -> bool:
        """
        Optional override: return True once your external sensor has produced at least
        one valid reading. Defaults to True.
        """
        return True

    def get_point_cloud(self) -> np.ndarray:
        """
        Override this method in your subclass to supply obstacle points from your sensor.

        Returns:
            np.ndarray of shape (K, 3) with (x, y, z) coordinates in robot `base_link` frame
            (+X forward, +Y left, +Z up). Return an empty (0, 3) array when no obstacles are visible.
        """
        raise NotImplementedError(
            "Subclass RealEpisodeRunner and implement get_point_cloud() "
            "(or override get_real_observation() directly)."
        )

    def get_real_observation(self, target_world: np.ndarray) -> np.ndarray:
        """
        Builds the 80-dim network input: 72 spherical proximity features + 8 odometry features.
        Override this method directly only if you want full control over all 80 inputs.
        """
        points_body = np.asarray(self.get_point_cloud(), dtype=np.float32)
        if points_body.size == 0:
            points_body = np.empty((0, 3), dtype=np.float32)
        else:
            points_body = points_body.reshape(-1, 3)

        grid_72 = encode_point_cloud_spherical(
            points_body=points_body,
            range_max=self.default_range_max,
        )
        nav_8 = self.get_nav_observation(target_world)
        obs = np.concatenate([grid_72, nav_8]).astype(np.float64)
        if obs.shape != (self.nn.input_size,):
            raise ValueError(f"Expected observation shape ({self.nn.input_size},), got {obs.shape}")
        return obs

    def pre_rollout_hook(
        self,
        has_sim_clock: bool,
        clock,
        control_freq: float,
        verbose: bool,
    ) -> None:
        """Optional hook called after /clock sync and before the navigation rollout loop."""
        pass

    def on_control_step(self, elapsed_s: float) -> None:
        """Optional hook called on each control step right after sending thruster commands."""
        pass

    def post_rollout_hook(self) -> None:
        """Optional hook called inside finally after stopping thrusters at rollout end."""
        pass

    # --------------------------------------------------------------------------
    # Visualization & Deployment Rollout Loop
    # --------------------------------------------------------------------------

    def publish_target_marker(self, target_world: np.ndarray, threshold: float = 0.55) -> None:
        """Publishes a translucent sphere marker at target_world for RViz visualization."""
        marker = Marker()
        marker.header.frame_id = 'world'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'real_navigation'
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(target_world[0])
        marker.pose.position.y = float(target_world[1])
        marker.pose.position.z = float(target_world[2])
        marker.pose.orientation.w = 1.0
        diameter = float(2.0 * threshold)
        marker.scale.x = diameter
        marker.scale.y = diameter
        marker.scale.z = diameter
        marker.color.a = 0.45
        marker.color.r = 0.10
        marker.color.g = 0.90
        marker.color.b = 0.25
        self.marker_pub.publish(marker)

    def run_real_episode(
        self,
        target_pos: Sequence[float],
        weights: Optional[np.ndarray] = None,
        max_duration: float = 60.0,
        control_freq: float = 10.0,
        target_threshold: float = 0.55,
        surface_breach_z: Optional[float] = -0.05,
        floor_breach_z: Optional[float] = None,
        sensor_wait_timeout: float = 10.0,
        save_csv: Optional[str] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes a closed-loop navigation run from the ROV's current pose towards `target_pos`.

        Stopping conditions:
          1. Target reached (`distance < target_threshold`)
          2. Optional surface safety guard (`z >= surface_breach_z`, set None to disable)
          3. Optional seafloor safety guard (`z <= floor_breach_z`, set None to disable)
          4. Timeout (`max_duration` seconds)
          5. Manual Ctrl+C (thrusters are always stopped cleanly in `finally`)
        """
        if weights is not None:
            self.nn.set_weights_flat(np.asarray(weights, dtype=np.float64))

        target_world = np.asarray(target_pos, dtype=np.float64).reshape(3)

        # Wait for DDS discovery with thruster_manager
        if self.motion.wrench_pub.get_subscription_count() == 0:
            disc_deadline = time.time() + 3.0
            while time.time() < disc_deadline and rclpy.ok():
                if self.motion.wrench_pub.get_subscription_count() > 0:
                    break
                rclpy.spin_once(self, timeout_sec=0.02)

        # Wait for live odometry and external sensor readiness
        wait_deadline = time.time() + float(sensor_wait_timeout)
        while rclpy.ok() and (not self.has_odom or not self.is_sensor_ready()):
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.time() >= wait_deadline:
                missing = []
                if not self.has_odom:
                    missing.append(f'/{self.namespace}/odom')
                if not self.is_sensor_ready():
                    missing.append('external sensor')
                raise TimeoutError(f"Timed out after {sensor_wait_timeout:.1f}s waiting for: {', '.join(missing)}")

        dt = 1.0 / float(control_freq)
        max_steps = int(float(max_duration) * float(control_freq))

        clock = self.get_clock()
        use_sim = self.get_parameter('use_sim_time').get_parameter_value().bool_value
        if use_sim and clock.now().nanoseconds == 0:
            clk_deadline = time.time() + 0.5
            while time.time() < clk_deadline and rclpy.ok() and clock.now().nanoseconds == 0:
                rclpy.spin_once(self, timeout_sec=0.01)
        else:
            rclpy.spin_once(self, timeout_sec=0.005)
        has_sim_clock = use_sim and (clock.now().nanoseconds > 0)
        sim_start_ns = clock.now().nanoseconds if has_sim_clock else 0
        wall_start = time.time()

        initial_dist = float(np.linalg.norm(target_world - self.pos_world))
        min_dist = initial_dist
        reached_target = False
        surface_breach = False
        floor_breach = False
        aborted = False
        trajectory = []
        commands = []
        step = 0

        if verbose:
            self.get_logger().info(
                f">>> [REAL RUN] Start={self.pos_world.round(2).tolist()} -> "
                f"Target={target_world.round(2).tolist()} (Dist={initial_dist:.2f}m, MaxDur={max_duration:.1f}s)"
            )

        self.publish_target_marker(target_world, threshold=target_threshold)

        try:
            self.pre_rollout_hook(has_sim_clock, clock, control_freq, verbose)
            sim_start_ns = clock.now().nanoseconds if has_sim_clock else 0
            wall_start = time.time()

            while step < max_steps and rclpy.ok():
                step_wall_start = time.time()
                if has_sim_clock:
                    step_sim_target = clock.now().nanoseconds + int(dt * 1e9)

                # Drain queued ROS callbacks so odometry and sensor readings are fresh
                rclpy.spin_once(self, timeout_sec=0.002)
                for _ in range(10):
                    rclpy.spin_once(self, timeout_sec=0.0)

                curr_dist = float(np.linalg.norm(target_world - self.pos_world))
                if curr_dist < min_dist:
                    min_dist = curr_dist

                # 1. Target arrival check
                if curr_dist < float(target_threshold):
                    reached_target = True
                    if verbose:
                        self.get_logger().info(f"[TARGET REACHED] Step {step} | Dist={curr_dist:.2f}m")
                    break

                # 2. Optional surface & seafloor safety guards
                if surface_breach_z is not None and self.pos_world[2] >= float(surface_breach_z):
                    surface_breach = True
                    if verbose:
                        self.get_logger().warn(
                            f"[SURFACE GUARD] Step {step} | Z={self.pos_world[2]:.2f}m >= {surface_breach_z:.2f}m — stopping."
                        )
                    break

                if floor_breach_z is not None and self.pos_world[2] <= float(floor_breach_z):
                    floor_breach = True
                    if verbose:
                        self.get_logger().warn(
                            f"[FLOOR GUARD] Step {step} | Z={self.pos_world[2]:.2f}m <= {floor_breach_z:.2f}m — stopping."
                        )
                    break

                # 3. Real sensor observation -> neural policy -> thruster command
                obs = self.get_real_observation(target_world)
                actions = self.nn.forward(obs)
                surge, sway, heave, yaw = float(actions[0]), float(actions[1]), float(actions[2]), float(actions[3])
                self.motion.send_cmd(surge, sway, heave, yaw)

                elapsed_sim = (clock.now().nanoseconds - sim_start_ns) * 1e-9 if has_sim_clock else (time.time() - wall_start)
                self.on_control_step(elapsed_sim)
                trajectory.append([
                    float(elapsed_sim),
                    float(self.pos_world[0]),
                    float(self.pos_world[1]),
                    float(self.pos_world[2]),
                    float(curr_dist),
                ])
                commands.append([surge, sway, heave, yaw])

                if verbose and (step % max(1, int(control_freq)) == 0):
                    self.publish_target_marker(target_world, threshold=target_threshold)
                    self.get_logger().info(
                        f"t={elapsed_sim:5.1f}s | Step {step:3d}/{max_steps} | "
                        f"Pos=[{self.pos_world[0]:+5.2f}, {self.pos_world[1]:+5.2f}, {self.pos_world[2]:+5.2f}] | "
                        f"Dist={curr_dist:5.2f}m | Cmd=[{surge:+.2f}, {sway:+.2f}, {heave:+.2f}, {yaw:+.2f}]"
                    )

                step += 1

                # Advance exactly one control period dt
                if has_sim_clock:
                    safety_deadline = time.time() + 2.0
                    while rclpy.ok() and clock.now().nanoseconds < step_sim_target and time.time() < safety_deadline:
                        rclpy.spin_once(self, timeout_sec=0.001)
                else:
                    time.sleep(max(0.0, dt - (time.time() - step_wall_start)))

        except KeyboardInterrupt:
            aborted = True
            if verbose:
                self.get_logger().info("[ABORTED] Ctrl+C received — stopping thrusters cleanly.")
        finally:
            self.motion.stop()
            self.post_rollout_hook()

        final_dist = float(np.linalg.norm(target_world - self.pos_world))
        elapsed_wall = time.time() - wall_start
        elapsed_sim = (clock.now().nanoseconds - sim_start_ns) * 1e-9 if has_sim_clock else elapsed_wall
        traj_arr = np.asarray(trajectory, dtype=np.float64)
        cmd_arr = np.asarray(commands, dtype=np.float64)

        if save_csv and len(traj_arr) > 0:
            save_real_trajectory_csv(save_csv, traj_arr, cmd_arr, target_world)
            if verbose:
                self.get_logger().info(f"[CSV] Trajectory saved to: {save_csv} ({len(traj_arr)} steps)")

        if verbose:
            status = (
                'SUCCESS' if reached_target else (
                    'SURFACE_GUARD' if surface_breach else (
                        'FLOOR_GUARD' if floor_breach else (
                            'ABORTED' if aborted else 'TIMEOUT'
                        )
                    )
                )
            )
            self.get_logger().info(
                f"<<< [REAL RUN COMPLETE] Status={status} | Steps={step}/{max_steps} | "
                f"FinalDist={final_dist:.2f}m (Min={min_dist:.2f}m) | Time={elapsed_sim:.1f}s"
            )

        return {
            'reached_target': bool(reached_target),
            'surface_breach': bool(surface_breach),
            'floor_breach': bool(floor_breach),
            'aborted': bool(aborted),
            'initial_dist': float(initial_dist),
            'min_dist': float(min_dist),
            'final_dist': float(final_dist),
            'steps_taken': int(step),
            'max_steps': int(max_steps),
            'elapsed_sim_s': float(elapsed_sim),
            'elapsed_wall_s': float(elapsed_wall),
            'trajectory': traj_arr,
            'commands': cmd_arr,
        }
