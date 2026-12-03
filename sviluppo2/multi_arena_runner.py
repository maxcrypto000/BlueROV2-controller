#!/usr/bin/env python3
"""
Parallel Multi-Arena Closed-Loop Episode Rollout Runner for BlueROV2.
Executes K independent candidate policies simultaneously across spatially separated
arenas inside a single Gazebo Fortress world, synchronized on a single ROS 2 Node
and shared /clock.
"""

import time
from typing import Any, Dict, List, Optional, Tuple
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from sviluppo2.environment import get_arena_configs
from sviluppo2.episode_runner import (
    SetEntityPose,
    compute_fitness_metrics,
    teleport_models_batch,
    teleport_models_vector,
    teleport_via_ros_service,
)
from sviluppo2.motion_controller import MotionController
from sviluppo2.neural_network import NeuralNetwork
from sviluppo2.point_cloud import compute_synthetic_spherical_obs
from sviluppo2.sensor_node import build_nav_observation, process_sonar_scan


class ArenaSlot:
    """
    Isolated sensor/actuation slot for a single robot arena inside MultiArenaRunner.
    All coordinates are converted to local arena coordinates centered at `origin`.
    """

    def __init__(
        self,
        parent_node: Node,
        config: Dict[str, Any],
        input_size: int = 80,
        hidden_size: int = 32,
        use_synthetic_perception: Optional[bool] = None,
    ):
        self.index = int(config['index'])
        self.namespace = str(config['namespace']).strip('/')
        self.origin = (float(config['origin'][0]), float(config['origin'][1]))
        self.origin_vec = np.array([self.origin[0], self.origin[1], 0.0], dtype=np.float64)
        self.pillar_prefix = str(config['pillar_prefix'])

        self.target_sonar_rays = 45
        self.default_range_max = 20.0
        self.collision_threshold = 0.26
        self.target_ref_range = 5.0

        self.use_synthetic_perception = (
            (input_size == 80) if use_synthetic_perception is None else bool(use_synthetic_perception)
        )

        self.nn = NeuralNetwork(input_size=input_size, hidden_size=hidden_size, output_size=4)
        self.motion = MotionController(node=parent_node, namespace=self.namespace)

        # Perception state in local arena frame
        self.sonar_normalized = np.zeros(self.target_sonar_rays, dtype=np.float32)
        self.collision_detected = False
        self.pos_local = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.quat_world = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.linear_vel_body = np.zeros(3, dtype=np.float64)
        self.angular_vel_z = 0.0
        self.has_sonar = False
        self.has_odom = False

        # Namespaced subscriptions registered on the shared MultiArenaRunner node
        if not self.use_synthetic_perception:
            self.sonar_sub = parent_node.create_subscription(
                LaserScan, f'/{self.namespace}/sonar', self.sonar_callback, 10
            )
        else:
            self.sonar_sub = None
        self.odom_sub = parent_node.create_subscription(
            Odometry, f'/{self.namespace}/odom', self.odom_callback, 10
        )

    def sonar_callback(self, msg: LaserScan):
        self.sonar_normalized, self.collision_detected = process_sonar_scan(
            raw_ranges=msg.ranges,
            range_min=msg.range_min,
            range_max=msg.range_max,
            target_rays=self.target_sonar_rays,
            default_range_max=self.default_range_max,
            collision_threshold=self.collision_threshold,
        )
        self.has_sonar = True

    def odom_callback(self, msg: Odometry):
        pos = msg.pose.pose.position
        self.pos_local = np.array([pos.x, pos.y, pos.z], dtype=np.float64) - self.origin_vec

        quat = msg.pose.pose.orientation
        self.quat_world = np.array([quat.x, quat.y, quat.z, quat.w], dtype=np.float64)

        lin = msg.twist.twist.linear
        self.linear_vel_body = np.array([lin.x, lin.y, lin.z], dtype=np.float64)
        self.angular_vel_z = float(msg.twist.twist.angular.z)
        self.has_odom = True

    def reset_buffers(self):
        self.sonar_normalized = np.zeros(self.target_sonar_rays, dtype=np.float32)
        self.collision_detected = False
        self.linear_vel_body = np.zeros(3, dtype=np.float64)
        self.angular_vel_z = 0.0

    def get_sonar_nav_observation(self, target_local: np.ndarray) -> np.ndarray:
        nav_obs = build_nav_observation(
            pos_local=self.pos_local,
            quat_world=self.quat_world,
            linear_vel_body=self.linear_vel_body,
            angular_vel_z=self.angular_vel_z,
            target_local=target_local,
            target_ref_range=self.target_ref_range,
        )
        return np.concatenate([self.sonar_normalized, nav_obs]).astype(np.float64)

    def get_synthetic_3d_observation(
        self,
        target_local: np.ndarray,
        obstacles_local: np.ndarray,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
    ) -> np.ndarray:
        grid_72, _ = compute_synthetic_spherical_obs(
            pos_local=self.pos_local,
            quat_world=self.quat_world,
            obstacles_local=obstacles_local,
            range_max=self.default_range_max,
            noise_std=noise_std,
            dropout_prob=dropout_prob,
            rng=rng,
        )
        nav_obs = build_nav_observation(
            pos_local=self.pos_local,
            quat_world=self.quat_world,
            linear_vel_body=self.linear_vel_body,
            angular_vel_z=self.angular_vel_z,
            target_local=target_local,
            target_ref_range=self.target_ref_range,
        )
        return np.concatenate([grid_72, nav_obs]).astype(np.float64)


class MultiArenaRunner(Node):
    """
    Single ROS 2 node managing K parallel simulation arenas synchronized on /clock.
    """

    def __init__(
        self,
        num_arenas: int = 4,
        arena_spacing: float = 50.0,
        input_size: int = 80,
        hidden_size: int = 32,
        node_name: str = 'multi_arena_runner',
        use_sim_time: bool = True,
        use_synthetic_perception: Optional[bool] = None,
        teleport_gazebo_obstacles: Optional[bool] = None,
    ):
        overrides = [rclpy.parameter.Parameter('use_sim_time', rclpy.parameter.Parameter.Type.BOOL, use_sim_time)]
        super().__init__(node_name, parameter_overrides=overrides)

        self.num_arenas = max(1, int(num_arenas))
        self.arena_spacing = float(arena_spacing)
        self.use_synthetic_perception = (
            (input_size == 80) if use_synthetic_perception is None else bool(use_synthetic_perception)
        )
        self.teleport_gazebo_obstacles = (
            (not self.use_synthetic_perception)
            if teleport_gazebo_obstacles is None
            else bool(teleport_gazebo_obstacles)
        )

        configs = get_arena_configs(self.num_arenas, self.arena_spacing)
        self.slots: List[ArenaSlot] = [
            ArenaSlot(
                self,
                cfg,
                input_size=input_size,
                hidden_size=hidden_size,
                use_synthetic_perception=self.use_synthetic_perception,
            )
            for cfg in configs
        ]
        # Expose primary network reference for compatibility with train_es initialization
        self.nn = self.slots[0].nn

        self.target_local = np.array([3.5, 1.5, -1.5], dtype=np.float64)
        self.obstacles_local = np.zeros((0, 3), dtype=np.float64)

        # Persistent ROS 2 service client for zero-subprocess Gazebo teleportation
        self.set_pose_client = (
            self.create_client(SetEntityPose, '/world/ocean/set_pose')
            if SetEntityPose is not None
            else None
        )

        mode_label = 'Synthetic3D' if self.use_synthetic_perception else 'Sonar'
        self.get_logger().info(
            f'=== [MultiArenaRunner] Ready with {self.num_arenas} parallel arenas '
            f'(spacing={self.arena_spacing:.1f}m, {self.nn.input_size}->{self.nn.hidden_size}->4, '
            f'mode={mode_label}, teleport_obs={self.teleport_gazebo_obstacles}) ==='
        )

    def stop_all(self):
        """Zeroes thrusters across all arenas."""
        for slot in self.slots:
            slot.motion.stop()

    def wait_for_sensors(self, slots: Optional[List[ArenaSlot]] = None, timeout: float = 30.0) -> bool:
        """Waits until required sensor streams are live for the specified slots."""
        target_slots = slots if slots is not None else self.slots

        def _ready(s: ArenaSlot) -> bool:
            return s.has_odom and (s.has_sonar or s.use_synthetic_perception or s.nn.input_size == 8)

        deadline = time.time() + timeout
        while rclpy.ok() and time.time() < deadline:
            if all(_ready(s) for s in target_slots):
                return True
            rclpy.spin_once(self, timeout_sec=0.05)
        return all(_ready(s) for s in target_slots)

    def setup_scenario_all_arenas(
        self,
        target_pos: np.ndarray,
        obstacle_positions: np.ndarray,
        max_pillars: int = 6,
    ) -> bool:
        """
        Updates target/obstacle geometry and, when enabled, teleports pillars into Gazebo.
        """
        self.target_local = np.asarray(target_pos, dtype=np.float64)
        obs_arr = np.asarray(obstacle_positions, dtype=np.float64)
        if obs_arr.ndim == 1:
            obs_arr = np.array([obs_arr], dtype=np.float64)
        self.obstacles_local = obs_arr
        if not self.teleport_gazebo_obstacles:
            return True
        n_active = len(obs_arr)

        calls: List[Tuple[str, float, float, float, float]] = []
        for slot in self.slots:
            ax, ay = slot.origin
            for i in range(max_pillars):
                p_name = f'{slot.pillar_prefix}_{i+1}'
                if i < n_active:
                    ox, oy, oz = ax + float(obs_arr[i][0]), ay + float(obs_arr[i][1]), float(obs_arr[i][2])
                else:
                    ox, oy, oz = ax + 100.0, ay + 100.0, -100.0
                calls.append((p_name, ox, oy, oz, 0.0))
                if i == 0 and slot.pillar_prefix == 'obstacle_pillar':
                    calls.append(('obstacle_pillar', ox, oy, oz, 0.0))

        return teleport_models_batch(calls, max_workers=min(12, len(calls)))

    def setup_scenarios_per_arena(
        self,
        scenarios_list: List[Dict[str, Any]],
        max_pillars: int = 6,
    ) -> bool:
        """
        Teleports an independent obstacle layout into each active arena simultaneously.
        Unused pillar slots (< max_pillars) are hidden at z = -100m.
        """
        if not scenarios_list:
            return True
        if len(scenarios_list) > self.num_arenas:
            raise ValueError(f'Scenario batch size {len(scenarios_list)} exceeds num_arenas={self.num_arenas}')
        if not self.teleport_gazebo_obstacles:
            return True

        calls: List[Tuple[str, float, float, float, float]] = []
        for slot, scen in zip(self.slots[: len(scenarios_list)], scenarios_list):
            obs_arr = np.asarray(scen['obstacles'], dtype=np.float64)
            if obs_arr.ndim == 1:
                obs_arr = np.array([obs_arr], dtype=np.float64)
            n_active = len(obs_arr)
            ax, ay = slot.origin
            for i in range(max_pillars):
                p_name = f'{slot.pillar_prefix}_{i+1}'
                if i < n_active:
                    ox, oy, oz = ax + float(obs_arr[i][0]), ay + float(obs_arr[i][1]), float(obs_arr[i][2])
                else:
                    ox, oy, oz = ax + 100.0, ay + 100.0, -100.0
                calls.append((p_name, ox, oy, oz, 0.0))
                if i == 0 and slot.pillar_prefix == 'obstacle_pillar':
                    calls.append(('obstacle_pillar', ox, oy, oz, 0.0))

        return teleport_models_batch(calls, max_workers=min(12, len(calls)))

    def reset_robots_batch(
        self,
        active_slots: List[ArenaSlot],
        x: float = 0.0,
        y: float = 0.0,
        z: float = -1.0,
        yaw: float = 0.0,
    ):
        """
        Damps residual inertia, stops thrusters, teleports all active robots in a single
        Gazebo set_pose_vector call, and flushes the OdometryPublisher velocity spike
        so every candidate starts cleanly from rest at [x, y, z, yaw].
        """
        target_xy = np.array([x, y], dtype=np.float64)

        def is_vel_settled(slot: ArenaSlot) -> bool:
            return (
                np.linalg.norm(slot.linear_vel_body[:2]) < 0.12
                and abs(slot.linear_vel_body[2]) < 0.20
                and abs(slot.angular_vel_z) < 0.15
            )

        def is_settled(slot: ArenaSlot) -> bool:
            return (
                slot.has_odom
                and np.linalg.norm(slot.pos_local[:2] - target_xy) < 0.20
                and abs(slot.pos_local[2] - z) < 0.15
                and is_vel_settled(slot)
            )

        # Phase 1: Brief proportional counter-thrust damping on moving robots (throttled to ~30 Hz, no queue spam)
        if any(s.has_odom and not is_vel_settled(s) for s in active_slots):
            brake_deadline = time.time() + 0.45
            last_cmd_t = 0.0
            stopped_once = set()
            while time.time() < brake_deadline and rclpy.ok():
                all_slow = all((not s.has_odom) or is_vel_settled(s) for s in active_slots)
                if all_slow:
                    break
                now_t = time.time()
                if now_t - last_cmd_t >= 0.03:
                    for s in active_slots:
                        if not s.has_odom or is_vel_settled(s):
                            if s.index not in stopped_once:
                                s.motion.stop()
                                stopped_once.add(s.index)
                        else:
                            stopped_once.discard(s.index)
                            v = s.linear_vel_body
                            wz = s.angular_vel_z
                            s.motion.send_cmd(
                                float(np.clip(-0.8 * v[0], -1.0, 1.0)),
                                float(np.clip(-0.8 * v[1], -1.0, 1.0)),
                                float(np.clip(-0.8 * v[2], -1.0, 1.0)),
                                float(np.clip(-0.7 * wz, -1.0, 1.0)),
                            )
                    last_cmd_t = now_t
                rclpy.spin_once(self, timeout_sec=0.005)

        # Send stop ONCE per slot before teleport and let thruster_manager apply it (no FIFO queue spam)
        for s in active_slots:
            s.motion.stop()
        stop_deadline = time.time() + 0.05
        while time.time() < stop_deadline and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.005)

        # Phase 2 & 3: Persistent ROS 2 SetEntityPose service (zero subprocesses) + odom flush
        for attempt in range(3):
            pending = [s for s in active_slots if not is_settled(s)] if attempt > 0 else list(active_slots)
            if not pending:
                return

            calls = [(s.namespace, s.origin[0] + x, s.origin[1] + y, z, yaw) for s in pending]
            if not teleport_via_ros_service(self, self.set_pose_client, calls, timeout_sec=1.5):
                teleport_models_vector(calls)

            for s in pending:
                s.reset_buffers()
                s.has_odom = False

            deadline = time.time() + 0.8
            while time.time() < deadline and rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.005)
                if all(is_settled(s) for s in active_slots):
                    return

        for s in active_slots:
            if not is_settled(s):
                s.pos_local = np.array([x, y, z], dtype=np.float64)
                s.linear_vel_body = np.zeros(3, dtype=np.float64)
                s.angular_vel_z = 0.0

    def run_batch(
        self,
        weights_list: List[np.ndarray],
        target_pos: np.ndarray,
        obstacle_positions: np.ndarray,
        max_duration: float = 20.0,
        control_freq: float = 10.0,
        target_threshold: float = 0.55,
        teleport_pillars: bool = False,
        verbose: bool = False,
        sensor_noise_std: float = 0.0,
        sensor_dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes up to `num_arenas` candidate genomes in parallel on the given scenario.
        Returns a list of result dicts matching the exact order of `weights_list`.
        """
        if len(weights_list) == 0:
            return []
        if len(weights_list) > self.num_arenas:
            raise ValueError(f'Batch size {len(weights_list)} exceeds num_arenas={self.num_arenas}')

        self.target_local = np.asarray(target_pos, dtype=np.float64)
        obs_arr = np.asarray(obstacle_positions, dtype=np.float64)
        if obs_arr.ndim == 1:
            obs_arr = np.array([obs_arr], dtype=np.float64)
        self.obstacles_local = obs_arr

        if teleport_pillars:
            self.setup_scenario_all_arenas(self.target_local, self.obstacles_local)

        active_slots = self.slots[: len(weights_list)]
        for slot, weights in zip(active_slots, weights_list):
            slot.nn.set_weights_flat(weights)
        for idle_slot in self.slots[len(weights_list) :]:
            idle_slot.motion.stop()

        # 0. Ensure DDS discovery with all active thruster_managers before first batch
        if any(s.motion.wrench_pub.get_subscription_count() == 0 for s in active_slots):
            disc_deadline = time.time() + 3.0
            while time.time() < disc_deadline and rclpy.ok():
                if all(s.motion.wrench_pub.get_subscription_count() > 0 for s in active_slots):
                    break
                rclpy.spin_once(self, timeout_sec=0.02)

        # 1. Reset active robots and ensure sensor streams are live
        self.reset_robots_batch(active_slots, 0.0, 0.0, -1.0, 0.0)
        self.wait_for_sensors(active_slots, timeout=15.0)

        # Safety & danger boundaries identical to single-arena EpisodeRunner
        danger_zone_radius = 0.95
        hard_collision_radius = 0.54
        surface_warning_z = -0.25
        surface_breach_z = -0.05

        dt = 1.0 / control_freq
        max_steps = int(max_duration * control_freq)

        states: List[Dict[str, Any]] = []
        for slot in active_slots:
            if np.linalg.norm(slot.pos_local[:2]) > 0.8:
                slot.pos_local = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            init_dist = float(np.linalg.norm(self.target_local - slot.pos_local))
            prev_pillar_dists = np.linalg.norm(slot.pos_local[:2] - self.obstacles_local[:, :2], axis=1)
            states.append({
                'initial_dist': init_dist,
                'prev_dist': init_dist,
                'min_dist': init_dist,
                'final_dist': init_dist,
                'accumulated_progress': 0.0,
                'accumulated_proximity_penalty': 0.0,
                'prev_pillar_dists': prev_pillar_dists,
                'total_energy': 0.0,
                'steps_taken': 0,
                'done': False,
                'reached_target': False,
                'collision_occurred': False,
                'surface_breach_occurred': False,
            })

        clock = self.get_clock()
        use_sim = self.get_parameter('use_sim_time').get_parameter_value().bool_value
        rclpy.spin_once(self, timeout_sec=0.005)
        has_sim_clock = use_sim and (clock.now().nanoseconds > 0)

        step = 0
        while step < max_steps and rclpy.ok():
            step_wall_start = time.time()
            if has_sim_clock:
                step_sim_target = clock.now().nanoseconds + int(dt * 1e9)

            rclpy.spin_once(self, timeout_sec=0.002)
            for _ in range(16):
                rclpy.spin_once(self, timeout_sec=0.0)

            for slot, st in zip(active_slots, states):
                if st['done']:
                    continue

                curr_dist = float(np.linalg.norm(self.target_local - slot.pos_local))
                step_progress = st['prev_dist'] - curr_dist
                st['accumulated_progress'] += 150.0 * step_progress
                st['prev_dist'] = curr_dist
                st['final_dist'] = curr_dist
                if curr_dist < st['min_dist']:
                    st['min_dist'] = curr_dist

                # 1. Early exit: Target reached
                if curr_dist < target_threshold:
                    st['reached_target'] = True
                    st['done'] = True
                    slot.motion.stop()
                    continue

                # 2. Pillar repulsive field (Nearest-Obstacle calculation)
                pillar_dists = np.linalg.norm(slot.pos_local[:2] - self.obstacles_local[:, :2], axis=1)
                nearest_idx = int(np.argmin(pillar_dists))
                pillar_dist = float(pillar_dists[nearest_idx])

                if pillar_dist < danger_zone_radius and curr_dist > 0.60:
                    penetration = min(
                        1.0,
                        max(0.0, (danger_zone_radius - pillar_dist) / (danger_zone_radius - hard_collision_radius)),
                    )
                    st['accumulated_proximity_penalty'] += 10.0 * (penetration ** 2)

                    step_obs_closing = st['prev_pillar_dists'][nearest_idx] - pillar_dist
                    if step_obs_closing > 0.0:
                        st['accumulated_proximity_penalty'] += 50.0 * step_obs_closing

                st['prev_pillar_dists'] = pillar_dists.copy()

                # 3. Soft surface penalty
                if slot.pos_local[2] > surface_warning_z and curr_dist > 0.60:
                    surface_penetration = min(
                        1.0,
                        max(0.0, (slot.pos_local[2] - surface_warning_z) / (surface_breach_z - surface_warning_z)),
                    )
                    st['accumulated_proximity_penalty'] += 15.0 * (surface_penetration ** 2)

                # 4. Early exit: Hard surface breach
                if slot.pos_local[2] >= surface_breach_z:
                    st['collision_occurred'] = True
                    st['surface_breach_occurred'] = True
                    st['done'] = True
                    slot.motion.stop()
                    continue

                # 5. Early exit: Obstacle collision
                if pillar_dist < hard_collision_radius or (
                    (not slot.use_synthetic_perception) and slot.collision_detected and curr_dist > 0.60
                ):
                    st['collision_occurred'] = True
                    st['done'] = True
                    slot.motion.stop()
                    continue

                # 6. Perception & Inference
                if slot.nn.input_size == 80 or slot.use_synthetic_perception:
                    obs = slot.get_synthetic_3d_observation(
                        self.target_local,
                        self.obstacles_local,
                        noise_std=sensor_noise_std,
                        dropout_prob=sensor_dropout_prob,
                        rng=rng,
                    )
                elif slot.nn.input_size == 53:
                    obs = slot.get_sonar_nav_observation(self.target_local)
                else:
                    obs = build_nav_observation(
                        pos_local=slot.pos_local,
                        quat_world=slot.quat_world,
                        linear_vel_body=slot.linear_vel_body,
                        angular_vel_z=slot.angular_vel_z,
                        target_local=self.target_local,
                        target_ref_range=slot.target_ref_range,
                    )

                actions = slot.nn.forward(obs)
                surge, sway, heave, yaw = float(actions[0]), float(actions[1]), float(actions[2]), float(actions[3])
                slot.motion.send_cmd(surge, sway, heave, yaw)
                st['total_energy'] += float(surge**2 + sway**2 + heave**2 + yaw**2)
                st['steps_taken'] += 1

            if all(st['done'] for st in states):
                break

            step += 1

            if has_sim_clock:
                safety_deadline = time.time() + 2.0
                while rclpy.ok() and clock.now().nanoseconds < step_sim_target and time.time() < safety_deadline:
                    rclpy.spin_once(self, timeout_sec=0.001)
            else:
                elapsed_step = time.time() - step_wall_start
                time.sleep(max(0.0, dt - elapsed_step))

        for slot in active_slots:
            slot.motion.stop()

        results: List[Dict[str, Any]] = []
        for st in states:
            results.append(
                compute_fitness_metrics(
                    initial_dist=st['initial_dist'],
                    final_dist=st['final_dist'],
                    reached_target=st['reached_target'],
                    steps_taken=st['steps_taken'],
                    max_steps=max_steps,
                    collision=st['collision_occurred'],
                    surface_breach=st['surface_breach_occurred'],
                    total_energy=st['total_energy'],
                    accumulated_progress=st['accumulated_progress'],
                    min_dist=st['min_dist'],
                    proximity_penalty=st['accumulated_proximity_penalty'],
                )
            )
        return results

    def run_scenarios_batch(
        self,
        weights: np.ndarray,
        scenarios_list: List[Dict[str, Any]],
        max_duration: float = 20.0,
        control_freq: float = 10.0,
        target_threshold: float = 0.55,
    ) -> List[Dict[str, Any]]:
        """
        Evaluates a single fixed policy (`weights`) across up to `num_arenas` distinct
        scenarios simultaneously (one scenario per arena). Used for fast parallel validation.
        """
        if len(scenarios_list) == 0:
            return []
        if len(scenarios_list) > self.num_arenas:
            raise ValueError(f'Scenario batch size {len(scenarios_list)} exceeds num_arenas={self.num_arenas}')

        active_slots = self.slots[: len(scenarios_list)]
        for slot in active_slots:
            slot.nn.set_weights_flat(weights)
        for idle_slot in self.slots[len(scenarios_list) :]:
            idle_slot.motion.stop()

        targets: List[np.ndarray] = []
        obstacles_list: List[np.ndarray] = []
        for scen in scenarios_list:
            targets.append(np.asarray(scen['target'], dtype=np.float64))
            obs_arr = np.asarray(scen['obstacles'], dtype=np.float64)
            if obs_arr.ndim == 1:
                obs_arr = np.array([obs_arr], dtype=np.float64)
            obstacles_list.append(obs_arr)

        # 0. Ensure DDS discovery with all active thruster_managers before first validation batch
        if any(s.motion.wrench_pub.get_subscription_count() == 0 for s in active_slots):
            disc_deadline = time.time() + 3.0
            while time.time() < disc_deadline and rclpy.ok():
                if all(s.motion.wrench_pub.get_subscription_count() > 0 for s in active_slots):
                    break
                rclpy.spin_once(self, timeout_sec=0.02)

        # 1. Teleport per-arena obstacles and reset active robots in parallel
        self.setup_scenarios_per_arena(scenarios_list)
        self.reset_robots_batch(active_slots, 0.0, 0.0, -1.0, 0.0)
        self.wait_for_sensors(active_slots, timeout=15.0)

        # Safety & danger boundaries identical to run_batch and EpisodeRunner
        danger_zone_radius = 0.95
        hard_collision_radius = 0.54
        surface_warning_z = -0.25
        surface_breach_z = -0.05

        dt = 1.0 / control_freq
        max_steps = int(max_duration * control_freq)

        states: List[Dict[str, Any]] = []
        for slot, tgt, obs_arr in zip(active_slots, targets, obstacles_list):
            if np.linalg.norm(slot.pos_local[:2]) > 0.8:
                slot.pos_local = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            init_dist = float(np.linalg.norm(tgt - slot.pos_local))
            prev_pillar_dists = np.linalg.norm(slot.pos_local[:2] - obs_arr[:, :2], axis=1)
            states.append({
                'initial_dist': init_dist,
                'prev_dist': init_dist,
                'min_dist': init_dist,
                'final_dist': init_dist,
                'accumulated_progress': 0.0,
                'accumulated_proximity_penalty': 0.0,
                'prev_pillar_dists': prev_pillar_dists,
                'total_energy': 0.0,
                'steps_taken': 0,
                'done': False,
                'reached_target': False,
                'collision_occurred': False,
                'surface_breach_occurred': False,
            })

        clock = self.get_clock()
        use_sim = self.get_parameter('use_sim_time').get_parameter_value().bool_value
        rclpy.spin_once(self, timeout_sec=0.005)
        has_sim_clock = use_sim and (clock.now().nanoseconds > 0)

        step = 0
        while step < max_steps and rclpy.ok():
            step_wall_start = time.time()
            if has_sim_clock:
                step_sim_target = clock.now().nanoseconds + int(dt * 1e9)

            rclpy.spin_once(self, timeout_sec=0.002)
            for _ in range(16):
                rclpy.spin_once(self, timeout_sec=0.0)

            for slot, st, tgt, obs_arr in zip(active_slots, states, targets, obstacles_list):
                if st['done']:
                    continue

                curr_dist = float(np.linalg.norm(tgt - slot.pos_local))
                step_progress = st['prev_dist'] - curr_dist
                st['accumulated_progress'] += 150.0 * step_progress
                st['prev_dist'] = curr_dist
                st['final_dist'] = curr_dist
                if curr_dist < st['min_dist']:
                    st['min_dist'] = curr_dist

                # 1. Early exit: Target reached
                if curr_dist < target_threshold:
                    st['reached_target'] = True
                    st['done'] = True
                    slot.motion.stop()
                    continue

                # 2. Pillar repulsive field (Nearest-Obstacle calculation)
                pillar_dists = np.linalg.norm(slot.pos_local[:2] - obs_arr[:, :2], axis=1)
                nearest_idx = int(np.argmin(pillar_dists))
                pillar_dist = float(pillar_dists[nearest_idx])

                if pillar_dist < danger_zone_radius and curr_dist > 0.60:
                    penetration = min(
                        1.0,
                        max(0.0, (danger_zone_radius - pillar_dist) / (danger_zone_radius - hard_collision_radius)),
                    )
                    st['accumulated_proximity_penalty'] += 10.0 * (penetration ** 2)

                    step_obs_closing = st['prev_pillar_dists'][nearest_idx] - pillar_dist
                    if step_obs_closing > 0.0:
                        st['accumulated_proximity_penalty'] += 50.0 * step_obs_closing

                st['prev_pillar_dists'] = pillar_dists.copy()

                # 3. Soft surface penalty
                if slot.pos_local[2] > surface_warning_z and curr_dist > 0.60:
                    surface_penetration = min(
                        1.0,
                        max(0.0, (slot.pos_local[2] - surface_warning_z) / (surface_breach_z - surface_warning_z)),
                    )
                    st['accumulated_proximity_penalty'] += 15.0 * (surface_penetration ** 2)

                # 4. Early exit: Hard surface breach
                if slot.pos_local[2] >= surface_breach_z:
                    st['collision_occurred'] = True
                    st['surface_breach_occurred'] = True
                    st['done'] = True
                    slot.motion.stop()
                    continue

                # 5. Early exit: Obstacle collision
                if pillar_dist < hard_collision_radius or (
                    (not slot.use_synthetic_perception) and slot.collision_detected and curr_dist > 0.60
                ):
                    st['collision_occurred'] = True
                    st['done'] = True
                    slot.motion.stop()
                    continue

                # 6. Perception & Inference
                if slot.nn.input_size == 80 or slot.use_synthetic_perception:
                    obs = slot.get_synthetic_3d_observation(
                        tgt,
                        obs_arr,
                        noise_std=0.0,
                        dropout_prob=0.0,
                        rng=None,
                    )
                elif slot.nn.input_size == 53:
                    obs = slot.get_sonar_nav_observation(tgt)
                else:
                    obs = build_nav_observation(
                        pos_local=slot.pos_local,
                        quat_world=slot.quat_world,
                        linear_vel_body=slot.linear_vel_body,
                        angular_vel_z=slot.angular_vel_z,
                        target_local=tgt,
                        target_ref_range=slot.target_ref_range,
                    )

                actions = slot.nn.forward(obs)
                surge, sway, heave, yaw = float(actions[0]), float(actions[1]), float(actions[2]), float(actions[3])
                slot.motion.send_cmd(surge, sway, heave, yaw)
                st['total_energy'] += float(surge**2 + sway**2 + heave**2 + yaw**2)
                st['steps_taken'] += 1

            if all(st['done'] for st in states):
                break

            step += 1

            if has_sim_clock:
                safety_deadline = time.time() + 2.0
                while rclpy.ok() and clock.now().nanoseconds < step_sim_target and time.time() < safety_deadline:
                    rclpy.spin_once(self, timeout_sec=0.001)
            else:
                elapsed_step = time.time() - step_wall_start
                time.sleep(max(0.0, dt - elapsed_step))

        for slot in active_slots:
            slot.motion.stop()

        results: List[Dict[str, Any]] = []
        for st in states:
            results.append(
                compute_fitness_metrics(
                    initial_dist=st['initial_dist'],
                    final_dist=st['final_dist'],
                    reached_target=st['reached_target'],
                    steps_taken=st['steps_taken'],
                    max_steps=max_steps,
                    collision=st['collision_occurred'],
                    surface_breach=st['surface_breach_occurred'],
                    total_energy=st['total_energy'],
                    accumulated_progress=st['accumulated_progress'],
                    min_dist=st['min_dist'],
                    proximity_penalty=st['accumulated_proximity_penalty'],
                )
            )
        return results
