#!/usr/bin/env python3
"""
Parallel multi-arena rollout runner for BlueROV2 Evolution Strategies.

Evaluates K policies (or K validation scenarios) simultaneously across spatially
separated arenas inside a single Gazebo Fortress world, synchronized on /clock.
Uses 3D synthetic perception (80 inputs) and the persistent ROS 2 /world/ocean/set_pose
service bridge for fast zero-inertia resets.
"""

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from sviluppo2.environment import get_arena_configs
from sviluppo2.episode_runner import (
    SetEntityPose,
    compute_fitness_metrics,
    compute_obstacle_surface_dists,
    teleport_models_vector,
    teleport_via_ros_service,
)
from sviluppo2.motion_controller import MotionController
from sviluppo2.neural_network import NeuralNetwork
from sviluppo2.point_cloud import GimbalSonarSimulator, compute_synthetic_spherical_obs, quat_to_rot_matrix
from sviluppo2.sensor_node import build_nav_observation


class ArenaSlot:
    """Isolated state, policy MLP, and actuation slot for one arena inside MultiArenaRunner."""

    def __init__(
        self,
        parent_node: Node,
        config: Dict[str, Any],
        input_size: int = 80,
        hidden_size: int = 32,
        gimbal_sonar: bool = False,
        gimbal_nod_deg: float = 35.0,
        gimbal_nod_freq: float = 0.5,
        gimbal_memory_sec: float = 3.5,
        gimbal_warmup_sec: float = 2.0,
    ):
        self.index = int(config['index'])
        self.namespace = str(config['namespace']).strip('/')
        self.origin = (float(config['origin'][0]), float(config['origin'][1]))
        self.origin_vec = np.array([self.origin[0], self.origin[1], 0.0], dtype=np.float64)
        self.pillar_prefix = str(config['pillar_prefix'])

        self.default_range_max = 20.0
        self.target_ref_range = 5.0

        self.nn = NeuralNetwork(input_size=input_size, hidden_size=hidden_size, output_size=4)
        self.motion = MotionController(node=parent_node, namespace=self.namespace)
        self.gimbal_sim = (
            GimbalSonarSimulator(
                nod_deg=gimbal_nod_deg,
                nod_freq=gimbal_nod_freq,
                memory_sec=gimbal_memory_sec,
                warmup_sec=gimbal_warmup_sec,
            )
            if gimbal_sonar
            else None
        )

        # Odometry state in local arena coordinates (world_pos - arena_origin)
        self.pos_local = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.quat_world = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.linear_vel_body = np.zeros(3, dtype=np.float64)
        self.angular_vel_z = 0.0
        self.has_odom = False

        self.odom_sub = parent_node.create_subscription(
            Odometry, f'/{self.namespace}/odom', self.odom_callback, 10
        )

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
        self.linear_vel_body = np.zeros(3, dtype=np.float64)
        self.angular_vel_z = 0.0

    def get_synthetic_3d_observation(
        self,
        target_local: np.ndarray,
        obstacles_local: np.ndarray,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
        boxes_local: Optional[np.ndarray] = None,
        floor_z: Optional[float] = None,
        sim_time_sec: float = 0.0,
    ) -> np.ndarray:
        """Builds the 80-dim observation: 72 spherical grid features + 8 nav features."""
        boxes_arg = boxes_local if (boxes_local is not None and len(boxes_local) > 0) else None
        if self.gimbal_sim is not None:
            grid_72, _ = self.gimbal_sim.step_and_encode(
                t_sec=sim_time_sec,
                pos_local=self.pos_local,
                quat_world=self.quat_world,
                obstacles_local=obstacles_local,
                boxes_local=boxes_arg,
                floor_z=floor_z,
                range_max=self.default_range_max,
                noise_std=noise_std,
                dropout_prob=dropout_prob,
                rng=rng,
            )
        else:
            grid_72, _ = compute_synthetic_spherical_obs(
                pos_local=self.pos_local,
                quat_world=self.quat_world,
                obstacles_local=obstacles_local,
                range_max=self.default_range_max,
                noise_std=noise_std,
                dropout_prob=dropout_prob,
                rng=rng,
                boxes_local=boxes_arg,
                floor_z=floor_z,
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
    """Single ROS 2 node managing K parallel arenas synchronized on /clock."""

    def __init__(
        self,
        num_arenas: int = 4,
        arena_spacing: float = 50.0,
        input_size: int = 80,
        hidden_size: int = 32,
        node_name: str = 'multi_arena_runner',
        use_sim_time: bool = True,
        gimbal_sonar: bool = False,
        gimbal_nod_deg: float = 35.0,
        gimbal_nod_freq: float = 0.5,
        gimbal_memory_sec: float = 3.5,
        gimbal_warmup_sec: float = 2.0,
    ):
        overrides = [
            rclpy.parameter.Parameter('use_sim_time', rclpy.parameter.Parameter.Type.BOOL, use_sim_time)
        ]
        super().__init__(node_name, parameter_overrides=overrides)

        self.num_arenas = max(1, int(num_arenas))
        self.arena_spacing = float(arena_spacing)
        self.gimbal_sonar = bool(gimbal_sonar)
        self.gimbal_nod_deg = float(gimbal_nod_deg)
        self.gimbal_nod_freq = float(gimbal_nod_freq)
        self.gimbal_memory_sec = float(gimbal_memory_sec)
        self.gimbal_warmup_sec = float(gimbal_warmup_sec)

        configs = get_arena_configs(self.num_arenas, self.arena_spacing)
        self.slots: List[ArenaSlot] = [
            ArenaSlot(
                self,
                cfg,
                input_size=input_size,
                hidden_size=hidden_size,
                gimbal_sonar=self.gimbal_sonar,
                gimbal_nod_deg=self.gimbal_nod_deg,
                gimbal_nod_freq=self.gimbal_nod_freq,
                gimbal_memory_sec=self.gimbal_memory_sec,
                gimbal_warmup_sec=self.gimbal_warmup_sec,
            )
            for cfg in configs
        ]
        # Primary MLP reference used by evolution.py to query param_count / initial weights
        self.nn = self.slots[0].nn

        # Persistent ROS 2 client for /world/ocean/set_pose
        self.set_pose_client = (
            self.create_client(SetEntityPose, '/world/ocean/set_pose') if SetEntityPose is not None else None
        )

        gimbal_tag = (
            f', gimbal=+/-{self.gimbal_nod_deg:.0f}deg@{self.gimbal_nod_freq:.2f}Hz/'
            f'mem{self.gimbal_memory_sec:.1f}s/warm{self.gimbal_warmup_sec:.1f}s'
            if self.gimbal_sonar
            else ''
        )
        self.get_logger().info(
            f'=== [MultiArenaRunner] Ready with {self.num_arenas} parallel arenas '
            f'(spacing={self.arena_spacing:.1f}m, {self.nn.input_size}->{self.nn.hidden_size}->4{gimbal_tag}) ==='
        )

    def stop_all(self):
        """Zeroes thrust demands across all arenas."""
        for slot in self.slots:
            slot.motion.stop()

    def wait_for_sensors(self, slots: Optional[List[ArenaSlot]] = None, timeout: float = 30.0) -> bool:
        """Waits until /odom streams are active for the requested slots."""
        target_slots = slots if slots is not None else self.slots
        deadline = time.time() + timeout
        while rclpy.ok() and time.time() < deadline:
            if all(s.has_odom for s in target_slots):
                return True
            rclpy.spin_once(self, timeout_sec=0.05)
        return all(s.has_odom for s in target_slots)

    def _wait_for_wrench_subscribers(self, active_slots: List[ArenaSlot], timeout: float = 3.0):
        """Ensures DDS discovery with thruster_manager is complete before the first rollout."""
        if all(s.motion.wrench_pub.get_subscription_count() > 0 for s in active_slots):
            return
        deadline = time.time() + timeout
        while time.time() < deadline and rclpy.ok():
            if all(s.motion.wrench_pub.get_subscription_count() > 0 for s in active_slots):
                return
            rclpy.spin_once(self, timeout_sec=0.02)

    def reset_robots_batch(
        self,
        active_slots: List[ArenaSlot],
        x: float = 0.0,
        y: float = 0.0,
        z: float = -1.0,
        yaw: float = 0.0,
    ):
        """
        Damps residual inertia, stops thrusters cleanly (no queue spam), teleports all
        active robots via the persistent ROS 2 SetEntityPose bridge, and flushes /odom
        so every candidate starts from rest at [x, y, z, yaw].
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

        # Phase 1: Proportional counter-thrust braking on moving robots (throttled to ~30 Hz)
        if any(s.has_odom and not is_vel_settled(s) for s in active_slots):
            brake_deadline = time.time() + 0.45
            last_cmd_t = 0.0
            stopped_once = set()
            while time.time() < brake_deadline and rclpy.ok():
                if all((not s.has_odom) or is_vel_settled(s) for s in active_slots):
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

        # Send stop once per slot before teleport 
        for s in active_slots:
            s.motion.stop()
        stop_deadline = time.time() + 0.05
        while time.time() < stop_deadline and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.005)

        # Phase 2 & 3: Teleport via ROS 2 service (fallback to CLI) and wait for clean /odom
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

    def _run_parallel_loop(
        self,
        active_slots: List[ArenaSlot],
        targets: List[np.ndarray],
        obstacles_list: List[np.ndarray],
        max_duration: float,
        control_freq: float,
        target_threshold: float,
        sensor_noise_std: float = 0.0,
        sensor_dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
        energy_weight: float = 0.005,
        jerk_weight: float = 0.0,
        boxes_list: Optional[List[Optional[np.ndarray]]] = None,
        floor_z_list: Optional[List[Optional[float]]] = None,
        danger_zone_surf: float = 0.65,
        prox_scale: float = 1.0,
        spl_weight: float = 0.0,
        time_bonus_weight: float = 100.0,
        heading_weight: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Shared 10 Hz synchronized rollout loop used by both run_batch and run_scenarios_batch."""
        danger_zone_surf = float(danger_zone_surf)
        prox_scale = float(prox_scale)
        heading_weight = float(heading_weight)
        hard_collision_surf = 0.24
        surface_warning_z = -0.25
        surface_breach_z = -0.05

        if boxes_list is None:
            boxes_list = [None] * len(active_slots)
        if floor_z_list is None:
            floor_z_list = [None] * len(active_slots)

        dt = 1.0 / control_freq
        max_steps = int(max_duration * control_freq)

        states: List[Dict[str, Any]] = []
        for slot, tgt, obs_arr, box_arr, fz in zip(active_slots, targets, obstacles_list, boxes_list, floor_z_list):
            if np.linalg.norm(slot.pos_local[:2]) > 0.8:
                slot.pos_local = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            if slot.gimbal_sim is not None:
                slot.gimbal_sim.reset(
                    pos_local=slot.pos_local,
                    quat_world=slot.quat_world,
                    obstacles_local=obs_arr,
                    boxes_local=box_arr,
                    floor_z=fz,
                    range_max=slot.default_range_max,
                    noise_std=sensor_noise_std,
                    dropout_prob=sensor_dropout_prob,
                    rng=rng,
                )
            init_dist = float(np.linalg.norm(tgt - slot.pos_local))
            prev_surf_dists = compute_obstacle_surface_dists(slot.pos_local, obs_arr, box_arr)
            states.append({
                'initial_dist': init_dist,
                'prev_dist': init_dist,
                'min_dist': init_dist,
                'final_dist': init_dist,
                'prev_pos': slot.pos_local.copy(),
                'path_length_m': 0.0,
                'accumulated_progress': 0.0,
                'accumulated_proximity_penalty': 0.0,
                'accumulated_heading_penalty': 0.0,
                'prev_surf_dists': prev_surf_dists,
                'floor_z': float(fz) if fz is not None else None,
                'total_energy': 0.0,
                'total_jerk': 0.0,
                'prev_cmd': None,
                'steps_taken': 0,
                'done': False,
                'reached_target': False,
                'collision_occurred': False,
                'surface_breach_occurred': False,
            })

        clock = self.get_clock()
        use_sim = self.get_parameter('use_sim_time').get_parameter_value().bool_value
        if use_sim and clock.now().nanoseconds == 0:
            clk_deadline = time.time() + 0.5
            while time.time() < clk_deadline and rclpy.ok() and clock.now().nanoseconds == 0:
                rclpy.spin_once(self, timeout_sec=0.01)
        else:
            rclpy.spin_once(self, timeout_sec=0.005)
        has_sim_clock = use_sim and (clock.now().nanoseconds > 0)

        step = 0
        while step < max_steps and rclpy.ok():
            step_wall_start = time.time()
            if has_sim_clock:
                step_sim_target = clock.now().nanoseconds + int(dt * 1e9)

            # Drain queued odom callbacks for freshest state across all active arenas
            rclpy.spin_once(self, timeout_sec=0.002)
            for _ in range(16):
                rclpy.spin_once(self, timeout_sec=0.0)

            for slot, st, tgt, obs_arr, box_arr in zip(active_slots, states, targets, obstacles_list, boxes_list):
                if st['done']:
                    continue

                curr_dist = float(np.linalg.norm(tgt - slot.pos_local))
                st['path_length_m'] += float(np.linalg.norm(slot.pos_local - st['prev_pos']))
                st['prev_pos'] = slot.pos_local.copy()
                st['accumulated_progress'] += 150.0 * (st['prev_dist'] - curr_dist)
                st['prev_dist'] = curr_dist
                st['final_dist'] = curr_dist
                if curr_dist < st['min_dist']:
                    st['min_dist'] = curr_dist

                # 1. Target arrival check
                if curr_dist < target_threshold:
                    st['reached_target'] = True
                    st['done'] = True
                    slot.motion.stop()
                    continue

                # 2. Nearest-obstacle repulsive field (pillars & 3D boxes)
                surf_dists = compute_obstacle_surface_dists(slot.pos_local, obs_arr, box_arr)
                if surf_dists.size > 0:
                    nearest_idx = int(np.argmin(surf_dists))
                    nearest_surf = float(surf_dists[nearest_idx])
                else:
                    nearest_idx = -1
                    nearest_surf = float('inf')

                if nearest_surf < danger_zone_surf and curr_dist > 0.60:
                    penetration = min(
                        1.0,
                        max(0.0, (danger_zone_surf - nearest_surf) / max(danger_zone_surf - hard_collision_surf, 1e-6)),
                    )
                    st['accumulated_proximity_penalty'] += prox_scale * 10.0 * (penetration ** 2)
                    if st['prev_surf_dists'].size == surf_dists.size and nearest_idx >= 0:
                        step_obs_closing = float(st['prev_surf_dists'][nearest_idx] - nearest_surf)
                        if step_obs_closing > 0.0:
                            st['accumulated_proximity_penalty'] += prox_scale * 50.0 * step_obs_closing
                st['prev_surf_dists'] = surf_dists.copy()

                # 3. Soft surface/seafloor penalties & hard boundary breaches
                if slot.pos_local[2] > surface_warning_z and curr_dist > 0.60:
                    surface_penetration = min(
                        1.0,
                        max(0.0, (slot.pos_local[2] - surface_warning_z) / (surface_breach_z - surface_warning_z)),
                    )
                    st['accumulated_proximity_penalty'] += 15.0 * (surface_penetration ** 2)

                if slot.pos_local[2] >= surface_breach_z:
                    st['collision_occurred'] = True
                    st['surface_breach_occurred'] = True
                    st['done'] = True
                    slot.motion.stop()
                    continue

                fz = st['floor_z']
                if fz is not None:
                    f_warn = fz + 0.25
                    f_breach = fz + 0.05
                    if slot.pos_local[2] < f_warn and curr_dist > 0.60:
                        f_pen = min(1.0, max(0.0, (f_warn - slot.pos_local[2]) / (f_warn - f_breach)))
                        st['accumulated_proximity_penalty'] += 15.0 * (f_pen ** 2)
                    if slot.pos_local[2] <= f_breach:
                        st['collision_occurred'] = True
                        st['done'] = True
                        slot.motion.stop()
                        continue

                # 4. Geometric hull-obstacle collision (pillars & 3D boxes)
                if nearest_surf < hard_collision_surf:
                    st['collision_occurred'] = True
                    st['done'] = True
                    slot.motion.stop()
                    continue

                # 5. Perception, inference, and thruster actuation
                obs = slot.get_synthetic_3d_observation(
                    tgt,
                    obs_arr,
                    noise_std=sensor_noise_std,
                    dropout_prob=sensor_dropout_prob,
                    rng=rng,
                    boxes_local=box_arr,
                    floor_z=fz,
                    sim_time_sec=step * dt,
                )
                if heading_weight > 0.0:
                    d_xy = tgt[:2] - slot.pos_local[:2]
                    d_xy_norm = float(np.linalg.norm(d_xy))
                    if d_xy_norm > 0.80:
                        R_h = quat_to_rot_matrix(
                            float(slot.quat_world[0]), float(slot.quat_world[1]),
                            float(slot.quat_world[2]), float(slot.quat_world[3]),
                        )
                        fwd_xy = R_h[:2, 0]
                        fwd_norm = float(np.linalg.norm(fwd_xy))
                        if fwd_norm > 1e-6:
                            cos_align = float(np.clip(np.dot(fwd_xy / fwd_norm, d_xy / d_xy_norm), -1.0, 1.0))
                            st['accumulated_heading_penalty'] += heading_weight * (1.0 - cos_align)

                actions = slot.nn.forward(obs)
                surge, sway, heave, yaw = float(actions[0]), float(actions[1]), float(actions[2]), float(actions[3])
                slot.motion.send_cmd(surge, sway, heave, yaw)
                st['total_energy'] += float(surge**2 + sway**2 + heave**2 + yaw**2)
                prev_cmd = st['prev_cmd']
                if prev_cmd is not None:
                    st['total_jerk'] += float(
                        (surge - prev_cmd[0]) ** 2
                        + (sway - prev_cmd[1]) ** 2
                        + (heave - prev_cmd[2]) ** 2
                        + (yaw - prev_cmd[3]) ** 2
                    )
                st['prev_cmd'] = (surge, sway, heave, yaw)
                st['steps_taken'] += 1

            if all(st['done'] for st in states):
                break

            step += 1

            if has_sim_clock:
                safety_deadline = time.time() + 2.0
                while rclpy.ok() and clock.now().nanoseconds < step_sim_target and time.time() < safety_deadline:
                    rclpy.spin_once(self, timeout_sec=0.001)
            else:
                time.sleep(max(0.0, dt - (time.time() - step_wall_start)))

        for slot in active_slots:
            slot.motion.stop()

        return [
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
                total_jerk=st['total_jerk'],
                energy_weight=energy_weight,
                jerk_weight=jerk_weight,
                path_length_m=st['path_length_m'],
                spl_weight=spl_weight,
                time_bonus_weight=time_bonus_weight,
                heading_penalty=st['accumulated_heading_penalty'],
            )
            for st in states
        ]

    def run_batch(
        self,
        weights: Union[np.ndarray, Sequence[np.ndarray]],
        scenarios: Union[Dict[str, Any], Sequence[Dict[str, Any]]],
        max_duration: float = 20.0,
        control_freq: float = 10.0,
        target_threshold: float = 0.55,
        sensor_noise_std: float = 0.0,
        sensor_dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
        energy_weight: float = 0.005,
        jerk_weight: float = 0.0,
        danger_zone_surf: float = 0.65,
        prox_scale: float = 1.0,
        spl_weight: float = 0.0,
        time_bonus_weight: float = 100.0,
        heading_weight: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Evaluates up to num_arenas episodes in parallel:
          - K distinct policies (`weights` = list) on 1 shared scenario (`scenarios` = dict), OR
          - 1 fixed policy (`weights` = 1D ndarray) across K validation scenarios (`scenarios` = list), OR
          - K paired (policy_i, scenario_i) rollouts.
        """
        single_policy = isinstance(weights, np.ndarray) and weights.ndim == 1
        single_scenario = isinstance(scenarios, dict)

        if single_policy and single_scenario:
            weights_list = [weights]
            scenarios_list = [scenarios]
        elif single_policy:
            scenarios_list = list(scenarios)
            weights_list = [weights] * len(scenarios_list)
        elif single_scenario:
            weights_list = list(weights)
            scenarios_list = [scenarios] * len(weights_list)
        else:
            weights_list = list(weights)
            scenarios_list = list(scenarios)
            if len(weights_list) != len(scenarios_list):
                raise ValueError(
                    f'Mismatched batch sizes: {len(weights_list)} policies vs {len(scenarios_list)} scenarios'
                )

        if not weights_list:
            return []
        if len(weights_list) > self.num_arenas:
            raise ValueError(f'Batch size {len(weights_list)} exceeds num_arenas={self.num_arenas}')

        active_slots = self.slots[: len(weights_list)]
        for slot, w in zip(active_slots, weights_list):
            slot.nn.set_weights_flat(w)
        for idle_slot in self.slots[len(weights_list) :]:
            idle_slot.motion.stop()

        targets: List[np.ndarray] = []
        obstacles_list: List[np.ndarray] = []
        boxes_list: List[Optional[np.ndarray]] = []
        floor_z_list: List[Optional[float]] = []
        for scen in scenarios_list:
            targets.append(np.asarray(scen['target'], dtype=np.float64))
            obs_arr = np.asarray(scen['obstacles'], dtype=np.float64)
            if obs_arr.size == 0:
                obstacles_list.append(np.empty((0, 3), dtype=np.float64))
            else:
                obstacles_list.append(obs_arr if obs_arr.ndim == 2 else np.array([obs_arr], dtype=np.float64))
            b_raw = scen.get('boxes', None)
            if b_raw is not None and np.asarray(b_raw).size > 0:
                boxes_list.append(np.asarray(b_raw, dtype=np.float64).reshape(-1, 7))
            else:
                boxes_list.append(None)
            floor_z_list.append(scen.get('floor_z', None))

        self._wait_for_wrench_subscribers(active_slots)
        self.reset_robots_batch(active_slots, 0.0, 0.0, -1.0, 0.0)
        self.wait_for_sensors(active_slots, timeout=15.0)

        return self._run_parallel_loop(
            active_slots=active_slots,
            targets=targets,
            obstacles_list=obstacles_list,
            max_duration=max_duration,
            control_freq=control_freq,
            target_threshold=target_threshold,
            sensor_noise_std=sensor_noise_std,
            sensor_dropout_prob=sensor_dropout_prob,
            rng=rng,
            energy_weight=energy_weight,
            jerk_weight=jerk_weight,
            boxes_list=boxes_list,
            floor_z_list=floor_z_list,
            danger_zone_surf=danger_zone_surf,
            prox_scale=prox_scale,
            spl_weight=spl_weight,
            time_bonus_weight=time_bonus_weight,
            heading_weight=heading_weight,
        )
