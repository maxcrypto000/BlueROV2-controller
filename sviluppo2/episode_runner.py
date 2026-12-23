#!/usr/bin/env python3
"""
Single-arena closed-loop episode runner for BlueROV2 3D obstacle avoidance.

Runs a 10 Hz policy rollout using:
  - Gazebo hydrodynamic odometry (/odom)
  - Sensor-agnostic 3D synthetic perception (3x24 spherical grid + 8 nav features = 80 inputs)
  - Persistent ROS 2 /world/ocean/set_pose teleportation with zero-inertia braking reset
"""

import concurrent.futures
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import rclpy
from visualization_msgs.msg import Marker
try:
    from ros_gz_interfaces.msg import Entity as GzEntity
    from ros_gz_interfaces.srv import SetEntityPose
except ImportError:
    GzEntity = None
    SetEntityPose = None
from sviluppo2.motion_controller import MotionController
from sviluppo2.neural_network import NeuralNetwork
from sviluppo2.point_cloud import (
    DEFAULT_PILLAR_RADIUS,
    GimbalSonarSimulator,
    compute_synthetic_spherical_obs,
    point_to_boxes_surface_dist,
    quat_to_rot_matrix,
)
from sviluppo2.sensor_node import SensorNode


# ==============================================================================
# Gazebo Teleportation Helpers
# ==============================================================================

def teleport_model(name: str, x: float, y: float, z: float, yaw: float = 0.0) -> bool:
    """Teleports a single Gazebo model via CLI fallback (`ign service /world/ocean/set_pose`)."""
    qw = float(np.cos(yaw / 2.0))
    qz = float(np.sin(yaw / 2.0))
    req = (
        f'name: "{name}", '
        f'position: {{x: {x:.3f}, y: {y:.3f}, z: {z:.3f}}}, '
        f'orientation: {{x: 0.0, y: 0.0, z: {qz:.4f}, w: {qw:.4f}}}'
    )
    cmd = [
        'ign', 'service',
        '-s', '/world/ocean/set_pose',
        '--reqtype', 'ignition.msgs.Pose',
        '--reptype', 'ignition.msgs.Boolean',
        '--timeout', '2000',
        '--req', req,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2.5)
        return res.returncode == 0 and b'data: true' in res.stdout
    except Exception:
        return False


def teleport_models_batch(calls: List[Tuple[str, float, float, float, float]], max_workers: int = 8) -> bool:
    """Fallback: teleports multiple models concurrently via CLI subprocesses."""
    if not calls:
        return True
    workers = max(1, min(max_workers, len(calls)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda c: teleport_model(c[0], c[1], c[2], c[3], c[4]), calls))
    return all(results)


def teleport_models_vector(calls: List[Tuple[str, float, float, float, float]]) -> bool:
    """Fallback: teleports multiple models in one `/world/ocean/set_pose_vector` CLI call."""
    if not calls:
        return True
    if len(calls) == 1:
        return teleport_model(*calls[0])

    pose_entries = []
    for name, x, y, z, yaw in calls:
        qw = float(np.cos(yaw / 2.0))
        qz = float(np.sin(yaw / 2.0))
        pose_entries.append(
            f'pose: {{name: "{name}", '
            f'position: {{x: {x:.3f}, y: {y:.3f}, z: {z:.3f}}}, '
            f'orientation: {{x: 0.0, y: 0.0, z: {qz:.4f}, w: {qw:.4f}}}}}'
        )

    cmd = [
        'ign', 'service',
        '-s', '/world/ocean/set_pose_vector',
        '--reqtype', 'ignition.msgs.Pose_V',
        '--reptype', 'ignition.msgs.Boolean',
        '--timeout', '2000',
        '--req', ' '.join(pose_entries),
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2.5)
        if res.returncode == 0 and b'data: true' in res.stdout:
            return True
    except Exception:
        pass
    return teleport_models_batch(calls, max_workers=len(calls))


def teleport_via_ros_service(
    node,
    client,
    calls: List[Tuple[str, float, float, float, float]],
    timeout_sec: float = 1.5,
) -> bool:
    """
    Teleports models asynchronously through the persistent ROS 2 `/world/ocean/set_pose`
    service bridge (~10 ms for 4 drones, zero ephemeral subprocesses).
    Returns False if the bridge is unavailable or any request fails.
    """
    if not calls:
        return True
    if client is None or SetEntityPose is None or GzEntity is None:
        return False
    if not client.service_is_ready():
        if not client.wait_for_service(timeout_sec=0.25):
            return False

    futures = []
    for name, x, y, z, yaw in calls:
        req = SetEntityPose.Request()
        req.entity.name = str(name)
        req.entity.type = GzEntity.MODEL
        req.pose.position.x = float(x)
        req.pose.position.y = float(y)
        req.pose.position.z = float(z)
        req.pose.orientation.x = 0.0
        req.pose.orientation.y = 0.0
        req.pose.orientation.z = float(np.sin(yaw / 2.0))
        req.pose.orientation.w = float(np.cos(yaw / 2.0))
        futures.append(client.call_async(req))

    deadline = time.time() + float(timeout_sec)
    while time.time() < deadline and rclpy.ok():
        if all(f.done() for f in futures):
            break
        rclpy.spin_once(node, timeout_sec=0.005)

    if not all(f.done() for f in futures):
        return False

    for f in futures:
        try:
            resp = f.result()
            if resp is None or not bool(resp.success):
                return False
        except Exception:
            return False
    return True


def teleport_obstacles(
    obstacles: np.ndarray,
    max_pillars: int = 6,
    prefix: str = 'obstacle_pillar',
    origin: Tuple[float, float] = (0.0, 0.0),
    node=None,
    client=None,
) -> bool:
    """
    Moves visual obstacle pillars in Gazebo (used in GUI evaluation).
    Unused slots (< max_pillars) are hidden at z = -100 m.
    """
    obs_arr = np.asarray(obstacles, dtype=np.float64)
    n_active = len(obs_arr)
    total_slots = max(int(max_pillars), n_active)
    ax, ay = float(origin[0]), float(origin[1])
    calls: List[Tuple[str, float, float, float, float]] = []
    for i in range(total_slots):
        p_name = f'{prefix}_{i + 1}'
        if i < n_active:
            ox, oy, oz = ax + float(obs_arr[i][0]), ay + float(obs_arr[i][1]), float(obs_arr[i][2])
        else:
            ox, oy, oz = ax + 100.0, ay + 100.0, -100.0
        calls.append((p_name, ox, oy, oz, 0.0))

    if node is not None and client is not None:
        if teleport_via_ros_service(node, client, calls, timeout_sec=1.5):
            return True
    return teleport_models_vector(calls)


def teleport_boxes(
    boxes: Optional[np.ndarray],
    box_types: Optional[List[str]] = None,
    floor_z: Optional[float] = None,
    origin: Tuple[float, float] = (0.0, 0.0),
    node=None,
    client=None,
) -> bool:
    """
    Moves visual 3D OBB archetype models (`bar`, `overhang`, `sill`, `wall`)
    and optional `seafloor_plane` in Gazebo GUI.
    Unused archetype slots are hidden at z = -100 m.
    """
    ax, ay = float(origin[0]), float(origin[1])
    slot_pools = {
        'bar': [f'obstacle_box_bar_{i}' for i in range(1, 4)],
        'overhang': [f'obstacle_box_overhang_{i}' for i in range(1, 4)],
        'sill': [f'obstacle_box_sill_{i}' for i in range(1, 11)],
        'wall': [f'obstacle_box_wall_{i}' for i in range(1, 13)],
    }
    used_idx = {k: 0 for k in slot_pools}
    calls: List[Tuple[str, float, float, float, float]] = []

    if boxes is not None and len(boxes) > 0:
        box_arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
        types_list = list(box_types) if box_types else ['bar'] * len(box_arr)
        for b, btype in zip(box_arr, types_list):
            key = btype if btype in slot_pools else 'bar'
            pool = slot_pools[key]
            idx = used_idx[key]
            if idx < len(pool):
                calls.append((pool[idx], ax + float(b[0]), ay + float(b[1]), float(b[2]), float(b[6])))
                used_idx[key] += 1

    for key, pool in slot_pools.items():
        for idx in range(used_idx[key], len(pool)):
            calls.append((pool[idx], ax + 100.0, ay + 100.0, -100.0, 0.0))

    if floor_z is not None:
        calls.append(('seafloor_plane', ax, ay, float(floor_z), 0.0))
    else:
        calls.append(('seafloor_plane', ax, ay, -100.0, 0.0))

    if node is not None and client is not None:
        return teleport_via_ros_service(node, client, calls, timeout_sec=1.0)
    return teleport_models_vector(calls)


def compute_obstacle_surface_dists(
    pos_local: np.ndarray,
    pillars_local: Optional[np.ndarray],
    boxes_local: Optional[np.ndarray] = None,
    pillar_radius: float = DEFAULT_PILLAR_RADIUS,
) -> np.ndarray:
    """
    Returns surface-to-robot-center distances (m) for all vertical pillars (XY distance - r)
    concatenated with exact 3D surface distances for all oriented boxes (OBBs).
    """
    parts: List[np.ndarray] = []
    if pillars_local is not None:
        obs_arr = np.asarray(pillars_local, dtype=np.float64)
        if obs_arr.size > 0:
            obs_arr = obs_arr.reshape(-1, 3)
            p_dists = np.linalg.norm(pos_local[:2] - obs_arr[:, :2], axis=1) - float(pillar_radius)
            parts.append(p_dists)
    if boxes_local is not None:
        b_dists = point_to_boxes_surface_dist(pos_local, boxes_local)
        if b_dists.size > 0:
            parts.append(b_dists)
    if not parts:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(parts)


# ==============================================================================
# Shared Fitness Computation
# ==============================================================================

def compute_fitness_metrics(
    initial_dist: float,
    final_dist: float,
    reached_target: bool,
    steps_taken: int,
    max_steps: int,
    collision: bool = False,
    surface_breach: bool = False,
    total_energy: float = 0.0,
    accumulated_progress: Optional[float] = None,
    min_dist: Optional[float] = None,
    proximity_penalty: float = 0.0,
    total_jerk: float = 0.0,
    energy_weight: float = 0.005,
    jerk_weight: float = 0.0,
    path_length_m: Optional[float] = None,
    spl_weight: float = 0.0,
    time_bonus_weight: float = 100.0,
    heading_penalty: float = 0.0,
) -> Dict[str, Any]:
    """
    Computes scalar episode fitness and telemetry:
      F = progress_reward + target_bonus + time_bonus + spl_bonus
          - energy_weight * total_energy - jerk_weight * total_jerk
          + collision_penalty - proximity_penalty - heading_penalty
    """
    progress_reward = (
        accumulated_progress if accumulated_progress is not None else 150.0 * (initial_dist - final_dist)
    )
    safe_reached = bool(reached_target and not collision and not surface_breach)
    any_crash = bool(collision or surface_breach)

    target_bonus = 1000.0 if safe_reached else 0.0
    time_bonus = float(time_bonus_weight) * (1.0 - steps_taken / max_steps) if safe_reached else 0.0
    spl_bonus = (
        float(spl_weight) * (float(initial_dist) / max(float(path_length_m), float(initial_dist), 1e-6))
        if (safe_reached and float(spl_weight) > 0.0 and path_length_m is not None and float(initial_dist) > 1e-6)
        else 0.0
    )
    collision_penalty = -500.0 if any_crash else 0.0
    prox_penalty = -abs(float(proximity_penalty))
    head_penalty = -abs(float(heading_penalty))
    energy_penalty = -abs(float(energy_weight)) * float(total_energy)
    jerk_penalty = -abs(float(jerk_weight)) * float(total_jerk)

    total_fitness = float(
        progress_reward
        + target_bonus
        + time_bonus
        + spl_bonus
        + energy_penalty
        + jerk_penalty
        + collision_penalty
        + prox_penalty
        + head_penalty
    )

    return {
        'total_fitness': total_fitness,
        'progress_reward': float(progress_reward),
        'target_bonus': float(target_bonus),
        'time_bonus': float(time_bonus),
        'spl_bonus': float(spl_bonus),
        'path_length_m': float(path_length_m) if path_length_m is not None else 0.0,
        'collision_penalty': float(collision_penalty),
        'proximity_penalty': float(prox_penalty),
        'heading_penalty': float(head_penalty),
        'energy_penalty': float(energy_penalty),
        'jerk_penalty': float(jerk_penalty),
        'initial_dist': float(initial_dist),
        'min_dist': float(min_dist if min_dist is not None else final_dist),
        'final_dist': float(final_dist),
        'progress_m': float(initial_dist - final_dist),
        'reached_target': safe_reached,
        'collision': any_crash,
        'surface_breach': bool(surface_breach),
        'steps_taken': int(steps_taken),
        'max_steps': int(max_steps),
        'total_energy': float(total_energy),
        'total_jerk': float(total_jerk),
    }


# ==============================================================================
# Single-Arena Episode Runner
# ==============================================================================

class EpisodeRunner(SensorNode):
    """Executes single-arena 10 Hz closed-loop episodes (used for evaluation & benchmarking)."""

    def __init__(
        self,
        node_name: str = 'episode_runner',
        input_size: int = 80,
        hidden_size: int = 32,
        namespace: str = 'bluerov2',
        arena_origin: Tuple[float, float] = (0.0, 0.0),
        pillar_prefix: str = 'obstacle_pillar',
        teleport_gazebo_obstacles: bool = True,
        max_pillars: int = 6,
        gimbal_sonar: bool = False,
        gimbal_nod_deg: float = 35.0,
        gimbal_nod_freq: float = 0.5,
        gimbal_memory_sec: float = 3.5,
        gimbal_warmup_sec: float = 2.0,
    ):
        super().__init__(
            node_name=node_name,
            namespace=namespace,
            arena_origin=arena_origin,
        )
        self.pillar_prefix = pillar_prefix
        self.teleport_gazebo_obstacles = bool(teleport_gazebo_obstacles)
        self.max_pillars = max(1, int(max_pillars))
        self.gimbal_sonar = bool(gimbal_sonar)
        self.gimbal_nod_deg = float(gimbal_nod_deg)
        self.gimbal_nod_freq = float(gimbal_nod_freq)
        self.gimbal_memory_sec = float(gimbal_memory_sec)
        self.gimbal_warmup_sec = float(gimbal_warmup_sec)
        self.gimbal_sim = (
            GimbalSonarSimulator(
                nod_deg=self.gimbal_nod_deg,
                nod_freq=self.gimbal_nod_freq,
                memory_sec=self.gimbal_memory_sec,
                warmup_sec=self.gimbal_warmup_sec,
            )
            if self.gimbal_sonar
            else None
        )

        # Policy MLP: 80 inputs (72 spherical grid + 8 nav) -> 32 hidden -> 4 outputs
        self.nn = NeuralNetwork(input_size=input_size, hidden_size=hidden_size, output_size=4)
        self.motion = MotionController(node=self, namespace=self.namespace)

        # Default scenario geometry in local arena frame
        self.target_world = np.array([3.5, 1.5, -1.5], dtype=np.float64)
        self.obstacles_world = np.array(
            [
                [1.6, 0.0, -1.5],
                [0.0, 1.8, -1.5],
                [-1.6, 0.0, -1.5],
                [0.0, -1.8, -1.5],
                [1.8, 1.8, -1.5],
                [-1.8, -1.8, -1.5],
            ],
            dtype=np.float64,
        )
        self.boxes_world = np.empty((0, 7), dtype=np.float64)
        self.floor_z: Optional[float] = None

        # Target marker for RViz and persistent ROS 2 client for fast teleportation
        self.marker_pub = self.create_publisher(Marker, f'/{self.namespace}/target_marker', 10)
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
            f'=== [EpisodeRunner:{self.namespace}] 3D Synthetic Ready '
            f'({self.nn.input_size}->{self.nn.hidden_size}->4, teleport_obs={self.teleport_gazebo_obstacles}{gimbal_tag}) ==='
        )

    def get_synthetic_3d_observation(
        self,
        target_world: np.ndarray,
        obstacles_world: Optional[np.ndarray] = None,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
        boxes_world: Optional[np.ndarray] = None,
        floor_z: Optional[float] = None,
        sim_time_sec: float = 0.0,
    ) -> np.ndarray:
        """Builds the 80-dim observation: 72 spherical proximity cells + 8 nav features."""
        obs_arr = self.obstacles_world if obstacles_world is None else obstacles_world
        boxes_arr = self.boxes_world if boxes_world is None else boxes_world
        boxes_arg = boxes_arr if (boxes_arr is not None and len(boxes_arr) > 0) else None
        eff_floor = self.floor_z if floor_z is None else floor_z
        if self.gimbal_sim is not None:
            grid_72, _ = self.gimbal_sim.step_and_encode(
                t_sec=sim_time_sec,
                pos_local=self.pos_world,
                quat_world=self.quat_world,
                obstacles_local=obs_arr,
                boxes_local=boxes_arg,
                floor_z=eff_floor,
                range_max=self.default_range_max,
                noise_std=noise_std,
                dropout_prob=dropout_prob,
                rng=rng,
            )
        else:
            grid_72, _ = compute_synthetic_spherical_obs(
                pos_local=self.pos_world,
                quat_world=self.quat_world,
                obstacles_local=obs_arr,
                range_max=self.default_range_max,
                noise_std=noise_std,
                dropout_prob=dropout_prob,
                rng=rng,
                boxes_local=boxes_arg,
                floor_z=eff_floor,
            )
        nav_obs = self.get_nav_observation(target_world)
        return np.concatenate([grid_72, nav_obs]).astype(np.float64)

    def publish_target_marker(self):
        """Publishes a sphere marker at target_world for RViz visualization."""
        marker = Marker()
        marker.header.frame_id = 'world'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'navigation'
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(self.target_world[0])
        marker.pose.position.y = float(self.target_world[1])
        marker.pose.position.z = float(self.target_world[2])
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.8
        marker.scale.y = 0.8
        marker.scale.z = 0.8
        marker.color.a = 0.6
        marker.color.r = 1.0
        marker.color.g = 0.15
        marker.color.b = 0.15
        self.marker_pub.publish(marker)

    def reset_robot(self, x: float = 0.0, y: float = 0.0, z: float = -1.0, yaw: float = 0.0):
        """
        Brakes residual inertia, stops thrusters cleanly (no queue spam), teleports the ROV,
        and waits until odometry confirms settled pose and cleared finite-difference velocity spike.
        """
        target_xy = np.array([x, y], dtype=np.float64)
        wx = float(self.arena_origin[0] + x)
        wy = float(self.arena_origin[1] + y)

        def is_vel_settled() -> bool:
            return (
                np.linalg.norm(self.linear_vel_body[:2]) < 0.12
                and abs(self.linear_vel_body[2]) < 0.20
                and abs(self.angular_vel_z) < 0.15
            )

        def is_pose_and_vel_settled() -> bool:
            return (
                self.has_odom
                and np.linalg.norm(self.pos_world[:2] - target_xy) < 0.20
                and abs(self.pos_world[2] - z) < 0.15
                and is_vel_settled()
            )

        # Phase 1: Proportional counter-thrust braking (throttled to ~30 Hz)
        if self.has_odom and not is_vel_settled():
            brake_deadline = time.time() + 0.45
            last_cmd_t = 0.0
            while time.time() < brake_deadline and rclpy.ok():
                if is_vel_settled():
                    break
                now_t = time.time()
                if now_t - last_cmd_t >= 0.03:
                    v = self.linear_vel_body
                    wz = self.angular_vel_z
                    self.motion.send_cmd(
                        float(np.clip(-0.8 * v[0], -1.0, 1.0)),
                        float(np.clip(-0.8 * v[1], -1.0, 1.0)),
                        float(np.clip(-0.8 * v[2], -1.0, 1.0)),
                        float(np.clip(-0.7 * wz, -1.0, 1.0)),
                    )
                    last_cmd_t = now_t
                rclpy.spin_once(self, timeout_sec=0.005)

        # Send stop ONCE before teleport so thruster_manager is not flooded
        self.motion.stop()
        stop_deadline = time.time() + 0.05
        while time.time() < stop_deadline and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.005)

        # Phase 2 & 3: Teleport via ROS 2 service (fallback to CLI) and wait for clean /odom
        for _ in range(3):
            call = [(self.namespace, wx, wy, z, yaw)]
            if not teleport_via_ros_service(self, self.set_pose_client, call, timeout_sec=1.5):
                teleport_model(self.namespace, wx, wy, z, yaw)
            self.reset_buffers()
            self.has_odom = False

            deadline = time.time() + 0.8
            while time.time() < deadline and rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.005)
                if is_pose_and_vel_settled():
                    return

        # Fallback state reset if odometry was delayed
        self.pos_world = np.array([x, y, z], dtype=np.float64)
        self.linear_vel_body = np.zeros(3, dtype=np.float64)
        self.angular_vel_z = 0.0

    def run_episode(
        self,
        weights: Optional[np.ndarray] = None,
        target_pos: Optional[np.ndarray] = None,
        obstacle_positions: Optional[Union[np.ndarray, List]] = None,
        max_duration: float = 25.0,
        control_freq: float = 10.0,
        target_threshold: float = 0.55,
        verbose: bool = True,
        sensor_noise_std: float = 0.0,
        sensor_dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
        energy_weight: float = 0.005,
        jerk_weight: float = 0.0,
        box_obstacles: Optional[Union[np.ndarray, List]] = None,
        box_types: Optional[List[str]] = None,
        floor_z: Optional[float] = None,
        danger_zone_surf: float = 0.65,
        prox_scale: float = 1.0,
        spl_weight: float = 0.0,
        time_bonus_weight: float = 100.0,
        heading_weight: float = 0.0,
    ) -> Dict[str, Any]:
        """Runs a 10 Hz closed-loop episode towards target_pos avoiding pillars and optional 3D boxes."""
        if weights is not None:
            self.nn.set_weights_flat(weights)

        if target_pos is not None:
            self.target_world = np.asarray(target_pos, dtype=np.float64)

        origin_xy = (float(self.arena_origin[0]), float(self.arena_origin[1]))
        if obstacle_positions is not None:
            obs_arr = np.asarray(obstacle_positions, dtype=np.float64)
            if obs_arr.size == 0:
                self.obstacles_world = np.empty((0, 3), dtype=np.float64)
            else:
                self.obstacles_world = obs_arr if obs_arr.ndim == 2 else np.array([obs_arr], dtype=np.float64)
            if self.teleport_gazebo_obstacles:
                teleport_obstacles(
                    self.obstacles_world,
                    max_pillars=max(self.max_pillars, len(self.obstacles_world)),
                    prefix=self.pillar_prefix,
                    origin=origin_xy,
                    node=self,
                    client=self.set_pose_client,
                )

        if box_obstacles is not None:
            b_arr = np.asarray(box_obstacles, dtype=np.float64)
            self.boxes_world = b_arr.reshape(-1, 7) if b_arr.size > 0 else np.empty((0, 7), dtype=np.float64)
        else:
            self.boxes_world = np.empty((0, 7), dtype=np.float64)
        self.floor_z = float(floor_z) if floor_z is not None else None

        if self.teleport_gazebo_obstacles and self.namespace == 'bluerov2':
            if len(self.boxes_world) > 0 or self.floor_z is not None:
                teleport_boxes(
                    self.boxes_world,
                    box_types=box_types,
                    floor_z=self.floor_z,
                    origin=origin_xy,
                    node=self,
                    client=self.set_pose_client,
                )

        # Move visual-only Gazebo target sphere (if spawned in GUI mode)
        if self.teleport_gazebo_obstacles and self.namespace == 'bluerov2':
            tx = origin_xy[0] + float(self.target_world[0])
            ty = origin_xy[1] + float(self.target_world[1])
            tz = float(self.target_world[2])
            teleport_via_ros_service(self, self.set_pose_client, [('target_marker', tx, ty, tz, 0.0)], timeout_sec=0.5)

        # Wait for DDS discovery with thruster_manager before first episode
        if self.motion.wrench_pub.get_subscription_count() == 0:
            disc_deadline = time.time() + 3.0
            while time.time() < disc_deadline and rclpy.ok():
                if self.motion.wrench_pub.get_subscription_count() > 0:
                    break
                rclpy.spin_once(self, timeout_sec=0.02)

        # Reset robot and wait for live odometry
        self.reset_robot(0.0, 0.0, -1.0, 0.0)
        while rclpy.ok() and not self.has_odom:
            rclpy.spin_once(self, timeout_sec=0.05)

        if np.linalg.norm(self.pos_world[:2]) > 0.8:
            self.pos_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        if self.gimbal_sim is not None:
            self.gimbal_sim.reset(
                pos_local=self.pos_world,
                quat_world=self.quat_world,
                obstacles_local=self.obstacles_world,
                boxes_local=self.boxes_world if len(self.boxes_world) > 0 else None,
                floor_z=self.floor_z,
                range_max=self.default_range_max,
                noise_std=sensor_noise_std,
                dropout_prob=sensor_dropout_prob,
                rng=rng,
            )

        initial_dist = float(np.linalg.norm(self.target_world - self.pos_world))
        prev_dist = initial_dist
        min_dist = initial_dist
        prev_pos = self.pos_world.copy()
        path_length_m = 0.0
        accumulated_progress = 0.0
        accumulated_proximity_penalty = 0.0
        accumulated_heading_penalty = 0.0
        heading_weight = float(heading_weight)

        # Obstacle, surface & optional seafloor safety boundaries
        # Unified surface clearance: ROV hull half-size = 0.24 m, repulsive cushion = danger_zone_surf
        danger_zone_surf = float(danger_zone_surf)
        prox_scale = float(prox_scale)
        hard_collision_surf = 0.24
        surface_warning_z = -0.25
        surface_breach_z = -0.05
        floor_warning_z = (self.floor_z + 0.25) if self.floor_z is not None else None
        floor_breach_z = (self.floor_z + 0.05) if self.floor_z is not None else None
        prev_surf_dists = compute_obstacle_surface_dists(self.pos_world, self.obstacles_world, self.boxes_world)

        dt = 1.0 / control_freq
        max_steps = int(max_duration * control_freq)
        total_energy = 0.0
        total_jerk = 0.0
        prev_cmd: Optional[Tuple[float, float, float, float]] = None
        step = 0
        reached_target = False
        collision_occurred = False
        surface_breach_occurred = False
        trajectory = []
        commands = []

        # Simulation clock synchronization (wait briefly for DDS /clock discovery on first episode)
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

        if verbose:
            self.get_logger().info(
                f'>>> STARTING EPISODE: Target=[{self.target_world[0]:.2f}, {self.target_world[1]:.2f}, {self.target_world[2]:.2f}], Initial Dist={initial_dist:.2f}m'
            )

        self.publish_target_marker()

        while step < max_steps and rclpy.ok():
            step_wall_start = time.time()
            if has_sim_clock:
                step_sim_target = clock.now().nanoseconds + int(dt * 1e9)

            # Drain queued odom packets so observation uses the freshest state
            rclpy.spin_once(self, timeout_sec=0.002)
            for _ in range(10):
                rclpy.spin_once(self, timeout_sec=0.0)

            curr_dist = float(np.linalg.norm(self.target_world - self.pos_world))
            path_length_m += float(np.linalg.norm(self.pos_world - prev_pos))
            prev_pos = self.pos_world.copy()
            accumulated_progress += 150.0 * (prev_dist - curr_dist)
            prev_dist = curr_dist
            if curr_dist < min_dist:
                min_dist = curr_dist

            # 1. Target arrival check
            if curr_dist < target_threshold:
                reached_target = True
                if verbose:
                    self.get_logger().info(f'[EARLY EXIT] Target Reached at step {step}! Dist: {curr_dist:.2f}m')
                break

            # 2. Nearest-obstacle repulsive potential field (unified across pillars & 3D boxes)
            surf_dists = compute_obstacle_surface_dists(self.pos_world, self.obstacles_world, self.boxes_world)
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
                accumulated_proximity_penalty += prox_scale * 10.0 * (penetration ** 2)
                if prev_surf_dists.size == surf_dists.size and nearest_idx >= 0:
                    step_obs_closing = float(prev_surf_dists[nearest_idx] - nearest_surf)
                    if step_obs_closing > 0.0:
                        accumulated_proximity_penalty += prox_scale * 50.0 * step_obs_closing
            prev_surf_dists = surf_dists.copy()

            # 3. Soft surface/seafloor warnings & hard boundary breaches
            if self.pos_world[2] > surface_warning_z and curr_dist > 0.60:
                surface_penetration = min(
                    1.0,
                    max(0.0, (self.pos_world[2] - surface_warning_z) / (surface_breach_z - surface_warning_z)),
                )
                accumulated_proximity_penalty += 15.0 * (surface_penetration ** 2)

            if self.pos_world[2] >= surface_breach_z:
                collision_occurred = True
                surface_breach_occurred = True
                if verbose:
                    self.get_logger().warn(
                        f'[SURFACE BREACH] Step {step} (Z={self.pos_world[2]:.2f}m >= {surface_breach_z:.2f}m)'
                    )
                break

            if floor_warning_z is not None and floor_breach_z is not None:
                if self.pos_world[2] < floor_warning_z and curr_dist > 0.60:
                    floor_penetration = min(
                        1.0,
                        max(0.0, (floor_warning_z - self.pos_world[2]) / (floor_warning_z - floor_breach_z)),
                    )
                    accumulated_proximity_penalty += 15.0 * (floor_penetration ** 2)
                if self.pos_world[2] <= floor_breach_z:
                    collision_occurred = True
                    if verbose:
                        self.get_logger().warn(
                            f'[FLOOR BREACH] Step {step} (Z={self.pos_world[2]:.2f}m <= {floor_breach_z:.2f}m)'
                        )
                    break

            # 4. Geometric hull-obstacle collision (pillars & 3D boxes)
            if nearest_surf < hard_collision_surf:
                collision_occurred = True
                if verbose:
                    n_p = len(self.obstacles_world)
                    obs_tag = f'pillar #{nearest_idx + 1}' if nearest_idx < n_p else f'box3D #{nearest_idx - n_p + 1}'
                    self.get_logger().warn(
                        f'[COLLISION] Hit {obs_tag} at step {step} (SurfClr={nearest_surf:.2f}m)'
                    )
                break

            # 5. Perception, MLP inference, and thruster actuation
            obs = self.get_synthetic_3d_observation(
                self.target_world,
                self.obstacles_world,
                noise_std=sensor_noise_std,
                dropout_prob=sensor_dropout_prob,
                rng=rng,
                boxes_world=self.boxes_world,
                floor_z=self.floor_z,
                sim_time_sec=step * dt,
            )
            if heading_weight > 0.0:
                d_xy = self.target_world[:2] - self.pos_world[:2]
                d_xy_norm = float(np.linalg.norm(d_xy))
                if d_xy_norm > 0.80:
                    R_h = quat_to_rot_matrix(
                        float(self.quat_world[0]), float(self.quat_world[1]),
                        float(self.quat_world[2]), float(self.quat_world[3]),
                    )
                    fwd_xy = R_h[:2, 0]
                    fwd_norm = float(np.linalg.norm(fwd_xy))
                    if fwd_norm > 1e-6:
                        cos_align = float(np.clip(np.dot(fwd_xy / fwd_norm, d_xy / d_xy_norm), -1.0, 1.0))
                        accumulated_heading_penalty += heading_weight * (1.0 - cos_align)

            actions = self.nn.forward(obs)
            surge, sway, heave, yaw = float(actions[0]), float(actions[1]), float(actions[2]), float(actions[3])
            self.motion.send_cmd(surge, sway, heave, yaw)
            total_energy += float(surge**2 + sway**2 + heave**2 + yaw**2)
            if prev_cmd is not None:
                total_jerk += float(
                    (surge - prev_cmd[0]) ** 2
                    + (sway - prev_cmd[1]) ** 2
                    + (heave - prev_cmd[2]) ** 2
                    + (yaw - prev_cmd[3]) ** 2
                )
            prev_cmd = (surge, sway, heave, yaw)

            trajectory.append([
                step * dt,
                float(self.pos_world[0]),
                float(self.pos_world[1]),
                float(self.pos_world[2]),
                float(curr_dist),
            ])
            commands.append([surge, sway, heave, yaw])

            if verbose and (step % int(control_freq) == 0):
                self.publish_target_marker()
                elapsed_sim = (clock.now().nanoseconds - sim_start_ns) * 1e-9 if has_sim_clock else (step * dt)
                self.get_logger().info(
                    f't={elapsed_sim:4.1f}s | Step {step:2d}/{max_steps} | '
                    f'Dist: {curr_dist:4.2f}m | MinDist: {min_dist:4.2f}m | '
                    f'NearestObsClr: {nearest_surf:4.2f}m (#{nearest_idx + 1}) | '
                    f'Reward: {accumulated_progress:+.1f} | ProxPen: {-accumulated_proximity_penalty:.1f} | '
                    f'Cmd: [{surge:+.2f}, {sway:+.2f}, {heave:+.2f}, {yaw:+.2f}]'
                )

            step += 1

            # Advance exactly one simulation step dt
            if has_sim_clock:
                safety_deadline = time.time() + 2.0
                while rclpy.ok() and clock.now().nanoseconds < step_sim_target and time.time() < safety_deadline:
                    rclpy.spin_once(self, timeout_sec=0.001)
            else:
                time.sleep(max(0.0, dt - (time.time() - step_wall_start)))

        self.motion.stop()
        final_dist = float(np.linalg.norm(self.target_world - self.pos_world))
        wall_elapsed = time.time() - wall_start
        sim_elapsed = step * dt
        speedup = sim_elapsed / wall_elapsed if wall_elapsed > 0 else 1.0

        if verbose:
            self.get_logger().info(
                f'<<< EPISODE COMPLETE: {step} steps ({sim_elapsed:.1f}s sim) in {wall_elapsed:.2f}s real ({speedup:.1f}x)'
            )

        fitness_dict = compute_fitness_metrics(
            initial_dist=initial_dist,
            final_dist=final_dist,
            reached_target=reached_target,
            steps_taken=step,
            max_steps=max_steps,
            collision=collision_occurred,
            surface_breach=surface_breach_occurred,
            total_energy=total_energy,
            accumulated_progress=accumulated_progress,
            min_dist=min_dist,
            proximity_penalty=accumulated_proximity_penalty,
            total_jerk=total_jerk,
            energy_weight=energy_weight,
            jerk_weight=jerk_weight,
            path_length_m=path_length_m,
            spl_weight=spl_weight,
            time_bonus_weight=time_bonus_weight,
            heading_penalty=accumulated_heading_penalty,
        )
        fitness_dict['trajectory'] = np.array(trajectory)
        fitness_dict['commands'] = np.array(commands)
        fitness_dict['obstacles_world'] = self.obstacles_world.copy()
        fitness_dict['boxes_world'] = self.boxes_world.copy()
        fitness_dict['floor_z'] = self.floor_z
        return fitness_dict


def main():
    rclpy.init()
    runner = EpisodeRunner()
    try:
        res = runner.run_episode(verbose=True)
        print('Episode Result:', res)
    finally:
        runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
