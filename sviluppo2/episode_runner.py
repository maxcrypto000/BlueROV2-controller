#!/usr/bin/env python3
"""
Target-Only Closed-Loop Episode Rollout Runner for BlueROV2.
Minimal Viable Navigation Architecture:
- Goal: Navigate to a 3D target coordinate in open water.
- No obstacle pillars (zero contact collision crashes).
- No arena walls / bounds penalties (free 3D water).
- Pure distance progress reward + target bonus.
- Instant BlueROV2 reset (<10ms).
"""

import concurrent.futures
import time
import subprocess
from typing import Dict, Any, Optional, Union, List, Tuple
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
from sviluppo2.point_cloud import compute_synthetic_spherical_obs
from sviluppo2.sensor_node import SensorNode


def teleport_model(name: str, x: float, y: float, z: float, yaw: float = 0.0) -> bool:
    """
    Instantly teleports any model (bluerov2, obstacle_pillar, target_marker) in Gazebo Fortress (<5ms).
    """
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
        '--req', req
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2.5)
        return res.returncode == 0 and b'data: true' in res.stdout
    except Exception:
        return False


def teleport_models_batch(calls: List[Tuple[str, float, float, float, float]], max_workers: int = 8) -> bool:
    """
    Executes multiple Gazebo set_pose calls concurrently via ThreadPoolExecutor.
    Each tuple is (model_name, x, y, z, yaw).
    """
    if not calls:
        return True
    workers = max(1, min(max_workers, len(calls)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda c: teleport_model(c[0], c[1], c[2], c[3], c[4]), calls))
    return all(results)


def teleport_models_vector(calls: List[Tuple[str, float, float, float, float]]) -> bool:
    """
    Teleports multiple models in a single Gazebo /world/ocean/set_pose_vector call (ignition.msgs.Pose_V),
    avoiding per-model subprocess overhead. Falls back to teleport_models_batch on error.
    Each tuple is (model_name, x, y, z, yaw).
    """
    if not calls:
        return True
    if len(calls) == 1:
        c = calls[0]
        return teleport_model(c[0], c[1], c[2], c[3], c[4])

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
    Teleports one or more Gazebo models asynchronously over a persistent ROS 2
    /world/ocean/set_pose service bridge (zero ephemeral `ign service` subprocesses).
    Returns False if the service is unavailable or any request fails/times out.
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


def teleport_bluerov2(x: float = 0.0, y: float = 0.0, z: float = -1.0, yaw: float = 0.0, name: str = "bluerov2") -> bool:
    return teleport_model(name, x, y, z, yaw)


def teleport_obstacle(x: float, y: float, z: float = -1.5, name: str = "obstacle_pillar_1") -> bool:
    teleport_model("obstacle_pillar", x, y, z)
    return teleport_model(name, x, y, z)


def teleport_obstacles(
    obstacles: np.ndarray,
    max_pillars: int = 6,
    prefix: str = "obstacle_pillar",
    origin: Tuple[float, float] = (0.0, 0.0),
) -> bool:
    """
    Instantly teleports active obstacle pillars in Gazebo Fortress in parallel.
    Unused pillars (if len(obstacles) < max_pillars) are hidden far away at z = -100m.
    """
    obs_arr = np.asarray(obstacles, dtype=np.float64)
    n_active = len(obs_arr)
    ax, ay = float(origin[0]), float(origin[1])
    calls: List[Tuple[str, float, float, float, float]] = []
    for i in range(max_pillars):
        p_name = f"{prefix}_{i+1}"
        if i < n_active:
            ox, oy, oz = ax + float(obs_arr[i][0]), ay + float(obs_arr[i][1]), float(obs_arr[i][2])
        else:
            # Hide unused pillar deep in the abyss (zero sonar reflection, zero collision)
            ox, oy, oz = ax + 100.0, ay + 100.0, -100.0
        calls.append((p_name, ox, oy, oz, 0.0))
        if i == 0 and prefix == "obstacle_pillar":
            calls.append(("obstacle_pillar", ox, oy, oz, 0.0))
    return teleport_models_batch(calls)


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
) -> Dict[str, Any]:
    """
    Computes scalar fitness and telemetry dictionary for target navigation with obstacle avoidance:
    F = Progress_Reward + Target_Bonus + Time_Bonus - Energy_Penalty + Collision_Penalty - Proximity_Penalty
    """
    if accumulated_progress is not None:
        progress_reward = accumulated_progress
    else:
        progress_reward = 150.0 * (initial_dist - final_dist)

    safe_reached = bool(reached_target and not collision and not surface_breach)
    any_crash = bool(collision or surface_breach)

    target_bonus = 1000.0 if safe_reached else 0.0
    time_bonus = 100.0 * (1.0 - steps_taken / max_steps) if safe_reached else 0.0
    collision_penalty = -500.0 if any_crash else 0.0
    prox_penalty = -abs(float(proximity_penalty))
    energy_penalty = -0.005 * total_energy

    total_fitness = float(
        progress_reward + target_bonus + time_bonus + energy_penalty + collision_penalty + prox_penalty
    )

    return {
        'total_fitness': total_fitness,
        'progress_reward': float(progress_reward),
        'target_bonus': float(target_bonus),
        'time_bonus': float(time_bonus),
        'collision_penalty': float(collision_penalty),
        'proximity_penalty': float(prox_penalty),
        'energy_penalty': float(energy_penalty),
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
    }


def teleport_target(x: float, y: float, z: float) -> bool:
    # Target is purely numerical waypoint coordinates (no physical/visual entity in Gazebo)
    return True


class EpisodeRunner(SensorNode):
    """
    Executes closed-loop evaluation episodes for target navigation.
    """

    def __init__(
        self,
        node_name: str = 'episode_runner',
        input_size: int = 80,
        hidden_size: int = 32,
        namespace: str = 'bluerov2',
        arena_origin: Tuple[float, float] = (0.0, 0.0),
        pillar_prefix: str = 'obstacle_pillar',
        subscribe_camera: bool = True,
        use_synthetic_perception: Optional[bool] = None,
        teleport_gazebo_obstacles: bool = True,
    ):
        resolved_synthetic = (input_size == 80) if use_synthetic_perception is None else bool(use_synthetic_perception)
        super().__init__(
            node_name=node_name,
            namespace=namespace,
            arena_origin=arena_origin,
            subscribe_camera=subscribe_camera,
            subscribe_sonar=(not resolved_synthetic),
        )
        self.pillar_prefix = pillar_prefix
        self.use_synthetic_perception = resolved_synthetic
        self.teleport_gazebo_obstacles = bool(teleport_gazebo_obstacles)

        # Policy MLP: 80 inputs (3x24 Spherical Grid + Target unit versor 3 + Distance 1 + Kinematics 4) -> 32 hidden -> 4 outputs
        self.nn = NeuralNetwork(input_size=input_size, hidden_size=hidden_size, output_size=4)

        # 4-DOF motion controller with feedforward trim
        self.motion = MotionController(node=self, namespace=self.namespace)

        # Default target position in open water [X, Y, Z]
        self.target_world = np.array([3.5, 1.5, -1.5], dtype=np.float64)

        # Default 3D Obstacle positions (up to 6 pillars, center Z=-1.5m, height=5.0m)
        self.obstacles_world = np.array([
            [1.6, 0.0, -1.5],
            [0.0, 1.8, -1.5],
            [-1.6, 0.0, -1.5],
            [0.0, -1.8, -1.5],
            [1.8, 1.8, -1.5],
            [-1.8, -1.8, -1.5]
        ], dtype=np.float64)
        self.obstacle_world = self.obstacles_world[0]

        # 3D Target Marker publisher for RViz visualization
        self.marker_pub = self.create_publisher(Marker, f'/{self.namespace}/target_marker', 10)

        # Persistent ROS 2 service client for zero-subprocess Gazebo teleportation
        self.set_pose_client = (
            self.create_client(SetEntityPose, '/world/ocean/set_pose')
            if SetEntityPose is not None
            else None
        )

        mode_label = '3D Synthetic' if self.use_synthetic_perception else 'Sonar'
        self.get_logger().info(
            f'=== [EpisodeRunner:{self.namespace}] {mode_label} Navigation & Obstacle Avoidance Ready '
            f'({self.nn.input_size} in, {self.nn.hidden_size} hidden, teleport_obs={self.teleport_gazebo_obstacles}) ==='
        )

    def get_synthetic_3d_observation(
        self,
        target_world: np.ndarray,
        obstacles_world: Optional[np.ndarray] = None,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
    ) -> np.ndarray:
        """
        Builds the 80-dimensional 3D synthetic observation vector:
        - 72 Spherical Grid features (3 elevation bands x 24 azimuth sectors)
        - 8 Navigation features from get_nav_observation
        """
        obs_arr = self.obstacles_world if obstacles_world is None else obstacles_world
        grid_72, _ = compute_synthetic_spherical_obs(
            pos_local=self.pos_world,
            quat_world=self.quat_world,
            obstacles_local=obs_arr,
            range_max=self.default_range_max,
            noise_std=noise_std,
            dropout_prob=dropout_prob,
            rng=rng,
        )
        nav_obs = self.get_nav_observation(target_world)
        return np.concatenate([grid_72, nav_obs]).astype(np.float64)

    def publish_target_marker(self):
        """
        Publishes a 3D sphere marker at target position for RViz visualization.
        """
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
        marker.scale.x = 0.8  # Diameter = 2 * 0.40m threshold
        marker.scale.y = 0.8
        marker.scale.z = 0.8
        marker.color.a = 0.6
        marker.color.r = 1.0
        marker.color.g = 0.15
        marker.color.b = 0.15
        self.marker_pub.publish(marker)

    def reset_robot(self, x: float = 0.0, y: float = 0.0, z: float = -1.0, yaw: float = 0.0):
        """
        Damps residual linear/angular inertia, stops thrusters, teleports BlueROV2,
        and flushes the Gazebo OdometryPublisher finite-difference velocity spike
        so every episode starts cleanly from rest at [x, y, z, yaw].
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

        # Phase 1: Brief proportional counter-thrust damping before teleport (throttled to ~30 Hz, no queue spam)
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

        # Send stop ONCE before teleport and let thruster_manager apply it (no FIFO queue spam)
        self.motion.stop()
        stop_deadline = time.time() + 0.05
        while time.time() < stop_deadline and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.005)

        # Phase 2 & 3: Teleport via persistent ROS 2 service (fallback to ign CLI) and flush odom spike
        for _ in range(3):
            call = [(self.namespace, wx, wy, z, yaw)]
            if not teleport_via_ros_service(self, self.set_pose_client, call, timeout_sec=1.5):
                teleport_bluerov2(wx, wy, z, yaw, name=self.namespace)
            self.reset_buffers()
            self.has_odom = False

            deadline = time.time() + 0.8
            while time.time() < deadline and rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.005)
                if is_pose_and_vel_settled():
                    return

        # Ensure memory state is consistent even if odom packet is delayed
        self.pos_world = np.array([x, y, z], dtype=np.float64)
        self.linear_vel_body = np.zeros(3, dtype=np.float64)
        self.angular_vel_z = 0.0

    def compute_fitness(
        self,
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
    ) -> Dict[str, Any]:
        """
        Computes scalar fitness for target navigation with obstacle avoidance.
        Delegates to shared compute_fitness_metrics helper.
        """
        return compute_fitness_metrics(
            initial_dist=initial_dist,
            final_dist=final_dist,
            reached_target=reached_target,
            steps_taken=steps_taken,
            max_steps=max_steps,
            collision=collision,
            surface_breach=surface_breach,
            total_energy=total_energy,
            accumulated_progress=accumulated_progress,
            min_dist=min_dist,
            proximity_penalty=proximity_penalty,
        )

    def run_episode(
        self,
        weights: Optional[np.ndarray] = None,
        target_pos: Optional[np.ndarray] = None,
        obstacle_pos: Optional[np.ndarray] = None,
        obstacle_positions: Optional[Union[np.ndarray, List]] = None,
        max_duration: float = 25.0,
        control_freq: float = 10.0,
        target_threshold: float = 0.55,
        verbose: bool = True,
        sensor_noise_std: float = 0.0,
        sensor_dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Runs a 10 Hz closed-loop rollout towards target_pos with multi-obstacle avoidance.
        """
        if weights is not None:
            self.nn.set_weights_flat(weights)

        if target_pos is not None:
            self.target_world = np.asarray(target_pos, dtype=np.float64)
            teleport_target(self.target_world[0], self.target_world[1], self.target_world[2])

        origin_xy = (float(self.arena_origin[0]), float(self.arena_origin[1]))
        if obstacle_positions is not None:
            self.obstacles_world = np.asarray(obstacle_positions, dtype=np.float64)
            if self.teleport_gazebo_obstacles:
                teleport_obstacles(self.obstacles_world, prefix=self.pillar_prefix, origin=origin_xy)
            self.obstacle_world = self.obstacles_world[0]
        elif obstacle_pos is not None:
            obs_in = np.asarray(obstacle_pos, dtype=np.float64)
            if obs_in.ndim == 2:
                self.obstacles_world = obs_in
            else:
                self.obstacles_world = np.array([obs_in], dtype=np.float64)
            if self.teleport_gazebo_obstacles:
                teleport_obstacles(self.obstacles_world, prefix=self.pillar_prefix, origin=origin_xy)
            self.obstacle_world = self.obstacles_world[0]

        # 0. Ensure DDS discovery with thruster_manager is complete before first episode
        if self.motion.wrench_pub.get_subscription_count() == 0:
            disc_deadline = time.time() + 3.0
            while time.time() < disc_deadline and rclpy.ok():
                if self.motion.wrench_pub.get_subscription_count() > 0:
                    break
                rclpy.spin_once(self, timeout_sec=0.02)

        # 1. Reset robot to start position
        self.reset_robot(0.0, 0.0, -1.0, 0.0)

        # 2. Ensure initial sensor streams are alive
        need_sonar = (not self.use_synthetic_perception) and (self.nn.input_size != 8)
        while rclpy.ok() and not (self.has_odom and (self.has_sonar or not need_sonar)):
            rclpy.spin_once(self, timeout_sec=0.05)

        # Strictly enforce that initial distance is measured from origin [0, 0, -1]
        if np.linalg.norm(self.pos_world[:2] - np.array([0.0, 0.0])) > 0.8:
            self.pos_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        initial_dist = float(np.linalg.norm(self.target_world - self.pos_world))
        prev_dist = initial_dist
        min_dist = initial_dist
        accumulated_progress = 0.0
        accumulated_proximity_penalty = 0.0

        # Safety & danger boundaries around obstacle pillars (Nearest-Obstacle)
        # Pillar radius = 0.30m, ROV hull half-size ~ 0.24m -> Physical hull touch at 0.54m center-to-center
        danger_zone_radius = 0.95     # Outer boundary of repulsive potential field (meters)
        hard_collision_radius = 0.54  # Hard crash boundary (real hull contact)
        prev_pillar_dists = np.linalg.norm(self.pos_world[:2] - self.obstacles_world[:, :2], axis=1)

        # Water surface safety boundaries (Z axis, underwater is Z < 0)
        surface_warning_z = -0.25     # Below this, no surface penalty
        surface_breach_z = -0.05      # At or above this, hard failure (breach / cavitation)
        surface_breach_occurred = False

        dt = 1.0 / control_freq
        max_steps = int(max_duration * control_freq)
        total_energy = 0.0
        step = 0
        reached_target = False
        collision_occurred = False
        trajectory = []
        commands = []

        # Simulation clock synchronization (unthrottled headless execution)
        clock = self.get_clock()
        use_sim = self.get_parameter('use_sim_time').get_parameter_value().bool_value
        rclpy.spin_once(self, timeout_sec=0.005)
        has_sim_clock = use_sim and (clock.now().nanoseconds > 0)
        sim_start_ns = clock.now().nanoseconds if has_sim_clock else 0
        wall_start = time.time()

        if verbose:
            self.get_logger().info(
                f'>>> STARTING EPISODE: Target=[{self.target_world[0]:.2f}, {self.target_world[1]:.2f}, {self.target_world[2]:.2f}], Initial Dist={initial_dist:.2f}m'
            )

        self.publish_target_marker()

        # 3. Main 10 Hz Control Loop (Simulation Clock Synchronized)
        while step < max_steps and rclpy.ok():
            step_wall_start = time.time()
            if has_sim_clock:
                step_sim_target = clock.now().nanoseconds + int(dt * 1e9)

            # Drain queued sensor packets so observation uses the freshest odom state
            rclpy.spin_once(self, timeout_sec=0.002)
            for _ in range(10):
                rclpy.spin_once(self, timeout_sec=0.0)

            curr_dist = float(np.linalg.norm(self.target_world - self.pos_world))

            # Step-by-step progress tracking: 150 * (prev_dist - curr_dist)
            step_progress = prev_dist - curr_dist
            accumulated_progress += 150.0 * step_progress
            prev_dist = curr_dist
            if curr_dist < min_dist:
                min_dist = curr_dist

            # Early exit: Target reached! (checked first so target proximity is never penalized)
            if curr_dist < target_threshold:
                reached_target = True
                if verbose:
                    self.get_logger().info(f'[EARLY EXIT] Target Reached at step {step}! Dist: {curr_dist:.2f}m')
                break

            # Continuous Repulsive Potential Field (Nearest-Obstacle calculation)
            pillar_dists = np.linalg.norm(self.pos_world[:2] - self.obstacles_world[:, :2], axis=1)
            nearest_idx = int(np.argmin(pillar_dists))
            pillar_dist = float(pillar_dists[nearest_idx])

            if pillar_dist < danger_zone_radius and curr_dist > 0.60:
                # 1. Static penetration penalty: quadratic scale from 0.0 at danger_zone_radius (0.70m) to 1.0 at collision (0.30m)
                penetration = min(1.0, max(0.0, (danger_zone_radius - pillar_dist) / (danger_zone_radius - hard_collision_radius)))
                accumulated_proximity_penalty += 10.0 * (penetration ** 2)

                # 2. Dynamic approach penalty: penalizes actively closing the distance to the nearest obstacle
                step_obs_closing = prev_pillar_dists[nearest_idx] - pillar_dist
                if step_obs_closing > 0.0:
                    accumulated_proximity_penalty += 50.0 * step_obs_closing

            prev_pillar_dists = pillar_dists.copy()

            # 3. Soft surface penalty: prevents skimming at water line (quadratic scale from -0.25m to -0.05m)
            if self.pos_world[2] > surface_warning_z and curr_dist > 0.60:
                surface_penetration = min(1.0, max(0.0, (self.pos_world[2] - surface_warning_z) / (surface_breach_z - surface_warning_z)))
                accumulated_proximity_penalty += 15.0 * (surface_penetration ** 2)

            # Early exit: Hard surface breach (cavitation / surface cheating prevention)
            if self.pos_world[2] >= surface_breach_z:
                collision_occurred = True
                surface_breach_occurred = True
                if verbose:
                    self.get_logger().warn(
                        f'[SURFACE BREACH] Breached water surface at step {step}! (Z: {self.pos_world[2]:.2f}m >= {surface_breach_z:.2f}m)'
                    )
                break

            # Early exit: Collision detected via geometric hull contact (<0.54m) or Sonar backup (<0.26m) outside target arrival zone
            if pillar_dist < hard_collision_radius or (
                (not self.use_synthetic_perception) and self.collision_detected and curr_dist > 0.60
            ):
                collision_occurred = True
                if verbose:
                    self.get_logger().warn(
                        f'[COLLISION] Hit obstacle #{nearest_idx+1} at step {step}! (Sonar: {self.collision_detected}, PillarDist: {pillar_dist:.2f}m)'
                    )
                break

            # 4. Perception observation (80-dim 3D synthetic, 53-dim sonar, or 8-dim nav)
            if self.nn.input_size == 80 or self.use_synthetic_perception:
                obs = self.get_synthetic_3d_observation(
                    self.target_world,
                    self.obstacles_world,
                    noise_std=sensor_noise_std,
                    dropout_prob=sensor_dropout_prob,
                    rng=rng,
                )
            elif self.nn.input_size == 53:
                obs = self.get_sonar_nav_observation(self.target_world)
            else:
                obs = self.get_nav_observation(self.target_world)

            # 5. Forward inference
            actions = self.nn.forward(obs)
            surge, sway, heave, yaw = float(actions[0]), float(actions[1]), float(actions[2]), float(actions[3])

            # 6. Dispatch thruster command
            self.motion.send_cmd(surge, sway, heave, yaw)
            total_energy += float(surge**2 + sway**2 + heave**2 + yaw**2)

            trajectory.append([
                step * dt,
                float(self.pos_world[0]),
                float(self.pos_world[1]),
                float(self.pos_world[2]),
                float(curr_dist),
            ])
            commands.append([float(surge), float(sway), float(heave), float(yaw)])

            # Telemetry logging every second in verbose mode
            if verbose and (step % int(control_freq) == 0):
                self.publish_target_marker()
                elapsed_sim = (clock.now().nanoseconds - sim_start_ns) * 1e-9 if has_sim_clock else (step * dt)
                self.get_logger().info(
                    f't={elapsed_sim:4.1f}s | Step {step:2d}/{max_steps} | '
                    f'Dist: {curr_dist:4.2f}m | MinDist: {min_dist:4.2f}m | '
                    f'NearestObs: {pillar_dist:4.2f}m (#{nearest_idx+1}) | '
                    f'Reward: {accumulated_progress:+.1f} | ProxPen: {-accumulated_proximity_penalty:.1f} | '
                    f'Cmd: [{surge:+.2f}, {sway:+.2f}, {heave:+.2f}, {yaw:+.2f}]'
                )

            step += 1

            # Pacing: Advance exactly dt (0.1s) in simulation time without wall-clock throttling
            if has_sim_clock:
                safety_deadline = time.time() + 2.0
                while rclpy.ok() and clock.now().nanoseconds < step_sim_target and time.time() < safety_deadline:
                    rclpy.spin_once(self, timeout_sec=0.001)
            else:
                elapsed_step = time.time() - step_wall_start
                time.sleep(max(0.0, dt - elapsed_step))

        self.motion.stop()
        final_dist = float(np.linalg.norm(self.target_world - self.pos_world))
        wall_elapsed = time.time() - wall_start
        sim_elapsed = step * dt
        speedup = sim_elapsed / wall_elapsed if wall_elapsed > 0 else 1.0

        if verbose:
            self.get_logger().info(
                f'<<< EPISODE COMPLETE: {step} steps ({sim_elapsed:.1f}s sim) executed in {wall_elapsed:.2f}s real ({speedup:.1f}x speedup)'
            )

        fitness_dict = self.compute_fitness(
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
        )
        fitness_dict['trajectory'] = np.array(trajectory)
        fitness_dict['commands'] = np.array(commands)
        fitness_dict['obstacles_world'] = self.obstacles_world.copy()
        return fitness_dict


def main():
    rclpy.init()
    runner = EpisodeRunner()
    try:
        res = runner.run_episode(verbose=True)
        print("Episode Result:", res)
    finally:
        runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
