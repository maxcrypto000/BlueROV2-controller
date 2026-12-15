#!/usr/bin/env python3
"""
Working example: driving the trained BlueROV2 policy with Gazebo's Ping360 sonar (/bluerov2/sonar).

Demonstrates how to subclass `RealEpisodeRunner` and override `get_point_cloud()` to
convert `sensor_msgs/LaserScan` returns into (K, 3) points in `base_link` frame.

Usage (with Gazebo running `sensors:=true obstacle:=true num_arenas:=1`):
  python3 examples/bluerov2_sonar_example.py --model best_model.npy --target 3.5 1.5 -1.5 --extrude-3d
  python3 examples/bluerov2_sonar_example.py --model best_model.npy --map maps/long_forest_18m.json --extrude-3d
"""

import argparse
from collections import deque
import os
import sys
import time
from typing import Deque, List, Optional, Sequence, Tuple
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState, LaserScan
from std_msgs.msg import Float64

from sviluppo2.environment import load_map_file
from sviluppo2.point_cloud import encode_point_cloud_spherical, quat_to_rot_matrix
from sviluppo2.real_runner import RealEpisodeRunner, save_trajectory_csv
try:
    from ros_gz_interfaces.srv import SetEntityPose
except ImportError:
    SetEntityPose = None


# Clear front-mounted Ping360 nodding bracket relative to `${ns}/base_link` (ahead of nose x=+0.23m, above deck z=+0.13m)
PING360_OFFSET: Tuple[float, float, float] = (0.26, 0.0, 0.16)
_EXTRUDE_EL_RAD = np.radians(np.array([-28.5, 28.5], dtype=np.float64))


def laserscan_to_body_points(
    ranges: np.ndarray,
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    sensor_offset: Tuple[float, float, float] = PING360_OFFSET,
    min_valid_range: float = 0.25,
    extrude_3d: bool = False,
    tilt_rad: float = 0.0,
) -> np.ndarray:
    """
    Converts a 2D Ping360 LaserScan into (K, 3) float32 points in robot `base_link` frame.

    Args:
        min_valid_range: Filters out ROV hull self-reflections near range_min (default 0.25 m).
        extrude_3d: Since Ping360 is planar (2D), setting True projects hits into the top/bottom
            elevation bands (+/-28.5 deg) so a 3-band policy receives balanced obstacle energy.
        tilt_rad: Instantaneous pitch angle (rad around body +Y) of the nodding sonar joint.
            Positive tilt pitches forward (+X) downward (-Z), populating Band 0 / seafloor.
    """
    r = np.asarray(ranges, dtype=np.float64)
    if r.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    low_cut = max(float(range_min) + 0.03, float(min_valid_range))
    high_cut = float(range_max) - 1e-3
    valid = np.isfinite(r) & (r >= low_cut) & (r < high_cut)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32)

    angles = float(angle_min) + np.arange(r.size, dtype=np.float64) * float(angle_increment)
    r_v = r[valid]
    a_v = angles[valid]

    x_s = r_v * np.cos(a_v)
    y_s = r_v * np.sin(a_v)

    ox, oy, oz = float(sensor_offset[0]), float(sensor_offset[1]), float(sensor_offset[2])
    c_t = float(np.cos(tilt_rad))
    s_t = float(np.sin(tilt_rad))
    x = x_s * c_t + ox
    y = y_s + oy
    z = -x_s * s_t + oz

    in_hull = (np.abs(x) < 0.27) & (np.abs(y) < 0.22) & (np.abs(z) < 0.18)
    keep = ~in_hull
    if not np.any(keep):
        return np.empty((0, 3), dtype=np.float32)
    x, y, z = x[keep], y[keep], z[keep]
    base_pts = np.column_stack((x, y, z))

    if not extrude_3d:
        return base_pts.astype(np.float32)

    r_xy = np.hypot(x, y)
    layers = [base_pts]
    for el in _EXTRUDE_EL_RAD:
        layers.append(np.column_stack((x, y, r_xy * np.tan(el))))
    return np.vstack(layers).astype(np.float32)


class PointCloudSlidingWindow:
    """
    Temporal sliding-window point cloud memory in world frame.
    Accumulates 2D sonar scans swept across changing nodding-joint / ROV poses and
    reprojects valid points back into the current `base_link` frame.
    """

    def __init__(self, window_sec: float = 3.5, max_world_z: Optional[float] = -0.15):
        self.window_sec = max(0.0, float(window_sec))
        self.max_world_z = float(max_world_z) if max_world_z is not None else None
        self._buffer: Deque[Tuple[float, np.ndarray]] = deque()

    def clear(self) -> None:
        self._buffer.clear()

    def _prune(self, t_now: float) -> None:
        cutoff = float(t_now) - self.window_sec
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

    def add_scan(
        self,
        t_sec: float,
        pts_body: np.ndarray,
        pos_world: np.ndarray,
        quat_world: np.ndarray,
    ) -> None:
        self._prune(t_sec)
        pts = np.asarray(pts_body, dtype=np.float64)
        if pts.size == 0:
            return
        pts = pts.reshape(-1, 3)
        R = quat_to_rot_matrix(
            float(quat_world[0]), float(quat_world[1]), float(quat_world[2]), float(quat_world[3])
        )
        pts_world = pts @ R.T + np.asarray(pos_world, dtype=np.float64).reshape(1, 3)
        if self.max_world_z is not None:
            pts_world = pts_world[pts_world[:, 2] < self.max_world_z]
            if pts_world.size == 0:
                return
        self._buffer.append((float(t_sec), pts_world.astype(np.float32)))

    def get_body_cloud(
        self,
        t_now: float,
        pos_world: np.ndarray,
        quat_world: np.ndarray,
    ) -> np.ndarray:
        self._prune(t_now)
        if not self._buffer:
            return np.empty((0, 3), dtype=np.float32)
        all_world = np.vstack([entry[1] for entry in self._buffer]).astype(np.float64)
        R = quat_to_rot_matrix(
            float(quat_world[0]), float(quat_world[1]), float(quat_world[2]), float(quat_world[3])
        )
        rel_world = all_world - np.asarray(pos_world, dtype=np.float64).reshape(1, 3)
        return (rel_world @ R).astype(np.float32)


class BlueROV2SonarRunner(RealEpisodeRunner):
    """RealEpisodeRunner subclass fed by Gazebo's Ping360 /bluerov2/sonar LaserScan."""

    def __init__(
        self,
        model_path: str,
        sonar_topic: str = '/bluerov2/sonar',
        min_valid_range: float = 0.25,
        extrude_3d: bool = False,
        use_sim_time: bool = True,
        namespace: str = 'bluerov2',
        nod_sonar: bool = False,
        nod_deg: float = 35.0,
        nod_freq: float = 0.5,
        memory_sec: float = 0.0,
        warmup_sec: float = 0.0,
    ):
        super().__init__(
            model_path=model_path,
            node_name='bluerov2_sonar_runner',
            use_sim_time=use_sim_time,
            namespace=namespace,
        )
        self.min_valid_range = float(min_valid_range)
        self.extrude_3d = bool(extrude_3d)
        self.nod_sonar = bool(nod_sonar)
        self.nod_deg = float(np.clip(nod_deg, 0.0, 45.0))
        self.nod_freq = float(nod_freq)
        self.memory_sec = max(0.0, float(memory_sec))
        self.warmup_sec = max(0.0, float(warmup_sec))

        if self.nod_sonar and self.extrude_3d:
            self.get_logger().warn(
                "[BlueROV2SonarRunner] Both --nod-sonar and --extrude-3d requested; disabling --extrude-3d "
                "so 3D elevation bands reflect real nodding-sonar sweeps."
            )
            self.extrude_3d = False

        self._latest_points = np.empty((0, 3), dtype=np.float32)
        self._cloud_memory = PointCloudSlidingWindow(window_sec=self.memory_sec, max_world_z=-0.15)
        self._has_sonar = False
        self._sonar_tilt_rad = 0.0
        self._has_sonar_joint = False
        self._last_cmd_tilt_rad = 0.0

        self.sonar_tilt_pub = self.create_publisher(Float64, f'/{self.namespace}/cmd_sonar_tilt', 10)
        self.joint_state_sub = self.create_subscription(
            JointState,
            f'/{self.namespace}/joint_states',
            self._joint_state_callback,
            10,
        )
        self.sonar_sub = self.create_subscription(
            LaserScan,
            sonar_topic,
            self._sonar_callback,
            qos_profile_sensor_data,
        )
        self._set_pose_client = (
            self.create_client(SetEntityPose, '/world/ocean/set_pose')
            if (use_sim_time and SetEntityPose is not None)
            else None
        )
        if self.nod_sonar:
            mode = (
                f"nodding (+/-{self.nod_deg:.0f}deg @ {self.nod_freq:.2f}Hz, "
                f"mem={self.memory_sec:.1f}s, warmup={self.warmup_sec:.1f}s)"
            )
        elif self.extrude_3d:
            mode = '3D-extruded (3 bands)'
        else:
            mode = 'raw 2D plane'
        self.get_logger().info(f"[BlueROV2SonarRunner] Subscribed to '{sonar_topic}' ({mode})")

    def _now_sec(self) -> float:
        use_sim = self.get_parameter('use_sim_time').get_parameter_value().bool_value
        if use_sim:
            clk_ns = self.get_clock().now().nanoseconds
            if clk_ns > 0:
                return float(clk_ns) * 1e-9
        return time.time()

    def _publish_sonar_tilt(self, angle_rad: float) -> None:
        self._last_cmd_tilt_rad = float(angle_rad)
        msg = Float64()
        msg.data = float(angle_rad)
        self.sonar_tilt_pub.publish(msg)

    def _joint_state_callback(self, msg: JointState) -> None:
        for name, pos in zip(msg.name, msg.position):
            if name == 'sonar' or name.endswith('/sonar'):
                self._sonar_tilt_rad = float(pos)
                self._has_sonar_joint = True
                return

    def prepare_gazebo_scene(
        self,
        start_pos: Sequence[float],
        target_pos: Sequence[float],
        reset_robot: bool = True,
        obstacles: Optional[np.ndarray] = None,
        boxes: Optional[np.ndarray] = None,
        box_types: Optional[List[str]] = None,
        floor_z: Optional[float] = None,
        max_pillars: int = 6,
    ) -> None:
        """
        Gazebo-only convenience helper: moves the visual `target_marker` to `target_pos`,
        optionally teleports custom `--map` obstacles/boxes/seafloor, and optionally repositions
        the ROV to `start_pos` (leaving user-placed obstacles untouched when `obstacles is None`).
        """
        from sviluppo2.episode_runner import (
            teleport_boxes,
            teleport_model,
            teleport_obstacles,
            teleport_via_ros_service,
        )

        if obstacles is not None:
            teleport_obstacles(
                obstacles,
                max_pillars=max(int(max_pillars), len(obstacles)),
                prefix='obstacle_pillar',
                origin=(0.0, 0.0),
                node=self,
                client=self._set_pose_client,
            )

        if (boxes is not None and len(boxes) > 0) or floor_z is not None:
            teleport_boxes(
                boxes,
                box_types=box_types,
                floor_z=floor_z,
                origin=(0.0, 0.0),
                node=self,
                client=self._set_pose_client,
            )

        tx, ty = float(target_pos[0]), float(target_pos[1])
        # Keep above-water buoy at Z=0 (visual floats in [+1.0, +2.2]m) so underwater sonar never hits it
        teleport_via_ros_service(self, self._set_pose_client, [('target_marker', tx, ty, 0.0, 0.0)], timeout_sec=0.5)

        if not reset_robot:
            return

        sx, sy, sz = float(start_pos[0]), float(start_pos[1]), float(start_pos[2])
        self.motion.stop()
        if not teleport_via_ros_service(self, self._set_pose_client, [(self.namespace, sx, sy, sz, 0.0)], timeout_sec=1.5):
            teleport_model(self.namespace, sx, sy, sz, 0.0)

        # Wait briefly for settled odom and a fresh sonar scan from the new pose
        self.reset_buffers()
        self._cloud_memory.clear()
        self._publish_sonar_tilt(0.0)
        self.has_odom = False
        self._has_sonar = False
        deadline = time.time() + 2.0
        while rclpy.ok() and time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.02)
            if (
                self.has_odom
                and self._has_sonar
                and abs(self.pos_world[2] - sz) < 0.20
                and np.linalg.norm(self.pos_world[:2] - np.array([sx, sy])) < 0.25
            ):
                break

    def _sonar_callback(self, msg: LaserScan) -> None:
        tilt_rad = self._sonar_tilt_rad if self._has_sonar_joint else self._last_cmd_tilt_rad
        pts = laserscan_to_body_points(
            ranges=np.asarray(msg.ranges, dtype=np.float64),
            angle_min=msg.angle_min,
            angle_increment=msg.angle_increment,
            range_min=msg.range_min,
            range_max=msg.range_max,
            min_valid_range=self.min_valid_range,
            extrude_3d=self.extrude_3d,
            tilt_rad=tilt_rad,
        )
        self._latest_points = pts
        if self.memory_sec > 0.0 and self.has_odom:
            self._cloud_memory.add_scan(self._now_sec(), pts, self.pos_world, self.quat_world)
        elif self.nod_sonar and self.has_odom and pts.size > 0:
            R = quat_to_rot_matrix(
                float(self.quat_world[0]), float(self.quat_world[1]),
                float(self.quat_world[2]), float(self.quat_world[3]),
            )
            pts_w = pts.astype(np.float64) @ R.T + self.pos_world.reshape(1, 3)
            self._latest_points = pts[pts_w[:, 2] < -0.15]
        self._has_sonar = True

    def is_sensor_ready(self) -> bool:
        return self._has_sonar

    def get_point_cloud(self) -> np.ndarray:
        if self.memory_sec > 0.0:
            return self._cloud_memory.get_body_cloud(self._now_sec(), self.pos_world, self.quat_world)
        return self._latest_points

    def _target_nod_angle(self, t_sec: float) -> float:
        return float(np.radians(self.nod_deg) * np.sin(2.0 * np.pi * self.nod_freq * float(t_sec)))

    def pre_rollout_hook(
        self,
        has_sim_clock: bool,
        clock,
        control_freq: float,
        verbose: bool,
    ) -> None:
        if not (self.nod_sonar and self.warmup_sec > 0.0):
            return
        dt = 1.0 / float(control_freq)
        warmup_steps = max(1, int(round(self.warmup_sec * float(control_freq))))
        if verbose:
            self.get_logger().info(f"[NOD WARMUP] Sweeping sonar in place for {self.warmup_sec:.1f}s...")
        for step_idx in range(warmup_steps):
            if not rclpy.ok():
                break
            step_wall_start = time.time()
            step_sim_target = (clock.now().nanoseconds + int(dt * 1e9)) if has_sim_clock else 0
            rclpy.spin_once(self, timeout_sec=0.002)
            for _ in range(10):
                rclpy.spin_once(self, timeout_sec=0.0)
            self.motion.stop()
            self._publish_sonar_tilt(self._target_nod_angle(step_idx * dt))
            if has_sim_clock:
                safety_deadline = time.time() + 2.0
                while rclpy.ok() and clock.now().nanoseconds < step_sim_target and time.time() < safety_deadline:
                    rclpy.spin_once(self, timeout_sec=0.001)
            else:
                time.sleep(max(0.0, dt - (time.time() - step_wall_start)))
        if verbose:
            pts = self.get_point_cloud()
            g = encode_point_cloud_spherical(pts, range_max=self.default_range_max)
            b0 = int(np.count_nonzero(g[0:24]))
            b1 = int(np.count_nonzero(g[24:48]))
            b2 = int(np.count_nonzero(g[48:72]))
            self.get_logger().info(
                f"[NOD WARMUP COMPLETE] {len(pts)} pts in memory | active sectors B0={b0}/24, B1={b1}/24, B2={b2}/24"
            )

    def on_control_step(self, elapsed_s: float) -> None:
        if self.nod_sonar:
            self._publish_sonar_tilt(self._target_nod_angle(self.warmup_sec + elapsed_s))

    def post_rollout_hook(self) -> None:
        if self.nod_sonar:
            self._publish_sonar_tilt(0.0)


def main():
    parser = argparse.ArgumentParser(description='Run trained BlueROV2 policy using /bluerov2/sonar')
    parser.add_argument('--model', type=str, default='best_model.npy', help='Trained weights (.npy)')
    parser.add_argument('--sonar-topic', type=str, default='/bluerov2/sonar', help='LaserScan sonar topic')
    parser.add_argument('--map', type=str, default=None, help='Custom JSON map (teleports pillars/boxes/floor in Gazebo and loads target/duration)')
    parser.add_argument('--max-pillars', type=int, default=6, help='Number of pillar slots spawned in Gazebo (default 6)')
    parser.add_argument('--target', type=float, nargs=3, default=None, metavar=('X', 'Y', 'Z'), help='Target X Y Z (overrides map target if both given; default 3.5 1.5 -1.5)')
    parser.add_argument('--start', type=float, nargs=3, default=[0.0, 0.0, -1.0], metavar=('X', 'Y', 'Z'), help='Start pose in Gazebo when resetting ROV (default: 0 0 -1)')
    parser.add_argument('--no-reset', action='store_true', help='Do not teleport ROV back to --start before running in Gazebo')
    parser.add_argument('--duration', type=float, default=None, help='Max duration in seconds (defaults to map duration or 45.0)')
    parser.add_argument('--min-range', type=float, default=0.25, help='Hull deadband filter (m)')
    parser.add_argument('--extrude-3d', action='store_true', help='Replicate 2D hits across all 3 elevation bands')
    parser.add_argument('--nod-sonar', action='store_true', help='Enable active nodding pitch sweep on the Ping360 joint + sliding-window memory')
    parser.add_argument('--nod-deg', type=float, default=35.0, help='Sonar nodding pitch amplitude in degrees, clamped to [0, 45] (default 35.0)')
    parser.add_argument('--nod-freq', type=float, default=0.5, help='Sonar nodding frequency in Hz (default 0.5)')
    parser.add_argument('--memory-sec', type=float, default=None, help='Sliding-window point cloud memory in seconds (default 3.5 with --nod-sonar, else 0.0)')
    parser.add_argument('--warmup-sec', type=float, default=None, help='In-place nodding warmup seconds before moving (default 2.0 with --nod-sonar, else 0.0)')
    parser.add_argument('--no-surface-guard', action='store_true', help='Disable Z >= -0.05m surface stop')
    parser.add_argument('--floor-guard', type=float, default=None, help='Minimum safe depth Z (m); defaults to map floor_z + 0.20m when --map defines floor_z')
    parser.add_argument('--no-floor-guard', action='store_true', help='Disable seafloor depth stop even when --map defines floor_z')
    parser.add_argument('--real-hardware', action='store_true', help='Disable use_sim_time for physical ROV')
    parser.add_argument('--save-csv', type=str, default=None, help='Optional trajectory CSV path')
    args = parser.parse_args()

    custom_map = None
    if args.map:
        try:
            custom_map = load_map_file(args.map)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[ERRORE] {exc}")
            sys.exit(1)

    if args.target is not None:
        effective_target = list(args.target)
    elif custom_map is not None:
        effective_target = custom_map['target'].tolist()
    else:
        effective_target = [3.5, 1.5, -1.5]

    if args.duration is not None:
        effective_duration = float(args.duration)
    elif custom_map is not None and custom_map['duration'] is not None:
        effective_duration = float(custom_map['duration'])
    else:
        effective_duration = 45.0

    if args.no_floor_guard:
        effective_floor_guard = None
    elif args.floor_guard is not None:
        effective_floor_guard = float(args.floor_guard)
    elif custom_map is not None and custom_map['floor_z'] is not None:
        # 0.20 m margin above seafloor_plane matches ROV hull half-height so guard triggers before resting on collider
        effective_floor_guard = float(custom_map['floor_z']) + 0.20
    else:
        effective_floor_guard = None

    effective_memory_sec = (
        float(args.memory_sec)
        if args.memory_sec is not None
        else (3.5 if args.nod_sonar else 0.0)
    )
    effective_warmup_sec = (
        float(args.warmup_sec)
        if args.warmup_sec is not None
        else (2.0 if args.nod_sonar else 0.0)
    )

    rclpy.init()
    runner = BlueROV2SonarRunner(
        model_path=args.model,
        sonar_topic=args.sonar_topic,
        min_valid_range=args.min_range,
        extrude_3d=args.extrude_3d,
        use_sim_time=not args.real_hardware,
        nod_sonar=args.nod_sonar,
        nod_deg=args.nod_deg,
        nod_freq=args.nod_freq,
        memory_sec=effective_memory_sec,
        warmup_sec=effective_warmup_sec,
    )
    try:
        if not args.real_hardware:
            if custom_map is not None:
                print(
                    f"[MAP] Caricata '{custom_map['name']}' "
                    f"({len(custom_map['obstacles'])} pilastri, {len(custom_map['boxes'])} box 3D, "
                    f"floor_z={custom_map['floor_z']})"
                )
            runner.prepare_gazebo_scene(
                start_pos=args.start,
                target_pos=effective_target,
                reset_robot=not args.no_reset,
                obstacles=custom_map['obstacles'] if custom_map is not None else None,
                boxes=custom_map['boxes'] if custom_map is not None else None,
                box_types=custom_map['box_types'] if custom_map is not None else None,
                floor_z=custom_map['floor_z'] if custom_map is not None else None,
                max_pillars=args.max_pillars,
            )
        res = runner.run_real_episode(
            target_pos=effective_target,
            max_duration=effective_duration,
            surface_breach_z=None if args.no_surface_guard else -0.05,
            floor_breach_z=effective_floor_guard,
            save_csv=None if (args.save_csv and custom_map is not None) else args.save_csv,
            verbose=True,
        )
        if args.save_csv and custom_map is not None and len(res.get('trajectory', [])) > 0:
            scene_3d_path = os.path.join(os.path.dirname(os.path.abspath(args.save_csv)), 'eval_scene_3d.json')
            save_trajectory_csv(
                args.save_csv,
                res['trajectory'],
                res['commands'],
                np.asarray(effective_target, dtype=np.float64),
                obstacles=custom_map['obstacles'],
                boxes=custom_map['boxes'],
                box_types=custom_map['box_types'],
                floor_z=custom_map['floor_z'],
                scene_3d_path=scene_3d_path,
            )
    finally:
        runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
