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
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from sviluppo2.real_runner import RealEpisodeRunner, save_real_trajectory_csv
try:
    from ros_gz_interfaces.srv import SetEntityPose
except ImportError:
    SetEntityPose = None


def load_map_file(map_path: str) -> Dict[str, Any]:
    """
    Loads a custom JSON scenario map (same schema as `evaluate_model.py --map`):
      - 'target': [x, y, z]
      - 'obstacles': [[x, y, z], ...] (z defaults to -1.5 if only [x, y] is provided)
      - 'boxes' (optional): [[cx, cy, cz, sx, sy, sz, yaw], ...]
      - 'box_types' (optional): ['bar' | 'overhang' | 'sill' | 'wall', ...]
      - 'floor_z' (optional): float or null
      - 'duration' (optional): max rollout duration in seconds
    """
    if not os.path.exists(map_path):
        raise FileNotFoundError(f"Map file not found: {map_path}")
    with open(map_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if 'target' not in data or 'obstacles' not in data:
        raise ValueError(f"Map '{map_path}' must contain 'target' and 'obstacles' keys.")

    target = np.asarray(data['target'], dtype=np.float64).reshape(3)
    obs_rows = []
    for item in data['obstacles']:
        if len(item) == 2:
            obs_rows.append([float(item[0]), float(item[1]), -1.5])
        elif len(item) >= 3:
            obs_rows.append([float(item[0]), float(item[1]), float(item[2])])
    obstacles = np.asarray(obs_rows, dtype=np.float64) if obs_rows else np.empty((0, 3), dtype=np.float64)
    boxes = (
        np.asarray(data['boxes'], dtype=np.float64).reshape(-1, 7)
        if data.get('boxes')
        else np.empty((0, 7), dtype=np.float64)
    )
    return {
        'name': str(data.get('name', os.path.basename(map_path))),
        'target': target,
        'obstacles': obstacles,
        'boxes': boxes,
        'box_types': list(data.get('box_types', [])),
        'floor_z': float(data['floor_z']) if data.get('floor_z') is not None else None,
        'duration': float(data['duration']) if 'duration' in data else None,
    }


# Exact Ping360 mount offset relative to `${ns}/base_link` from bluerov2_description/urdf/sensors.xacro
PING360_OFFSET: Tuple[float, float, float] = (0.135, -0.108, 0.118)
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
) -> np.ndarray:
    """
    Converts a 2D Ping360 LaserScan into (K, 3) float32 points in robot `base_link` frame.

    Args:
        min_valid_range: Filters out ROV hull self-reflections near range_min (default 0.25 m).
        extrude_3d: Since Ping360 is planar (2D), setting True projects hits into the top/bottom
            elevation bands (+/-28.5 deg) so a 3-band policy receives balanced obstacle energy.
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

    ox, oy, oz = float(sensor_offset[0]), float(sensor_offset[1]), float(sensor_offset[2])
    x = r_v * np.cos(a_v) + ox
    y = r_v * np.sin(a_v) + oy
    z = np.full_like(x, oz)
    base_pts = np.column_stack((x, y, z))

    if not extrude_3d:
        return base_pts.astype(np.float32)

    r_xy = np.hypot(x, y)
    layers = [base_pts]
    for el in _EXTRUDE_EL_RAD:
        layers.append(np.column_stack((x, y, r_xy * np.tan(el))))
    return np.vstack(layers).astype(np.float32)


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
    ):
        super().__init__(
            model_path=model_path,
            node_name='bluerov2_sonar_runner',
            use_sim_time=use_sim_time,
            namespace=namespace,
        )
        self.min_valid_range = float(min_valid_range)
        self.extrude_3d = bool(extrude_3d)
        self._latest_points = np.empty((0, 3), dtype=np.float32)
        self._has_sonar = False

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
        mode = '3D-extruded (3 bands)' if self.extrude_3d else 'raw 2D plane'
        self.get_logger().info(f"[BlueROV2SonarRunner] Subscribed to '{sonar_topic}' ({mode})")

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
        self._latest_points = laserscan_to_body_points(
            ranges=np.asarray(msg.ranges, dtype=np.float64),
            angle_min=msg.angle_min,
            angle_increment=msg.angle_increment,
            range_min=msg.range_min,
            range_max=msg.range_max,
            min_valid_range=self.min_valid_range,
            extrude_3d=self.extrude_3d,
        )
        self._has_sonar = True

    def is_sensor_ready(self) -> bool:
        return self._has_sonar

    def get_point_cloud(self) -> np.ndarray:
        return self._latest_points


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
    parser.add_argument('--no-surface-guard', action='store_true', help='Disable Z >= -0.05m surface stop')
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

    rclpy.init()
    runner = BlueROV2SonarRunner(
        model_path=args.model,
        sonar_topic=args.sonar_topic,
        min_valid_range=args.min_range,
        extrude_3d=args.extrude_3d,
        use_sim_time=not args.real_hardware,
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
            save_csv=None if (args.save_csv and custom_map is not None) else args.save_csv,
            verbose=True,
        )
        if args.save_csv and custom_map is not None and len(res.get('trajectory', [])) > 0:
            save_real_trajectory_csv(
                args.save_csv,
                res['trajectory'],
                res['commands'],
                np.asarray(effective_target, dtype=np.float64),
                obstacles=custom_map['obstacles'],
            )
            scene_3d_path = os.path.join(os.path.dirname(os.path.abspath(args.save_csv)), 'eval_scene_3d.json')
            with open(scene_3d_path, 'w', encoding='utf-8') as f3d:
                json.dump(
                    {
                        'boxes': custom_map['boxes'].tolist() if len(custom_map['boxes']) > 0 else [],
                        'box_types': custom_map['box_types'],
                        'floor_z': custom_map['floor_z'],
                    },
                    f3d,
                    indent=2,
                )
    finally:
        runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
