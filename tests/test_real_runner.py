#!/usr/bin/env python3
"""
Offline unit tests for `sviluppo2/real_runner.py`, `examples/custom_sensor_template.py`,
and `examples/bluerov2_sonar_example.py` (no Gazebo required).
"""

import os
import sys
import tempfile
import numpy as np
import rclpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from sviluppo2.point_cloud import encode_point_cloud_spherical
from sviluppo2.real_runner import RealEpisodeRunner, save_real_trajectory_csv
from examples.bluerov2_sonar_example import (
    PointCloudSlidingWindow,
    laserscan_to_body_points,
    load_map_file,
)


class _DummySensorRunner(RealEpisodeRunner):
    def __init__(self, pts: np.ndarray):
        super().__init__(node_name='test_dummy_real_runner', use_sim_time=False)
        self._pts = pts

    def get_point_cloud(self) -> np.ndarray:
        return self._pts


class _CustomObsRunner(RealEpisodeRunner):
    def __init__(self):
        super().__init__(node_name='test_custom_obs_runner', use_sim_time=False)

    def get_real_observation(self, target_world: np.ndarray) -> np.ndarray:
        obs = np.zeros(80, dtype=np.float64)
        obs[24] = 0.75
        obs[72:80] = self.get_nav_observation(target_world)
        return obs


def test_laserscan_conversion():
    ranges = np.full(360, np.inf, dtype=np.float64)
    ranges[0] = 2.0
    ranges[90] = 0.15  # below deadband 0.25m -> must be filtered

    pts_2d = laserscan_to_body_points(
        ranges=ranges,
        angle_min=0.0,
        angle_increment=np.radians(1.0),
        range_min=0.1,
        range_max=20.0,
        min_valid_range=0.25,
        extrude_3d=False,
    )
    assert pts_2d.shape == (1, 3)
    assert np.allclose(pts_2d[0], [2.0, 0.0, 0.35], atol=1e-5)

    # Hull self-reflection filter check: tilted forward ray r=0.30 at +45 deg hits (0.212, 0.0, 0.138) inside hull box
    ranges_hull = np.full(360, np.inf, dtype=np.float64)
    ranges_hull[0] = 0.30
    pts_hull = laserscan_to_body_points(
        ranges=ranges_hull,
        angle_min=0.0,
        angle_increment=np.radians(1.0),
        range_min=0.1,
        range_max=20.0,
        min_valid_range=0.25,
        tilt_rad=np.radians(45.0),
    )
    assert pts_hull.shape == (0, 3)

    # Default min_valid_range=0.15 keeps close wall returns at r=0.20 m on the elevated mast
    ranges_close = np.full(360, np.inf, dtype=np.float64)
    ranges_close[0] = 0.20
    pts_close = laserscan_to_body_points(
        ranges=ranges_close,
        angle_min=0.0,
        angle_increment=np.radians(1.0),
        range_min=0.1,
        range_max=20.0,
    )
    assert pts_close.shape == (1, 3) and np.allclose(pts_close[0], [0.20, 0.0, 0.35], atol=1e-5)

    g2 = encode_point_cloud_spherical(pts_2d)
    assert g2[0:24].max() == 0.0 and g2[24] > 0.35 and g2[48:72].max() == 0.0

    pts_3d = laserscan_to_body_points(
        ranges=ranges,
        angle_min=0.0,
        angle_increment=np.radians(1.0),
        range_min=0.1,
        range_max=20.0,
        min_valid_range=0.25,
        extrude_3d=True,
    )
    assert pts_3d.shape == (3, 3)
    g3 = encode_point_cloud_spherical(pts_3d)
    assert g3[0] > 0.30 and g3[24] > 0.35 and g3[48] > 0.30


def test_real_runner_observations_and_csv():
    rclpy.init()
    try:
        # 1. Subclass overriding get_point_cloud()
        pts = np.array([[2.0, 0.0, 0.0], [1.5, 0.0, 0.8]], dtype=np.float32)
        r1 = _DummySensorRunner(pts)
        r1.pos_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        r1.quat_world = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        target = np.array([4.0, 0.0, -1.0], dtype=np.float64)

        obs = r1.get_real_observation(target)
        assert obs.shape == (80,)
        assert obs[24] > 0.35  # middle band, front sector
        assert obs[48] > 0.35  # top band, front sector
        assert np.allclose(obs[72:75], [1.0, 0.0, 0.0], atol=1e-6)  # target straight ahead
        assert abs(obs[75] - 0.8) < 1e-6  # 4.0 / 5.0

        # Empty point cloud handled cleanly
        r1._pts = np.empty((0, 3), dtype=np.float32)
        obs_empty = r1.get_real_observation(target)
        assert obs_empty.shape == (80,)
        assert np.all(obs_empty[:72] == 0.0)

        # Forward pass produces 4 bounded commands in [-1, 1]
        act = r1.nn.forward(obs)
        assert act.shape == (4,) and np.all(np.abs(act) <= 1.0)
        r1.destroy_node()

        # 2. Subclass overriding get_real_observation() directly
        r2 = _CustomObsRunner()
        r2.pos_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        r2.quat_world = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        obs2 = r2.get_real_observation(target)
        assert obs2.shape == (80,) and abs(obs2[24] - 0.75) < 1e-9

        # Floor guard triggers immediately when ROV starts at/below floor_breach_z
        r2.pos_world = np.array([0.0, 0.0, -3.35], dtype=np.float64)
        r2.has_odom = True
        r2.motion.wrench_pub.get_subscription_count = lambda: 1
        res_floor = r2.run_real_episode(
            target_pos=target,
            max_duration=2.0,
            floor_breach_z=-3.30,
            verbose=False,
        )
        assert res_floor['floor_breach'] is True and res_floor['reached_target'] is False
        assert res_floor['steps_taken'] == 0
        r2.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()

    # 3. CSV export compatibility
    with tempfile.TemporaryDirectory() as tmpdir:
        # 3. CSV export compatibility (without and with map obstacles)
        csv_path = os.path.join(tmpdir, 'real_traj.csv')
        traj = np.array([[0.0, 0.0, 0.0, -1.0, 4.0], [0.1, 0.1, 0.0, -1.0, 3.9]])
        cmds = np.array([[0.5, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0]])
        save_real_trajectory_csv(csv_path, traj, cmds, np.array([4.0, 0.0, -1.0]))
        loaded = np.genfromtxt(csv_path, delimiter=',', skip_header=1)
        assert loaded.shape == (2, 15)
        assert loaded[0, 14] < -50.0  # hidden placeholder obstacle

        csv_map_path = os.path.join(tmpdir, 'real_traj_map.csv')
        map_obs = np.array([[2.0, 0.5, -1.5], [3.0, -0.5, -1.5]])
        save_real_trajectory_csv(csv_map_path, traj, cmds, np.array([4.0, 0.0, -1.0]), obstacles=map_obs)
        loaded_map = np.genfromtxt(csv_map_path, delimiter=',', skip_header=1)
        assert loaded_map.shape == (2, 33)  # 5 + 4 + 3 + 6*3 + 3
        assert np.allclose(loaded_map[0, 12:15], [2.0, 0.5, -1.5])

    # 4. Custom JSON map loader in sonar example
    m = load_map_file(os.path.join(REPO_ROOT, 'maps', 'percorso_3d_misto.json'))
    assert m['target'].shape == (3,)
    assert len(m['obstacles']) == 6 and len(m['boxes']) == 9 and m['floor_z'] == -3.5


def test_nodding_sonar_tilt_and_sliding_window():
    ranges = np.full(360, np.inf, dtype=np.float64)
    ranges[0] = 2.0  # straight ahead hit in sonar frame

    # 1. Positive tilt (+35 deg) pitches forward beam downward into Band 0 ([-45, -12] deg)
    pts_down = laserscan_to_body_points(
        ranges=ranges,
        angle_min=0.0,
        angle_increment=np.radians(1.0),
        range_min=0.1,
        range_max=20.0,
        tilt_rad=np.radians(35.0),
    )
    assert pts_down.shape == (1, 3) and pts_down[0, 2] < -0.75
    g_down = encode_point_cloud_spherical(pts_down)
    assert g_down[0:24].max() > 0.35 and g_down[24:72].max() == 0.0

    # 2. Negative tilt (-35 deg) pitches forward beam upward into Band 2 ([+12, +45] deg)
    pts_up = laserscan_to_body_points(
        ranges=ranges,
        angle_min=0.0,
        angle_increment=np.radians(1.0),
        range_min=0.1,
        range_max=20.0,
        tilt_rad=-np.radians(35.0),
    )
    assert pts_up.shape == (1, 3) and pts_up[0, 2] > 1.0
    g_up = encode_point_cloud_spherical(pts_up)
    assert g_up[48:72].max() > 0.30 and g_up[0:48].max() == 0.0

    # 3. Sliding-window combines sequential tilted scans into one 3D cloud covering Band 0 + Band 2
    mem = PointCloudSlidingWindow(window_sec=3.5, max_world_z=-0.15)
    pos = np.array([0.0, 0.0, -2.0], dtype=np.float64)
    quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    mem.add_scan(t_sec=1.0, pts_body=pts_down, pos_world=pos, quat_world=quat)
    mem.add_scan(t_sec=2.0, pts_body=pts_up, pos_world=pos, quat_world=quat)
    # Surface reflection at z_world=0.0 from pos_z=-2.0 (z_body=+2.0) must be filtered out
    pts_surface = np.array([[1.5, 0.0, 2.0]], dtype=np.float32)
    mem.add_scan(t_sec=2.1, pts_body=pts_surface, pos_world=pos, quat_world=quat)

    combined = mem.get_body_cloud(t_now=2.2, pos_world=pos, quat_world=quat)
    assert combined.shape == (2, 3)  # surface hit excluded, underwater overhang (z_world=-0.735) kept
    g_both = encode_point_cloud_spherical(combined)
    assert g_both[0:24].max() > 0.30 and g_both[48:72].max() > 0.30

    # Explicit water_plane check from Z=-1.0: hit at Z=0.0 rejected, underwater overhang at Z=-0.5 kept
    mem2 = PointCloudSlidingWindow(window_sec=3.5, max_world_z=-0.15)
    pos1 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    mem2.add_scan(t_sec=1.0, pts_body=np.array([[1.5, 0.0, 1.0]], dtype=np.float32), pos_world=pos1, quat_world=quat)
    assert mem2.get_body_cloud(t_now=1.1, pos_world=pos1, quat_world=quat).shape == (0, 3)
    mem2.add_scan(t_sec=1.2, pts_body=np.array([[1.5, 0.0, 0.5]], dtype=np.float32), pos_world=pos1, quat_world=quat)
    kept = mem2.get_body_cloud(t_now=1.3, pos_world=pos1, quat_world=quat)
    assert kept.shape == (1, 3) and encode_point_cloud_spherical(kept)[48:72].max() > 0.35

    # First scan expires cleanly after window_sec=3.5
    after_exp = mem.get_body_cloud(t_now=4.6, pos_world=pos, quat_world=quat)
    assert after_exp.shape == (1, 3) and after_exp[0, 2] > 1.0

    # 4. 2-DOF gimbal roll sweep fills left/right lateral Band 0 sectors (no lateral blind spots)
    ranges_right = np.full(360, np.inf, dtype=np.float64)
    ranges_right[270] = 2.0
    pts_right = laserscan_to_body_points(
        ranges=ranges_right,
        angle_min=0.0,
        angle_increment=np.radians(1.0),
        range_min=0.1,
        range_max=20.0,
        roll_rad=np.radians(35.0),
    )
    assert pts_right.shape == (1, 3) and pts_right[0, 2] < -0.75
    assert encode_point_cloud_spherical(pts_right)[0:24].max() > 0.30

    ranges_left = np.full(360, np.inf, dtype=np.float64)
    ranges_left[90] = 2.0
    pts_left = laserscan_to_body_points(
        ranges=ranges_left,
        angle_min=0.0,
        angle_increment=np.radians(1.0),
        range_min=0.1,
        range_max=20.0,
        roll_rad=-np.radians(35.0),
    )
    assert pts_left.shape == (1, 3) and pts_left[0, 2] < -0.75
    assert encode_point_cloud_spherical(pts_left)[0:24].max() > 0.30


def main():
    test_laserscan_conversion()
    test_real_runner_observations_and_csv()
    test_nodding_sonar_tilt_and_sliding_window()
    print('[PASS] All RealEpisodeRunner & sonar example unit tests passed!')


if __name__ == '__main__':
    main()
