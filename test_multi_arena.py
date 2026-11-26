#!/usr/bin/env python3
"""
Unit tests for Multi-Arena Parallel Architecture (branch multi-arena).
Validates without requiring a running Gazebo instance:
1. get_arena_configs(1) backward compatibility and get_arena_configs(4) spatial layout.
2. open_ocean.launch.py SDF generation for 1 arena and 4 arenas (24 pillars + 500x500 water plane).
3. MultiArenaRunner(num_arenas=4) single-node slot isolation, local-frame odom offset subtraction,
   independent sonar callbacks, and 53->4 forward inference.
4. Exact numerical parity between compute_fitness_metrics and EpisodeRunner.compute_fitness.
"""

import importlib.util
import os
import tempfile
from geometry_msgs.msg import Point, Quaternion, Twist, Vector3
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from sensor_msgs.msg import LaserScan
from sviluppo2.environment import get_arena_configs
from sviluppo2.episode_runner import EpisodeRunner, compute_fitness_metrics
from sviluppo2.multi_arena_runner import MultiArenaRunner
from evaluate_model import resolve_arena_config


def test_arena_configs_and_sdf():
    print('\n================ MULTI-ARENA CONFIG & SDF TEST ================')
    cfg1 = get_arena_configs(1)
    assert len(cfg1) == 1
    assert cfg1[0]['namespace'] == 'bluerov2'
    assert cfg1[0]['origin'] == (0.0, 0.0)
    assert cfg1[0]['pillar_prefix'] == 'obstacle_pillar'

    cfg4 = get_arena_configs(4, spacing=50.0)
    assert len(cfg4) == 4
    expected_origins = [(0.0, 0.0), (50.0, 0.0), (100.0, 0.0), (150.0, 0.0)]
    for i, c in enumerate(cfg4):
        assert c['namespace'] == f'bluerov2_{i+1}'
        assert c['origin'] == expected_origins[i]
        assert c['pillar_prefix'] == f'arena{i+1}_obstacle_pillar'
    print('[PASS] get_arena_configs(1) and get_arena_configs(4) verified')

    launch_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'launch', 'open_ocean.launch.py')
    spec = importlib.util.spec_from_file_location('open_ocean_launch', launch_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with tempfile.TemporaryDirectory() as tmpdir:
        sdf1_path = os.path.join(tmpdir, 'world_1.sdf')
        mod.generate_world_sdf(sdf1_path, num_arenas=1, arena_spacing=50.0)
        with open(sdf1_path, 'r', encoding='utf-8') as f:
            sdf1 = f.read()
        for k in range(1, 7):
            assert f'<model name="obstacle_pillar_{k}">' in sdf1
        assert '<model name="obstacle_pillar">' in sdf1
        assert '<size>500 500</size>' in sdf1

        sdf4_path = os.path.join(tmpdir, 'world_4.sdf')
        mod.generate_world_sdf(sdf4_path, num_arenas=4, arena_spacing=50.0)
        with open(sdf4_path, 'r', encoding='utf-8') as f:
            sdf4 = f.read()
        for a in range(1, 5):
            for k in range(1, 7):
                assert f'<model name="arena{a}_obstacle_pillar_{k}">' in sdf4, f'Missing arena{a}_obstacle_pillar_{k}'
        assert '<pose>151.600 0.000 -1.500 0 0 0</pose>' in sdf4
    print('[PASS] generate_world_sdf validated for both num_arenas=1 and num_arenas=4 (24 pillars)')

    # Test full ROS 2 launch expansion for num_arenas=4, camera=false (without spawning Gazebo processes)
    import launch
    from launch.actions import ExecuteLocal, GroupAction, IncludeLaunchDescription, OpaqueFunction, SetLaunchConfiguration
    from launch.launch_description_sources import PythonLaunchDescriptionSource

    ctx = launch.LaunchContext()
    ld_source = PythonLaunchDescriptionSource(launch_path)
    inc = IncludeLaunchDescription(
        ld_source,
        launch_arguments={'num_arenas': '4', 'camera': 'false', 'gui': 'false'}.items(),
    )

    def _expand(actions):
        collected = []
        for act in actions:
            collected.append(act)
            if isinstance(act, launch.LaunchDescription):
                collected.extend(_expand(act.entities))
            elif isinstance(act, ExecuteLocal):
                # Leaf action (Node / ExecuteProcess): collect without executing OS process
                continue
            elif isinstance(act, (IncludeLaunchDescription, OpaqueFunction, GroupAction)):
                sub = act.visit(ctx)
                if sub:
                    collected.extend(_expand(sub))
            elif hasattr(act, 'execute') and not isinstance(act, (launch.actions.DeclareLaunchArgument, SetLaunchConfiguration)):
                try:
                    sub = act.visit(ctx)
                    if sub:
                        collected.extend(_expand(sub))
                except Exception:
                    pass
            elif isinstance(act, (launch.actions.DeclareLaunchArgument, SetLaunchConfiguration)):
                act.visit(ctx)
        return collected

    expanded = _expand([inc])
    type_names = [type(a).__name__ for a in expanded]
    node_count = type_names.count('Node')
    assert node_count >= 16, f'Expected >=16 ROS nodes across 4 arenas (tf/gz/bridges/thruster_manager), got: {node_count} (types: {set(type_names)})'
    assert os.path.exists('/tmp/open_ocean_target.sdf'), 'Expected /tmp/open_ocean_target.sdf generated during launch expansion'
    with open('/tmp/open_ocean_target.sdf', 'r', encoding='utf-8') as f:
        runtime_sdf = f.read()
    assert '<model name="arena4_obstacle_pillar_6">' in runtime_sdf
    print(f'[PASS] ROS 2 launch expansion for num_arenas=4, camera=false succeeded ({len(expanded)} actions, {node_count} nodes)')


def test_multi_arena_runner_isolation_and_parity():
    rclpy.init()
    multi = MultiArenaRunner(num_arenas=4, arena_spacing=50.0, use_sim_time=False)
    single = EpisodeRunner(node_name='single_parity_check')
    try:
        assert len(multi.slots) == 4
        assert multi.slots[1].origin == (50.0, 0.0)
        assert multi.slots[3].origin == (150.0, 0.0)

        # Inject world odometry on slot 1 (origin (50, 0)) -> local pos must be [1.2, -0.5, -1.2]
        odom = Odometry()
        odom.pose.pose.position = Point(x=51.2, y=-0.5, z=-1.2)
        odom.pose.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        odom.twist.twist = Twist(linear=Vector3(x=0.3, y=0.0, z=-0.1), angular=Vector3(x=0.0, y=0.0, z=0.05))
        multi.slots[1].odom_callback(odom)
        assert np.allclose(multi.slots[1].pos_local, np.array([1.2, -0.5, -1.2]), atol=1e-6)
        assert np.allclose(multi.slots[0].pos_local, np.array([0.0, 0.0, -1.0]), atol=1e-6)

        # Independent sonar isolation across slots
        scan_clear = LaserScan(range_min=0.2, range_max=20.0, ranges=[20.0] * 360)
        scan_hit = LaserScan(range_min=0.2, range_max=20.0, ranges=[20.0] * 359 + [0.25])
        multi.slots[0].sonar_callback(scan_clear)
        multi.slots[1].sonar_callback(scan_hit)
        assert not multi.slots[0].collision_detected
        assert multi.slots[1].collision_detected

        obs = multi.slots[1].get_sonar_nav_observation(np.array([3.5, 1.5, -1.5]))
        assert obs.shape == (53,)
        act = multi.slots[1].nn.forward(obs)
        assert act.shape == (4,) and np.all(act >= -1.0) and np.all(act <= 1.0)
        print('[PASS] MultiArenaRunner single-node isolation, local coordinates, and 53->4 inference verified')

        # Fitness parity check across cases
        cases = [
            dict(initial_dist=4.5, final_dist=0.3, reached_target=True, steps_taken=80, max_steps=200, collision=False, surface_breach=False, total_energy=12.3, accumulated_progress=630.0, min_dist=0.3, proximity_penalty=5.4),
            dict(initial_dist=4.5, final_dist=2.1, reached_target=False, steps_taken=45, max_steps=200, collision=True, surface_breach=True, total_energy=8.1, accumulated_progress=360.0, min_dist=2.1, proximity_penalty=22.0),
        ]
        for kwargs in cases:
            f_single = single.compute_fitness(**kwargs)
            f_shared = compute_fitness_metrics(**kwargs)
            assert f_single == f_shared, f'Fitness parity mismatch: {f_single} vs {f_shared}'
        print('[PASS] 100% fitness parity verified between single-arena and multi-arena')

        cfg_a1 = resolve_arena_config(1)
        cfg_a4 = resolve_arena_config(4)
        assert cfg_a1['namespace'] == 'bluerov2_1' and cfg_a1['pillar_prefix'] == 'arena1_obstacle_pillar'
        assert cfg_a4['namespace'] == 'bluerov2_4' and cfg_a4['origin'] == (150.0, 0.0)
        print('[PASS] evaluate_model.resolve_arena_config verified')
        print('================ ALL MULTI-ARENA TESTS PASSED! ================\n')
    finally:
        multi.stop_all()
        single.motion.stop()
        multi.destroy_node()
        single.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    test_arena_configs_and_sdf()
    test_multi_arena_runner_isolation_and_parity()
