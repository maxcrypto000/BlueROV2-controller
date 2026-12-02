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
        assert 'ignition-gazebo-sensors-system' in sdf4
        assert 'ignition-gazebo-imu-system' in sdf4

        sdf_nosens_path = os.path.join(tmpdir, 'world_nosens.sdf')
        mod.generate_world_sdf(sdf_nosens_path, num_arenas=4, arena_spacing=50.0, obstacle=False, sensors=False)
        with open(sdf_nosens_path, 'r', encoding='utf-8') as f:
            sdf_ns = f.read()
        assert 'ignition-gazebo-sensors-system' not in sdf_ns
        assert 'ignition-gazebo-imu-system' not in sdf_ns
        assert 'obstacle_pillar' not in sdf_ns
    print('[PASS] generate_world_sdf validated for num_arenas=1, num_arenas=4, and sensors=False/obstacle=False')

    # Test full ROS 2 launch expansion for num_arenas=4 (without spawning Gazebo processes)
    import launch
    from launch.actions import ExecuteLocal, GroupAction, IncludeLaunchDescription, OpaqueFunction, SetLaunchConfiguration
    from launch.launch_description_sources import PythonLaunchDescriptionSource

    def _expand(actions, ctx):
        collected = []
        for act in actions:
            collected.append(act)
            if isinstance(act, launch.LaunchDescription):
                collected.extend(_expand(act.entities, ctx))
            elif isinstance(act, ExecuteLocal):
                # Leaf action (Node / ExecuteProcess): collect without executing OS process
                continue
            elif isinstance(act, (IncludeLaunchDescription, OpaqueFunction, GroupAction)):
                sub = act.visit(ctx)
                if sub:
                    collected.extend(_expand(sub, ctx))
            elif hasattr(act, 'execute') and not isinstance(act, (launch.actions.DeclareLaunchArgument, SetLaunchConfiguration)):
                try:
                    sub = act.visit(ctx)
                    if sub:
                        collected.extend(_expand(sub, ctx))
                except Exception:
                    pass
            elif isinstance(act, (launch.actions.DeclareLaunchArgument, SetLaunchConfiguration)):
                act.visit(ctx)
        return collected

    # Case A: sensors:=true, obstacle:=true
    ctx_full = launch.LaunchContext()
    inc_full = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(launch_path),
        launch_arguments={
            'num_arenas': '4',
            'camera': 'false',
            'sensors': 'true',
            'obstacle': 'true',
            'gui': 'false',
        }.items(),
    )
    expanded_full = _expand([inc_full], ctx_full)
    type_names = [type(a).__name__ for a in expanded_full]
    node_count = type_names.count('Node')
    assert node_count >= 16, f'Expected >=16 ROS nodes across 4 arenas, got: {node_count} (types: {set(type_names)})'
    assert os.path.exists('/tmp/open_ocean_target.sdf'), 'Expected /tmp/open_ocean_target.sdf generated during launch expansion'
    with open('/tmp/open_ocean_target.sdf', 'r', encoding='utf-8') as f:
        runtime_sdf_full = f.read()
    assert '<model name="arena4_obstacle_pillar_6">' in runtime_sdf_full
    assert 'ignition-gazebo-sensors-system' in runtime_sdf_full
    assert 'ignition-gazebo-imu-system' in runtime_sdf_full

    # Case B: sensors:=false, obstacle:=false (synthetic headless training mode)
    ctx_fast = launch.LaunchContext()
    inc_fast = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(launch_path),
        launch_arguments={
            'num_arenas': '4',
            'camera': 'false',
            'sensors': 'false',
            'obstacle': 'false',
            'gui': 'false',
        }.items(),
    )
    _expand([inc_fast], ctx_fast)
    with open('/tmp/open_ocean_target.sdf', 'r', encoding='utf-8') as f:
        runtime_sdf_fast = f.read()
    assert 'ignition-gazebo-sensors-system' not in runtime_sdf_fast, 'sensors:=false still emitted sensors plugin'
    assert 'ignition-gazebo-imu-system' not in runtime_sdf_fast, 'sensors:=false still emitted imu plugin'
    assert 'obstacle_pillar' not in runtime_sdf_fast, 'obstacle:=false still spawned obstacle pillars'
    print(f'[PASS] ROS 2 launch expansion validated for both sensors=true/obstacle=true and sensors=false/obstacle=false ({node_count} nodes)')


def test_multi_arena_runner_isolation_and_parity():
    rclpy.init()
    multi = MultiArenaRunner(num_arenas=4, arena_spacing=50.0, use_sim_time=False)
    legacy_multi = MultiArenaRunner(num_arenas=2, arena_spacing=50.0, input_size=53, node_name='legacy_multi_check', use_sim_time=False)
    single = EpisodeRunner(node_name='single_parity_check')
    try:
        assert len(multi.slots) == 4
        assert multi.use_synthetic_perception is True
        assert multi.teleport_gazebo_obstacles is False
        assert multi.nn.input_size == 80 and multi.nn.param_count == 2724
        assert all(s.sonar_sub is None for s in multi.slots)
        assert multi.slots[1].origin == (50.0, 0.0)
        assert multi.slots[3].origin == (150.0, 0.0)

        # Inject world odometry on all slots -> wait_for_sensors must succeed with odom-only (no sonar needed!)
        odom = Odometry()
        odom.pose.pose.position = Point(x=51.2, y=-0.5, z=-1.2)
        odom.pose.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        odom.twist.twist = Twist(linear=Vector3(x=0.3, y=0.0, z=-0.1), angular=Vector3(x=0.0, y=0.0, z=0.05))
        for idx, slot in enumerate(multi.slots):
            slot_odom = Odometry()
            slot_odom.pose.pose.position = Point(x=slot.origin[0] + 1.2, y=-0.5, z=-1.2)
            slot_odom.pose.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
            slot_odom.twist.twist = Twist(linear=Vector3(x=0.3, y=0.0, z=-0.1), angular=Vector3(x=0.0, y=0.0, z=0.05))
            if idx == 0:
                continue
            slot.odom_callback(slot_odom)
        assert not multi.wait_for_sensors(slots=multi.slots[:1], timeout=0.05)
        multi.slots[0].odom_callback(Odometry())
        assert multi.wait_for_sensors(timeout=0.5), 'wait_for_sensors failed on odom-only synthetic slots'
        assert np.allclose(multi.slots[1].pos_local, np.array([1.2, -0.5, -1.2]), atol=1e-6)

        # Synthetic 3D observation (80 inputs) & 80->4 forward pass
        multi.setup_scenario_all_arenas(
            np.array([3.5, 1.5, -1.5]),
            np.array([[2.0, -0.5, -1.5], [-1.5, 1.2, -1.5]]),
        )
        obs_80 = multi.slots[1].get_synthetic_3d_observation(multi.target_local, multi.obstacles_local)
        assert obs_80.shape == (80,)
        act_80 = multi.slots[1].nn.forward(obs_80)
        assert act_80.shape == (4,) and np.all(act_80 >= -1.0) and np.all(act_80 <= 1.0)
        print('[PASS] MultiArenaRunner 80-input 3D synthetic perception, odom-only readiness, and skip-teleport verified')

        # Legacy 53-dim sonar isolation & obstacle teleport preservation
        assert legacy_multi.use_synthetic_perception is False
        assert legacy_multi.teleport_gazebo_obstacles is True
        legacy_multi.slots[1].odom_callback(odom)
        assert np.allclose(legacy_multi.slots[1].pos_local, np.array([1.2, -0.5, -1.2]), atol=1e-6)
        assert np.allclose(legacy_multi.slots[0].pos_local, np.array([0.0, 0.0, -1.0]), atol=1e-6)

        scan_clear = LaserScan(range_min=0.2, range_max=20.0, ranges=[20.0] * 360)
        scan_hit = LaserScan(range_min=0.2, range_max=20.0, ranges=[20.0] * 359 + [0.25])
        legacy_multi.slots[0].sonar_callback(scan_clear)
        legacy_multi.slots[1].sonar_callback(scan_hit)
        assert not legacy_multi.slots[0].collision_detected
        assert legacy_multi.slots[1].collision_detected

        obs = legacy_multi.slots[1].get_sonar_nav_observation(np.array([3.5, 1.5, -1.5]))
        assert obs.shape == (53,)
        act = legacy_multi.slots[1].nn.forward(obs)
        assert act.shape == (4,) and np.all(act >= -1.0) and np.all(act <= 1.0)
        print('[PASS] Legacy MultiArenaRunner 53->4 sonar isolation & teleport flag preserved')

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
        legacy_multi.stop_all()
        single.motion.stop()
        multi.destroy_node()
        legacy_multi.destroy_node()
        single.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    test_arena_configs_and_sdf()
    test_multi_arena_runner_isolation_and_parity()
