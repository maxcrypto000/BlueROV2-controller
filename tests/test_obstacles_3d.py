#!/usr/bin/env python3
"""
Unit tests for 3D oriented box (OBB) raycasting, seafloor plane, surface distance math,
and unified 3D Standard/Hard scenario generation.
"""

import os
import sys
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from sviluppo2.environment import BOX_ARCHETYPES, sample_scenario, sample_epoch_scenarios, sample_validation_scenarios
from sviluppo2.point_cloud import (
    DEFAULT_FLOOR_Z,
    compute_synthetic_spherical_obs,
    point_to_boxes_surface_dist,
    raycast_scene_point_cloud,
)


def test_point_to_boxes_surface_dist():
    # Axis-aligned box centered at (2, 0, -1), size (1, 2, 1) -> X in [1.5, 2.5], Y in [-1, 1], Z in [-1.5, -0.5]
    box = np.array([[2.0, 0.0, -1.0, 1.0, 2.0, 1.0, 0.0]], dtype=np.float64)
    assert abs(point_to_boxes_surface_dist(np.array([0.0, 0.0, -1.0]), box)[0] - 1.5) < 1e-9
    assert abs(point_to_boxes_surface_dist(np.array([2.0, 0.0, -1.0]), box)[0] - 0.0) < 1e-9  # inside
    assert abs(point_to_boxes_surface_dist(np.array([2.0, 0.0, -2.0]), box)[0] - 0.5) < 1e-9  # below

    # Rotated 90 deg around Z -> now X in [1.0, 3.0], Y in [-0.5, 0.5]
    box_rot = np.array([[2.0, 0.0, -1.0, 1.0, 2.0, 1.0, np.pi / 2.0]], dtype=np.float64)
    assert abs(point_to_boxes_surface_dist(np.array([0.0, 0.0, -1.0]), box_rot)[0] - 1.0) < 1e-9
    assert abs(point_to_boxes_surface_dist(np.array([2.0, 1.5, -1.0]), box_rot)[0] - 1.0) < 1e-9


def test_elevation_band_discrimination():
    pos = np.array([0.0, 0.0, -1.5], dtype=np.float64)
    quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    empty_pillars = np.empty((0, 3), dtype=np.float64)

    # 1. Suspended horizontal bar at robot depth (2.0m ahead): lights up Band 1 only (Band 0 & Band 2 clear!)
    bar = np.array([[2.0, 0.0, -1.5, 0.45, 3.20, 0.50, 0.0]], dtype=np.float64)
    g_bar, _ = compute_synthetic_spherical_obs(pos, quat, empty_pillars, boxes_local=bar, floor_z=None)
    assert g_bar[24] > 0.40, f"Expected front middle band hit, got {g_bar[24]}"
    assert g_bar[0] == 0.0, f"Expected bottom band clear below bar, got {g_bar[0]}"
    assert g_bar[48] == 0.0, f"Expected top band clear above bar, got {g_bar[48]}"

    # 2. Overhang wall (Z in [-1.6, +0.6]): lights up Band 1 + Band 2, leaves Band 0 clear!
    overhang = np.array([[2.0, 0.0, -0.5, 0.45, 3.40, 2.20, 0.0]], dtype=np.float64)
    g_ov, _ = compute_synthetic_spherical_obs(pos, quat, empty_pillars, boxes_local=overhang, floor_z=None)
    assert g_ov[24] > 0.40 and g_ov[48] > 0.35
    assert g_ov[0] == 0.0, f"Expected bottom band open under overhang, got {g_ov[0]}"

    # 3. Sill wall from floor (Z in [-3.8, -1.85]) seen from Z=-1.5: lights up Band 0, leaves Band 2 clear!
    sill = np.array([[2.0, 0.0, -2.825, 0.45, 3.40, 1.95, 0.0]], dtype=np.float64)
    g_sill, _ = compute_synthetic_spherical_obs(pos, quat, empty_pillars, boxes_local=sill, floor_z=None)
    assert g_sill[0] > 0.30, f"Expected bottom band hit on sill, got {g_sill[0]}"
    assert g_sill[48] == 0.0, f"Expected top band open above sill, got {g_sill[48]}"

    # 4. Seafloor plane at Z=-3.5 seen from Z=-2.5: strong in Band 0, weak far-range hit in -6 deg Band 1, zero in Band 2
    pos_low = np.array([0.0, 0.0, -2.5], dtype=np.float64)
    g_floor, _ = compute_synthetic_spherical_obs(pos_low, quat, empty_pillars, boxes_local=None, floor_z=DEFAULT_FLOOR_Z)
    assert np.all(g_floor[0:24] > 0.30), "Expected strong seafloor signal across all 24 Band-0 sectors"
    assert g_floor[24:48].max() < 0.15, f"Expected only weak far-range floor hit in Band 1, got {g_floor[24:48].max()}"
    assert g_floor[48:72].max() == 0.0, "Expected Band 2 completely clear of seafloor"


def test_occlusion_between_pillar_and_box():
    pos = np.array([0.0, 0.0, -1.5], dtype=np.float64)
    quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    # Near box at x=2.0 (front face x=1.775) occludes far pillar at x=4.0
    box = np.array([[2.0, 0.0, -1.5, 0.45, 3.20, 2.0, 0.0]], dtype=np.float64)
    pillar = np.array([[4.0, 0.0, -1.5]], dtype=np.float64)
    pts = raycast_scene_point_cloud(pos, quat, pillar, boxes_local=box, floor_z=None)
    front_pts = pts[(pts[:, 0] > 0.0) & (np.abs(pts[:, 1]) < 0.3) & (np.abs(pts[:, 2]) < 0.3)]
    assert len(front_pts) > 0
    assert np.all(front_pts[:, 0] < 2.1), f"Far pillar leaked through front box: {front_pts}"


def test_unified_3d_scenario_generator():
    start = np.array([0.0, 0.0, -1.0])
    seen_types = set()
    for hard in (False, True):
        for seed in range(20000, 20100):
            s = sample_scenario(seed=seed, hard=hard, enable_3d_obstacles=True)
            assert s['is_3d'] is True
            assert s['floor_z'] == DEFAULT_FLOOR_Z
            assert len(s['boxes']) >= 1, f"Missing 3D box on seed={seed}, hard={hard}"
            assert len(s['boxes']) == len(s['box_types'])
            seen_types.update(s['box_types'])

            # Strict safety clearances from start and target
            b_start = point_to_boxes_surface_dist(start, s['boxes']).min()
            b_tgt = point_to_boxes_surface_dist(s['target'], s['boxes']).min()
            assert b_start >= 0.94, f"Box too close to start ({b_start:.2f}m) on seed={seed}"
            assert b_tgt >= 0.89, f"Box too close to target ({b_tgt:.2f}m) on seed={seed}"
            if len(s['obstacles']) > 0:
                p_start = np.linalg.norm(s['obstacles'][:, :2] - start[:2], axis=1).min()
                p_tgt = np.linalg.norm(s['obstacles'][:, :2] - s['target'][:2], axis=1).min()
                assert p_start >= 1.09
                assert p_tgt >= 0.99

    assert seen_types == set(BOX_ARCHETYPES.keys()), f"Not all archetypes sampled: {seen_types}"

    # Verify epoch and validation batch helpers pass enable_3d_obstacles cleanly
    ep_scens = sample_epoch_scenarios(epoch=1, num_samples=8, hard_ratio=0.5, enable_3d_obstacles=True)
    assert len(ep_scens) == 8 and all(sc['is_3d'] for sc in ep_scens)
    val_scens = sample_validation_scenarios(num_episodes=20, hard_ratio=0.8, enable_3d_obstacles=True)
    assert len(val_scens) == 20 and all(sc['is_3d'] for sc in val_scens)


def test_floor_domain_randomization():
    ep = sample_epoch_scenarios(
        epoch=1, num_samples=8, hard_ratio=0.5, enable_3d_obstacles=True, randomize_floor=True
    )
    assert len(ep) == 8
    modes = [s['floor_mode'] for s in ep]
    assert modes.count('shallow') == 4, f"Expected 4 shallow, got {modes}"
    assert modes.count('deep') == 2, f"Expected 2 deep, got {modes}"
    assert modes.count('none_pillars') == 1 and modes.count('none_3d') == 1, f"Unexpected open modes: {modes}"
    for s in ep:
        if s['floor_mode'] == 'shallow':
            assert s['floor_z'] == DEFAULT_FLOOR_Z
        elif s['floor_mode'] == 'deep':
            assert -7.50 <= s['floor_z'] <= -4.50
            assert 'sill' not in s['box_types'], "Floating sill should never be spawned in deep mode"
        elif s['floor_mode'] == 'none_3d':
            assert s['floor_z'] is None
            assert 'sill' not in s['box_types'], "Floating sill should never be spawned without seafloor"
            assert len(s['boxes']) >= 1
        elif s['floor_mode'] == 'none_pillars':
            assert s['floor_z'] is None
            assert len(s['boxes']) == 0 and len(s['obstacles']) >= 3

    val = sample_validation_scenarios(
        num_episodes=20, hard_ratio=0.8, enable_3d_obstacles=True, randomize_floor=True
    )
    assert len(val) == 20
    assert sum(1 for s in val if s['floor_mode'] == 'shallow') == 10
    assert sum(1 for s in val if s['floor_mode'] == 'deep') == 5
    assert sum(1 for s in val if s['floor_z'] is None) == 5


def test_corridor_scenarios_and_stratification():
    start = np.array([0.0, 0.0, -1.0])
    for f_mode in ('shallow', 'deep', 'none_3d', 'none_pillars'):
        for hard in (False, True):
            for seed in range(30000, 30015):
                s = sample_scenario(
                    seed=seed,
                    hard=hard,
                    enable_3d_obstacles=True,
                    floor_mode=f_mode,
                    corridor=True,
                )
                assert s['corridor'] is True
                assert s['box_types'][:2] == ['wall', 'wall']
                if hard and f_mode != 'none_pillars':
                    assert len(s['boxes']) >= 3, f"Expected full-width gate in hard corridor ({f_mode})"
                    if f_mode in ('deep', 'none_3d'):
                        assert 'sill' not in s['box_types'], f"Unexpected sill in {f_mode}"
                b_start = point_to_boxes_surface_dist(start, s['boxes']).min()
                b_tgt = point_to_boxes_surface_dist(s['target'], s['boxes']).min()
                assert b_start >= 0.90, f"Corridor box too close to start ({b_start:.2f}m) on {f_mode}/hard={hard}/seed={seed}"
                assert b_tgt >= 0.90, f"Corridor box too close to target ({b_tgt:.2f}m) on {f_mode}/hard={hard}/seed={seed}"
                if len(s['obstacles']) > 0:
                    p_start = np.linalg.norm(s['obstacles'][:, :2] - start[:2], axis=1).min()
                    p_tgt = np.linalg.norm(s['obstacles'][:, :2] - s['target'][:2], axis=1).min()
                    assert p_start >= 1.09 and p_tgt >= 0.99

    ep = sample_epoch_scenarios(
        epoch=1, num_samples=8, hard_ratio=0.5, enable_3d_obstacles=True, randomize_floor=True, corridor_ratio=0.375
    )
    assert len(ep) == 8
    n_corr = sum(1 for s in ep if s.get('corridor', False))
    n_hard_corr = sum(1 for s in ep if s.get('corridor', False) and s.get('hard', False))
    n_std_corr = sum(1 for s in ep if s.get('corridor', False) and not s.get('hard', False))
    assert n_corr == 3 and n_hard_corr >= 1 and n_std_corr >= 1, f"Bad epoch corridor split: {n_corr} ({n_hard_corr}H/{n_std_corr}S)"

    val = sample_validation_scenarios(
        num_episodes=20, hard_ratio=0.8, enable_3d_obstacles=True, randomize_floor=True, corridor_ratio=0.375
    )
    assert len(val) == 20
    v_corr = sum(1 for s in val if s.get('corridor', False))
    v_hard_corr = sum(1 for s in val if s.get('corridor', False) and s.get('hard', False))
    v_std_corr = sum(1 for s in val if s.get('corridor', False) and not s.get('hard', False))
    assert v_corr == 8 and v_hard_corr >= 1 and v_std_corr >= 1, f"Bad val corridor split: {v_corr} ({v_hard_corr}H/{v_std_corr}S)"


def test_spl_and_time_bonus_fitness():
    try:
        from sviluppo2.episode_runner import compute_fitness_metrics
    except ImportError:
        return  # host Python without rclpy

    f_legacy = compute_fitness_metrics(
        initial_dist=5.0, final_dist=0.3, reached_target=True, steps_taken=100, max_steps=200
    )
    assert abs(f_legacy['time_bonus'] - 50.0) < 1e-9
    assert f_legacy['spl_bonus'] == 0.0

    f_straight = compute_fitness_metrics(
        initial_dist=5.0, final_dist=0.3, reached_target=True, steps_taken=100, max_steps=200,
        path_length_m=5.0, spl_weight=300.0, time_bonus_weight=200.0,
    )
    f_detour = compute_fitness_metrics(
        initial_dist=5.0, final_dist=0.3, reached_target=True, steps_taken=100, max_steps=200,
        path_length_m=10.0, spl_weight=300.0, time_bonus_weight=200.0,
    )
    f_crash = compute_fitness_metrics(
        initial_dist=5.0, final_dist=0.3, reached_target=True, steps_taken=100, max_steps=200,
        collision=True, path_length_m=5.0, spl_weight=300.0, time_bonus_weight=200.0,
    )
    assert abs(f_straight['spl_bonus'] - 300.0) < 1e-9
    assert abs(f_straight['time_bonus'] - 100.0) < 1e-9
    assert abs(f_detour['spl_bonus'] - 150.0) < 1e-9
    assert f_straight['total_fitness'] > f_detour['total_fitness']
    assert f_crash['spl_bonus'] == 0.0 and f_crash['time_bonus'] == 0.0


def test_sill_bias_and_heading_penalty():
    sill_count = 0
    total_shallow = 100
    for seed in range(40000, 40000 + total_shallow):
        s = sample_scenario(
            seed=seed, hard=True, enable_3d_obstacles=True, floor_mode='shallow', corridor=True, sill_bias=0.70
        )
        if 'sill' in s['box_types']:
            sill_count += 1
    assert 50 <= sill_count <= 90, f"Expected ~70%% sill bias, got {sill_count}/{total_shallow}"

    for f_mode in ('deep', 'none_3d', 'none_pillars'):
        s = sample_scenario(
            seed=40001, hard=True, enable_3d_obstacles=True, floor_mode=f_mode, corridor=True, sill_bias=0.70
        )
        assert 'sill' not in s['box_types'], f"Unexpected sill with sill_bias on {f_mode}"

    try:
        from sviluppo2.episode_runner import compute_fitness_metrics
    except ImportError:
        return
    f_base = compute_fitness_metrics(initial_dist=5.0, final_dist=0.3, reached_target=True, steps_taken=100, max_steps=200)
    f_head = compute_fitness_metrics(
        initial_dist=5.0, final_dist=0.3, reached_target=True, steps_taken=100, max_steps=200, heading_penalty=40.0
    )
    assert f_base['heading_penalty'] == 0.0
    assert abs(f_head['heading_penalty'] + 40.0) < 1e-9
    assert abs((f_base['total_fitness'] - f_head['total_fitness']) - 40.0) < 1e-9


def main():
    test_point_to_boxes_surface_dist()
    test_elevation_band_discrimination()
    test_occlusion_between_pillar_and_box()
    test_unified_3d_scenario_generator()
    test_floor_domain_randomization()
    test_corridor_scenarios_and_stratification()
    test_spl_and_time_bonus_fitness()
    test_sill_bias_and_heading_penalty()
    print('[PASS] All 3D OBB obstacle & unified scenario tests passed!')


if __name__ == '__main__':
    main()
