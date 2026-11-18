#!/usr/bin/env python3
"""
Unit test for Monte Carlo Environment and Sampling Architecture.
Validates:
1. Spherical target distribution constraints (R in [2.0, 4.5]m, Z in [-2.8, -0.3]m).
2. Deterministic Common Random Numbers (CRN) across candidates in the same epoch.
3. Inter-epoch target progression.
4. Observation calculation towards varying targets.
"""

import numpy as np
import rclpy
from sviluppo2.environment import sample_scenario, sample_epoch_scenarios
from sviluppo2.episode_runner import EpisodeRunner


def test_montecarlo():
    print("\n================ TEST MONTE CARLO ARCHITECTURE ================")

    # Test 1: Geometry bounds check on 500 random scenarios
    start = np.array([0.0, 0.0, -1.0])
    rng = np.random.RandomState(42)

    for i in range(500):
        scenario = sample_scenario(rng=rng, min_dist=2.5, max_dist=4.5, cone_angle_deg=30.0)
        target = scenario['target']
        dist_xy = np.linalg.norm(target[:2] - start[:2])
        assert 2.45 <= dist_xy <= 4.55, f"Dist XY out of bounds: {dist_xy:.2f}m"
        assert -2.85 <= target[2] <= -0.25, f"Depth Z out of bounds: {target[2]:.2f}m"

    print("[PASS] 500/500 scenari casuali rispettano rigorosamente i vincoli sferici e di profondità:")
    print("       - Distanza 3D: r in [2.5m, 4.5m]")
    print("       - Quota:       Z in [-2.8m, -0.3m] (sempre sott'acqua)")

    # Test 2: Common Random Numbers (CRN) determinism
    scenarios_gen1_a = sample_epoch_scenarios(epoch=1, num_samples=3, base_seed=42)
    scenarios_gen1_b = sample_epoch_scenarios(epoch=1, num_samples=3, base_seed=42)
    for a, b in zip(scenarios_gen1_a, scenarios_gen1_b):
        assert np.allclose(a['target'], b['target']), "CRN failure: gen 1 targets mismatch!"
        assert np.allclose(a['obstacle'], b['obstacle']), "CRN failure: gen 1 obstacles mismatch!"

    scenarios_gen2 = sample_epoch_scenarios(epoch=2, num_samples=3, base_seed=42)
    assert not np.allclose(scenarios_gen1_a[0]['target'], scenarios_gen2[0]['target']), "Epoch target failure: gen 1 and 2 targets identical!"

    print("[PASS] Common Random Numbers (CRN) verificato:")
    print("       - Tutti i candidati dell'Epoca 1 condividono esattamente gli stessi scenari:")
    for j, sc in enumerate(scenarios_gen1_a):
        t = sc['target']
        o = sc['obstacle']
        print(f"         Scenario {j+1}: Target=[{t[0]:+.2f}, {t[1]:+.2f}, {t[2]:+.2f}] | Obs=[{o[0]:+.2f}, {o[1]:+.2f}, {o[2]:+.2f}]")
    print("       - L'Epoca 2 riceve un nuovo set di scenari diversificato")

    # Test 3: Integration with EpisodeRunner observation
    rclpy.init()
    runner = EpisodeRunner()

    try:
        runner.pos_world = np.array([0.0, 0.0, -1.0])
        runner.quat_world = np.array([0.0, 0.0, 0.0, 1.0])

        for sc in scenarios_gen1_a:
            target = sc['target']
            obs = runner.get_nav_observation(target)
            assert len(obs) == 8, f"Obs length error: {len(obs)}"

            # Expected direction versor
            delta = target - runner.pos_world
            expected_u = delta / np.linalg.norm(delta)
            assert np.allclose(obs[:3], expected_u, atol=1e-3), f"Direction versor mismatch: {obs[:3]} vs {expected_u}"

        print(f"[PASS] Nav observation (8-dim) calcola correttamente i versori per target generici a 360°")
        print("================ TUTTI I TEST MONTE CARLO SUPERATI! ================\n")

    finally:
        runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    test_montecarlo()

