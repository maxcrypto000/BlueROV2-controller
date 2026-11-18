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
from sviluppo2.environment import sample_random_target, sample_epoch_targets
from sviluppo2.episode_runner import EpisodeRunner


def test_montecarlo():
    print("\n================ TEST MONTE CARLO ARCHITECTURE ================")

    # Test 1: Geometry bounds check on 500 random targets
    start = np.array([0.0, 0.0, -1.0])
    rng = np.random.RandomState(42)

    for i in range(500):
        target = sample_random_target(rng=rng, min_dist=2.0, max_dist=4.5, z_min=-2.8, z_max=-0.3)
        dist = np.linalg.norm(target - start)
        assert 1.95 <= dist <= 4.55, f"Dist out of bounds: {dist:.2f}m"
        assert -2.85 <= target[2] <= -0.25, f"Depth Z out of bounds: {target[2]:.2f}m"

    print("[PASS] 500/500 target casuali rispettano rigorosamente i vincoli sferici e di profondità:")
    print("       - Distanza 3D: r in [2.0m, 4.5m]")
    print("       - Quota:       Z in [-2.8m, -0.3m] (sempre sott'acqua)")

    # Test 2: Common Random Numbers (CRN) determinism
    targets_gen1_a = sample_epoch_targets(epoch=1, num_samples=3, base_seed=42)
    targets_gen1_b = sample_epoch_targets(epoch=1, num_samples=3, base_seed=42)
    assert np.allclose(targets_gen1_a, targets_gen1_b), "CRN failure: gen 1 targets mismatch!"

    targets_gen2 = sample_epoch_targets(epoch=2, num_samples=3, base_seed=42)
    assert not np.allclose(targets_gen1_a, targets_gen2), "Epoch target failure: gen 1 and 2 targets identical!"

    print("[PASS] Common Random Numbers (CRN) verificato:")
    print("       - Tutti i candidati dell'Epoca 1 condividono esattamente gli stessi 3 target:")
    for j, t in enumerate(targets_gen1_a):
        print(f"         Target {j+1}: [{t[0]:+.2f}, {t[1]:+.2f}, {t[2]:+.2f}] (distanza: {np.linalg.norm(t - start):.2f}m)")
    print("       - L'Epoca 2 riceve un nuovo set di target diversificato:")
    for j, t in enumerate(targets_gen2):
        print(f"         Target {j+1}: [{t[0]:+.2f}, {t[1]:+.2f}, {t[2]:+.2f}] (distanza: {np.linalg.norm(t - start):.2f}m)")

    # Test 3: Integration with EpisodeRunner observation
    rclpy.init()
    runner = EpisodeRunner()

    try:
        # Fake odometry at origin
        runner.pos_world = np.array([0.0, 0.0, -1.0])
        runner.quat_world = np.array([0.0, 0.0, 0.0, 1.0])

        for target in targets_gen1_a:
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

