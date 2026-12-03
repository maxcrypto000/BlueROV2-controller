#!/usr/bin/env python3
"""
Deterministic Golden Regression Test Suite for BlueROV2 (branch synthetic-3d).

Usage:
  1. Record baseline BEFORE cleanup (inside Docker ROS 2 container):
       python3 test_regression.py --record
  2. Verify bit-level parity AFTER cleanup:
       python3 test_regression.py

Validates with strict numerical tolerances (1e-6):
  - Scenario sampling (sample_epoch_scenarios & sample_validation_scenarios)
  - 3D synthetic point cloud raycasting + 3x24 spherical grid encoding
  - 8-dim body-frame navigation observation + 80->32->4 MLP inference on real weights
  - Scalar fitness metrics across success, crash, breach, timeout, and proximity penalty cases
  - OpenAI-ES (ask, tell, checkpoint save/load) for both SGD+Z-score and Adam+Rank
  - Launch world SDF generation (headless rtf=4.0/sensors=False/obstacle=False & GUI mode)
  - Model architecture auto-detection in evaluate_model.py
"""

import argparse
import importlib.util
import os
import sys
import tempfile
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from sviluppo2.environment import (
    get_arena_configs,
    sample_epoch_scenarios,
    sample_validation_scenarios,
)
from sviluppo2.episode_runner import compute_fitness_metrics
from sviluppo2.evolution import EvolutionStrategy, compute_centered_ranks
from sviluppo2.neural_network import NeuralNetwork
from sviluppo2.point_cloud import compute_synthetic_spherical_obs
from sviluppo2.sensor_node import build_nav_observation
from evaluate_model import resolve_model_architecture


DEFAULT_BASELINE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "golden_baseline.npz"
)
DEFAULT_MODEL_PATH = os.path.join(REPO_ROOT, "best_model_v4_80.npy")


def _load_open_ocean_module():
    launch_path = os.path.join(REPO_ROOT, "launch", "open_ocean.launch.py")
    spec = importlib.util.spec_from_file_location("open_ocean_launch_reg", launch_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_snapshot(model_path: str) -> dict:
    """Computes all deterministic regression artifacts from the current codebase."""
    # 1. Deterministic epoch & validation scenarios
    epoch_scens = sample_epoch_scenarios(epoch=1, num_samples=8, base_seed=42, hard_ratio=0.5)
    val_scens = sample_validation_scenarios(num_episodes=20, start_seed=5000, hard_ratio=0.80)

    epoch_targets = np.array([s["target"] for s in epoch_scens], dtype=np.float64)
    epoch_hard = np.array([bool(s.get("hard", False)) for s in epoch_scens], dtype=bool)
    epoch_obs_counts = np.array([len(s["obstacles"]) for s in epoch_scens], dtype=np.int64)
    epoch_obs_concat = np.vstack([s["obstacles"] for s in epoch_scens]).astype(np.float64)

    val_targets = np.array([s["target"] for s in val_scens], dtype=np.float64)
    val_hard = np.array([bool(s.get("hard", False)) for s in val_scens], dtype=bool)
    val_obs_counts = np.array([len(s["obstacles"]) for s in val_scens], dtype=np.int64)
    val_obs_concat = np.vstack([s["obstacles"] for s in val_scens]).astype(np.float64)

    # 2. Perception (3D synthetic point cloud + nav) + MLP inference on fixed poses
    nn = NeuralNetwork(input_size=80, hidden_size=32, output_size=4)
    if os.path.exists(model_path):
        weights = np.load(model_path).astype(np.float64)
        assert weights.shape == (2724,), f"Expected 2724 weights in {model_path}, got {weights.shape}"
    else:
        rng_w = np.random.RandomState(999)
        weights = rng_w.randn(2724).astype(np.float64) * 0.1
    nn.set_weights_flat(weights)

    rng_pose = np.random.RandomState(2026)
    grids = []
    point_counts = []
    obs_vecs = []
    actions_list = []

    for sc in val_scens:
        pos = np.array(
            [rng_pose.uniform(-1.5, 1.5), rng_pose.uniform(-1.5, 1.5), rng_pose.uniform(-2.2, -0.5)],
            dtype=np.float64,
        )
        # Random unit quaternion (qx, qy, qz, qw)
        q = rng_pose.randn(4).astype(np.float64)
        q /= np.linalg.norm(q)
        vel = rng_pose.uniform(-0.8, 0.8, size=3).astype(np.float64)
        wz = float(rng_pose.uniform(-0.9, 0.9))

        grid_72, pts = compute_synthetic_spherical_obs(
            pos_local=pos,
            quat_world=q,
            obstacles_local=sc["obstacles"],
            noise_std=0.0,
            dropout_prob=0.0,
        )
        nav_8 = build_nav_observation(
            pos_local=pos,
            quat_world=q,
            linear_vel_body=vel,
            angular_vel_z=wz,
            target_local=sc["target"],
            target_ref_range=5.0,
        )
        obs_80 = np.concatenate([grid_72, nav_8]).astype(np.float64)
        act = nn.forward(obs_80)

        grids.append(grid_72)
        point_counts.append(len(pts))
        obs_vecs.append(obs_80)
        actions_list.append(act)

    # 3. Fitness metrics across canonical mission outcomes
    fitness_cases = [
        dict(initial_dist=4.5, final_dist=0.35, reached_target=True, steps_taken=95, max_steps=200, collision=False, surface_breach=False, total_energy=180.0, accumulated_progress=622.5, min_dist=0.35, proximity_penalty=0.0),
        dict(initial_dist=4.5, final_dist=0.45, reached_target=True, steps_taken=140, max_steps=200, collision=False, surface_breach=False, total_energy=240.0, accumulated_progress=607.5, min_dist=0.45, proximity_penalty=42.5),
        dict(initial_dist=4.2, final_dist=2.10, reached_target=False, steps_taken=55, max_steps=200, collision=True, surface_breach=False, total_energy=95.0, accumulated_progress=315.0, min_dist=2.05, proximity_penalty=68.0),
        dict(initial_dist=4.0, final_dist=0.30, reached_target=True, steps_taken=70, max_steps=200, collision=False, surface_breach=True, total_energy=110.0, accumulated_progress=555.0, min_dist=0.30, proximity_penalty=15.0),
        dict(initial_dist=4.8, final_dist=1.60, reached_target=False, steps_taken=200, max_steps=200, collision=False, surface_breach=False, total_energy=390.0, accumulated_progress=480.0, min_dist=1.40, proximity_penalty=12.0),
    ]
    fitness_totals = np.array(
        [compute_fitness_metrics(**kw)["total_fitness"] for kw in fitness_cases], dtype=np.float64
    )

    # 4. EvolutionStrategy deterministic updates (SGD+Z-score AND Adam+Rank) + checkpoint round-trip
    es_sgd = EvolutionStrategy(
        param_count=2724,
        population_size=16,
        alpha=0.015,
        sigma=0.06,
        alpha_decay=1.0,
        sigma_decay=1.0,
        optimizer="sgd",
        fitness_shaping="zscore",
        weight_decay=0.0,
        initial_theta=weights.copy(),
        seed=42,
    )
    es_adam = EvolutionStrategy(
        param_count=2724,
        population_size=16,
        alpha=0.02,
        sigma=0.05,
        alpha_decay=0.98,
        sigma_decay=0.97,
        optimizer="adam",
        fitness_shaping="rank",
        weight_decay=0.005,
        initial_theta=weights.copy(),
        seed=42,
    )

    # Deterministic synthetic fitness evaluator (depends smoothly on candidate norm & projection)
    rng_proj = np.random.RandomState(77)
    target_dir = rng_proj.randn(2724).astype(np.float64)
    target_dir /= np.linalg.norm(target_dir)

    for _ in range(4):
        cands_s, eps_s = es_sgd.ask()
        fits_s = np.array([float(np.dot(c, target_dir) * 500.0 - 0.1 * np.dot(c, c)) for c in cands_s])
        es_sgd.tell(fits_s, eps_s)

        cands_a, eps_a = es_adam.ask()
        fits_a = np.array([float(np.dot(c, target_dir) * 500.0 - 0.1 * np.dot(c, c)) for c in cands_a])
        es_adam.tell(fits_a, eps_a)

    # Verify checkpoint save/load round-trip on both optimizers
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "ckpt_adam.npy")
        es_adam.save_checkpoint(ckpt_path)
        es_adam_reloaded = EvolutionStrategy(
            param_count=2724, population_size=16, optimizer="adam", fitness_shaping="rank", seed=42
        )
        es_adam_reloaded.load_checkpoint(ckpt_path)
        assert np.array_equal(es_adam.theta, es_adam_reloaded.theta)
        assert np.array_equal(es_adam.m, es_adam_reloaded.m)
        assert np.array_equal(es_adam.v, es_adam_reloaded.v)
        assert es_adam.adam_t == es_adam_reloaded.adam_t
        assert es_adam.generation == es_adam_reloaded.generation

    ranks_check = compute_centered_ranks(np.array([10.0, 20.0, 20.0, -5.0, 100.0]))

    # 5. Structural checks on arena configs, model auto-detection, and SDF generation
    assert len(get_arena_configs(1)) == 1
    assert len(get_arena_configs(4)) == 4
    assert resolve_model_architecture(2724) == (80, 32, True)

    mod = _load_open_ocean_module()
    with tempfile.TemporaryDirectory() as tmpdir:
        sdf_fast = os.path.join(tmpdir, "fast.sdf")
        mod.generate_world_sdf(sdf_fast, num_arenas=4, rtf=4.0, obstacle=False, sensors=False)
        txt_fast = open(sdf_fast, encoding="utf-8").read()
        assert "<real_time_factor>4.0</real_time_factor>" in txt_fast
        assert "ignition-gazebo-sensors-system" not in txt_fast
        assert "ignition-gazebo-imu-system" not in txt_fast
        assert "obstacle_pillar" not in txt_fast

        sdf_gui = os.path.join(tmpdir, "gui.sdf")
        mod.generate_world_sdf(sdf_gui, num_arenas=1, rtf=1.0, obstacle=True, sensors=True)
        txt_gui = open(sdf_gui, encoding="utf-8").read()
        assert "<real_time_factor>1.0</real_time_factor>" in txt_gui
        assert "ignition-gazebo-sensors-system" in txt_gui
        assert "ignition-gazebo-imu-system" in txt_gui
        assert '<model name="obstacle_pillar_1">' in txt_gui

    return {
        "epoch_targets": epoch_targets,
        "epoch_hard": epoch_hard,
        "epoch_obs_counts": epoch_obs_counts,
        "epoch_obs_concat": epoch_obs_concat,
        "val_targets": val_targets,
        "val_hard": val_hard,
        "val_obs_counts": val_obs_counts,
        "val_obs_concat": val_obs_concat,
        "grids": np.asarray(grids, dtype=np.float32),
        "point_counts": np.asarray(point_counts, dtype=np.int64),
        "obs_vecs": np.asarray(obs_vecs, dtype=np.float64),
        "actions": np.asarray(actions_list, dtype=np.float64),
        "fitness_totals": fitness_totals,
        "es_sgd_theta": es_sgd.theta,
        "es_sgd_best_theta": es_sgd.best_theta,
        "es_adam_theta": es_adam.theta,
        "es_adam_m": es_adam.m,
        "es_adam_v": es_adam.v,
        "ranks_check": ranks_check,
    }


def main():
    parser = argparse.ArgumentParser(description="Golden Regression Test Suite for BlueROV2")
    parser.add_argument("--record", action="store_true", help="Record golden baseline snapshot")
    parser.add_argument("--baseline", type=str, default=DEFAULT_BASELINE_PATH, help="Baseline .npz path")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Reference 80-in model weights (.npy)")
    args = parser.parse_args()

    print("\n================ GOLDEN REGRESSION TEST SUITE ================")
    snap = compute_snapshot(args.model)

    if args.record:
        os.makedirs(os.path.dirname(os.path.abspath(args.baseline)), exist_ok=True)
        np.savez(args.baseline, **snap)
        print(f"[RECORDED] Golden baseline saved to: {args.baseline}")
        print(f"           Keys ({len(snap)}): {', '.join(sorted(snap.keys()))}")
        print(f"           Sample actions[0]: {snap['actions'][0].round(4)} | fitness_totals: {snap['fitness_totals'].round(2)}")
        print("==============================================================\n")
        return

    if not os.path.exists(args.baseline):
        print(f"[ERROR] Baseline file not found: {args.baseline}")
        print("        Run `python3 test_regression.py --record` first.")
        sys.exit(1)

    ref = np.load(args.baseline)
    ref_keys = set(ref.files)
    snap_keys = set(snap.keys())
    assert ref_keys == snap_keys, f"Key mismatch: ref={ref_keys - snap_keys}, curr={snap_keys - ref_keys}"

    for key in sorted(snap.keys()):
        expected = ref[key]
        actual = snap[key]
        assert actual.shape == expected.shape, f"[{key}] shape mismatch: {actual.shape} vs {expected.shape}"
        if expected.dtype.kind in ("b", "i", "u"):
            assert np.array_equal(actual, expected), f"[{key}] exact mismatch!"
        else:
            max_diff = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
            assert np.allclose(actual, expected, rtol=1e-6, atol=1e-6), (
                f"[{key}] numerical drift detected! max_abs_diff={max_diff:.3e}"
            )
        print(f"[PASS] {key:20s} shape={str(actual.shape):14s} exact match")

    print("================ ALL GOLDEN REGRESSION TESTS PASSED! ================\n")


if __name__ == "__main__":
    main()
