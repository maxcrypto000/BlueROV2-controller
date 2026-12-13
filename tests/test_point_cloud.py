#!/usr/bin/env python3
"""
Pure-NumPy unit tests for the sensor-agnostic 3D synthetic perception pipeline.
Runs directly on host Python (no ROS 2 dependency) as well as inside Docker.
"""

import time
import numpy as np
from sviluppo2.point_cloud import (
    DEFAULT_NONLINEAR_SCALE,
    DEFAULT_RANGE_MAX,
    ELEVATION_BANDS,
    NUM_AZIMUTH_SECTORS,
    SPHERICAL_GRID_SIZE,
    compute_synthetic_spherical_obs,
    encode_point_cloud_spherical,
    hyperbolic_proximity,
    raycast_cylinders_point_cloud,
)


def test_empty_obstacles():
    pos = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    pts = raycast_cylinders_point_cloud(pos, quat, np.zeros((0, 3), dtype=np.float64))
    assert pts.shape == (0, 3), f"Expected empty (0, 3), got {pts.shape}"
    grid = encode_point_cloud_spherical(pts)
    assert grid.shape == (SPHERICAL_GRID_SIZE,)
    assert np.all(grid == 0.0), "Expected all-zero spherical grid for empty cloud"
    print("[PASS] Empty obstacle cloud -> empty (0, 3) point cloud & zero 72-dim grid")


def test_single_cylinder_exact_range_and_sectors():
    pos = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    obs = np.array([[2.0, 0.0, -1.5]], dtype=np.float64)  # r=0.30 -> front face at x=1.70

    # Custom dead-ahead horizontal ray checks exact lateral hit distance 1.70 m
    exact_ray = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    pts_exact = raycast_cylinders_point_cloud(pos, quat, obs, ray_dirs_body=exact_ray)
    assert pts_exact.shape == (1, 3), f"Expected 1 exact hit, got {pts_exact.shape}"
    assert np.allclose(pts_exact[0], np.array([1.70, 0.0, 0.0], dtype=np.float32), atol=1e-4)

    grid, pts = compute_synthetic_spherical_obs(pos, quat, obs)
    assert pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0
    expected_prox = float(hyperbolic_proximity(np.array([1.70]))[0])

    # Cylinder spans z in [-4.0, +1.0], so from z=-1.0 it fills sector 0 across all 3 elevation bands
    for band in range(len(ELEVATION_BANDS)):
        val = float(grid[band * NUM_AZIMUTH_SECTORS + 0])
        assert val > 0.0, f"Expected non-zero proximity in band {band} sector 0"
        if band == 1:
            # Horizontal band hits near 1.70m / cos(el) -> very close to hyperbolic_proximity(1.70)
            assert abs(val - expected_prox) < 0.03, f"Middle band prox {val:.4f} vs expected {expected_prox:.4f}"
    # Backward sector 12 must be 0.0
    for band in range(len(ELEVATION_BANDS)):
        assert grid[band * NUM_AZIMUTH_SECTORS + 12] == 0.0
    print(f"[PASS] Single cylinder exact 1.70m hit & 3x24 sector mapping verified (prox={expected_prox:.4f})")


def test_vertical_bands_and_caps():
    pos = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    # Floating 3D box strictly ABOVE the robot (z=0.0, sz=0.5 -> z in [-0.25, +0.25])
    # Distance ~1.2m, dz in [+0.75, +1.25] -> el in [32 deg, 46 deg] -> strictly Band 2 ([+12, +45])
    box_above = np.array([[1.5, 0.0, 0.0, 0.60, 0.60, 0.50, 0.0]], dtype=np.float64)
    grid_up, pts_up = compute_synthetic_spherical_obs(
        pos, quat, np.empty((0, 3), dtype=np.float64), boxes_local=box_above
    )
    assert len(pts_up) > 0, "Expected hits on upper 3D box"
    assert np.all(grid_up[0:48] == 0.0), f"Upper box leaked into lower/middle bands: {grid_up[0:48].max()}"
    assert np.max(grid_up[48:72]) > 0.0, "Upper box missing from top elevation band"

    # Grounded vertical pillars extend down to z=-20m (matching XY collision depth), so visible even below z=-4m
    deep_pos = np.array([0.0, 0.0, -5.0], dtype=np.float64)
    grid_deep, pts_deep = compute_synthetic_spherical_obs(deep_pos, quat, np.array([[2.0, 0.0, -1.5]]))
    assert len(pts_deep) > 0 and grid_deep[24] > 0.0, "Deep pillar must remain visible at z=-5.0m"

    # Short floating cylinder strictly BELOW the robot (z=-2.0, h=0.5 -> z in [-2.25, -1.75])
    obs_below = np.array([[1.5, 0.0, -2.0]], dtype=np.float64)
    grid_dn, pts_dn = compute_synthetic_spherical_obs(pos, quat, obs_below, pillar_radius=0.30, pillar_height=0.50)
    assert len(pts_dn) > 0, "Expected hits on lower cylinder"
    assert np.all(grid_dn[24:72] == 0.0), f"Lower cylinder leaked into middle/upper bands: {grid_dn[24:72].max()}"
    assert np.max(grid_dn[0:24]) > 0.0, "Lower cylinder missing from bottom elevation band"

    # Direct vertical ray hitting the top circular cap of a cylinder below
    ray_down = np.array([[0.0, 0.0, -1.0]], dtype=np.float64)
    pts_cap = raycast_cylinders_point_cloud(
        pos_local=np.array([0.0, 0.0, 1.0]),
        quat_world=quat,
        obstacles_local=np.array([[0.1, 0.0, -1.0]]),  # top cap at z = -1.0 + 1.0 = 0.0
        pillar_radius=0.50,
        pillar_height=2.0,
        ray_dirs_body=ray_down,
    )
    assert pts_cap.shape == (1, 3) and np.isclose(abs(pts_cap[0, 2]), 1.0, atol=1e-4)
    print("[PASS] Vertical finite-height bands (SOTTO/ORIZZ/SOPRA) and circular cap intersections verified")


def test_line_of_sight_occlusion():
    pos = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    # Pillar #2 at x=3.5 is directly behind Pillar #1 at x=2.0 (both r=0.30)
    obs = np.array([[2.0, 0.0, -1.5], [3.5, 0.0, -1.5]], dtype=np.float64)
    pts = raycast_cylinders_point_cloud(pos, quat, obs)
    assert len(pts) > 0
    # Every forward point near |y| < 0.25 must stop at pillar #1 (x <= 2.15), never pass through to pillar #2 (~3.2)
    forward_pts = pts[np.abs(pts[:, 1]) < 0.25]
    assert len(forward_pts) > 0
    assert np.all(forward_pts[:, 0] < 2.2), f"Occlusion failed, saw hidden rear cylinder: {forward_pts}"
    print("[PASS] True 3D line-of-sight occlusion verified (rear pillar occluded by front pillar)")


def test_rotation_invariance_and_tilt():
    pos = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    # 90-degree yaw rotation: cylinder at world +Y [0, 2.0, -1.5] matches yaw=0 cylinder at [2.0, 0, -1.5]
    q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q_yaw90 = np.array([0.0, 0.0, np.sin(np.pi / 4.0), np.cos(np.pi / 4.0)], dtype=np.float64)

    grid_ref, _ = compute_synthetic_spherical_obs(pos, q_id, np.array([[2.0, 0.0, -1.5]]))
    grid_rot, _ = compute_synthetic_spherical_obs(pos, q_yaw90, np.array([[0.0, 2.0, -1.5]]))
    assert np.allclose(grid_ref, grid_rot, atol=1e-5), "Yaw rotation invariance failed"

    # Pitch-up by +30 deg looks up at a cylinder at [1.5, 0, 0.0] -> moves it into robot's middle band
    half_p = np.radians(-30.0) / 2.0  # pitch up (+X -> +Z) is negative rotation around +Y
    q_pitch_up = np.array([0.0, np.sin(half_p), 0.0, np.cos(half_p)], dtype=np.float64)
    grid_tilted, _ = compute_synthetic_spherical_obs(
        pos, q_pitch_up, np.array([[1.5, 0.0, 0.0]]), pillar_radius=0.30, pillar_height=0.50
    )
    assert np.max(grid_tilted[24:48]) > 0.0, "Pitch tilt did not shift elevated obstacle into middle body band"
    print("[PASS] 3D quaternion yaw invariance and pitch band response verified")


def test_permutation_invariance_and_augmentation():
    pos = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    obs = np.array([[2.0, 0.3, -1.5], [-1.5, 1.8, -1.5], [0.5, -2.2, -1.5]], dtype=np.float64)

    grid_a, pts = compute_synthetic_spherical_obs(pos, quat, obs)
    rng = np.random.RandomState(123)
    perm = rng.permutation(len(pts))
    grid_b = encode_point_cloud_spherical(pts[perm])
    assert np.array_equal(grid_a, grid_b), "Encoder is not strictly permutation-invariant"

    # Deterministic check when noise=0, dropout=0
    pts_det1 = raycast_cylinders_point_cloud(pos, quat, obs, noise_std=0.0, dropout_prob=0.0)
    pts_det2 = raycast_cylinders_point_cloud(pos, quat, obs, noise_std=0.0, dropout_prob=0.0)
    assert np.array_equal(pts_det1, pts_det2)

    # Stochastic dropout & noise check
    pts_noisy = raycast_cylinders_point_cloud(pos, quat, obs, noise_std=0.05, dropout_prob=0.25, rng=rng)
    assert 0 < len(pts_noisy) < len(pts_det1), (
        f"Expected dropout to reduce point count (~25%): base={len(pts_det1)}, noisy={len(pts_noisy)}"
    )
    ranges_noisy = np.linalg.norm(pts_noisy, axis=1)
    assert np.all((ranges_noisy >= 0.199) & (ranges_noisy <= DEFAULT_RANGE_MAX + 1e-4))
    print(f"[PASS] Permutation invariance and training noise/dropout verified (base={len(pts_det1)}, drop25%={len(pts_noisy)})")


def test_performance_benchmark():
    pos = np.array([0.2, -0.3, -1.2], dtype=np.float64)
    quat = np.array([0.0, 0.0, 0.3826834, 0.9238795], dtype=np.float64)
    obs_6 = np.array([
        [1.6, 0.0, -1.5],
        [0.0, 1.8, -1.5],
        [-1.6, 0.0, -1.5],
        [0.0, -1.8, -1.5],
        [1.8, 1.8, -1.5],
        [-1.8, -1.8, -1.5],
    ], dtype=np.float64)

    # Warm-up
    compute_synthetic_spherical_obs(pos, quat, obs_6)

    n_iters = 500
    t0 = time.perf_counter()
    for _ in range(n_iters):
        compute_synthetic_spherical_obs(pos, quat, obs_6)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    assert elapsed_ms < 1.0, f"Synthetic 3D perception too slow: {elapsed_ms:.3f} ms/step (limit < 1.0 ms)"
    print(f"[PASS] Vectorized raycast + spherical encoding speed: {elapsed_ms:.3f} ms/call (< 1.0 ms limit)")


if __name__ == '__main__':
    print("\n================ 3D POINT CLOUD PERCEPTION TEST ================")
    test_empty_obstacles()
    test_single_cylinder_exact_range_and_sectors()
    test_vertical_bands_and_caps()
    test_line_of_sight_occlusion()
    test_rotation_invariance_and_tilt()
    test_permutation_invariance_and_augmentation()
    test_performance_benchmark()
    print("================ ALL POINT CLOUD TESTS PASSED! ================\n")
