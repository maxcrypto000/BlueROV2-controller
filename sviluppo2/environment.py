#!/usr/bin/env python3
"""
Environment and Target Sampling Utilities for BlueROV2 Monte Carlo Training.
Multi-Pillar Slalom Environment:
- Spherical target sampling in 3D open water:
  * Radial distance R in [3.0, 5.0] meters
  * Horizontal azimuth in [-pi, +pi] (full 360 degree coverage)
  * Depth Z strictly underwater in [-2.8, -0.3] meters
- 4 Obstacle Pillars in transit corridor:
  * Placed sequentially across 4 distance stages along the route (18-35%, 38-55%, 58-73%, 75-88%)
  * Alternating lateral offsets for natural slalom corridor
  * Rejection sampling guarantees clearance from robot (>0.70m), target (>0.70m), and between pillars (>0.85m)
- Common Random Numbers (CRN) deterministic generation per epoch
"""

from typing import Dict, Any, List, Optional
import numpy as np


def sample_scenario(
    rng: Optional[np.random.RandomState] = None,
    seed: Optional[int] = None,
    start_pos: np.ndarray = np.array([0.0, 0.0, -1.0]),
    min_dist: float = 3.0,
    max_dist: float = 5.0,
    z_min: float = -2.8,
    z_max: float = -0.3,
    num_obstacles: int = 4,
    min_inter_obstacle_dist: float = 0.85,
    min_clearance_start: float = 0.70,
    min_clearance_target: float = 0.70,
) -> Dict[str, Any]:
    """
    Samples an environment scenario with 1 Target and 4 Obstacle Pillars forming a navigable slalom:
    1. Target: randomly sampled in full 360 degrees around start_pos.
    2. 4 Pillars: staged along the trajectory with alternating lateral deviations.
    """
    if rng is None:
        rng = np.random.RandomState(seed)

    # 1. Sample Target (360 degrees, underwater)
    r_target_xy = float(rng.uniform(min_dist, max_dist))
    theta_target = float(rng.uniform(-np.pi, np.pi))
    z_target = float(rng.uniform(z_min, z_max))
    tx = float(start_pos[0] + r_target_xy * np.cos(theta_target))
    ty = float(start_pos[1] + r_target_xy * np.sin(theta_target))
    tz = float(z_target)
    target = np.array([round(tx, 3), round(ty, 3), round(tz, 3)], dtype=np.float64)

    # 2. Sample 4 Obstacles in staged slalom corridor
    stages = [
        (0.18, 0.35),
        (0.38, 0.55),
        (0.58, 0.73),
        (0.75, 0.88),
    ]
    # Alternating signs (left, right, left, right) with random first side
    initial_sign = 1 if rng.rand() > 0.5 else -1
    signs = [initial_sign, -initial_sign, initial_sign, -initial_sign]

    pillars: List[np.ndarray] = []

    for idx, (b_min, b_max) in enumerate(stages[:num_obstacles]):
        sign = signs[idx]
        placed = False
        for _ in range(120):
            alpha = float(rng.uniform(b_min, b_max))
            r_obs = alpha * r_target_xy
            # Lateral deviation angle with alternating sign
            delta_deg = sign * float(rng.uniform(12.0, 32.0)) + float(rng.uniform(-4.0, 4.0))
            theta_obs = theta_target + np.radians(delta_deg)

            ox = float(start_pos[0] + r_obs * np.cos(theta_obs))
            oy = float(start_pos[1] + r_obs * np.sin(theta_obs))
            oz = -2.0  # Pillar center depth (cylinder length = 4.0m, spans Z in [-4.0, 0.0])
            cand = np.array([round(ox, 3), round(oy, 3), round(oz, 3)], dtype=np.float64)

            # Rejection checks:
            # 1. Clearance from robot start
            if np.linalg.norm(cand[:2] - start_pos[:2]) < min_clearance_start:
                continue
            # 2. Clearance from target
            if np.linalg.norm(cand[:2] - target[:2]) < min_clearance_target:
                continue
            # 3. Clearance from previously placed pillars
            if any(np.linalg.norm(cand[:2] - p[:2]) < min_inter_obstacle_dist for p in pillars):
                continue

            pillars.append(cand)
            placed = True
            break

        if not placed:
            # Fallback deterministic placement if rejection sampling times out
            fallback_alpha = (b_min + b_max) / 2.0
            fallback_r = fallback_alpha * r_target_xy
            fallback_theta = theta_target + np.radians(sign * 20.0)
            fallback_cand = np.array([
                round(float(start_pos[0] + fallback_r * np.cos(fallback_theta)), 3),
                round(float(start_pos[1] + fallback_r * np.sin(fallback_theta)), 3),
                -2.0
            ], dtype=np.float64)
            pillars.append(fallback_cand)

    obstacles_arr = np.array(pillars, dtype=np.float64)

    return {
        'target': target,
        'obstacles': obstacles_arr,
        'obstacle': obstacles_arr[0],  # Backward compatibility
        'r_target': float(r_target_xy),
        'theta_target_deg': float(np.degrees(theta_target)),
        'num_obstacles': len(pillars),
    }


def sample_epoch_scenarios(
    epoch: int,
    num_samples: int = 3,
    base_seed: int = 1000,
    min_dist: float = 3.0,
    max_dist: float = 5.0,
) -> List[Dict[str, Any]]:
    """
    Generates a deterministic set of M multi-pillar environment scenarios
    for a specific epoch using Common Random Numbers (CRN).
    Ensures all candidates in the same generation face the exact same environments.
    """
    if num_samples <= 0:
        return [sample_scenario(seed=base_seed, min_dist=min_dist, max_dist=max_dist)]

    epoch_seed = int(base_seed + epoch * 37)
    rng = np.random.RandomState(epoch_seed)
    return [sample_scenario(rng=rng, min_dist=min_dist, max_dist=max_dist) for _ in range(num_samples)]
