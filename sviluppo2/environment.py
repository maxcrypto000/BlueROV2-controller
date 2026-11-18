#!/usr/bin/env python3
"""
Environment and Target Sampling Utilities for BlueROV2 Monte Carlo Training.
Provides spherical target sampling in 3D open water:
- Radial distance r in [2.0, 4.5] meters
- Horizontal azimuth in [0, 2*pi] (full 360 degree coverage)
- Depth Z strictly underwater in [-2.8, -0.3] meters
- Common Random Numbers (CRN) deterministic generation per generation
"""

from typing import List, Optional
import numpy as np


def sample_random_target(
    rng: Optional[np.random.RandomState] = None,
    seed: Optional[int] = None,
    min_dist: float = 2.0,
    max_dist: float = 4.5,
    z_min: float = -2.8,
    z_max: float = -0.3,
    start_pos: np.ndarray = np.array([0.0, 0.0, -1.0]),
    obstacle_xy: Optional[np.ndarray] = np.array([1.8, 0.7]),
    obstacle_clearance: float = 0.8,
) -> np.ndarray:
    """
    Samples a random 3D target coordinate distributed spherically around start_pos.
    Rejects targets that fall inside or too close to obstacles.
    """
    if rng is None:
        rng = np.random.RandomState(seed)

    for _ in range(200):
        dist = rng.uniform(min_dist, max_dist)
        theta = rng.uniform(0.0, 2.0 * np.pi)
        delta_z = rng.uniform(z_min - start_pos[2], z_max - start_pos[2])

        if abs(delta_z) >= dist:
            continue

        r_xy = np.sqrt(dist**2 - delta_z**2)
        x = float(start_pos[0] + r_xy * np.cos(theta))
        y = float(start_pos[1] + r_xy * np.sin(theta))
        z = float(start_pos[2] + delta_z)

        # Ensure target is not inside or too close to the obstacle pillar
        if obstacle_xy is not None:
            dist_to_obs = np.linalg.norm(np.array([x, y]) - np.asarray(obstacle_xy))
            if dist_to_obs < obstacle_clearance:
                continue

        return np.array([round(x, 3), round(y, 3), round(z, 3)], dtype=np.float64)

    # Safe fallback
    return np.array([3.50, 1.50, -1.50], dtype=np.float64)


def sample_epoch_targets(
    epoch: int,
    num_samples: int = 3,
    base_seed: int = 1000,
    min_dist: float = 2.0,
    max_dist: float = 4.5,
) -> List[np.ndarray]:
    """
    Generates a deterministic set of M target coordinates for a specific epoch (Common Random Numbers).
    Ensures all candidates in the same generation face the exact same targets.
    """
    if num_samples <= 0:
        return [np.array([3.50, 1.50, -1.50], dtype=np.float64)]

    # Deterministic epoch seed
    epoch_seed = int(base_seed + epoch * 37)
    rng = np.random.RandomState(epoch_seed)

    return [sample_random_target(rng=rng, min_dist=min_dist, max_dist=max_dist) for _ in range(num_samples)]

