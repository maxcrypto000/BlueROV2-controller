#!/usr/bin/env python3
"""
Environment and Target Sampling Utilities for BlueROV2 Monte Carlo Training.
Provides spherical target sampling in 3D open water:
- Radial distance r in [2.0, 4.5] meters
- Horizontal azimuth in [0, 2*pi] (full 360 degree coverage)
- Depth Z strictly underwater in [-2.8, -0.3] meters
- Common Random Numbers (CRN) deterministic generation per generation
"""

from typing import Dict, Any, List, Optional
import numpy as np


def sample_scenario(
    rng: Optional[np.random.RandomState] = None,
    seed: Optional[int] = None,
    start_pos: np.ndarray = np.array([0.0, 0.0, -1.0]),
    min_dist: float = 2.5,
    max_dist: float = 4.5,
    z_min: float = -2.8,
    z_max: float = -0.3,
    cone_angle_deg: float = 30.0,
    alpha_min: float = 0.40,
    alpha_max: float = 0.70,
    obstacle_radius: float = 0.30,
) -> Dict[str, Any]:
    """
    Samples an environment scenario with 1 Target and 1 Obstacle Pillar inside an angular cone:
    1. Target: randomly sampled in full 360 degrees around start_pos:
       - Horizontal distance: R_target in [min_dist, max_dist]
       - Azimuth: theta_target in [-pi, +pi]
       - Depth: Z_target in [z_min, z_max]
    2. Obstacle Pillar: placed inside an angular cone of +-cone_angle_deg around theta_target:
       - Distance: R_obs = alpha * R_target, with alpha in [alpha_min, alpha_max]
       - Bearing: theta_obs = theta_target + Delta_theta, with Delta_theta in [-cone_angle, +cone_angle]
       - Position: [ox, oy, -2.0]
    """
    if rng is None:
        rng = np.random.RandomState(seed)

    # 1. Sample Target (360 degrees, underwater)
    r_target_xy = rng.uniform(min_dist, max_dist)
    theta_target = rng.uniform(-np.pi, np.pi)
    z_target = rng.uniform(z_min, z_max)
    tx = float(start_pos[0] + r_target_xy * np.cos(theta_target))
    ty = float(start_pos[1] + r_target_xy * np.sin(theta_target))
    tz = float(z_target)
    target = np.array([round(tx, 3), round(ty, 3), round(tz, 3)], dtype=np.float64)

    # 2. Sample Obstacle in cone (+- cone_angle_deg) between start and target
    alpha = rng.uniform(alpha_min, alpha_max)
    r_obs = alpha * r_target_xy
    cone_rad = np.radians(cone_angle_deg)
    delta_theta = rng.uniform(-cone_rad, cone_rad)
    theta_obs = theta_target + delta_theta
    ox = float(start_pos[0] + r_obs * np.cos(theta_obs))
    oy = float(start_pos[1] + r_obs * np.sin(theta_obs))
    oz = -2.0  # Pillar center depth (cylinder length = 4.0m, spans Z in [-4.0, 0.0])
    obstacle = np.array([round(ox, 3), round(oy, 3), round(oz, 3)], dtype=np.float64)

    dist_start_obs = float(np.linalg.norm(obstacle[:2] - start_pos[:2]))
    dist_obs_target = float(np.linalg.norm(target[:2] - obstacle[:2]))

    return {
        'target': target,
        'obstacle': obstacle,
        'r_target': float(r_target_xy),
        'theta_target_deg': float(np.degrees(theta_target)),
        'r_obs': float(r_obs),
        'theta_obs_deg': float(np.degrees(theta_obs)),
        'delta_theta_deg': float(np.degrees(delta_theta)),
        'alpha': float(alpha),
        'dist_start_obs': dist_start_obs,
        'dist_obs_target': dist_obs_target,
    }


def sample_epoch_scenarios(
    epoch: int,
    num_samples: int = 3,
    base_seed: int = 1000,
    cone_angle_deg: float = 30.0,
) -> List[Dict[str, Any]]:
    """
    Generates a deterministic set of M environment scenarios (Target + Obstacle in cone)
    for a specific epoch using Common Random Numbers (CRN).
    Ensures all candidates in the same generation face the exact same environments.
    """
    if num_samples <= 0:
        return [sample_scenario(seed=base_seed, cone_angle_deg=cone_angle_deg)]

    epoch_seed = int(base_seed + epoch * 37)
    rng = np.random.RandomState(epoch_seed)
    return [sample_scenario(rng=rng, cone_angle_deg=cone_angle_deg) for _ in range(num_samples)]


# ==============================================================================
# DEPRECATED / LEGACY FUNCTIONS (superseded by sample_scenario & sample_epoch_scenarios)
# Kept commented for reference.
# ==============================================================================
# def sample_random_target(
#     rng: Optional[np.random.RandomState] = None,
#     seed: Optional[int] = None,
#     min_dist: float = 2.0,
#     max_dist: float = 4.5,
#     z_min: float = -2.8,
#     z_max: float = -0.3,
#     start_pos: np.ndarray = np.array([0.0, 0.0, -1.0]),
#     obstacle_xy: Optional[np.ndarray] = np.array([1.8, 0.7]),
#     obstacle_clearance: float = 0.8,
# ) -> np.ndarray:
#     """
#     [DEPRECATED] Samples a random 3D target coordinate distributed spherically around start_pos.
#     Replaced by sample_scenario() which generates both target and dynamic obstacle in cone.
#     """
#     if rng is None:
#         rng = np.random.RandomState(seed)
#
#     for _ in range(200):
#         dist = rng.uniform(min_dist, max_dist)
#         theta = rng.uniform(0.0, 2.0 * np.pi)
#         delta_z = rng.uniform(z_min - start_pos[2], z_max - start_pos[2])
#         if abs(delta_z) >= dist:
#             continue
#         r_xy = np.sqrt(dist**2 - delta_z**2)
#         x = float(start_pos[0] + r_xy * np.cos(theta))
#         y = float(start_pos[1] + r_xy * np.sin(theta))
#         z = float(start_pos[2] + delta_z)
#         if obstacle_xy is not None:
#             dist_to_obs = np.linalg.norm(np.array([x, y]) - np.asarray(obstacle_xy))
#             if dist_to_obs < obstacle_clearance:
#                 continue
#         return np.array([round(x, 3), round(y, 3), round(z, 3)], dtype=np.float64)
#     return np.array([3.50, 1.50, -1.50], dtype=np.float64)
#
#
# def sample_epoch_targets(
#     epoch: int,
#     num_samples: int = 3,
#     base_seed: int = 1000,
#     min_dist: float = 2.0,
#     max_dist: float = 4.5,
# ) -> List[np.ndarray]:
#     """
#     [DEPRECATED] Generates a deterministic set of M target coordinates for a specific epoch.
#     Replaced by sample_epoch_scenarios().
#     """
#     if num_samples <= 0:
#         return [np.array([3.50, 1.50, -1.50], dtype=np.float64)]
#     epoch_seed = int(base_seed + epoch * 37)
#     rng = np.random.RandomState(epoch_seed)
#     return [sample_random_target(rng=rng, min_dist=min_dist, max_dist=max_dist) for _ in range(num_samples)]


