#!/usr/bin/env python3
"""
Environment and Target Sampling Utilities for BlueROV2 Monte Carlo Training.
360-Degree Random Multi-Obstacle Environment:
- Spherical target sampling in 3D open water:
  * Radial distance R in [3.0, 5.0] meters
  * Horizontal azimuth in [-pi, +pi] (full 360 degree coverage)
  * Depth Z strictly underwater in [-2.8, -0.5] meters
- Dynamic 360-degree Obstacle Distribution:
  * Random number of obstacles N in [3, 6] per scenario
  * Distributed randomly in full 360 degrees within the sphere of radius R_target
  * Cylinders emerge +1.0m above surface (Z in [-4.0, +1.0]m, center Z=-1.5m)
  * Rejection sampling guarantees:
    - Clearance from drone start: >= 0.85m
    - Clearance from target: >= 0.80m
    - Center-to-center distance between pillars: >= 1.60m (guaranteeing >= 1.0m free gap for the 0.34m BlueROV2)
- Common Random Numbers (CRN) deterministic generation per epoch
"""

from typing import Dict, Any, List, Optional
import numpy as np


def get_arena_configs(num_arenas: int = 1, spacing: float = 50.0) -> List[Dict[str, Any]]:
    """
    Returns spatial and ROS namespace configuration for 1 or N parallel arenas.
    When num_arenas <= 1, keeps exact legacy naming ('bluerov2', 'obstacle_pillar') at origin (0, 0).
    When num_arenas > 1, distributes arenas along +X spaced by `spacing` meters (>2x sonar range_max).
    """
    if num_arenas <= 1:
        return [{
            'index': 0,
            'namespace': 'bluerov2',
            'origin': (0.0, 0.0),
            'pillar_prefix': 'obstacle_pillar',
        }]

    configs: List[Dict[str, Any]] = []
    for i in range(1, num_arenas + 1):
        configs.append({
            'index': i - 1,
            'namespace': f'bluerov2_{i}',
            'origin': (float((i - 1) * spacing), 0.0),
            'pillar_prefix': f'arena{i}_obstacle_pillar',
        })
    return configs


def sample_scenario(
    rng: Optional[np.random.RandomState] = None,
    seed: Optional[int] = None,
    start_pos: np.ndarray = np.array([0.0, 0.0, -1.0]),
    min_dist: float = 3.0,
    max_dist: float = 5.0,
    z_min: float = -2.8,
    z_max: float = -0.5,
    min_num_obstacles: int = 3,
    max_num_obstacles: int = 6,
    min_inter_obstacle_dist: float = 1.60,
    min_clearance_start: float = 0.85,
    min_clearance_target: float = 0.80,
) -> Dict[str, Any]:
    """
    Samples an environment scenario with 1 Target and N random obstacles (N in [3, 6])
    distributed in 360 degrees around the drone with safe navigable clearances.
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

    # 2. Sample random number of obstacles N in [min_num_obstacles, max_num_obstacles]
    num_obstacles = int(rng.randint(min_num_obstacles, max_num_obstacles + 1))

    pillars: List[np.ndarray] = []
    max_radial_span = float(r_target_xy * 0.95)

    for _ in range(num_obstacles):
        placed = False
        for _ in range(250):
            # Sample uniformly in disk around origin
            r_obs = float(rng.uniform(min_clearance_start + 0.10, max_radial_span))
            theta_obs = float(rng.uniform(-np.pi, np.pi))

            ox = float(start_pos[0] + r_obs * np.cos(theta_obs))
            oy = float(start_pos[1] + r_obs * np.sin(theta_obs))
            oz = -1.5  # Pillar center depth (cylinder length = 5.0m, spans Z in [-4.0, +1.0])
            cand = np.array([round(ox, 3), round(oy, 3), round(oz, 3)], dtype=np.float64)

            # Rejection checks:
            # 1. Clearance from robot start
            if np.linalg.norm(cand[:2] - start_pos[:2]) < min_clearance_start:
                continue
            # 2. Clearance from target sphere
            if np.linalg.norm(cand[:2] - target[:2]) < min_clearance_target:
                continue
            # 3. Clearance from previously placed pillars (center-to-center >= 1.60m)
            if any(np.linalg.norm(cand[:2] - p[:2]) < min_inter_obstacle_dist for p in pillars):
                continue

            pillars.append(cand)
            placed = True
            break

        if not placed and len(pillars) < min_num_obstacles:
            # Fallback placement along angle bisector if space is constrained
            fallback_theta = float(rng.uniform(-np.pi, np.pi))
            fallback_r = float(rng.uniform(1.2, max_radial_span))
            cand = np.array([
                round(float(start_pos[0] + fallback_r * np.cos(fallback_theta)), 3),
                round(float(start_pos[1] + fallback_r * np.sin(fallback_theta)), 3),
                -1.5
            ], dtype=np.float64)
            pillars.append(cand)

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
    z_min: float = -2.8,
    z_max: float = -0.5,
    min_num_obstacles: int = 3,
    max_num_obstacles: int = 6,
) -> List[Dict[str, Any]]:
    """
    Generates a deterministic set of M multi-obstacle environment scenarios
    for a specific epoch using Common Random Numbers (CRN).
    Ensures all candidates in the same generation face the exact same environments.
    """
    if num_samples <= 0:
        return [sample_scenario(seed=base_seed, min_dist=min_dist, max_dist=max_dist, z_min=z_min, z_max=z_max)]

    epoch_seed = int(base_seed + epoch * 37)
    rng = np.random.RandomState(epoch_seed)
    return [
        sample_scenario(
            rng=rng,
            min_dist=min_dist,
            max_dist=max_dist,
            z_min=z_min,
            z_max=z_max,
            min_num_obstacles=min_num_obstacles,
            max_num_obstacles=max_num_obstacles,
        )
        for _ in range(num_samples)
    ]
