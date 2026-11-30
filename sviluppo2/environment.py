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
    - Clearance from drone start: >= 1.10m (outside 0.95m danger zone)
    - Clearance from target: >= 1.00m (outside 0.95m danger zone)
    - Center-to-center distance between pillars: >= 2.10m (guaranteeing >= 0.20m zero-penalty danger-free corridor)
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


def _is_valid_pillar(
    cand: np.ndarray,
    start_pos: np.ndarray,
    target: np.ndarray,
    pillars: List[np.ndarray],
    min_clearance_start: float,
    min_clearance_target: float,
    min_inter_obstacle_dist: float,
) -> bool:
    """Checks Euclidean XY clearances from start, target, and existing pillars."""
    if np.linalg.norm(cand[:2] - start_pos[:2]) < min_clearance_start:
        return False
    if np.linalg.norm(cand[:2] - target[:2]) < min_clearance_target:
        return False
    if any(np.linalg.norm(cand[:2] - p[:2]) < min_inter_obstacle_dist for p in pillars):
        return False
    return True


def _sample_angle_cone_pillar(
    rng: np.random.RandomState,
    start_pos: np.ndarray,
    target: np.ndarray,
    pillars: List[np.ndarray],
    center_angle: float,
    half_cone_rad: float,
    r_min: float,
    r_max: float,
    min_clearance_start: float,
    min_clearance_target: float,
    min_inter_obstacle_dist: float,
    attempts: int,
) -> Optional[np.ndarray]:
    """Rejection-samples one valid pillar within [center_angle - half_cone, center_angle + half_cone]."""
    for _ in range(attempts):
        r_obs = float(rng.uniform(r_min, r_max))
        theta_obs = center_angle + float(rng.uniform(-half_cone_rad, half_cone_rad))
        ox = float(start_pos[0] + r_obs * np.cos(theta_obs))
        oy = float(start_pos[1] + r_obs * np.sin(theta_obs))
        cand = np.array([round(ox, 3), round(oy, 3), -1.5], dtype=np.float64)
        if _is_valid_pillar(
            cand, start_pos, target, pillars,
            min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
        ):
            return cand
    return None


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
    min_inter_obstacle_dist: float = 2.10,
    min_clearance_start: float = 1.10,
    min_clearance_target: float = 1.00,
    hard: bool = False,
) -> Dict[str, Any]:
    """
    Samples an environment scenario with 1 Target and N random obstacles.
    When hard=True, places 5-6 obstacles with 1 direct blocker on the start->target line,
    1-2 frontal cone pillars (+/-35 deg, fallback +/-55 deg) for slaloms, and remaining
    pillars via uniform 360-degree rejection sampling without invalid overlaps.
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

    pillars: List[np.ndarray] = []
    max_radial_span = float(r_target_xy * 0.95)

    if hard:
        eff_min = max(min_num_obstacles, 5)
        eff_max = max(max_num_obstacles, 6)
        if eff_min > eff_max:
            eff_min = eff_max
        num_obstacles = int(rng.randint(eff_min, eff_max + 1))

        u = np.array([np.cos(theta_target), np.sin(theta_target)], dtype=np.float64)
        v = np.array([-np.sin(theta_target), np.cos(theta_target)], dtype=np.float64)

        # Direct blocker on the start->target segment
        d_low = max(min_clearance_start + 0.15, 0.35 * r_target_xy)
        d_high = min(r_target_xy - min_clearance_target - 0.15, 0.65 * r_target_xy)
        if d_low > d_high:
            d_low = d_high = 0.5 * r_target_xy

        for _ in range(100):
            d_along = float(rng.uniform(d_low, d_high))
            d_lat = float(rng.uniform(-0.25, 0.25))
            ox = float(start_pos[0] + d_along * u[0] + d_lat * v[0])
            oy = float(start_pos[1] + d_along * u[1] + d_lat * v[1])
            cand = np.array([round(ox, 3), round(oy, 3), -1.5], dtype=np.float64)
            if _is_valid_pillar(
                cand, start_pos, target, pillars,
                min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
            ):
                pillars.append(cand)
                break

        # 1-2 frontal cone pillars (+/-35 deg, fallback +/-55 deg)
        num_cone = min(int(rng.randint(1, 3)), max(0, num_obstacles - len(pillars)))
        for _ in range(num_cone):
            cand = _sample_angle_cone_pillar(
                rng, start_pos, target, pillars,
                theta_target, float(np.radians(35.0)),
                min_clearance_start + 0.10, max_radial_span,
                min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
                attempts=250,
            )
            if cand is None:
                cand = _sample_angle_cone_pillar(
                    rng, start_pos, target, pillars,
                    theta_target, float(np.radians(55.0)),
                    min_clearance_start + 0.10, max_radial_span,
                    min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
                    attempts=150,
                )
            if cand is not None:
                pillars.append(cand)

        # Fill remaining slots up to num_obstacles via 360-degree rejection sampling
        remaining = max(0, num_obstacles - len(pillars))
        for _ in range(remaining):
            cand = _sample_angle_cone_pillar(
                rng, start_pos, target, pillars,
                0.0, float(np.pi),
                min_clearance_start + 0.10, max_radial_span,
                min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
                attempts=250,
            )
            if cand is not None:
                pillars.append(cand)
    else:
        # 2. Sample random number of obstacles N in [min_num_obstacles, max_num_obstacles]
        num_obstacles = int(rng.randint(min_num_obstacles, max_num_obstacles + 1))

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

                if not _is_valid_pillar(
                    cand, start_pos, target, pillars,
                    min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
                ):
                    continue

                pillars.append(cand)
                placed = True
                break

            if not placed and len(pillars) < min_num_obstacles:
                # Fallback placement along angle bisector, still enforcing strict clearances
                for _ in range(50):
                    fallback_theta = float(rng.uniform(-np.pi, np.pi))
                    fallback_r = float(rng.uniform(min_clearance_start + 0.10, max_radial_span))
                    cand = np.array([
                        round(float(start_pos[0] + fallback_r * np.cos(fallback_theta)), 3),
                        round(float(start_pos[1] + fallback_r * np.sin(fallback_theta)), 3),
                        -1.5
                    ], dtype=np.float64)
                    if _is_valid_pillar(
                        cand, start_pos, target, pillars,
                        min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
                    ):
                        pillars.append(cand)
                        break

    obstacles_arr = np.array(pillars, dtype=np.float64)

    return {
        'target': target,
        'obstacles': obstacles_arr,
        'obstacle': obstacles_arr[0],  # Backward compatibility
        'r_target': float(r_target_xy),
        'theta_target_deg': float(np.degrees(theta_target)),
        'num_obstacles': len(pillars),
        'hard': bool(hard),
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
    hard_ratio: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Generates a deterministic set of M multi-obstacle environment scenarios
    for a specific epoch using Common Random Numbers (CRN).
    Ensures all candidates in the same generation face the exact same environments.
    """
    hard_ratio = float(np.clip(hard_ratio, 0.0, 1.0))
    if num_samples <= 0:
        return [
            sample_scenario(
                seed=base_seed,
                min_dist=min_dist,
                max_dist=max_dist,
                z_min=z_min,
                z_max=z_max,
                min_num_obstacles=min_num_obstacles,
                max_num_obstacles=max_num_obstacles,
                hard=(hard_ratio > 0.0),
            )
        ]

    epoch_seed = int(base_seed + epoch * 37)
    rng = np.random.RandomState(epoch_seed)
    num_hard = int(round(num_samples * hard_ratio))
    return [
        sample_scenario(
            rng=rng,
            min_dist=min_dist,
            max_dist=max_dist,
            z_min=z_min,
            z_max=z_max,
            min_num_obstacles=min_num_obstacles,
            max_num_obstacles=max_num_obstacles,
            hard=(i < num_hard),
        )
        for i in range(num_samples)
    ]


def sample_validation_scenarios(
    num_episodes: int = 20,
    start_seed: int = 5000,
    hard_ratio: float = 0.80,
    min_dist: float = 3.0,
    max_dist: float = 5.0,
    z_min: float = -2.8,
    z_max: float = -0.5,
    min_num_obstacles: int = 3,
    max_num_obstacles: int = 6,
) -> List[Dict[str, Any]]:
    """
    Generates a fixed, deterministic validation set of scenarios on dedicated seeds
    (default 5000..5019, disjoint from training and benchmark 10000+).
    First round(num_episodes * hard_ratio) scenarios are hard; the rest are standard.
    """
    if num_episodes <= 0:
        return []

    hard_ratio = float(np.clip(hard_ratio, 0.0, 1.0))
    num_hard = int(round(num_episodes * hard_ratio))
    scenarios: List[Dict[str, Any]] = []
    for i in range(num_episodes):
        seed = int(start_seed + i)
        scen = sample_scenario(
            seed=seed,
            min_dist=min_dist,
            max_dist=max_dist,
            z_min=z_min,
            z_max=z_max,
            min_num_obstacles=min_num_obstacles,
            max_num_obstacles=max_num_obstacles,
            hard=(i < num_hard),
        )
        scen['seed'] = seed
        scenarios.append(scen)
    return scenarios
