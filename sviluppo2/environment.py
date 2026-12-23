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

import json
import os
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from sviluppo2.point_cloud import DEFAULT_FLOOR_Z, point_to_boxes_surface_dist


# 3D Oriented Box (OBB) obstacle archetypes: (sx_thickness, sy_width, sz_height, center_z)
# All provide >= 1.40 m vertical navigable clearance within water column Z in [-3.50, -0.05] m.
BOX_ARCHETYPES: Dict[str, Tuple[float, float, float, float]] = {
    'bar':      (0.45, 3.20, 0.55, -1.55),  # Suspended horizontal bar: open above & below
    'overhang': (0.45, 3.40, 2.20, -0.50),  # Upper wall Z in [-1.60, +0.60]: forces diving under
    'sill':     (0.45, 3.40, 1.95, -2.825), # Lower wall Z in [-3.80, -1.85]: forces climbing over
}
BOX_ARCHETYPE_NAMES: Tuple[str, ...] = ('bar', 'overhang', 'sill')


def _pick_box_archetype(
    allowed_archetypes: Tuple[str, ...],
    rng: np.random.RandomState,
    sill_bias: float = 0.0,
) -> str:
    """Samples a 3D box archetype; oversamples 'sill' when sill_bias > 0 and allowed."""
    if sill_bias <= 0.0 or 'sill' not in allowed_archetypes or len(allowed_archetypes) <= 1:
        return allowed_archetypes[int(rng.randint(0, len(allowed_archetypes)))]
    if rng.uniform(0.0, 1.0) < float(np.clip(sill_bias, 0.0, 1.0)):
        return 'sill'
    others = [a for a in allowed_archetypes if a != 'sill']
    return others[int(rng.randint(0, len(others)))]


def _point_xy_to_box_surface_dist(pt_xy: np.ndarray, box: np.ndarray) -> float:
    """Computes horizontal XY distance from a 2D point to an OBB's footprint."""
    dx = float(pt_xy[0]) - float(box[0])
    dy = float(pt_xy[1]) - float(box[1])
    c = float(np.cos(box[6]))
    s = float(np.sin(box[6]))
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    qx = max(abs(lx) - 0.5 * float(box[3]), 0.0)
    qy = max(abs(ly) - 0.5 * float(box[4]), 0.0)
    return float(np.hypot(qx, qy))


def _is_valid_box(
    cand: np.ndarray,
    start_pos: np.ndarray,
    target: np.ndarray,
    existing_boxes: List[np.ndarray],
    min_clearance_start: float = 0.95,
    min_clearance_target: float = 0.90,
    min_box_center_dist: float = 2.20,
) -> bool:
    """Checks 3D and XY footprint clearances of a candidate OBB against start, target, and other boxes."""
    if _point_xy_to_box_surface_dist(start_pos[:2], cand) < min_clearance_start:
        return False
    if _point_xy_to_box_surface_dist(target[:2], cand) < min_clearance_target:
        return False
    if float(point_to_boxes_surface_dist(start_pos, cand)[0]) < min_clearance_start:
        return False
    if float(point_to_boxes_surface_dist(target, cand)[0]) < min_clearance_target:
        return False
    for b in existing_boxes:
        if np.linalg.norm(cand[:2] - b[:2]) < min_box_center_dist:
            return False
    return True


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
    boxes: Optional[List[np.ndarray]] = None,
    min_pillar_box_clearance: float = 1.50,
) -> bool:
    """Checks Euclidean XY clearances from start, target, existing pillars, and optional 3D boxes."""
    if np.linalg.norm(cand[:2] - start_pos[:2]) < min_clearance_start:
        return False
    if np.linalg.norm(cand[:2] - target[:2]) < min_clearance_target:
        return False
    if any(np.linalg.norm(cand[:2] - p[:2]) < min_inter_obstacle_dist for p in pillars):
        return False
    if boxes:
        if any(_point_xy_to_box_surface_dist(cand[:2], b) < min_pillar_box_clearance for b in boxes):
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
    boxes: Optional[List[np.ndarray]] = None,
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
            boxes=boxes,
        ):
            return cand
    return None


def _make_box_from_archetype(
    archetype: str,
    cx: float,
    cy: float,
    yaw: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Builds a 7-dim OBB [cx, cy, cz, sx, sy, sz, yaw] from a named 3D archetype."""
    sx, sy, sz, cz = BOX_ARCHETYPES[archetype]
    if archetype == 'bar':
        # Slight vertical randomization for suspended bars while preserving >= 1.0m gaps above & below
        cz = float(cz + rng.uniform(-0.15, 0.15))
    return np.array(
        [round(cx, 3), round(cy, 3), round(cz, 3), sx, sy, sz, round(float(yaw), 4)],
        dtype=np.float64,
    )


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
    enable_3d_obstacles: bool = False,
    floor_mode: str = 'fixed',
    corridor: bool = False,
    sill_bias: float = 0.0,
) -> Dict[str, Any]:
    """
    Samples an environment scenario with 1 Target, vertical pillars, and optional 3D OBBs.

    When enable_3d_obstacles=False (default): preserves exact legacy pillar-only scenarios.
    When enable_3d_obstacles=True: unifies vertical pillars + 3D horizontal bars/overhangs/sills
    in BOTH Standard and Hard modes. `floor_mode` controls seafloor depth randomization:
      - 'fixed' / 'shallow': seafloor at Z = -3.50 m with all archetypes ('bar', 'overhang', 'sill').
      - 'deep':              seafloor randomized in [-7.50, -4.50] m with ('bar', 'overhang') only
                             (no floating sill).
      - 'none_3d':           no seafloor (floor_z=None, open deep water) with ('bar', 'overhang').
      - 'none_pillars':      no seafloor (floor_z=None) and legacy pillar-only layout.
    """
    if rng is None:
        rng = np.random.RandomState(seed)

    if corridor:
        if floor_mode in ('fixed', 'shallow'):
            scen_floor_z: Optional[float] = DEFAULT_FLOOR_Z
            allowed_archetypes: Tuple[str, ...] = BOX_ARCHETYPE_NAMES
        elif floor_mode == 'deep':
            scen_floor_z = round(float(rng.uniform(-7.50, -4.50)), 2)
            allowed_archetypes = ('bar', 'overhang')
        elif floor_mode == 'none_3d':
            scen_floor_z = None
            allowed_archetypes = ('bar', 'overhang')
        elif floor_mode == 'none_pillars':
            scen_floor_z = None
            allowed_archetypes = ()
        else:
            raise ValueError(f"Unknown floor_mode: {floor_mode}")

        eff_min_dist = max(float(min_dist), 3.5)
        eff_max_dist = max(float(max_dist), 5.5)
        eff_z_max = min(float(z_max), -0.60)
        r_target_xy = float(rng.uniform(eff_min_dist, eff_max_dist))
        theta_target = float(rng.uniform(-np.pi, np.pi))
        z_target = float(rng.uniform(z_min, eff_z_max))
        tx = float(start_pos[0] + r_target_xy * np.cos(theta_target))
        ty = float(start_pos[1] + r_target_xy * np.sin(theta_target))
        target = np.array([round(tx, 3), round(ty, 3), round(z_target, 3)], dtype=np.float64)

        u = np.array([np.cos(theta_target), np.sin(theta_target)], dtype=np.float64)
        v = np.array([-np.sin(theta_target), np.cos(theta_target)], dtype=np.float64)

        corridor_width = float(rng.uniform(4.5, 6.5))
        wall_thickness = 0.45
        wall_len = r_target_xy + 2.4
        wall_mid = 0.5 * r_target_xy + 0.4
        wall_yaw = float(theta_target + 0.5 * np.pi)
        lat_offset = 0.5 * corridor_width + 0.5 * wall_thickness

        boxes = [
            np.array([
                round(float(start_pos[0] + wall_mid * u[0] + lat_offset * v[0]), 3),
                round(float(start_pos[1] + wall_mid * u[1] + lat_offset * v[1]), 3),
                -1.70, wall_thickness, round(wall_len, 3), 3.80, round(wall_yaw, 4),
            ], dtype=np.float64),
            np.array([
                round(float(start_pos[0] + wall_mid * u[0] - lat_offset * v[0]), 3),
                round(float(start_pos[1] + wall_mid * u[1] - lat_offset * v[1]), 3),
                -1.70, wall_thickness, round(wall_len, 3), 3.80, round(wall_yaw, 4),
            ], dtype=np.float64),
        ]
        box_types = ['wall', 'wall']
        internal_boxes: List[np.ndarray] = []
        pillars: List[np.ndarray] = []

        if hard and allowed_archetypes:
            arch = _pick_box_archetype(allowed_archetypes, rng, sill_bias)
            sx, _, sz, cz = BOX_ARCHETYPES[arch]
            if sill_bias > 0.0 and arch == 'sill':
                d_lo = max(1.25, 0.30 * r_target_xy)
                d_hi = max(d_lo + 0.05, 0.60 * r_target_xy)
                d_along = float(rng.uniform(d_lo, d_hi))
            else:
                d_along = float(rng.uniform(0.38 * r_target_xy, 0.62 * r_target_xy))
            gx = float(start_pos[0] + d_along * u[0])
            gy = float(start_pos[1] + d_along * u[1])
            gate_box = np.array(
                [round(gx, 3), round(gy, 3), float(cz), float(sx), round(corridor_width + 0.10, 3), float(sz), round(theta_target, 4)],
                dtype=np.float64,
            )
            boxes.append(gate_box)
            box_types.append(arch)
            internal_boxes.append(gate_box)

            n_internal_pillars = int(rng.randint(0, 2))
            lat_lim = max(0.2, 0.5 * corridor_width - 0.85)
            for _ in range(n_internal_pillars):
                for _ in range(120):
                    pd = float(rng.uniform(1.2, max(1.3, r_target_xy - 1.0)))
                    pl = float(rng.uniform(-lat_lim, lat_lim))
                    px = float(start_pos[0] + pd * u[0] + pl * v[0])
                    py = float(start_pos[1] + pd * u[1] + pl * v[1])
                    cand = np.array([round(px, 3), round(py, 3), -1.5], dtype=np.float64)
                    if _is_valid_pillar(
                        cand, start_pos, target, pillars,
                        min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
                        boxes=internal_boxes, min_pillar_box_clearance=1.20,
                    ):
                        pillars.append(cand)
                        break
        else:
            if allowed_archetypes and rng.uniform(0.0, 1.0) < 0.5:
                arch = _pick_box_archetype(allowed_archetypes, rng, sill_bias)
                sx, _, sz, cz = BOX_ARCHETYPES[arch]
                part_w = min(2.4, 0.5 * corridor_width)
                side = -1.0 if rng.uniform(0.0, 1.0) < 0.5 else 1.0
                d_along = float(rng.uniform(0.35 * r_target_xy, 0.65 * r_target_xy))
                d_lat = side * (0.5 * corridor_width - 0.5 * part_w - 0.15)
                bx = float(start_pos[0] + d_along * u[0] + d_lat * v[0])
                by = float(start_pos[1] + d_along * u[1] + d_lat * v[1])
                part_box = np.array(
                    [round(bx, 3), round(by, 3), float(cz), float(sx), round(part_w, 3), float(sz), round(theta_target, 4)],
                    dtype=np.float64,
                )
                boxes.append(part_box)
                box_types.append(arch)
                internal_boxes.append(part_box)

            n_internal_pillars = int(rng.randint(2, 4))
            lat_lim = max(0.2, 0.5 * corridor_width - 0.75)
            for _ in range(n_internal_pillars):
                for _ in range(150):
                    pd = float(rng.uniform(1.2, max(1.3, r_target_xy - 1.0)))
                    pl = float(rng.uniform(-lat_lim, lat_lim))
                    px = float(start_pos[0] + pd * u[0] + pl * v[0])
                    py = float(start_pos[1] + pd * u[1] + pl * v[1])
                    cand = np.array([round(px, 3), round(py, 3), -1.5], dtype=np.float64)
                    if _is_valid_pillar(
                        cand, start_pos, target, pillars,
                        min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
                        boxes=internal_boxes, min_pillar_box_clearance=1.20,
                    ):
                        pillars.append(cand)
                        break

        obstacles_arr = np.array(pillars, dtype=np.float64) if pillars else np.empty((0, 3), dtype=np.float64)
        boxes_arr = np.array(boxes, dtype=np.float64)
        return {
            'target': target,
            'obstacles': obstacles_arr,
            'obstacle': obstacles_arr[0] if len(obstacles_arr) > 0 else np.array([100.0, 100.0, -100.0]),
            'boxes': boxes_arr,
            'box_types': box_types,
            'floor_z': scen_floor_z,
            'floor_mode': floor_mode,
            'r_target': float(r_target_xy),
            'theta_target_deg': float(np.degrees(theta_target)),
            'num_obstacles': len(pillars) + len(boxes),
            'num_pillars': len(pillars),
            'num_boxes': len(boxes),
            'hard': bool(hard),
            'is_3d': True,
            'corridor': True,
        }

    # Pure open-ocean pillar-only regime (used when randomize_floor=True)
    effective_3d = bool(enable_3d_obstacles) and (floor_mode != 'none_pillars')

    # 1. Sample Target (360 degrees, underwater)
    eff_z_max = min(float(z_max), -0.60) if effective_3d else float(z_max)
    r_target_xy = float(rng.uniform(min_dist, max_dist))
    theta_target = float(rng.uniform(-np.pi, np.pi))
    z_target = float(rng.uniform(z_min, eff_z_max))
    tx = float(start_pos[0] + r_target_xy * np.cos(theta_target))
    ty = float(start_pos[1] + r_target_xy * np.sin(theta_target))
    tz = float(z_target)
    target = np.array([round(tx, 3), round(ty, 3), round(tz, 3)], dtype=np.float64)

    pillars: List[np.ndarray] = []
    boxes: List[np.ndarray] = []
    box_types: List[str] = []
    max_radial_span = float(r_target_xy * 0.95)

    if effective_3d:
        if floor_mode in ('fixed', 'shallow'):
            scen_floor_z: Optional[float] = DEFAULT_FLOOR_Z
            allowed_archetypes = BOX_ARCHETYPE_NAMES
        elif floor_mode == 'deep':
            scen_floor_z = round(float(rng.uniform(-7.50, -4.50)), 2)
            allowed_archetypes = ('bar', 'overhang')
        elif floor_mode == 'none_3d':
            scen_floor_z = None
            allowed_archetypes = ('bar', 'overhang')
        else:
            raise ValueError(f"Unknown floor_mode: {floor_mode}")

        u = np.array([np.cos(theta_target), np.sin(theta_target)], dtype=np.float64)
        v = np.array([-np.sin(theta_target), np.cos(theta_target)], dtype=np.float64)

        if hard:
            # Hard 3D: 1 direct blocking 3D box (bar / overhang / sill) across start->target
            arch = _pick_box_archetype(allowed_archetypes, rng, sill_bias)
            d_low = max(1.25, 0.36 * r_target_xy)
            d_high = min(r_target_xy - 1.20, 0.64 * r_target_xy)
            if d_low > d_high:
                d_low = d_high = 0.5 * r_target_xy

            for _ in range(120):
                d_along = float(rng.uniform(d_low, d_high))
                d_lat = float(rng.uniform(-0.35, 0.35))
                bx = float(start_pos[0] + d_along * u[0] + d_lat * v[0])
                by = float(start_pos[1] + d_along * u[1] + d_lat * v[1])
                yaw = theta_target + float(rng.uniform(-np.radians(12.0), np.radians(12.0)))
                cand_box = _make_box_from_archetype(arch, bx, by, yaw, rng)
                if _is_valid_box(cand_box, start_pos, target, boxes):
                    boxes.append(cand_box)
                    box_types.append(arch)
                    break

            # Add 3-4 vertical pillars (1-2 in frontal cone + remaining 360 deg)
            num_pillars = int(rng.randint(3, 5))
            num_cone = min(int(rng.randint(1, 3)), num_pillars)
            for _ in range(num_cone):
                cand = _sample_angle_cone_pillar(
                    rng, start_pos, target, pillars,
                    theta_target, float(np.radians(45.0)),
                    min_clearance_start + 0.10, max_radial_span,
                    min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
                    attempts=250, boxes=boxes,
                )
                if cand is not None:
                    pillars.append(cand)
            for _ in range(max(0, num_pillars - len(pillars))):
                cand = _sample_angle_cone_pillar(
                    rng, start_pos, target, pillars,
                    0.0, float(np.pi),
                    min_clearance_start + 0.10, max_radial_span,
                    min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
                    attempts=250, boxes=boxes,
                )
                if cand is not None:
                    pillars.append(cand)
        else:
            # Standard 3D: 1-2 scattered 3D boxes + 2-4 vertical pillars
            num_boxes = int(rng.randint(1, 3))
            # Avoid duplicate overhang/sill names by capping each archetype cleanly to available GUI slots
            used_non_bar = set()
            for _ in range(num_boxes):
                avail = tuple(a for a in allowed_archetypes if (a == 'bar' or a not in used_non_bar))
                arch = _pick_box_archetype(avail, rng, sill_bias)
                for _ in range(150):
                    r_b = float(rng.uniform(1.30, max(1.40, max_radial_span)))
                    th_b = float(rng.uniform(-np.pi, np.pi))
                    bx = float(start_pos[0] + r_b * np.cos(th_b))
                    by = float(start_pos[1] + r_b * np.sin(th_b))
                    yaw = float(rng.uniform(-np.pi, np.pi))
                    cand_box = _make_box_from_archetype(arch, bx, by, yaw, rng)
                    if _is_valid_box(cand_box, start_pos, target, boxes):
                        boxes.append(cand_box)
                        box_types.append(arch)
                        if arch != 'bar':
                            used_non_bar.add(arch)
                        break

            num_pillars = int(rng.randint(2, 5))
            for _ in range(num_pillars):
                cand = _sample_angle_cone_pillar(
                    rng, start_pos, target, pillars,
                    0.0, float(np.pi),
                    min_clearance_start + 0.10, max_radial_span,
                    min_clearance_start, min_clearance_target, min_inter_obstacle_dist,
                    attempts=250, boxes=boxes,
                )
                if cand is not None:
                    pillars.append(cand)

        obstacles_arr = np.array(pillars, dtype=np.float64) if pillars else np.empty((0, 3), dtype=np.float64)
        boxes_arr = np.array(boxes, dtype=np.float64) if boxes else np.empty((0, 7), dtype=np.float64)
        return {
            'target': target,
            'obstacles': obstacles_arr,
            'obstacle': obstacles_arr[0] if len(obstacles_arr) > 0 else np.array([100.0, 100.0, -100.0]),
            'boxes': boxes_arr,
            'box_types': box_types,
            'floor_z': scen_floor_z,
            'floor_mode': floor_mode,
            'r_target': float(r_target_xy),
            'theta_target_deg': float(np.degrees(theta_target)),
            'num_obstacles': len(pillars) + len(boxes),
            'num_pillars': len(pillars),
            'num_boxes': len(boxes),
            'hard': bool(hard),
            'is_3d': True,
        }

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
        'boxes': np.empty((0, 7), dtype=np.float64),
        'box_types': [],
        'floor_z': None,
        'floor_mode': floor_mode,
        'r_target': float(r_target_xy),
        'theta_target_deg': float(np.degrees(theta_target)),
        'num_obstacles': len(pillars),
        'hard': bool(hard),
        'is_3d': False,
    }


# Deterministic stratified seafloor domain randomization cycle (50% shallow -3.5m, 25% deep, 25% open ocean)
FLOOR_RANDOMIZATION_CYCLE: Tuple[str, ...] = (
    'shallow', 'shallow', 'deep', 'none_pillars',
    'shallow', 'shallow', 'deep', 'none_3d',
)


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
    enable_3d_obstacles: bool = False,
    randomize_floor: bool = False,
    corridor_ratio: float = 0.0,
    sill_bias: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Generates a deterministic set of M multi-obstacle environment scenarios
    for a specific epoch using Common Random Numbers (CRN).
    Ensures all candidates in the same generation face the exact same environments.
    When enable_3d_obstacles=True and randomize_floor=True, applies stratified seafloor
    domain randomization (50% shallow -3.5m, 25% deep [-7.5,-4.5]m, 25% open ocean None).
    When corridor_ratio > 0.0, stratifies enclosed 3D corridors across both Hard and Standard slots.
    """
    hard_ratio = float(np.clip(hard_ratio, 0.0, 1.0))
    corridor_ratio = float(np.clip(corridor_ratio, 0.0, 1.0))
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
                enable_3d_obstacles=enable_3d_obstacles,
                floor_mode=('shallow' if (enable_3d_obstacles and randomize_floor) else 'fixed'),
                corridor=(corridor_ratio > 0.0),
                sill_bias=sill_bias,
            )
        ]

    epoch_seed = int(base_seed + epoch * 37)
    rng = np.random.RandomState(epoch_seed)
    num_hard = int(round(num_samples * hard_ratio))
    num_std = num_samples - num_hard
    num_corr = int(round(num_samples * corridor_ratio)) if corridor_ratio > 0.0 else 0
    hard_corr = min(num_hard, int(round(num_hard * corridor_ratio))) if num_corr > 0 else 0
    std_corr = min(num_std, max(0, num_corr - hard_corr)) if num_corr > 0 else 0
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
            enable_3d_obstacles=enable_3d_obstacles,
            floor_mode=(FLOOR_RANDOMIZATION_CYCLE[i % len(FLOOR_RANDOMIZATION_CYCLE)] if (enable_3d_obstacles and randomize_floor) else 'fixed'),
            corridor=((i < hard_corr) or (num_hard <= i < num_hard + std_corr)),
            sill_bias=sill_bias,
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
    enable_3d_obstacles: bool = False,
    randomize_floor: bool = False,
    corridor_ratio: float = 0.0,
    sill_bias: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Generates a fixed, deterministic validation set of scenarios on dedicated seeds
    (default 5000..5019, disjoint from training and benchmark 10000+).
    First round(num_episodes * hard_ratio) scenarios are hard; the rest are standard.
    When enable_3d_obstacles=True and randomize_floor=True, evaluates across all seafloor
    regimes (50% shallow -3.5m, 25% deep, 25% open ocean) so checkpoint selection rewards
    universal altitude control.
    When corridor_ratio > 0.0, stratifies enclosed 3D corridors across both Hard and Standard slots.
    """
    if num_episodes <= 0:
        return []

    hard_ratio = float(np.clip(hard_ratio, 0.0, 1.0))
    corridor_ratio = float(np.clip(corridor_ratio, 0.0, 1.0))
    num_hard = int(round(num_episodes * hard_ratio))
    num_std = num_episodes - num_hard
    num_corr = int(round(num_episodes * corridor_ratio)) if corridor_ratio > 0.0 else 0
    hard_corr = min(num_hard, int(round(num_hard * corridor_ratio))) if num_corr > 0 else 0
    std_corr = min(num_std, max(0, num_corr - hard_corr)) if num_corr > 0 else 0
    scenarios: List[Dict[str, Any]] = []
    for i in range(num_episodes):
        seed = int(start_seed + i)
        f_mode = (
            FLOOR_RANDOMIZATION_CYCLE[i % len(FLOOR_RANDOMIZATION_CYCLE)]
            if (enable_3d_obstacles and randomize_floor)
            else 'fixed'
        )
        scen = sample_scenario(
            seed=seed,
            min_dist=min_dist,
            max_dist=max_dist,
            z_min=z_min,
            z_max=z_max,
            min_num_obstacles=min_num_obstacles,
            max_num_obstacles=max_num_obstacles,
            hard=(i < num_hard),
            enable_3d_obstacles=enable_3d_obstacles,
            floor_mode=f_mode,
            corridor=((i < hard_corr) or (num_hard <= i < num_hard + std_corr)),
            sill_bias=sill_bias,
        )
        scen['seed'] = seed
        scenarios.append(scen)
    return scenarios


def load_map_file(map_path: str) -> Dict[str, Any]:
    """
    Loads a custom JSON scenario map with keys:
      - 'target': [x, y, z]
      - 'obstacles': [[x, y, z], ...] (z defaults to -1.5 if only [x, y] is provided)
      - 'boxes' (optional): [[cx, cy, cz, sx, sy, sz, yaw], ...]
      - 'box_types' (optional): ['bar' | 'overhang' | 'sill' | 'wall', ...]
      - 'floor_z' (optional): float or null
      - 'duration' (optional): max rollout duration in seconds
    """
    if not os.path.exists(map_path):
        raise FileNotFoundError(f"Map file not found: {map_path}")
    with open(map_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if 'target' not in data or 'obstacles' not in data:
        raise ValueError(f"Map '{map_path}' must contain 'target' and 'obstacles' keys.")

    target = np.asarray(data['target'], dtype=np.float64).reshape(3)
    obs_rows = []
    for item in data['obstacles']:
        if len(item) == 2:
            obs_rows.append([float(item[0]), float(item[1]), -1.5])
        elif len(item) >= 3:
            obs_rows.append([float(item[0]), float(item[1]), float(item[2])])
    obstacles = np.asarray(obs_rows, dtype=np.float64) if obs_rows else np.empty((0, 3), dtype=np.float64)
    boxes = (
        np.asarray(data['boxes'], dtype=np.float64).reshape(-1, 7)
        if data.get('boxes')
        else np.empty((0, 7), dtype=np.float64)
    )
    return {
        'name': str(data.get('name', os.path.basename(map_path))),
        'target': target,
        'obstacles': obstacles,
        'boxes': boxes,
        'box_types': list(data.get('box_types', [])),
        'floor_z': float(data['floor_z']) if data.get('floor_z') is not None else None,
        'duration': float(data['duration']) if 'duration' in data else None,
    }
