#!/usr/bin/env python3
"""
Sensor-agnostic 3D synthetic perception pipeline for BlueROV2.

Stage 1: Analytic vectorized 3D ray-cylinder intersection (lateral surface + top/bottom caps)
         producing a 3D Point Cloud (K, 3) in robot body frame with true line-of-sight occlusion.
Stage 2: Permutation-invariant 3x24 spherical grid encoder (72 continuous hyperbolic proximity features)
         matching sensor_node.process_sonar_scan semantics.

This module is strictly pure NumPy (zero ROS/rclpy/cv_bridge dependencies).
"""

from collections import deque
from typing import Any, Deque, Optional, Sequence, Tuple
import numpy as np


ELEVATION_BANDS: Tuple[Tuple[float, float], ...] = ((-45.0, -12.0), (-12.0, 12.0), (12.0, 45.0))
NUM_AZIMUTH_SECTORS: int = 24
SPHERICAL_GRID_SIZE: int = len(ELEVATION_BANDS) * NUM_AZIMUTH_SECTORS  # 72

DEFAULT_SUB_AZ_PER_SECTOR: int = 3  # 72 azimuth rays at 5 deg step
DEFAULT_SUB_EL_PER_BAND: int = 2    # 6 elevation levels across 3 bands -> 432 total rays
DEFAULT_RANGE_MIN: float = 0.20
DEFAULT_RANGE_MAX: float = 20.0
DEFAULT_NONLINEAR_SCALE: float = 1.5
DEFAULT_PILLAR_RADIUS: float = 0.30
DEFAULT_PILLAR_HEIGHT: float = 5.0
DEFAULT_FLOOR_Z: float = -3.50
PING360_OFFSET: Tuple[float, float, float] = (0.0, 0.0, 0.35)


def point_to_boxes_surface_dist(pos_local: np.ndarray, boxes_local: Optional[np.ndarray]) -> np.ndarray:
    """
    Computes exact Euclidean distance from `pos_local` (3,) to the surface of each
    3D oriented bounding box in `boxes_local` of shape (B, 7): [cx, cy, cz, sx, sy, sz, yaw].
    Returns 0.0 when the point is inside a box, or an empty (0,) array if no boxes exist.
    """
    if boxes_local is None:
        return np.empty(0, dtype=np.float64)
    boxes = np.asarray(boxes_local, dtype=np.float64)
    if boxes.size == 0:
        return np.empty(0, dtype=np.float64)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)

    pos = np.asarray(pos_local, dtype=np.float64)
    rel = pos[None, :] - boxes[:, 0:3]  # (B, 3)
    yaw = boxes[:, 6]
    c = np.cos(yaw)
    s = np.sin(yaw)

    lx = c * rel[:, 0] + s * rel[:, 1]
    ly = -s * rel[:, 0] + c * rel[:, 1]
    lz = rel[:, 2]

    half_ext = 0.5 * boxes[:, 3:6]
    qx = np.maximum(np.abs(lx) - half_ext[:, 0], 0.0)
    qy = np.maximum(np.abs(ly) - half_ext[:, 1], 0.0)
    qz = np.maximum(np.abs(lz) - half_ext[:, 2], 0.0)
    return np.sqrt(qx * qx + qy * qy + qz * qz)


def quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """
    Converts a quaternion (qx, qy, qz, qw) into a 3x3 orthonormal rotation matrix R (body -> world).
    """
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qz * qw)
    r02 = 2.0 * (qx * qz + qy * qw)

    r10 = 2.0 * (qx * qy + qz * qw)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qx * qw)

    r20 = 2.0 * (qx * qz - qy * qw)
    r21 = 2.0 * (qy * qz + qx * qw)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

    return np.array(
        [[r00, r01, r02],
         [r10, r11, r12],
         [r20, r21, r22]],
        dtype=np.float64,
    )


_quat_to_rot_matrix = quat_to_rot_matrix


def build_spherical_ray_directions(
    num_azimuth: int = NUM_AZIMUTH_SECTORS,
    elevation_bands: Sequence[Tuple[float, float]] = ELEVATION_BANDS,
    sub_az_per_sector: int = DEFAULT_SUB_AZ_PER_SECTOR,
    sub_el_per_band: int = DEFAULT_SUB_EL_PER_BAND,
) -> np.ndarray:
    """
    Builds precomputed unit ray directions in robot body frame (+X forward, +Y left, +Z up).
    Returns an array of shape (M, 3) with dtype float64.
    """
    d_az = 360.0 / float(num_azimuth)
    az_list = []
    for s in range(num_azimuth):
        center_az = s * d_az
        for i in range(sub_az_per_sector):
            offset = ((i + 0.5) / float(sub_az_per_sector) - 0.5) * d_az
            az_list.append(center_az + offset)

    el_list = []
    for el_lo, el_hi in elevation_bands:
        span = float(el_hi) - float(el_lo)
        for j in range(sub_el_per_band):
            el_list.append(float(el_lo) + span * (j + 0.5) / float(sub_el_per_band))

    az_rad = np.radians(np.asarray(az_list, dtype=np.float64))
    el_rad = np.radians(np.asarray(el_list, dtype=np.float64))

    el_grid, az_grid = np.meshgrid(el_rad, az_rad, indexing='ij')
    cos_el = np.cos(el_grid)
    dirs = np.stack(
        [
            (cos_el * np.cos(az_grid)).ravel(),
            (cos_el * np.sin(az_grid)).ravel(),
            np.sin(el_grid).ravel(),
        ],
        axis=1,
    )
    return dirs.astype(np.float64)


DEFAULT_RAY_DIRS_BODY: np.ndarray = build_spherical_ray_directions()


def hyperbolic_proximity(
    ranges: np.ndarray,
    range_max: float = DEFAULT_RANGE_MAX,
    nonlinear_scale: float = DEFAULT_NONLINEAR_SCALE,
) -> np.ndarray:
    """
    Maps radial distances to continuous proximity values in [0.0, 1.0] using the
    exact hyperbolic curve from sensor_node.process_sonar_scan.
    """
    r = np.asarray(ranges, dtype=np.float64)
    eff_max = float(range_max) if range_max > 0.0 else DEFAULT_RANGE_MAX
    scale = float(nonlinear_scale)

    if scale > 0.0:
        inv_max = 1.0 / (1.0 + (eff_max / scale))
        raw_prox = 1.0 / (1.0 + (r / scale))
        prox = (raw_prox - inv_max) / (1.0 - inv_max)
    else:
        prox = 1.0 - (r / eff_max)

    return np.clip(prox, 0.0, 1.0).astype(np.float32)


def _raycast_cylinders_t(
    pos: np.ndarray,
    dirs_world: np.ndarray,
    obstacles_local: Optional[np.ndarray],
    pillar_radius: float,
    pillar_height: float,
    range_min: float,
    range_max: float,
) -> np.ndarray:
    """Returns closest valid hit distance per ray (M,) against vertical cylinders (np.inf on miss)."""
    n_rays = dirs_world.shape[0]
    if obstacles_local is None:
        return np.full(n_rays, np.inf, dtype=np.float64)
    obs_arr = np.asarray(obstacles_local, dtype=np.float64)
    if obs_arr.size == 0:
        return np.full(n_rays, np.inf, dtype=np.float64)
    if obs_arr.ndim == 1:
        obs_arr = obs_arr.reshape(1, -1)

    dx = dirs_world[:, 0:1]  # (M, 1)
    dy = dirs_world[:, 1:2]  # (M, 1)
    dz = dirs_world[:, 2:3]  # (M, 1)

    ox = pos[0] - obs_arr[:, 0][None, :]  # (1, N)
    oy = pos[1] - obs_arr[:, 1][None, :]  # (1, N)
    cz = obs_arr[:, 2][None, :]           # (1, N)
    half_h = 0.5 * float(pillar_height)
    # Extend vertical pillars deep underwater (-20m) so they remain visible in deep/open water
    # (matching XY infinite-depth pillar collision checks) while preserving top emergence (z_max = cz + half_h).
    z_min = np.minimum(cz - half_h, -20.0)
    z_max = cz + half_h
    oz = pos[2]

    r_sq = float(pillar_radius) ** 2
    r_min = float(range_min)
    r_max = float(range_max)

    # 1. Lateral cylinder surface: a*t^2 + 2*h*t + c = 0
    a = dx * dx + dy * dy  # (M, 1)
    h = ox * dx + oy * dy  # (M, N)
    c = ox * ox + oy * oy - r_sq  # (1, N)
    disc = h * h - a * c   # (M, N)

    valid_lat_base = (a > 1e-12) & (disc >= 0.0)
    safe_a = np.where(a > 1e-12, a, 1.0)
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))

    t_best = np.full(h.shape, np.inf, dtype=np.float64)

    for sign in (-1.0, 1.0):
        t_cand = (-h + sign * sqrt_disc) / safe_a
        z_cand = oz + t_cand * dz
        valid_cand = (
            valid_lat_base
            & (t_cand >= r_min)
            & (t_cand <= r_max)
            & (z_cand >= z_min)
            & (z_cand <= z_max)
        )
        t_best = np.where(valid_cand & (t_cand < t_best), t_cand, t_best)

    # 2. Top & bottom circular caps
    valid_dz = np.abs(dz) > 1e-12
    safe_dz = np.where(valid_dz, dz, 1.0)
    for z_cap in (z_min, z_max):
        t_cap = (z_cap - oz) / safe_dz
        px_cap = ox + t_cap * dx
        py_cap = oy + t_cap * dy
        valid_cap = (
            valid_dz
            & (t_cap >= r_min)
            & (t_cap <= r_max)
            & ((px_cap * px_cap + py_cap * py_cap) <= r_sq)
        )
        t_best = np.where(valid_cap & (t_cap < t_best), t_cap, t_best)

    return np.min(t_best, axis=1)


def _raycast_boxes_t(
    pos: np.ndarray,
    dirs_world: np.ndarray,
    boxes_local: Optional[np.ndarray],
    range_min: float,
    range_max: float,
) -> np.ndarray:
    """
    Vectorized Kay-Kajiya slab ray-OBB intersection for 3D oriented boxes (B, 7):
      [cx, cy, cz, sx, sy, sz, yaw].
    Returns closest valid hit distance per ray (M,) (np.inf on miss).
    """
    n_rays = dirs_world.shape[0]
    if boxes_local is None:
        return np.full(n_rays, np.inf, dtype=np.float64)
    boxes = np.asarray(boxes_local, dtype=np.float64)
    if boxes.size == 0:
        return np.full(n_rays, np.inf, dtype=np.float64)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)

    yaw = boxes[:, 6]
    c = np.cos(yaw)[None, :]  # (1, B)
    s = np.sin(yaw)[None, :]  # (1, B)

    # Transform ray origin into each box's local frame (1, B)
    rx = (pos[0] - boxes[:, 0])[None, :]
    ry = (pos[1] - boxes[:, 1])[None, :]
    rz = (pos[2] - boxes[:, 2])[None, :]
    ox = c * rx + s * ry
    oy = -s * rx + c * ry
    oz = rz

    # Transform ray directions into each box's local frame (M, B)
    wdx = dirs_world[:, 0:1]
    wdy = dirs_world[:, 1:2]
    wdz = dirs_world[:, 2:3]
    dx = wdx * c + wdy * s
    dy = -wdx * s + wdy * c
    dz = np.broadcast_to(wdz, dx.shape)

    hx = (0.5 * boxes[:, 3])[None, :]
    hy = (0.5 * boxes[:, 4])[None, :]
    hz = (0.5 * boxes[:, 5])[None, :]

    t_enter = np.full(dx.shape, -np.inf, dtype=np.float64)
    t_exit = np.full(dx.shape, np.inf, dtype=np.float64)

    for ou, du, hu in ((ox, dx, hx), (oy, dy, hy), (oz, dz, hz)):
        non_par = np.abs(du) > 1e-12
        safe_du = np.where(non_par, du, 1.0)
        t1 = (-hu - ou) / safe_du
        t2 = (hu - ou) / safe_du
        slab_lo = np.minimum(t1, t2)
        slab_hi = np.maximum(t1, t2)

        inside_slab = np.abs(ou) <= hu
        axis_lo = np.where(non_par, slab_lo, np.where(inside_slab, -np.inf, np.inf))
        axis_hi = np.where(non_par, slab_hi, np.where(inside_slab, np.inf, -np.inf))

        t_enter = np.maximum(t_enter, axis_lo)
        t_exit = np.minimum(t_exit, axis_hi)

    r_min = float(range_min)
    r_max = float(range_max)
    t_hit = np.where(t_enter >= r_min, t_enter, t_exit)
    valid = (t_exit >= t_enter) & (t_hit >= r_min) & (t_hit <= r_max)
    t_boxes = np.where(valid, t_hit, np.inf)
    return np.min(t_boxes, axis=1)


def _raycast_floor_t(
    pos: np.ndarray,
    dirs_world: np.ndarray,
    floor_z: Optional[float],
    range_min: float,
    range_max: float,
) -> np.ndarray:
    """Returns hit distance per ray (M,) against horizontal seafloor plane z = floor_z."""
    n_rays = dirs_world.shape[0]
    if floor_z is None:
        return np.full(n_rays, np.inf, dtype=np.float64)
    dz = dirs_world[:, 2]
    downward = dz < -1e-9
    safe_dz = np.where(downward, dz, -1.0)
    t = (float(floor_z) - float(pos[2])) / safe_dz
    valid = downward & (t >= float(range_min)) & (t <= float(range_max))
    return np.where(valid, t, np.inf)


def raycast_scene_point_cloud(
    pos_local: np.ndarray,
    quat_world: np.ndarray,
    obstacles_local: Optional[np.ndarray],
    boxes_local: Optional[np.ndarray] = None,
    floor_z: Optional[float] = None,
    pillar_radius: float = DEFAULT_PILLAR_RADIUS,
    pillar_height: float = DEFAULT_PILLAR_HEIGHT,
    range_min: float = DEFAULT_RANGE_MIN,
    range_max: float = DEFAULT_RANGE_MAX,
    ray_dirs_body: Optional[np.ndarray] = None,
    noise_std: float = 0.0,
    dropout_prob: float = 0.0,
    rng: Optional[Any] = None,
) -> np.ndarray:
    """
    Stage 1: Analytic vectorized 3D ray-scene intersection (vertical cylinders +
    3D oriented boxes + optional horizontal seafloor) with exact line-of-sight occlusion.
    Returns hit points of shape (K, 3) in robot body frame (float32).
    """
    dirs_body = DEFAULT_RAY_DIRS_BODY if ray_dirs_body is None else np.asarray(ray_dirs_body, dtype=np.float64)
    pos = np.asarray(pos_local, dtype=np.float64)
    q = np.asarray(quat_world, dtype=np.float64)

    R = quat_to_rot_matrix(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    dirs_world = dirs_body @ R.T  # (M, 3)

    t_min = _raycast_cylinders_t(
        pos, dirs_world, obstacles_local, pillar_radius, pillar_height, range_min, range_max
    )
    if boxes_local is not None:
        t_box = _raycast_boxes_t(pos, dirs_world, boxes_local, range_min, range_max)
        t_min = np.minimum(t_min, t_box)
    if floor_z is not None:
        t_floor = _raycast_floor_t(pos, dirs_world, floor_z, range_min, range_max)
        t_min = np.minimum(t_min, t_floor)

    hit_mask = np.isfinite(t_min)
    if not np.any(hit_mask):
        return np.empty((0, 3), dtype=np.float32)

    t_hits = t_min[hit_mask]
    hit_dirs_body = dirs_body[hit_mask]

    r_min = float(range_min)
    r_max = float(range_max)
    if dropout_prob > 0.0 or noise_std > 0.0:
        rand_src = rng if rng is not None else np.random
        if dropout_prob > 0.0:
            keep_mask = rand_src.uniform(0.0, 1.0, size=len(t_hits)) >= float(dropout_prob)
            if not np.any(keep_mask):
                return np.empty((0, 3), dtype=np.float32)
            t_hits = t_hits[keep_mask]
            hit_dirs_body = hit_dirs_body[keep_mask]
        if noise_std > 0.0:
            t_hits = np.clip(
                t_hits + rand_src.normal(0.0, float(noise_std), size=len(t_hits)),
                r_min,
                r_max,
            )

    return (hit_dirs_body * t_hits[:, None]).astype(np.float32)


def raycast_cylinders_point_cloud(
    pos_local: np.ndarray,
    quat_world: np.ndarray,
    obstacles_local: np.ndarray,
    pillar_radius: float = DEFAULT_PILLAR_RADIUS,
    pillar_height: float = DEFAULT_PILLAR_HEIGHT,
    range_min: float = DEFAULT_RANGE_MIN,
    range_max: float = DEFAULT_RANGE_MAX,
    ray_dirs_body: Optional[np.ndarray] = None,
    noise_std: float = 0.0,
    dropout_prob: float = 0.0,
    rng: Optional[Any] = None,
) -> np.ndarray:
    """
    Backward-compatible cylinder-only wrapper around `raycast_scene_point_cloud`.
    """
    return raycast_scene_point_cloud(
        pos_local=pos_local,
        quat_world=quat_world,
        obstacles_local=obstacles_local,
        boxes_local=None,
        floor_z=None,
        pillar_radius=pillar_radius,
        pillar_height=pillar_height,
        range_min=range_min,
        range_max=range_max,
        ray_dirs_body=ray_dirs_body,
        noise_std=noise_std,
        dropout_prob=dropout_prob,
        rng=rng,
    )


def encode_point_cloud_spherical(
    points_body: np.ndarray,
    num_azimuth: int = NUM_AZIMUTH_SECTORS,
    elevation_bands: Sequence[Tuple[float, float]] = ELEVATION_BANDS,
    range_min: float = DEFAULT_RANGE_MIN,
    range_max: float = DEFAULT_RANGE_MAX,
    nonlinear_scale: float = DEFAULT_NONLINEAR_SCALE,
) -> np.ndarray:
    """
    Stage 2: Sensor-agnostic, permutation-invariant spherical grid encoder.
    Projects any (K, 3) body-frame point cloud into a flat 1D vector of length
    len(elevation_bands) * num_azimuth (default 3 x 24 = 72) using hyperbolic proximity
    and max-pooling per spherical cell.
    """
    num_bands = len(elevation_bands)
    grid = np.zeros(num_bands * num_azimuth, dtype=np.float32)

    pts = np.asarray(points_body, dtype=np.float64)
    if pts.size == 0:
        return grid
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)

    r = np.linalg.norm(pts, axis=1)
    valid_r = np.isfinite(r) & (r >= float(range_min)) & (r < float(range_max))
    if not np.any(valid_r):
        return grid

    pts = pts[valid_r]
    r = r[valid_r]

    el_deg = np.degrees(np.arcsin(np.clip(pts[:, 2] / r, -1.0, 1.0)))
    az_deg = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))

    band_idx = np.full(len(r), -1, dtype=np.int64)
    for b, (lo, hi) in enumerate(elevation_bands):
        if b < num_bands - 1:
            in_band = (el_deg >= float(lo)) & (el_deg < float(hi))
        else:
            in_band = (el_deg >= float(lo)) & (el_deg <= float(hi))
        band_idx[in_band] = b

    in_fov = band_idx >= 0
    if not np.any(in_fov):
        return grid

    r = r[in_fov]
    band_idx = band_idx[in_fov]
    az_deg = az_deg[in_fov]

    d_az = 360.0 / float(num_azimuth)
    az_idx = (np.floor(((az_deg + 0.5 * d_az) % 360.0) / d_az).astype(np.int64)) % int(num_azimuth)

    prox = hyperbolic_proximity(r, range_max=range_max, nonlinear_scale=nonlinear_scale)
    cell_idx = band_idx * int(num_azimuth) + az_idx
    np.maximum.at(grid, cell_idx, prox)
    return grid


def compute_synthetic_spherical_obs(
    pos_local: np.ndarray,
    quat_world: np.ndarray,
    obstacles_local: np.ndarray,
    pillar_radius: float = DEFAULT_PILLAR_RADIUS,
    pillar_height: float = DEFAULT_PILLAR_HEIGHT,
    range_min: float = DEFAULT_RANGE_MIN,
    range_max: float = DEFAULT_RANGE_MAX,
    nonlinear_scale: float = DEFAULT_NONLINEAR_SCALE,
    num_azimuth: int = NUM_AZIMUTH_SECTORS,
    elevation_bands: Sequence[Tuple[float, float]] = ELEVATION_BANDS,
    ray_dirs_body: Optional[np.ndarray] = None,
    noise_std: float = 0.0,
    dropout_prob: float = 0.0,
    rng: Optional[Any] = None,
    boxes_local: Optional[np.ndarray] = None,
    floor_z: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Runs the full 2-stage synthetic perception pipeline:
    1. Raycasts cylinders (+ optional 3D OBBs & seafloor) -> (K, 3) body-frame point cloud.
    2. Encodes the point cloud into the spherical proximity grid -> (72,) float32.
    Returns (grid_72, points_body).
    """
    points_body = raycast_scene_point_cloud(
        pos_local=pos_local,
        quat_world=quat_world,
        obstacles_local=obstacles_local,
        boxes_local=boxes_local,
        floor_z=floor_z,
        pillar_radius=pillar_radius,
        pillar_height=pillar_height,
        range_min=range_min,
        range_max=range_max,
        ray_dirs_body=ray_dirs_body,
        noise_std=noise_std,
        dropout_prob=dropout_prob,
        rng=rng,
    )
    grid = encode_point_cloud_spherical(
        points_body=points_body,
        num_azimuth=num_azimuth,
        elevation_bands=elevation_bands,
        range_min=range_min,
        range_max=range_max,
        nonlinear_scale=nonlinear_scale,
    )
    return grid, points_body


def build_planar_sonar_rays(num_rays: int = 72) -> np.ndarray:
    """
    Builds unit ray directions in a planar 360-degree sensor XY plane [cos(a), sin(a), 0].
    Returns an array of shape (num_rays, 3) with dtype float64.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, int(num_rays), endpoint=False, dtype=np.float64)
    return np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles))).astype(np.float64)


def rotate_planar_rays_gimbal(
    planar_rays: np.ndarray,
    tilt_rad: float,
    roll_rad: float,
) -> np.ndarray:
    """
    Rotates planar sensor ray directions (M, 3) by R_x(roll_rad) @ R_y(tilt_rad)
    into `base_link` body frame, matching `laserscan_to_body_points`.
    """
    rays = np.asarray(planar_rays, dtype=np.float64)
    x_s = rays[:, 0]
    y_s = rays[:, 1]
    c_t, s_t = float(np.cos(tilt_rad)), float(np.sin(tilt_rad))
    c_r, s_r = float(np.cos(roll_rad)), float(np.sin(roll_rad))
    x = x_s * c_t
    y = y_s * c_r + x_s * s_t * s_r
    z = y_s * s_r - x_s * s_t * c_r
    return np.column_stack((x, y, z)).astype(np.float64)


class PointCloudSlidingWindow:
    """
    Temporal sliding-window point cloud memory in world frame.
    Accumulates 2D sonar scans swept across changing nodding-joint / ROV poses and
    reprojects valid points back into the current `base_link` frame.
    """

    def __init__(self, window_sec: float = 3.5, max_world_z: Optional[float] = -0.15):
        self.window_sec = max(0.0, float(window_sec))
        self.max_world_z = float(max_world_z) if max_world_z is not None else None
        self._buffer: Deque[Tuple[float, np.ndarray]] = deque()

    def clear(self) -> None:
        self._buffer.clear()

    def _prune(self, t_now: float) -> None:
        cutoff = float(t_now) - self.window_sec
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

    def add_scan(
        self,
        t_sec: float,
        pts_body: np.ndarray,
        pos_world: np.ndarray,
        quat_world: np.ndarray,
    ) -> None:
        self._prune(t_sec)
        pts = np.asarray(pts_body, dtype=np.float64)
        if pts.size == 0:
            return
        pts = pts.reshape(-1, 3)
        R = quat_to_rot_matrix(
            float(quat_world[0]), float(quat_world[1]), float(quat_world[2]), float(quat_world[3])
        )
        pts_world = pts @ R.T + np.asarray(pos_world, dtype=np.float64).reshape(1, 3)
        if self.max_world_z is not None:
            pts_world = pts_world[pts_world[:, 2] < self.max_world_z]
            if pts_world.size == 0:
                return
        self._buffer.append((float(t_sec), pts_world.astype(np.float32)))

    def get_body_cloud(
        self,
        t_now: float,
        pos_world: np.ndarray,
        quat_world: np.ndarray,
    ) -> np.ndarray:
        self._prune(t_now)
        if not self._buffer:
            return np.empty((0, 3), dtype=np.float32)
        all_world = np.vstack([entry[1] for entry in self._buffer]).astype(np.float64)
        R = quat_to_rot_matrix(
            float(quat_world[0]), float(quat_world[1]), float(quat_world[2]), float(quat_world[3])
        )
        rel_world = all_world - np.asarray(pos_world, dtype=np.float64).reshape(1, 3)
        return (rel_world @ R).astype(np.float32)


class GimbalSonarSimulator:
    """
    Pure-NumPy simulator of a 2-DOF precessing planar sonar gimbal + temporal
    sliding-window 3D point cloud memory matching Gazebo's Ping360 sweep pipeline.
    """

    def __init__(
        self,
        nod_deg: float = 35.0,
        nod_freq: float = 0.5,
        scan_freq: float = 5.0,
        memory_sec: float = 3.5,
        warmup_sec: float = 2.0,
        num_rays: int = 72,
        sensor_offset: Tuple[float, float, float] = PING360_OFFSET,
        max_world_z: Optional[float] = -0.15,
    ):
        self.nod_deg = float(np.clip(nod_deg, 0.0, 45.0))
        self.nod_freq = float(nod_freq)
        self.scan_freq = max(1e-3, float(scan_freq))
        self.memory_sec = max(0.0, float(memory_sec))
        self.warmup_sec = max(0.0, float(warmup_sec))
        self.num_rays = int(num_rays)
        self._offset_vec = np.asarray(sensor_offset, dtype=np.float64).reshape(3)
        self._planar_rays = build_planar_sonar_rays(self.num_rays)
        self._window = PointCloudSlidingWindow(window_sec=self.memory_sec, max_world_z=max_world_z)
        self._last_scan_t = -1e9
        self._phase_rad = 0.0

    def _scan_once(
        self,
        t_sec: float,
        pos_local: np.ndarray,
        quat_world: np.ndarray,
        obstacles_local: Optional[np.ndarray],
        boxes_local: Optional[np.ndarray] = None,
        floor_z: Optional[float] = None,
        range_min: float = DEFAULT_RANGE_MIN,
        range_max: float = DEFAULT_RANGE_MAX,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
    ) -> None:
        amp = float(np.radians(self.nod_deg))
        angle = 2.0 * np.pi * self.nod_freq * float(t_sec) + self._phase_rad
        tilt_rad = amp * float(np.sin(angle))
        roll_rad = amp * float(np.cos(angle))

        dirs_body = rotate_planar_rays_gimbal(self._planar_rays, tilt_rad, roll_rad)
        q = np.asarray(quat_world, dtype=np.float64)
        R = quat_to_rot_matrix(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        pos_sensor = np.asarray(pos_local, dtype=np.float64) + (R @ self._offset_vec)

        pts_sensor = raycast_scene_point_cloud(
            pos_local=pos_sensor,
            quat_world=quat_world,
            obstacles_local=obstacles_local,
            boxes_local=boxes_local,
            floor_z=floor_z,
            range_min=range_min,
            range_max=range_max,
            ray_dirs_body=dirs_body,
            noise_std=noise_std,
            dropout_prob=dropout_prob,
            rng=rng,
        )
        if pts_sensor.size > 0:
            pts_body = pts_sensor.astype(np.float64) + self._offset_vec.reshape(1, 3)
            in_hull = (
                (np.abs(pts_body[:, 0]) < 0.27)
                & (np.abs(pts_body[:, 1]) < 0.22)
                & (np.abs(pts_body[:, 2]) < 0.18)
            )
            pts_body = pts_body[~in_hull].astype(np.float32)
        else:
            pts_body = np.empty((0, 3), dtype=np.float32)

        self._window.add_scan(float(t_sec), pts_body, pos_local, quat_world)

    def reset(
        self,
        pos_local: np.ndarray,
        quat_world: np.ndarray,
        obstacles_local: Optional[np.ndarray],
        boxes_local: Optional[np.ndarray] = None,
        floor_z: Optional[float] = None,
        range_min: float = DEFAULT_RANGE_MIN,
        range_max: float = DEFAULT_RANGE_MAX,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
    ) -> None:
        self._window.clear()
        self._last_scan_t = -1e9
        self._phase_rad = float(rng.uniform(0.0, 2.0 * np.pi)) if rng is not None else 0.0
        n_warm = int(round(self.warmup_sec * self.scan_freq))
        for k in range(n_warm):
            t_warm = -float(n_warm - k) / self.scan_freq
            self._scan_once(
                t_sec=t_warm,
                pos_local=pos_local,
                quat_world=quat_world,
                obstacles_local=obstacles_local,
                boxes_local=boxes_local,
                floor_z=floor_z,
                range_min=range_min,
                range_max=range_max,
                noise_std=noise_std,
                dropout_prob=dropout_prob,
                rng=rng,
            )

    def step_and_encode(
        self,
        t_sec: float,
        pos_local: np.ndarray,
        quat_world: np.ndarray,
        obstacles_local: Optional[np.ndarray],
        boxes_local: Optional[np.ndarray] = None,
        floor_z: Optional[float] = None,
        range_min: float = DEFAULT_RANGE_MIN,
        range_max: float = DEFAULT_RANGE_MAX,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        rng: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        scan_period = 1.0 / self.scan_freq
        if float(t_sec) - self._last_scan_t >= scan_period - 1e-6:
            self._scan_once(
                t_sec=t_sec,
                pos_local=pos_local,
                quat_world=quat_world,
                obstacles_local=obstacles_local,
                boxes_local=boxes_local,
                floor_z=floor_z,
                range_min=range_min,
                range_max=range_max,
                noise_std=noise_std,
                dropout_prob=dropout_prob,
                rng=rng,
            )
            self._last_scan_t = float(t_sec)

        pts_body = self._window.get_body_cloud(float(t_sec), pos_local, quat_world)
        grid = encode_point_cloud_spherical(
            points_body=pts_body,
            range_min=range_min,
            range_max=range_max,
        )
        return grid, pts_body
