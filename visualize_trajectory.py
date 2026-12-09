#!/usr/bin/env python3
"""
Trajectory Visualizer for BlueROV2 Target-Only Navigation.
Plots:
  1. 3D Spatial Trajectory: Robot path, Start [0,0,-1], Target [3.5, 1.5, -1.5], and Target Threshold Sphere (r=0.4m).
  2. Telemetry Subplots: Distance to target, Depth (Z), and Thruster Commands (Surge, Sway, Heave, Yaw) over time.

Usage:
  python3 visualize_trajectory.py
  python3 visualize_trajectory.py --csv eval_trajectory.csv --save my_plot.png
"""

import argparse
import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def _draw_oriented_box(ax3d, box, color='darkorange', alpha=0.45):
    """Draws a 3D oriented box [cx, cy, cz, sx, sy, sz, yaw] on a Matplotlib 3D axes."""
    cx, cy, cz, sx, sy, sz, yaw = [float(v) for v in box]
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    corners_local = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
    ], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts = corners_local @ R.T + np.array([cx, cy, cz])
    faces = [
        [pts[0], pts[1], pts[2], pts[3]],
        [pts[4], pts[5], pts[6], pts[7]],
        [pts[0], pts[1], pts[5], pts[4]],
        [pts[2], pts[3], pts[7], pts[6]],
        [pts[1], pts[2], pts[6], pts[5]],
        [pts[0], pts[3], pts[7], pts[4]],
    ]
    poly = Poly3DCollection(faces, facecolors=color, edgecolors='black', linewidths=0.7, alpha=alpha)
    ax3d.add_collection3d(poly)


def plot_trajectory(csv_path: str = "eval_trajectory.csv", save_path: str = "eval_trajectory.png", show: bool = True):
    if not os.path.exists(csv_path):
        print(f"[ERRORE] File traiettoria non trovato: {csv_path}")
        print("         Esegui prima la valutazione: python3 evaluate_model.py")
        sys.exit(1)

    # Header: time,x,y,z,dist,surge,sway,heave,yaw
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    time_pts = data[:, 0]
    x_pts = data[:, 1]
    y_pts = data[:, 2]
    z_pts = data[:, 3]
    dist_pts = data[:, 4]
    surge_pts = data[:, 5]
    sway_pts = data[:, 6]
    heave_pts = data[:, 7]
    yaw_pts = data[:, 8]

    # Read target from CSV if available (Monte Carlo multi-target support)
    if data.shape[1] >= 12:
        target = np.array([data[0, 9], data[0, 10], data[0, 11]])
    else:
        target = np.array([3.5, 1.5, -1.5])

    # Read obstacles from CSV (supports arbitrary N pillars via header, plus legacy 6/4/1 formats)
    obstacles = []
    with open(csv_path, 'r', encoding='utf-8') as f_hdr:
        header_cols = [c.strip() for c in f_hdr.readline().split(',')]
    numbered_obs_indices = [
        idx for idx, col in enumerate(header_cols)
        if col.startswith('obs') and col.endswith('_x') and col[3:-2].isdigit()
    ]
    if numbered_obs_indices:
        for c_idx in numbered_obs_indices:
            if c_idx + 2 < data.shape[1]:
                oz = float(data[0, c_idx + 2])
                if oz > -50.0:  # Skip hidden obstacles (z = -100m)
                    obstacles.append([float(data[0, c_idx]), float(data[0, c_idx + 1]), oz])
    elif data.shape[1] >= 30:
        for i in range(6):
            c_idx = 12 + i * 3
            oz = float(data[0, c_idx + 2])
            if oz > -50.0:
                obstacles.append([float(data[0, c_idx]), float(data[0, c_idx + 1]), oz])
    elif data.shape[1] >= 24:
        for i in range(4):
            c_idx = 12 + i * 3
            oz = float(data[0, c_idx + 2])
            if oz > -50.0:
                obstacles.append([float(data[0, c_idx]), float(data[0, c_idx + 1]), oz])
    elif data.shape[1] >= 14:
        oz = float(data[0, 14]) if data.shape[1] >= 15 else -2.0
        if oz > -50.0:
            obstacles.append([float(data[0, 12]), float(data[0, 13]), oz])
    else:
        obstacles.append([1.8, 0.7, -2.0])

    # Load optional 3D boxes & seafloor sidecar written by evaluate_model.py
    boxes_3d = []
    box_types = []
    floor_z = None
    scene_3d_path = os.path.join(os.path.dirname(os.path.abspath(csv_path)), "eval_scene_3d.json")
    if os.path.exists(scene_3d_path):
        try:
            with open(scene_3d_path, 'r', encoding='utf-8') as f3d:
                s3d = json.load(f3d)
                boxes_3d = s3d.get('boxes', [])
                box_types = s3d.get('box_types', [])
                floor_z = s3d.get('floor_z', None)
        except Exception:
            pass

    start = np.array([0.0, 0.0, -1.0])
    threshold = 0.55

    min_dist = np.min(dist_pts)
    final_dist = dist_pts[-1]
    reached = np.any(dist_pts < threshold)

    # Setup Figure (1 large 3D plot + 3 side subplots)
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(
        f"BlueROV2 Valutazione Volo 3D | Target Reached: {'SI' if reached else 'NO'} | Min Dist: {min_dist:.2f}m",
        fontsize=14,
        fontweight='bold',
    )

    # -------------------------------------------------------------
    # 1. 3D Subplot (Left)
    # -------------------------------------------------------------
    ax3d = fig.add_subplot(1, 2, 1, projection='3d')

    # Trajectory curve
    ax3d.plot(x_pts, y_pts, z_pts, color='royalblue', linewidth=2.5, label='Traiettoria BlueROV2')

    # Markers for Start and End
    ax3d.scatter([start[0]], [start[1]], [start[2]], color='green', s=120, marker='o', label=f'Start ({start[0]}, {start[1]}, {start[2]})')
    ax3d.scatter([x_pts[-1]], [y_pts[-1]], [z_pts[-1]], color='darkblue', s=100, marker='s', label=f'Fine ({x_pts[-1]:.2f}, {y_pts[-1]:.2f}, {z_pts[-1]:.2f})')

    # Target Marker
    ax3d.scatter([target[0]], [target[1]], [target[2]], color='red', s=180, marker='*', label=f'Target ({target[0]}, {target[1]}, {target[2]})')

    # Target Sphere (Radius 0.40m)
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 20)
    xs = target[0] + threshold * np.outer(np.cos(u), np.sin(v))
    ys = target[1] + threshold * np.outer(np.sin(u), np.sin(v))
    zs = target[2] + threshold * np.outer(np.ones(np.size(u)), np.cos(v))
    ax3d.plot_wireframe(xs, ys, zs, color='green', alpha=0.35, linewidth=0.8, label=f'Target Sphere (r={threshold}m)')

    # Obstacle Pillars (Vertical Cylinders: Radius=0.3m, Z in [-3.5, +1.0] emerging above surface)
    obs_r = 0.3
    z_cyl = np.linspace(-3.5, 1.0, 20)
    theta_cyl = np.linspace(0, 2 * np.pi, 20)
    theta_grid, z_grid = np.meshgrid(theta_cyl, z_cyl)
    for i, obs in enumerate(obstacles):
        ox, oy = obs[0], obs[1]
        x_grid = ox + obs_r * np.cos(theta_grid)
        y_grid = oy + obs_r * np.sin(theta_grid)
        ax3d.plot_surface(x_grid, y_grid, z_grid, color='crimson', alpha=0.45)
        lbl = f'Pilastri Ostacolo (r={obs_r}m)' if i == 0 else ""
        ax3d.plot(ox + obs_r * np.cos(theta_cyl), oy + obs_r * np.sin(theta_cyl), 1.0, color='darkred', linewidth=1.5, label=lbl)
        # Line at water surface level
        ax3d.plot(ox + obs_r * np.cos(theta_cyl), oy + obs_r * np.sin(theta_cyl), 0.0, color='darkred', linestyle='--', linewidth=0.8)

    # 3D Oriented Box Obstacles (Bars / Overhangs / Sills / Walls)
    box_color_map = {
        'bar': ('darkorange', 0.55),
        'overhang': ('mediumorchid', 0.45),
        'sill': ('goldenrod', 0.50),
        'wall': ('teal', 0.25),
    }
    for idx_b, b in enumerate(boxes_3d):
        btype = box_types[idx_b] if idx_b < len(box_types) else 'bar'
        bcol, balpha = box_color_map.get(btype, ('darkorange', 0.45))
        _draw_oriented_box(ax3d, b, color=bcol, alpha=balpha)

    # Water Surface Reference (Z = 0) & Optional Seafloor Plane
    x_range = np.linspace(min(min(x_pts), start[0], target[0]) - 0.5, max(max(x_pts), start[0], target[0]) + 0.5, 5)
    y_range = np.linspace(min(min(y_pts), start[1], target[1]) - 0.5, max(max(y_pts), start[1], target[1]) + 0.5, 5)
    Xw, Yw = np.meshgrid(x_range, y_range)
    Zw = np.zeros_like(Xw)
    ax3d.plot_surface(Xw, Yw, Zw, alpha=0.10, color='deepskyblue')
    if floor_z is not None:
        Zf = np.full_like(Xw, float(floor_z))
        ax3d.plot_surface(Xw, Yw, Zf, alpha=0.12, color='saddlebrown')

    ax3d.set_xlabel('X [m] (Nord)', fontsize=10)
    ax3d.set_ylabel('Y [m] (Est)', fontsize=10)
    ax3d.set_zlabel('Z [m] (Profondità)', fontsize=10)
    ax3d.set_title("Ricostruzione Traiettoria 3D in Gazebo", fontsize=12)
    ax3d.legend(loc='upper left', fontsize=9)
    ax3d.grid(True, linestyle='--', alpha=0.5)

    # -------------------------------------------------------------
    # 2. Right Column Subplots (Distance, Depth, Commands)
    # -------------------------------------------------------------
    # Distance to Target
    ax_dist = fig.add_subplot(3, 2, 2)
    ax_dist.plot(time_pts, dist_pts, color='crimson', linewidth=2, label='Distanza dal Target')
    ax_dist.axhline(threshold, color='green', linestyle='--', linewidth=1.5, label=f'Soglia Successo ({threshold}m)')
    ax_dist.set_ylabel('Distanza [m]', fontsize=10)
    ax_dist.set_title('Distanza dal Target vs Tempo', fontsize=11)
    ax_dist.legend(loc='upper right', fontsize=8)
    ax_dist.grid(True, linestyle=':', alpha=0.6)

    # Depth (Z)
    ax_depth = fig.add_subplot(3, 2, 4)
    ax_depth.plot(time_pts, z_pts, color='navy', linewidth=2, label='Profondità Z Robot')
    ax_depth.axhline(target[2], color='red', linestyle='--', linewidth=1.5, label=f'Target Z ({target[2]:.1f}m)')
    ax_depth.axhline(0.0, color='deepskyblue', linestyle='-', linewidth=1.0, label='Superficie (Z=0)')
    if floor_z is not None:
        ax_depth.axhline(float(floor_z), color='saddlebrown', linestyle='-', linewidth=1.2, label=f'Fondale (Z={floor_z:.1f}m)')
    ax_depth.set_ylabel('Z [m]', fontsize=10)
    ax_depth.set_title('Profondità Robot vs Tempo', fontsize=11)
    ax_depth.legend(loc='lower right', fontsize=8)
    ax_depth.grid(True, linestyle=':', alpha=0.6)

    # Thruster Commands
    ax_cmd = fig.add_subplot(3, 2, 6)
    ax_cmd.plot(time_pts, surge_pts, label='Surge (avanti/indietro)', color='tab:blue', linewidth=1.5)
    ax_cmd.plot(time_pts, sway_pts, label='Sway (laterale)', color='tab:orange', linewidth=1.2)
    ax_cmd.plot(time_pts, heave_pts, label='Heave (verticale)', color='tab:green', linewidth=1.5)
    ax_cmd.plot(time_pts, yaw_pts, label='Yaw (rotazione)', color='tab:red', linewidth=1.5)
    ax_cmd.set_xlabel('Tempo Simulato [s]', fontsize=10)
    ax_cmd.set_ylabel('Comando [-1, +1]', fontsize=10)
    ax_cmd.set_ylim([-1.15, 1.15])
    ax_cmd.set_title('Comandi di Azionamento Motori', fontsize=11)
    ax_cmd.legend(loc='upper right', ncol=2, fontsize=8)
    ax_cmd.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\n[PLOT] Grafico salvato con successo in: {save_path}")

    # Show window if display is available
    if show and "DISPLAY" in os.environ and os.environ["DISPLAY"]:
        try:
            print("[PLOT] Apertura finestra interattiva (ruota con il mouse per esplorare la vista 3D)...")
            plt.show()
        except Exception as e:
            print(f"[INFO] Impossibile aprire finestra GUI ({e}), immagine salvata su file.")


def main():
    parser = argparse.ArgumentParser(description="Visualizza la traiettoria 3D del BlueROV2 salvata da evaluate_model.py")
    parser.add_argument("--csv", type=str, default="eval_trajectory.csv", help="File CSV dei dati di traiettoria")
    parser.add_argument("--save", type=str, default="eval_trajectory.png", help="Nome file immagine PNG di output")
    parser.add_argument("--no-show", action="store_true", help="Non aprire la finestra interattiva GUI (solo salva PNG)")
    args = parser.parse_args()

    plot_trajectory(csv_path=args.csv, save_path=args.save, show=not args.no_show)


if __name__ == '__main__':
    main()

