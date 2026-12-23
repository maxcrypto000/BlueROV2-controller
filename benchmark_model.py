#!/usr/bin/env python3
"""
Multi-Episode Statistical Benchmark for BlueROV2 Autonomous Policy.
Executes N deterministic episodes via a single EpisodeRunner node and outputs:
- Structured terminal report (reliability, SPL, path efficiency, safety margins, jerk, failed seeds)
- Per-episode telemetry CSV
- 2x2 summary dashboard PNG (headless Agg)
"""

import argparse
import csv
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from sviluppo2.environment import sample_scenario
from sviluppo2.neural_network import load_policy_weights
from sviluppo2.point_cloud import point_to_boxes_surface_dist


CSV_COLUMNS = [
    'seed',
    'mode',
    'outcome',
    'num_obstacles',
    'total_fitness',
    'initial_dist',
    'final_dist',
    'min_dist',
    'straight_line_dist_m',
    'path_length_m',
    'path_efficiency_pct',
    'spl',
    'sim_time_s',
    'avg_speed_mps',
    'steps_taken',
    'max_steps',
    'min_obs_center_dist_m',
    'min_obs_clearance_m',
    'danger_zone_pct',
    'total_energy',
    'energy_per_meter',
    'control_jerk',
    'proximity_penalty',
    'collision_penalty',
]


def compute_episode_metrics(
    res: Dict[str, Any],
    scenario: Dict[str, Any],
    seed: int,
    mode: str,
    pillar_radius: float = 0.30,
    danger_zone_radius: float = 0.95,
    control_freq: float = 10.0,
) -> Dict[str, Any]:
    """Computes reliability, navigation efficiency, safety, and smoothness metrics for 1 episode."""
    if res.get('reached_target', False):
        outcome = 'success'
    elif res.get('surface_breach', False):
        outcome = 'surface_breach'
    elif res.get('collision', False):
        outcome = 'collision'
    else:
        outcome = 'timeout'

    traj = np.asarray(res.get('trajectory', []), dtype=np.float64)
    if traj.ndim == 2 and len(traj) >= 2:
        diffs = np.diff(traj[:, 1:4], axis=0)
        path_length_m = float(np.sum(np.linalg.norm(diffs, axis=1)))
    else:
        path_length_m = 0.0

    straight_line_dist_m = float(res.get('initial_dist', 0.0))
    if path_length_m > 1e-6:
        path_efficiency_pct = 100.0 * min(1.0, straight_line_dist_m / path_length_m)
    else:
        path_efficiency_pct = 0.0

    if outcome == 'success' and straight_line_dist_m > 1e-6:
        spl = float(straight_line_dist_m / max(path_length_m, straight_line_dist_m))
    else:
        spl = 0.0

    steps_taken = int(res.get('steps_taken', 0))
    max_steps = int(res.get('max_steps', 0))
    sim_time_s = float(steps_taken) / float(control_freq)
    avg_speed_mps = (path_length_m / sim_time_s) if sim_time_s > 1e-6 else 0.0

    obstacles = np.asarray(scenario.get('obstacles', []), dtype=np.float64)
    boxes = np.asarray(scenario.get('boxes', []), dtype=np.float64)
    has_pillars = (obstacles.ndim == 2 and len(obstacles) > 0)
    has_boxes = (boxes.ndim == 2 and len(boxes) > 0)
    if has_pillars or has_boxes:
        if traj.ndim == 2 and len(traj) >= 1:
            pts_3d = traj[:, 1:4]
        else:
            pts_3d = np.array([[0.0, 0.0, -1.0]], dtype=np.float64)
        surf_per_step = np.full(len(pts_3d), np.inf, dtype=np.float64)
        if has_pillars:
            p_mat = np.linalg.norm(pts_3d[:, None, :2] - obstacles[None, :, :2], axis=2) - float(pillar_radius)
            surf_per_step = np.minimum(surf_per_step, np.min(p_mat, axis=1))
        if has_boxes:
            b_min = np.array([float(np.min(point_to_boxes_surface_dist(p, boxes))) for p in pts_3d], dtype=np.float64)
            surf_per_step = np.minimum(surf_per_step, b_min)
        min_obs_clearance_m = float(np.min(surf_per_step))
        min_obs_center_dist_m = min_obs_clearance_m + float(pillar_radius)
        danger_surf = float(danger_zone_radius) - float(pillar_radius)
        danger_zone_pct = 100.0 * float(np.mean(surf_per_step < danger_surf))
    else:
        min_obs_center_dist_m = float('nan')
        min_obs_clearance_m = float('nan')
        danger_zone_pct = 0.0

    commands = np.asarray(res.get('commands', []), dtype=np.float64)
    total_energy = float(res.get('total_energy', 0.0))
    energy_per_meter = (total_energy / path_length_m) if path_length_m > 1e-3 else 0.0
    if commands.ndim == 2 and len(commands) >= 2:
        cmd_diffs = np.diff(commands, axis=0)
        control_jerk = float(np.mean(np.linalg.norm(cmd_diffs, axis=1)))
    else:
        control_jerk = 0.0

    return {
        'seed': int(seed),
        'mode': str(mode),
        'outcome': outcome,
        'num_obstacles': int(scenario.get('num_obstacles', len(obstacles))),
        'total_fitness': float(res.get('total_fitness', 0.0)),
        'initial_dist': straight_line_dist_m,
        'final_dist': float(res.get('final_dist', 0.0)),
        'min_dist': float(res.get('min_dist', 0.0)),
        'straight_line_dist_m': straight_line_dist_m,
        'path_length_m': path_length_m,
        'path_efficiency_pct': path_efficiency_pct,
        'spl': spl,
        'sim_time_s': sim_time_s,
        'avg_speed_mps': avg_speed_mps,
        'steps_taken': steps_taken,
        'max_steps': max_steps,
        'min_obs_center_dist_m': min_obs_center_dist_m,
        'min_obs_clearance_m': min_obs_clearance_m,
        'danger_zone_pct': danger_zone_pct,
        'total_energy': total_energy,
        'energy_per_meter': energy_per_meter,
        'control_jerk': control_jerk,
        'proximity_penalty': float(res.get('proximity_penalty', 0.0)),
        'collision_penalty': float(res.get('collision_penalty', 0.0)),
    }


def _nan_stats(vals: List[float]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return None, None, None
    return float(np.mean(arr)), float(np.std(arr)), float(np.min(arr))


def aggregate_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates per-episode metrics into reliability, efficiency, safety, and seed diagnostics."""
    n = len(rows)
    if n == 0:
        return {'n': 0}

    succ_rows = [r for r in rows if r['outcome'] == 'success']
    coll_rows = [r for r in rows if r['outcome'] == 'collision']
    breach_rows = [r for r in rows if r['outcome'] == 'surface_breach']
    to_rows = [r for r in rows if r['outcome'] == 'timeout']

    fits = np.array([r['total_fitness'] for r in rows], dtype=np.float64)
    dzs = np.array([r['danger_zone_pct'] for r in rows], dtype=np.float64)
    jerks = np.array([r['control_jerk'] for r in rows], dtype=np.float64)
    spl_mean = float(np.mean([r['spl'] for r in rows]))

    clr_all_mean, _, clr_all_min = _nan_stats([r['min_obs_clearance_m'] for r in rows])
    clr_succ_mean, _, clr_succ_min = _nan_stats([r['min_obs_clearance_m'] for r in succ_rows])

    if succ_rows:
        effs = np.array([r['path_efficiency_pct'] for r in succ_rows], dtype=np.float64)
        times = np.array([r['sim_time_s'] for r in succ_rows], dtype=np.float64)
        speeds = np.array([r['avg_speed_mps'] for r in succ_rows], dtype=np.float64)
        paths = np.array([r['path_length_m'] for r in succ_rows], dtype=np.float64)
        energies = np.array([r['total_energy'] for r in succ_rows], dtype=np.float64)
        epm = np.array([r['energy_per_meter'] for r in succ_rows], dtype=np.float64)

        succ_stats = {
            'path_efficiency_mean': float(np.mean(effs)),
            'path_efficiency_std': float(np.std(effs)),
            'path_efficiency_median': float(np.median(effs)),
            'time_to_goal_mean': float(np.mean(times)),
            'time_to_goal_std': float(np.std(times)),
            'time_to_goal_median': float(np.median(times)),
            'time_to_goal_p95': float(np.percentile(times, 95)),
            'avg_speed_mean': float(np.mean(speeds)),
            'avg_speed_std': float(np.std(speeds)),
            'path_length_mean': float(np.mean(paths)),
            'path_length_std': float(np.std(paths)),
            'energy_success_mean': float(np.mean(energies)),
            'energy_per_meter_mean': float(np.mean(epm)),
        }
    else:
        succ_stats = {
            'path_efficiency_mean': None,
            'path_efficiency_std': None,
            'path_efficiency_median': None,
            'time_to_goal_mean': None,
            'time_to_goal_std': None,
            'time_to_goal_median': None,
            'time_to_goal_p95': None,
            'avg_speed_mean': None,
            'avg_speed_std': None,
            'path_length_mean': None,
            'path_length_std': None,
            'energy_success_mean': None,
            'energy_per_meter_mean': None,
        }

    timeout_final_dist_mean = (
        float(np.mean([r['final_dist'] for r in to_rows])) if to_rows else None
    )

    return {
        'n': n,
        'success_count': len(succ_rows),
        'collision_count': len(coll_rows),
        'surface_breach_count': len(breach_rows),
        'timeout_count': len(to_rows),
        'success_rate': 100.0 * len(succ_rows) / n,
        'collision_rate': 100.0 * len(coll_rows) / n,
        'surface_breach_rate': 100.0 * len(breach_rows) / n,
        'timeout_rate': 100.0 * len(to_rows) / n,
        'spl': spl_mean,
        'fitness_mean': float(np.mean(fits)),
        'fitness_std': float(np.std(fits)),
        'fitness_median': float(np.median(fits)),
        'fitness_min': float(np.min(fits)),
        'fitness_max': float(np.max(fits)),
        'min_obs_clearance_all_mean': clr_all_mean,
        'min_obs_clearance_all_min': clr_all_min,
        'min_obs_clearance_success_mean': clr_succ_mean,
        'min_obs_clearance_success_min': clr_succ_min,
        'danger_zone_pct_mean': float(np.mean(dzs)),
        'danger_zone_pct_std': float(np.std(dzs)),
        'timeout_final_dist_mean': timeout_final_dist_mean,
        'control_jerk_mean': float(np.mean(jerks)),
        'control_jerk_std': float(np.std(jerks)),
        'collision_seeds': [r['seed'] for r in coll_rows],
        'surface_breach_seeds': [r['seed'] for r in breach_rows],
        'timeout_seeds': [r['seed'] for r in to_rows],
        **succ_stats,
    }


def _fmt_opt(val: Optional[float], fmt: str = '.2f', suffix: str = '') -> str:
    if val is None:
        return 'N/A'
    return f"{val:{fmt}}{suffix}"


def _print_mode_block(title: str, sub_rows: List[Dict[str, Any]], model_path: str):
    agg = aggregate_metrics(sub_rows)
    if agg['n'] == 0:
        return

    print("-" * 72)
    print(f"  {title}  (N = {agg['n']} episodi)")
    print("-" * 72)
    print(f"  [AFFIDABILITA']  Success Rate:       {agg['success_rate']:6.1f}%  ({agg['success_count']}/{agg['n']})")
    print(f"                   Obstacle Crash:     {agg['collision_rate']:6.1f}%  ({agg['collision_count']}/{agg['n']})")
    print(f"                   Surface Breach:     {agg['surface_breach_rate']:6.1f}%  ({agg['surface_breach_count']}/{agg['n']})")
    print(f"                   Timeout:            {agg['timeout_rate']:6.1f}%  ({agg['timeout_count']}/{agg['n']})")
    print(f"                   SPL (Success*Path): {agg['spl']:6.3f}")
    print(f"  [FITNESS]        Media ± Std:        {agg['fitness_mean']:+.1f} ± {agg['fitness_std']:.1f}")
    print(f"                   Mediana [Min, Max]: {agg['fitness_median']:+.1f} [{agg['fitness_min']:+.1f}, {agg['fitness_max']:+.1f}]")

    if agg['success_count'] > 0:
        print(f"  [EFFICIENZA*]    Path Efficiency:    {agg['path_efficiency_mean']:6.1f}% ± {agg['path_efficiency_std']:.1f}% (med {agg['path_efficiency_median']:.1f}%)")
        print(f"   (*solo successi)Tempo Arrivo:       {agg['time_to_goal_mean']:6.2f}s ± {agg['time_to_goal_std']:.2f}s (med {agg['time_to_goal_median']:.2f}s, p95 {agg['time_to_goal_p95']:.2f}s)")
        print(f"                   Velocita' Media:    {agg['avg_speed_mean']:6.2f} ± {agg['avg_speed_std']:.2f} m/s | Percorso: {agg['path_length_mean']:.2f}m")
        print(f"                   Energia / Metro:    {agg['energy_per_meter_mean']:6.2f} (Totale medio: {agg['energy_success_mean']:.1f})")
    else:
        print("  [EFFICIENZA*]    Nessun episodio completato con successo (metriche N/A)")

    print(f"  [SICUREZZA]      Clearance Min (All):  {_fmt_opt(agg['min_obs_clearance_all_mean'], '.2f', 'm')} (peggiore {_fmt_opt(agg['min_obs_clearance_all_min'], '.2f', 'm')})")
    if agg['success_count'] > 0:
        print(f"                   Clearance Min (OK):   {_fmt_opt(agg['min_obs_clearance_success_mean'], '.2f', 'm')} (peggiore {_fmt_opt(agg['min_obs_clearance_success_min'], '.2f', 'm')})")
    print(f"                   Tempo Danger Zone:    {agg['danger_zone_pct_mean']:5.1f}% ± {agg['danger_zone_pct_std']:.1f}%")
    if agg['timeout_final_dist_mean'] is not None:
        print(f"                   Dist. Media Timeout:  {agg['timeout_final_dist_mean']:.2f} m")
    print(f"  [CONTROLLO]      Control Jerk Medio:   {agg['control_jerk_mean']:.3f} ± {agg['control_jerk_std']:.3f}")

    # Failed seed diagnostics
    has_fails = agg['collision_seeds'] or agg['surface_breach_seeds'] or agg['timeout_seeds']
    if has_fails:
        print("  [SEED FALLITI]")
        if agg['collision_seeds']:
            print(f"                   Crash Ostacolo:     {agg['collision_seeds']}")
        if agg['surface_breach_seeds']:
            print(f"                   Surface Breach:     {agg['surface_breach_seeds']}")
        if agg['timeout_seeds']:
            print(f"                   Timeout:            {agg['timeout_seeds']}")
        first_fail = (agg['collision_seeds'] or agg['surface_breach_seeds'] or agg['timeout_seeds'])[0]
        is_hard_block = all(r['mode'] == 'hard' for r in sub_rows)
        hard_flag = " --hard" if is_hard_block else ""
        print(f"                   Replay esempio:     python3 evaluate_model.py --model {model_path} --seed {first_fail}{hard_flag}")


def print_summary_report(rows: List[Dict[str, Any]], model_path: str, wall_elapsed_s: float):
    """Prints formatted multi-episode benchmark statistics to stdout."""
    print("\n" + "=" * 72)
    print("               BENCHMARK STATISTICO BLUEROV2 — REPORT FINALE")
    print("=" * 72)
    print(f"  Modello:       {model_path}")
    print(f"  Episodi tot.:  {len(rows)} | Tempo reale: {wall_elapsed_s:.1f}s")

    modes_present = sorted({r['mode'] for r in rows})
    if modes_present == ['hard', 'standard']:
        _print_mode_block("MODALITA' STANDARD (3-6 pilastri a 360°)", [r for r in rows if r['mode'] == 'standard'], model_path)
        _print_mode_block("MODALITA' HARD (ostacolo bloccante + slalom)", [r for r in rows if r['mode'] == 'hard'], model_path)
        _print_mode_block("TOTALE COMBINATO (STANDARD + HARD)", rows, model_path)
    elif modes_present == ['hard']:
        _print_mode_block("MODALITA' HARD (ostacolo bloccante + slalom)", rows, model_path)
    else:
        _print_mode_block("MODALITA' STANDARD (3-6 pilastri a 360°)", rows, model_path)

    print("=" * 72 + "\n")


def save_csv(rows: List[Dict[str, Any]], csv_path: str):
    """Saves per-episode benchmark rows to a CSV file."""
    if not rows:
        return
    parent = os.path.dirname(os.path.abspath(csv_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in CSV_COLUMNS})


def generate_summary_plot(rows: List[Dict[str, Any]], png_path: str, model_path: str):
    """Generates a 2x2 summary PNG dashboard using headless matplotlib Agg."""
    if not rows:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    modes_present = sorted({r['mode'] for r in rows})
    is_both = (modes_present == ['hard', 'standard'])

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)
    fig.suptitle(f"BlueROV2 Benchmark Summary — {os.path.basename(model_path)} (N={len(rows)})", fontsize=14, fontweight='bold')

    # 1. Top-Left: Outcome Rates (%)
    ax = axes[0, 0]
    cats = ['Success', 'Crash', 'Breach', 'Timeout']
    cat_keys = ['success_rate', 'collision_rate', 'surface_breach_rate', 'timeout_rate']
    cat_colors = ['#2ca02c', '#d62728', '#ff7f0e', '#7f7f7f']
    x = np.arange(len(cats))
    if is_both:
        agg_std = aggregate_metrics([r for r in rows if r['mode'] == 'standard'])
        agg_hrd = aggregate_metrics([r for r in rows if r['mode'] == 'hard'])
        vals_std = [agg_std[k] for k in cat_keys]
        vals_hrd = [agg_hrd[k] for k in cat_keys]
        w = 0.36
        b1 = ax.bar(x - w / 2, vals_std, width=w, label='Standard', color='#1f77b4', alpha=0.9)
        b2 = ax.bar(x + w / 2, vals_hrd, width=w, label='Hard', color='#d62728', alpha=0.85)
        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 1.5, f"{h:.0f}%", ha='center', va='bottom', fontsize=8)
        ax.legend(loc='upper right')
    else:
        agg = aggregate_metrics(rows)
        vals = [agg[k] for k in cat_keys]
        bars = ax.bar(x, vals, width=0.55, color=cat_colors, alpha=0.9)
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 1.5, f"{h:.1f}%", ha='center', va='bottom', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 112)
    ax.set_ylabel('Percentuale (%)')
    ax.set_title('Esito Missioni (%)')
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    # 2. Top-Right: Fitness Distribution
    ax = axes[0, 1]
    outcome_palette = {
        'success': '#2ca02c',
        'collision': '#d62728',
        'surface_breach': '#ff7f0e',
        'timeout': '#7f7f7f',
    }
    groups = [('Standard', [r for r in rows if r['mode'] == 'standard']), ('Hard', [r for r in rows if r['mode'] == 'hard'])] if is_both else [(modes_present[0].capitalize(), rows)]
    fit_lists = [[r['total_fitness'] for r in grp] for _, grp in groups]
    ax.boxplot(fit_lists, labels=[lbl for lbl, _ in groups], showfliers=False)
    rng_jit = np.random.RandomState(0)
    for idx, (_, grp) in enumerate(groups, 1):
        for r in grp:
            jx = idx + float(rng_jit.uniform(-0.12, 0.12))
            ax.scatter(jx, r['total_fitness'], color=outcome_palette.get(r['outcome'], '#333333'), s=26, alpha=0.75, zorder=3)
    ax.axhline(0.0, color='black', linewidth=0.8, linestyle=':')
    ax.set_ylabel('Fitness Totale')
    ax.set_title('Distribuzione Fitness (Verde=OK, Rosso=Crash)')
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    # 3. Bottom-Left: Navigation Efficiency on Successes
    ax = axes[1, 0]
    succ_all = [r for r in rows if r['outcome'] == 'success']
    if succ_all:
        if is_both:
            eff_std = [r['path_efficiency_pct'] for r in rows if r['mode'] == 'standard' and r['outcome'] == 'success']
            eff_hrd = [r['path_efficiency_pct'] for r in rows if r['mode'] == 'hard' and r['outcome'] == 'success']
            time_std = [r['sim_time_s'] for r in rows if r['mode'] == 'standard' and r['outcome'] == 'success']
            time_hrd = [r['sim_time_s'] for r in rows if r['mode'] == 'hard' and r['outcome'] == 'success']
            metrics_labels = ['Path Eff. (%)', 'SPL x100']
            s_vals = [float(np.mean(eff_std)) if eff_std else 0.0, aggregate_metrics([r for r in rows if r['mode'] == 'standard'])['spl'] * 100.0]
            h_vals = [float(np.mean(eff_hrd)) if eff_hrd else 0.0, aggregate_metrics([r for r in rows if r['mode'] == 'hard'])['spl'] * 100.0]
            mx = np.arange(2)
            w = 0.35
            b1 = ax.bar(mx - w / 2, s_vals, width=w, label='Standard', color='#1f77b4')
            b2 = ax.bar(mx + w / 2, h_vals, width=w, label='Hard', color='#d62728')
            for rect in list(b1) + list(b2):
                h = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2.0, h + 1.5, f"{h:.1f}", ha='center', va='bottom', fontsize=9)
            ax.set_xticks(mx)
            ax.set_xticklabels(metrics_labels)
            ax.set_ylim(0, 115)
            ax.legend(loc='upper right')
            t_info = f"Tempo medio OK: Std={np.mean(time_std):.1f}s" if time_std else "Tempo Std=N/A"
            t_info += f" | Hard={np.mean(time_hrd):.1f}s" if time_hrd else " | Hard=N/A"
            ax.set_xlabel(t_info)
        else:
            times = [r['sim_time_s'] for r in succ_all]
            effs = [r['path_efficiency_pct'] for r in succ_all]
            sc = ax.scatter(times, effs, c=[r['avg_speed_mps'] for r in succ_all], cmap='viridis', s=42, alpha=0.85, edgecolors='k', linewidths=0.4)
            fig.colorbar(sc, ax=ax, label='Velocita\' (m/s)')
            ax.set_xlabel('Tempo di Arrivo (s)')
            ax.set_ylabel('Path Efficiency (%)')
            ax.set_ylim(0, 108)
            ax.grid(True, linestyle='--', alpha=0.4)
        ax.set_title(f'Efficienza di Navigazione (Successi N={len(succ_all)})')
    else:
        ax.text(0.5, 0.5, 'Nessun episodio riuscito\n(0% Success Rate)', ha='center', va='center', fontsize=11, transform=ax.transAxes)
        ax.set_title('Efficienza di Navigazione (Successi)')

    # 4. Bottom-Right: Obstacle Clearance & Safety Margins
    ax = axes[1, 1]
    clr_lists = []
    clr_labels = []
    for lbl, grp in groups:
        vals = [r['min_obs_clearance_m'] for r in grp if not np.isnan(r['min_obs_clearance_m'])]
        if vals:
            clr_lists.append(vals)
            clr_labels.append(lbl)
    if clr_lists:
        ax.boxplot(clr_lists, labels=clr_labels, showfliers=True)
        # Center-to-surface equivalents of 0.54m hull contact and 0.95m danger zone (pillar radius = 0.30m)
        ax.axhline(0.24, color='#d62728', linestyle='--', linewidth=1.3, label='Contatto scafo (0.24m sup.)')
        ax.axhline(0.65, color='#ff7f0e', linestyle='--', linewidth=1.3, label='Danger zone (0.65m sup.)')
        ax.legend(loc='upper right', fontsize=8)
    agg_all = aggregate_metrics(rows)
    ax.set_ylabel('Clearance Min centro-superficie (m)')
    ax.set_xlabel(f"Danger Zone: {agg_all['danger_zone_pct_mean']:.1f}% | Control Jerk: {agg_all['control_jerk_mean']:.3f}")
    ax.set_title('Sicurezza & Margini Ostacoli')
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    parent = os.path.dirname(os.path.abspath(png_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(png_path)
    plt.close(fig)


def run_benchmark(
    model_path: str = 'best_model.npy',
    episodes: int = 50,
    mode: str = 'standard',
    start_seed: int = 10000,
    duration: float = 25.0,
    arena_idx: int = 0,
    csv_path: str = 'benchmark_results.csv',
    plot_path: Optional[str] = 'benchmark_summary.png',
    verbose: bool = False,
    obstacles_3d: bool = False,
    floor_z_override: Optional[float] = None,
    gimbal_sonar: bool = False,
    gimbal_nod_deg: float = 35.0,
    gimbal_nod_freq: float = 0.5,
    gimbal_memory_sec: float = 3.5,
    gimbal_warmup_sec: float = 2.0,
):
    """Runs N deterministic episodes using a single EpisodeRunner and outputs report, CSV, and PNG."""
    try:
        weights, weight_info = load_policy_weights(model_path, return_info=True)
    except FileNotFoundError as exc:
        print(f"[ERRORE] {exc}")
        sys.exit(1)
    print(f"\n[MODEL] Caricato {model_path} ({weight_info}, {weights.shape[0]:,} parametri)")

    import rclpy
    from evaluate_model import resolve_arena_config
    from sviluppo2.episode_runner import EpisodeRunner

    rclpy.init()
    arena_cfg = resolve_arena_config(arena_idx)
    input_size, hidden_size = 80, 32
    teleport_obs = (arena_cfg['namespace'] == 'bluerov2')
    percep_label = (
        f"2-DOF Gimbal (+/-{gimbal_nod_deg:.0f}deg@{gimbal_nod_freq:.2f}Hz, "
        f"mem={gimbal_memory_sec:.1f}s, warm={gimbal_warmup_sec:.1f}s)"
        if gimbal_sonar
        else f"3D Synthetic ({input_size} in)"
    )
    print(
        f"[ARENA] Modalita' rilevata: namespace='{arena_cfg['namespace']}', "
        f"prefix='{arena_cfg['pillar_prefix']}', origin={arena_cfg['origin']} | "
        f"Percezione: {percep_label}"
    )

    runner = EpisodeRunner(
        input_size=input_size,
        hidden_size=hidden_size,
        namespace=arena_cfg['namespace'],
        arena_origin=arena_cfg['origin'],
        pillar_prefix=arena_cfg['pillar_prefix'],
        teleport_gazebo_obstacles=teleport_obs,
        gimbal_sonar=gimbal_sonar,
        gimbal_nod_deg=gimbal_nod_deg,
        gimbal_nod_freq=gimbal_nod_freq,
        gimbal_memory_sec=gimbal_memory_sec,
        gimbal_warmup_sec=gimbal_warmup_sec,
    )

    if weights.shape[0] != runner.nn.total_params:
        print(
            f"[ERRORE] Peso mismatch: '{model_path}' ha {weights.shape[0]:,} parametri, "
            f"la rete ne richiede {runner.nn.total_params:,}."
        )
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        sys.exit(1)

    seeds = list(range(start_seed, start_seed + episodes))
    if mode == 'both':
        tasks = [(s, 'standard') for s in seeds] + [(s, 'hard') for s in seeds]
    else:
        tasks = [(s, mode) for s in seeds]

    total_runs = len(tasks)
    rows: List[Dict[str, Any]] = []
    wall_t0 = time.time()

    print(f"[BENCHMARK] Avvio di {total_runs} episodi (mode={mode}, start_seed={start_seed}, duration={duration:.1f}s)\n", flush=True)

    try:
        for idx, (seed, scen_mode) in enumerate(tasks, 1):
            scen = sample_scenario(seed=seed, hard=(scen_mode == 'hard'), enable_3d_obstacles=obstacles_3d)
            eff_floor_z = floor_z_override if floor_z_override is not None else scen.get('floor_z', None)
            res = runner.run_episode(
                weights=weights,
                target_pos=scen['target'],
                obstacle_positions=scen['obstacles'],
                max_duration=duration,
                verbose=verbose,
                box_obstacles=scen.get('boxes', None),
                box_types=scen.get('box_types', None),
                floor_z=eff_floor_z,
            )
            row = compute_episode_metrics(res=res, scenario=scen, seed=seed, mode=scen_mode)
            rows.append(row)

            succ_so_far = sum(1 for r in rows if r['outcome'] == 'success')
            succ_pct = 100.0 * succ_so_far / idx
            elapsed = time.time() - wall_t0
            eta = (elapsed / idx) * (total_runs - idx)
            tag_map = {'success': 'OK    ', 'collision': 'CRASH ', 'surface_breach': 'BREACH', 'timeout': 'TIMEO '}
            print(
                f"  [{idx:3d}/{total_runs:3d}] Seed {seed} ({scen_mode[:4].upper()}) -> {tag_map[row['outcome']]} | "
                f"Fit: {row['total_fitness']:+7.1f} | Clr: {row['min_obs_clearance_m']:4.2f}m | "
                f"t: {row['sim_time_s']:4.1f}s | Succ: {succ_pct:5.1f}% | ETA: {eta:4.0f}s",
                flush=True,
            )
    except KeyboardInterrupt:
        print(f"\n[INFO] Benchmark interrotto manualmente dopo {len(rows)}/{total_runs} episodi. Genero report parziale...")
    finally:
        runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    wall_elapsed_s = time.time() - wall_t0
    if not rows:
        print("[WARN] Nessun episodio completato.")
        return

    print_summary_report(rows=rows, model_path=model_path, wall_elapsed_s=wall_elapsed_s)

    if csv_path:
        save_csv(rows, csv_path)
        print(f"[CSV]  Risultati per episodio salvati in: {csv_path}")

    if plot_path:
        generate_summary_plot(rows, plot_path, model_path)
        print(f"[PLOT] Grafico riassuntivo salvato in:  {plot_path}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Benchmark statistico multi-episodio per BlueROV2")
    parser.add_argument("--model", type=str, default="best_model.npy", help="Percorso del file modello (.npy)")
    parser.add_argument("-n", "--episodes", type=int, default=50, help="Numero di episodi per modalita' (default 50)")
    parser.add_argument("--mode", type=str, choices=["standard", "hard", "both"], default="standard", help="Modalita' scenari (default standard)")
    parser.add_argument("--hard", action="store_true", help="Scorciatoia per --mode hard")
    parser.add_argument("--start-seed", type=int, default=10000, help="Primo seed deterministico (default 10000)")
    parser.add_argument("--duration", type=float, default=25.0, help="Durata massima per episodio in secondi (default 25.0)")
    parser.add_argument("--arena", type=int, default=0, help="0=auto-rileva 1/4 arene, 1..4=forza arena specifica")
    parser.add_argument("--csv", type=str, default="benchmark_results.csv", help="Percorso CSV di output")
    parser.add_argument("--plot", type=str, default="benchmark_summary.png", help="Percorso PNG grafico di output")
    parser.add_argument("--no-plot", action="store_true", help="Disattiva generazione del grafico PNG")
    parser.add_argument("--verbose", action="store_true", help="Log dettagliato per singolo step")
    parser.add_argument("--obstacles-3d", action="store_true", help="Valuta su scenari 3D unificati (pilastri + box 3D + fondale -3.5m)")
    parser.add_argument("--floor-z", type=float, default=None, help="Forza quota fondale Z (es. -3.5 o -6.0) anche su scenari solo-pilastri")
    parser.add_argument("--gimbal-sonar", action="store_true", help="Valuta con simulatore gimbal 2-DOF a 5 Hz + finestra mobile")
    parser.add_argument("--gimbal-nod-deg", type=float, default=35.0, help="Ampiezza tilt/roll gimbal sintetico in gradi (default 35.0)")
    parser.add_argument("--gimbal-nod-freq", type=float, default=0.5, help="Frequenza precessione gimbal in Hz (default 0.5)")
    parser.add_argument("--gimbal-memory-sec", type=float, default=3.5, help="Finestra memoria point cloud in secondi (default 3.5)")
    parser.add_argument("--gimbal-warmup-sec", type=float, default=2.0, help="Secondi di warmup iniziale sul posto (default 2.0)")
    args = parser.parse_args()

    effective_mode = "hard" if args.hard else args.mode
    effective_plot = None if args.no_plot else args.plot

    run_benchmark(
        model_path=args.model,
        episodes=max(1, args.episodes),
        mode=effective_mode,
        start_seed=args.start_seed,
        duration=args.duration,
        arena_idx=args.arena,
        csv_path=args.csv,
        plot_path=effective_plot,
        verbose=args.verbose,
        obstacles_3d=args.obstacles_3d,
        floor_z_override=args.floor_z,
        gimbal_sonar=bool(args.gimbal_sonar),
        gimbal_nod_deg=float(args.gimbal_nod_deg),
        gimbal_nod_freq=float(args.gimbal_nod_freq),
        gimbal_memory_sec=float(args.gimbal_memory_sec),
        gimbal_warmup_sec=float(args.gimbal_warmup_sec),
    )


if __name__ == '__main__':
    main()
