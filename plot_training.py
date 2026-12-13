#!/usr/bin/env python3
"""
Plots training convergence curves from CSV telemetry log.
"""

import argparse
import csv
import os
import sys
from typing import Dict
import matplotlib
import numpy as np


def _load_training_csv(csv_path: str) -> Dict[str, np.ndarray]:
    """Loads numeric columns from a training CSV into float64 arrays (empty/invalid cells -> NaN)."""
    with open(csv_path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        raw_cols = {col: [] for col in columns}
        for row in reader:
            for col in columns:
                val = (row.get(col) or '').strip()
                try:
                    raw_cols[col].append(float(val) if val != '' else np.nan)
                except ValueError:
                    raw_cols[col].append(np.nan)
    return {col: np.asarray(vals, dtype=np.float64) for col, vals in raw_cols.items()}


def format_duration(seconds: float) -> str:
    """Formats seconds into a human-readable Hh Mm Ss string."""
    total_s = max(0, int(round(seconds)))
    hours, rem = divmod(total_s, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def plot_telemetry(csv_path: str = "training_log.csv", save_path: str = "training_curves.png", show: bool = False):
    if not os.path.exists(csv_path):
        print(f"[ERROR] CSV log file not found: {csv_path}")
        sys.exit(1)

    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = _load_training_csv(csv_path)
    epochs = data['Epoch']

    has_val_sr = 'ValSuccessRate' in data and bool(np.any(~np.isnan(data['ValSuccessRate'])))
    has_val_fit = 'ValFitness' in data and bool(np.any(~np.isnan(data['ValFitness'])))
    has_val_crash = 'ValCrashRate' in data and bool(np.any(~np.isnan(data['ValCrashRate'])))

    if has_val_sr:
        fig, (ax1, ax_val, ax2, ax3) = plt.subplots(
            4, 1, figsize=(12, 13), sharex=True,
            gridspec_kw={'height_ratios': [2.0, 1.8, 1.1, 0.9]},
        )
    else:
        fig, (ax1, ax2, ax3) = plt.subplots(
            3, 1, figsize=(12, 10), sharex=True,
            gridspec_kw={'height_ratios': [2.2, 1.2, 1.0]},
        )
        ax_val = None

    fig.suptitle('BlueROV2 Target Navigation — Evolution Strategy (ES) Telemetry', fontsize=14, fontweight='bold', y=0.97)

    # Panel 1: Fitness
    ax1.plot(epochs, data['GlobalBestFitness'], color='#2ca02c', linewidth=2.2, label='Global Best Train Candidate')
    ax1.plot(epochs, data['BestFitnessEpoch'], color='#1f77b4', linestyle='--', linewidth=1.4, label='Epoch Best Candidate')
    ax1.plot(epochs, data['MeanFitnessEpoch'], color='#ff7f0e', linewidth=2.0, label='Epoch Population Mean')
    ax1.plot(epochs, data['WorstFitnessEpoch'], color='#d62728', linestyle=':', linewidth=1.2, label='Epoch Worst Candidate')
    ax1.fill_between(epochs, data['WorstFitnessEpoch'], data['BestFitnessEpoch'], color='#1f77b4', alpha=0.10, label='Candidate Spread')
    if has_val_fit:
        val_fit = data['ValFitness']
        mask_vf = ~np.isnan(val_fit)
        ax1.plot(epochs[mask_vf], val_fit[mask_vf], color='#8c564b', linewidth=2.2, marker='o', markersize=3.5, label='Validation Fitness (es.theta)')
    ax1.set_ylabel('Fitness Score', fontsize=11, fontweight='bold')
    ax1.set_title('Evolution of Policy Fitness across Generations', fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='lower right', framealpha=0.9, fontsize=9)

    # Panel 2 (optional): Validation Reliability (Success Rate & Crash Rate)
    if ax_val is not None:
        val_sr = data['ValSuccessRate']
        mask_sr = ~np.isnan(val_sr)
        ep_v = epochs[mask_sr]
        sr_v = val_sr[mask_sr]
        running_best_sr = np.maximum.accumulate(sr_v)

        ax_val.plot(ep_v, sr_v, color='#2ca02c', linewidth=2.4, marker='o', markersize=4.5, label='Validation Success Rate (%)')
        ax_val.plot(ep_v, running_best_sr, color='#1b7837', linestyle='--', linewidth=1.5, alpha=0.85, label='Best Validation Success Rate (%)')

        if has_val_crash:
            val_cr = data['ValCrashRate']
            mask_cr = ~np.isnan(val_cr)
            ax_val.plot(epochs[mask_cr], val_cr[mask_cr], color='#d62728', linestyle=':', linewidth=1.8, marker='x', markersize=4.5, label='Validation Crash Rate (%)')

        # Highlight best validation epoch (lexicographic: ValSuccessRate, then ValFitness)
        if has_val_fit:
            val_fit_all = data['ValFitness']
            vf_v = np.where(np.isnan(val_fit_all[mask_sr]), -np.inf, val_fit_all[mask_sr])
            best_idx = max(range(len(sr_v)), key=lambda i: (sr_v[i], vf_v[i]))
        else:
            best_idx = int(np.argmax(sr_v))
        best_ep = ep_v[best_idx]
        best_sr = sr_v[best_idx]
        ax_val.scatter([best_ep], [best_sr], color='#006400', s=80, zorder=5, edgecolors='white', linewidths=1.2)
        ax_val.annotate(
            f'Best: Ep {int(best_ep)} ({best_sr:.1f}%)',
            xy=(best_ep, best_sr),
            xytext=(8, 6 if best_sr < 88 else -16),
            textcoords='offset points',
            fontsize=9,
            fontweight='bold',
            color='#006400',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#2ca02c', alpha=0.9),
        )

        ax_val.set_ylim(-4, 106)
        ax_val.set_ylabel('Reliability (%)', fontsize=11, fontweight='bold')
        ax_val.set_title('Validation Set Reliability (Unperturbed Central Genome es.theta)', fontsize=11)
        ax_val.grid(True, linestyle='--', alpha=0.6)
        ax_val.legend(loc='upper left', framealpha=0.9, fontsize=9)

    # Panel 3: Sigma & Alpha
    ax2.plot(epochs, data['Sigma'], color='#6a3d9a', linewidth=2.0, label='Exploration Noise (Sigma)')
    ax2.set_ylabel('Sigma (Noise Scale)', color='#6a3d9a', fontsize=11, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#6a3d9a')
    ax2.grid(True, linestyle='--', alpha=0.6)

    ax2_r = ax2.twinx()
    ax2_r.plot(epochs, data['Alpha'], color='#33a02c', linestyle='-.', linewidth=1.8, label='Learning Rate (Alpha)')
    ax2_r.set_ylabel('Alpha (Learning Rate)', color='#33a02c', fontsize=11, fontweight='bold')
    ax2_r.tick_params(axis='y', labelcolor='#33a02c')

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right', framealpha=0.9)
    ax2.set_title('Parameter Annealing (Exploration vs Exploitation)', fontsize=11)

    # Panel 4: Execution Time
    durations = data['DurationSec']
    ax3.bar(epochs, durations, color='#17becf', alpha=0.6, width=0.7, label='Wall-Clock Time (s)')
    mean_duration = float(np.mean(durations))
    total_duration = float(np.sum(durations))
    total_fmt = format_duration(total_duration)
    ax3.axhline(mean_duration, color='#e377c2', linestyle='--', linewidth=1.5, label=f'Mean: {mean_duration:.1f}s/epoch | Total: {total_fmt}')
    ax3.set_xlabel('Generation / Epoch', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Duration (seconds)', fontsize=11, fontweight='bold')
    ax3.set_title(f'Computational Telemetry — Total Training Time: {total_fmt} ({total_duration:.1f}s)', fontsize=11)
    ax3.grid(True, linestyle='--', alpha=0.6)
    ax3.legend(loc='upper right', framealpha=0.9)

    plt.tight_layout(rect=[0, 0.01, 1, 0.955])
    plt.savefig(save_path, dpi=300)
    print(f"[SUCCESS] Telemetry graph saved to: {save_path} (Total Training Time: {total_fmt})")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot BlueROV2 Training Telemetry Curves")
    parser.add_argument("--csv", type=str, default="training_log.csv", help="Path to CSV log file")
    parser.add_argument("--out", type=str, default="training_curves.png", help="Path to save graph")
    parser.add_argument("--show", action="store_true", help="Display graph interactively")
    args = parser.parse_args()

    plot_telemetry(csv_path=args.csv, save_path=args.out, show=args.show)


if __name__ == '__main__':
    main()

