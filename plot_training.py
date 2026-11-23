#!/usr/bin/env python3
"""
Plots training convergence curves from CSV telemetry log.
"""

import argparse
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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

    df = pd.read_csv(csv_path)
    epochs = df['Epoch'].values

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw={'height_ratios': [2.2, 1.2, 1.0]})
    fig.suptitle('BlueROV2 Target Navigation — Evolution Strategy (ES) Telemetry', fontsize=14, fontweight='bold', y=0.96)

    # Panel 1: Fitness
    ax1.plot(epochs, df['GlobalBestFitness'].values, color='#2ca02c', linewidth=2.5, label='Global Best Fitness (Master Genome)')
    ax1.plot(epochs, df['BestFitnessEpoch'].values, color='#1f77b4', linestyle='--', linewidth=1.5, label='Epoch Best Candidate')
    ax1.plot(epochs, df['MeanFitnessEpoch'].values, color='#ff7f0e', linewidth=2.0, label='Epoch Population Mean')
    ax1.plot(epochs, df['WorstFitnessEpoch'].values, color='#d62728', linestyle=':', linewidth=1.2, label='Epoch Worst Candidate')
    ax1.fill_between(epochs, df['WorstFitnessEpoch'].values, df['BestFitnessEpoch'].values, color='#1f77b4', alpha=0.12, label='Candidate Spread')
    ax1.set_ylabel('Fitness Score', fontsize=11, fontweight='bold')
    ax1.set_title('Evolution of Policy Fitness across Generations', fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='lower right', framealpha=0.9)

    # Panel 2: Sigma & Alpha
    ax2.plot(epochs, df['Sigma'].values, color='#6a3d9a', linewidth=2.0, label='Exploration Noise (Sigma)')
    ax2.set_ylabel('Sigma (Noise Scale)', color='#6a3d9a', fontsize=11, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#6a3d9a')
    ax2.grid(True, linestyle='--', alpha=0.6)

    ax2_r = ax2.twinx()
    ax2_r.plot(epochs, df['Alpha'].values, color='#33a02c', linestyle='-.', linewidth=1.8, label='Learning Rate (Alpha)')
    ax2_r.set_ylabel('Alpha (Learning Rate)', color='#33a02c', fontsize=11, fontweight='bold')
    ax2_r.tick_params(axis='y', labelcolor='#33a02c')

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right', framealpha=0.9)
    ax2.set_title('Parameter Annealing (Exploration vs Exploitation)', fontsize=11)

    # Panel 3: Execution Time
    durations = df['DurationSec'].values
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

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    plt.savefig(save_path, dpi=300)
    print(f"[SUCCESS] Telemetry graph saved to: {save_path} (Total Training Time: {total_fmt})")

    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot BlueROV2 Training Telemetry Curves")
    parser.add_argument("--csv", type=str, default="training_log.csv", help="Path to CSV log file")
    parser.add_argument("--out", type=str, default="training_curves.png", help="Path to save graph")
    parser.add_argument("--show", action="store_true", help="Display graph interactively")
    args = parser.parse_args()

    plot_telemetry(csv_path=args.csv, save_path=args.out, show=args.show)


if __name__ == '__main__':
    main()

