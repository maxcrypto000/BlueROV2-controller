#!/usr/bin/env python3
"""
Automatic Max-RTF Calibration Tool for BlueROV2 Multi-Arena Training.

Finds the highest Gazebo Real-Time Factor (RTF) that preserves closed-loop policy
fidelity under full 4-arena training load before fixed ROS/Gazebo loop latency
causes phase-lag degradation (spiraling, higher energy/jerk, or crashes).

Workflow:
  1. Runs a baseline evaluation at --start-rtf (default 4.0) using a trained model
     across deterministic Standard + Hard scenarios on 4 parallel arenas.
  2. Increments RTF by --step (default 0.5) inside an isolated ephemeral Docker
     container (separate ROS_DOMAIN_ID and IGN_PARTITION).
  3. Stops as soon as metrics degrade beyond tolerance vs baseline (or Gazebo CPU
     saturates) and reports the maximum safe RTF.
  4. Saves the sweep table to results/rtf_calibration.csv.

Usage (from host workspace root, when no other Gazebo training is running):
  python3 find_max_rtf.py --model best_model_v4_80.npy
  python3 find_max_rtf.py --model best_model_v4_80.npy --start-rtf 4.0 --step 0.5 --max-rtf 10.0 --episodes 20
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


RESULT_MARKER = '__RTF_CALIB_JSON__:'


# ==============================================================================
# Container Worker Mode (runs inside Docker alongside headless Gazebo)
# ==============================================================================

def _run_worker(args: argparse.Namespace) -> None:
    """Runs deterministic multi-arena evaluation inside the container and emits JSON metrics."""
    import rclpy
    from sviluppo2.environment import sample_scenario
    from sviluppo2.multi_arena_runner import MultiArenaRunner

    raw = np.load(args.model, allow_pickle=True)
    if raw.ndim == 0 and isinstance(raw.item(), dict) and 'best_theta' in raw.item():
        weights = np.asarray(raw.item()['best_theta'], dtype=np.float64)
    else:
        weights = np.asarray(raw, dtype=np.float64)

    n_total = max(args.num_arenas, int(args.episodes))
    n_hard = n_total // 2
    n_std = n_total - n_hard
    scenarios: List[Dict[str, Any]] = []
    for i in range(n_std):
        scenarios.append(sample_scenario(seed=args.start_seed + i, hard=False))
    for i in range(n_hard):
        scenarios.append(sample_scenario(seed=args.start_seed + i, hard=True))

    rclpy.init()
    runner = MultiArenaRunner(
        num_arenas=args.num_arenas,
        input_size=80,
        hidden_size=32,
        teleport_gazebo_obstacles=False,
    )

    results: List[Dict[str, Any]] = []
    total_sim_s = 0.0
    total_wall_s = 0.0
    try:
        # Warmup clock discovery
        for _ in range(10):
            rclpy.spin_once(runner, timeout_sec=0.02)

        for i in range(0, len(scenarios), args.num_arenas):
            batch = scenarios[i : i + args.num_arenas]
            t_wall0 = time.time()
            t_sim0_ns = runner.get_clock().now().nanoseconds

            batch_res = runner.run_scenarios_batch(
                weights=weights,
                scenarios_list=batch,
                max_duration=args.duration,
                control_freq=10.0,
            )

            t_wall1 = time.time()
            t_sim1_ns = runner.get_clock().now().nanoseconds

            results.extend(batch_res)
            total_wall_s += max(1e-6, t_wall1 - t_wall0)
            if t_sim1_ns > t_sim0_ns > 0:
                total_sim_s += (t_sim1_ns - t_sim0_ns) * 1e-9
            else:
                total_sim_s += max(r['steps_taken'] for r in batch_res) * 0.1
    finally:
        for slot in runner.slots:
            slot.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    n = len(results)
    succ = [r for r in results if r['reached_target']]
    crashes = [r for r in results if r['collision'] or r['surface_breach']]
    timeouts = [r for r in results if not r['reached_target'] and not r['collision'] and not r['surface_breach']]

    # Effective RTF includes reset overhead; also compute pure step-based average
    effective_rtf = total_sim_s / total_wall_s if total_wall_s > 0 else 0.0

    metrics = {
        'rtf_requested': float(args.rtf),
        'rtf_effective': round(float(effective_rtf), 3),
        'episodes': int(n),
        'success_count': len(succ),
        'crash_count': len(crashes),
        'timeout_count': len(timeouts),
        'success_rate': round(100.0 * len(succ) / n, 2) if n else 0.0,
        'crash_rate': round(100.0 * len(crashes) / n, 2) if n else 0.0,
        'mean_fitness': round(float(np.mean([r['total_fitness'] for r in results])), 2),
        'std_fitness': round(float(np.std([r['total_fitness'] for r in results])), 2),
        'mean_time_succ_s': round(float(np.mean([r['steps_taken'] * 0.1 for r in succ])), 2) if succ else float('nan'),
        'mean_energy_succ': round(float(np.mean([r['total_energy'] for r in succ])), 2) if succ else float('nan'),
        'mean_prox_pen': round(float(np.mean([abs(r['proximity_penalty']) for r in results])), 2),
        'wall_time_s': round(float(total_wall_s), 2),
    }
    print(RESULT_MARKER + json.dumps(metrics), flush=True)


# ==============================================================================
# Degradation Check Logic
# ==============================================================================

def evaluate_degradation(
    base: Dict[str, Any],
    curr: Dict[str, Any],
    prev: Dict[str, Any],
    max_success_drop: float,
    max_crash_increase: float,
    max_fitness_drop: float,
    max_time_increase_pct: float,
    max_energy_increase_pct: float,
) -> List[str]:
    """
    Compares current RTF metrics against the baseline (start-rtf).
    Returns a list of human-readable failure reasons (empty list = PASS).
    """
    reasons: List[str] = []

    succ_drop = base['success_rate'] - curr['success_rate']
    if succ_drop > max_success_drop + 1e-9:
        reasons.append(
            f"Success rate dropped {base['success_rate']:.1f}% -> {curr['success_rate']:.1f}% "
            f"(-{succ_drop:.1f}pp > {max_success_drop:.1f}pp)"
        )

    crash_inc = curr['crash_rate'] - base['crash_rate']
    if crash_inc > max_crash_increase + 1e-9:
        reasons.append(
            f"Crash rate increased {base['crash_rate']:.1f}% -> {curr['crash_rate']:.1f}% "
            f"(+{crash_inc:.1f}pp > {max_crash_increase:.1f}pp)"
        )

    fit_drop = base['mean_fitness'] - curr['mean_fitness']
    if fit_drop > max_fitness_drop + 1e-9:
        reasons.append(
            f"Mean fitness dropped {base['mean_fitness']:+.1f} -> {curr['mean_fitness']:+.1f} "
            f"(-{fit_drop:.1f} > {max_fitness_drop:.1f})"
        )

    base_t = base.get('mean_time_succ_s')
    curr_t = curr.get('mean_time_succ_s')
    if base_t and curr_t and np.isfinite(base_t) and np.isfinite(curr_t) and base_t > 0:
        t_inc_pct = 100.0 * (curr_t - base_t) / base_t
        if t_inc_pct > max_time_increase_pct:
            reasons.append(
                f"Time-to-goal inflated {base_t:.2f}s -> {curr_t:.2f}s "
                f"(+{t_inc_pct:.1f}% > {max_time_increase_pct:.1f}%)"
            )

    base_e = base.get('mean_energy_succ')
    curr_e = curr.get('mean_energy_succ')
    if base_e and curr_e and np.isfinite(base_e) and np.isfinite(curr_e) and base_e > 0:
        e_inc_pct = 100.0 * (curr_e - base_e) / base_e
        if e_inc_pct > max_energy_increase_pct:
            reasons.append(
                f"Control energy inflated {base_e:.1f} -> {curr_e:.1f} "
                f"(+{e_inc_pct:.1f}% > {max_energy_increase_pct:.1f}%)"
            )

    # CPU saturation check: requested RTF increased, but measured RTF stalled
    if curr['rtf_requested'] > prev['rtf_requested']:
        if curr['rtf_effective'] < curr['rtf_requested'] * 0.72 and curr['rtf_effective'] <= prev['rtf_effective'] * 1.04:
            reasons.append(
                f"CPU saturated (effective RTF stalled at {curr['rtf_effective']:.2f}x "
                f"for requested {curr['rtf_requested']:.1f}x)"
            )

    return reasons


# ==============================================================================
# Host Orchestrator Mode
# ==============================================================================

def _check_running_containers() -> List[str]:
    """Returns names of currently running bluerov2 containers (if any)."""
    try:
        out = subprocess.check_output(
            ['docker', 'ps', '--format', '{{.Names}}'],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return [line.strip() for line in out.splitlines() if 'bluerov2' in line]
    except Exception:
        return []


def _run_single_rtf_in_docker(
    rtf: float,
    args: argparse.Namespace,
    repo_root: str,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Spawns an isolated container with headless Gazebo at `rtf` and runs the worker."""
    inner_cmd = f"""
set -e
source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash
export PYTHONPATH=/ros2_ws/src/sviluppo2:$PYTHONPATH

ros2 launch sviluppo2 open_ocean.launch.py \
  gui:=false rtf:={rtf:.2f} num_arenas:={args.num_arenas} \
  camera:=false sensors:=false obstacle:=false > /tmp/gz_rtf.log 2>&1 &
GZ_PID=$!

cleanup() {{
  kill $GZ_PID 2>/dev/null || true
}}
trap cleanup EXIT

READY=0
for i in $(seq 1 35); do
  if ros2 service list 2>/dev/null | grep -q "/world/ocean/set_pose" && \
     ros2 topic list 2>/dev/null | grep -q "/bluerov2_{args.num_arenas}/odom"; then
    READY=1
    break
  fi
  sleep 1
done

if [ "$READY" -ne 1 ]; then
  echo "[ERROR] Gazebo did not become ready within 35s" >&2
  tail -n 20 /tmp/gz_rtf.log >&2
  exit 2
fi

sleep 1.5
python3 find_max_rtf.py --worker \
  --model "{args.model}" \
  --rtf {rtf:.2f} \
  --episodes {args.episodes} \
  --num-arenas {args.num_arenas} \
  --start-seed {args.start_seed} \
  --duration {args.duration}
"""

    docker_cmd = [
        'docker', 'run', '--rm', '--init',
        '-e', f'ROS_DOMAIN_ID={args.domain_id}',
        '-e', 'ROS_LOCALHOST_ONLY=1',
        '-e', 'IGN_IP=127.0.0.1',
        '-e', f'IGN_PARTITION=rtf_calib_{args.domain_id}',
        '-e', 'PYTHONUNBUFFERED=1',
        '-v', f'{repo_root}:/ros2_ws/src/sviluppo2',
        '-w', '/ros2_ws/src/sviluppo2',
        args.image,
        'bash', '-c', inner_cmd,
    ]

    proc = subprocess.run(
        docker_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    for line in proc.stdout.splitlines():
        if line.startswith(RESULT_MARKER):
            payload = line[len(RESULT_MARKER):].strip()
            return json.loads(payload), proc.stdout

    return None, proc.stdout


def _save_csv(rows: List[Dict[str, Any]], csv_path: str) -> None:
    if not rows:
        return
    parent = os.path.dirname(os.path.abspath(csv_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames = [
        'rtf_requested', 'rtf_effective', 'status', 'episodes',
        'success_rate', 'crash_rate', 'mean_fitness', 'std_fitness',
        'mean_time_succ_s', 'mean_energy_succ', 'mean_prox_pen',
        'wall_time_s', 'reasons',
    ]
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, '') for k in fieldnames})


def _run_orchestrator(args: argparse.Namespace) -> None:
    repo_root = os.path.dirname(os.path.abspath(__file__))
    model_abs = os.path.join(repo_root, args.model) if not os.path.isabs(args.model) else args.model
    if not os.path.exists(model_abs):
        print(f"[ERROR] Model file not found: {args.model}")
        sys.exit(1)

    running = _check_running_containers()
    if running:
        print(
            f"[WARN] Detected running BlueROV2 containers: {running}\n"
            f"       Running RTF calibration alongside active Gazebo training will compete for CPU\n"
            f"       and underestimate the maximum safe RTF. Stop training first for accurate results.\n"
        )
        if not args.force:
            print("       Re-run with --force if you want to proceed anyway.")
            sys.exit(2)

    rtf_values: List[float] = []
    val = float(args.start_rtf)
    while val <= float(args.max_rtf) + 1e-6:
        rtf_values.append(round(val, 2))
        val += float(args.step)

    print("=" * 84)
    print(f"  BLUEROV2 MAX-RTF CALIBRATION SWEEP ({args.num_arenas}-Arena Headless Training Load)")
    print("=" * 84)
    print(f"  Model:       {args.model}")
    print(f"  Episodes:    {args.episodes} deterministic ({args.episodes - args.episodes // 2} Std + {args.episodes // 2} Hard)")
    print(f"  Arenas:      {args.num_arenas} parallel | RTF sweep: {rtf_values[0]:.1f} -> {rtf_values[-1]:.1f} (step +{args.step:.1f})")
    print(
        f"  Tolerances:  SuccDrop <= {args.max_success_drop:.1f}pp | CrashInc <= {args.max_crash_increase:.1f}pp | "
        f"FitDrop <= {args.max_fitness_drop:.0f} | TimeInc <= +{args.max_time_increase:.0f}% | EnergyInc <= +{args.max_energy_increase:.0f}%"
    )
    print("=" * 84)
    print(
        f"  {'RTF':>5} | {'EffRTF':>6} | {'Succ%':>6} | {'Crash%':>6} | {'Fitness':>8} | "
        f"{'Time(s)':>7} | {'Energy':>7} | {'Wall(s)':>7} | Status"
    )
    print("-" * 84)

    rows: List[Dict[str, Any]] = []
    baseline: Optional[Dict[str, Any]] = None
    prev: Optional[Dict[str, Any]] = None
    max_safe_rtf: Optional[float] = None

    for rtf in rtf_values:
        metrics, raw_log = _run_single_rtf_in_docker(rtf, args, repo_root)
        if metrics is None:
            print(f"  {rtf:5.1f} | ERROR — worker failed to produce metrics:")
            print("\n".join(raw_log.splitlines()[-15:]))
            break

        if baseline is None:
            baseline = metrics
            prev = metrics
            status = 'BASELINE'
            reasons: List[str] = []
            max_safe_rtf = rtf
        else:
            reasons = evaluate_degradation(
                base=baseline,
                curr=metrics,
                prev=prev,
                max_success_drop=args.max_success_drop,
                max_crash_increase=args.max_crash_increase,
                max_fitness_drop=args.max_fitness_drop,
                max_time_increase_pct=args.max_time_increase,
                max_energy_increase_pct=args.max_energy_increase,
            )
            if not reasons:
                status = 'OK'
                max_safe_rtf = rtf
                prev = metrics
            else:
                status = 'DEGRADED'

        row = dict(metrics)
        row['status'] = status
        row['reasons'] = '; '.join(reasons)
        rows.append(row)

        t_str = f"{metrics['mean_time_succ_s']:7.2f}" if np.isfinite(metrics['mean_time_succ_s']) else "    N/A"
        e_str = f"{metrics['mean_energy_succ']:7.1f}" if np.isfinite(metrics['mean_energy_succ']) else "    N/A"
        print(
            f"  {rtf:5.1f} | {metrics['rtf_effective']:5.2f}x | {metrics['success_rate']:5.1f}% | "
            f"{metrics['crash_rate']:5.1f}% | {metrics['mean_fitness']:+8.1f} | "
            f"{t_str} | {e_str} | {metrics['wall_time_s']:7.1f} | {status}",
            flush=True,
        )

        _save_csv(rows, args.csv)

        if status == 'DEGRADED':
            print("-" * 84)
            print(f"  [STOP] Degradation detected at RTF = {rtf:.1f}:")
            for reason in reasons:
                print(f"         - {reason}")
            break

    print("=" * 84)
    if max_safe_rtf is not None:
        print(f"  >>> RECOMMENDED MAX SAFE RTF: {max_safe_rtf:.1f}  (set `rtf:={max_safe_rtf:.1f}` in docker-compose.yml)")
    else:
        print("  >>> Calibration failed before baseline completed.")
    print(f"  >>> Full sweep saved to: {args.csv}")
    print("=" * 84)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Find maximum safe Gazebo RTF before phase-lag degrades policy performance'
    )
    parser.add_argument('--model', type=str, default='best_model_v4_80.npy', help='Trained policy weights (.npy)')
    parser.add_argument('--start-rtf', type=float, default=4.0, help='Baseline RTF (default: 4.0)')
    parser.add_argument('--step', type=float, default=0.5, help='RTF increment per step (default: 0.5)')
    parser.add_argument('--max-rtf', type=float, default=12.0, help='Upper RTF bound (default: 12.0)')
    parser.add_argument('-n', '--episodes', type=int, default=20, help='Deterministic episodes per RTF (default: 20)')
    parser.add_argument('--num-arenas', type=int, default=4, help='Parallel arenas matching training (default: 4)')
    parser.add_argument('--start-seed', type=int, default=10000, help='First scenario seed (default: 10000)')
    parser.add_argument('--duration', type=float, default=20.0, help='Episode max duration in sim seconds (default: 20.0)')
    parser.add_argument('--max-success-drop', type=float, default=1.0, help='Max allowed success rate drop in pp (default: 1.0)')
    parser.add_argument('--max-crash-increase', type=float, default=1.0, help='Max allowed crash rate increase in pp (default: 1.0)')
    parser.add_argument('--max-fitness-drop', type=float, default=150.0, help='Max allowed mean fitness drop (default: 150.0)')
    parser.add_argument('--max-time-increase', type=float, default=15.0, help='Max allowed time-to-goal increase in %% (default: 15.0)')
    parser.add_argument('--max-energy-increase', type=float, default=20.0, help='Max allowed thruster energy increase in %% (default: 20.0)')
    parser.add_argument('--csv', type=str, default='results/rtf_calibration.csv', help='Output CSV path')
    parser.add_argument('--image', type=str, default='bluerov2_sviluppo2:latest', help='Docker image name')
    parser.add_argument('--domain-id', type=int, default=55, help='Isolated ROS_DOMAIN_ID (default: 55)')
    parser.add_argument('--force', action='store_true', help='Run even if other bluerov2 containers are active')
    # Internal worker flags
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--rtf', type=float, default=4.0, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        _run_worker(args)
    else:
        _run_orchestrator(args)


if __name__ == '__main__':
    main()
