#!/usr/bin/env python3
"""
OpenAI Evolution Strategy (ES) training pipeline for BlueROV2 3D obstacle avoidance.

Features:
  - Antithetic sampling with Common Random Numbers (CRN) across Monte Carlo scenarios
  - SGD natural-gradient update with Z-score fitness normalization
  - Fixed validation set evaluated on the central policy (es.theta) at the end of every epoch
  - Optional synthetic sensor range noise and point dropout for domain randomization
"""

import argparse
import csv
from datetime import datetime
import os
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sviluppo2.environment import sample_epoch_scenarios, sample_validation_scenarios


class EvolutionStrategy:
    """
    OpenAI Evolution Strategy (Salimans et al., 2017) with antithetic sampling,
    Z-score fitness normalization, and SGD master-genome updates.
    """

    def __init__(
        self,
        param_count: int,
        population_size: int = 20,
        alpha: float = 0.015,
        sigma: float = 0.06,
        initial_theta: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ):
        self.param_count = param_count
        self.population_size = max(4, population_size if population_size % 2 == 0 else population_size + 1)
        self.alpha = float(alpha)
        self.sigma = float(sigma)

        self.rng = np.random.RandomState(seed)

        if initial_theta is not None:
            self.theta = initial_theta.astype(np.float64).copy()
        else:
            self.theta = self.rng.randn(param_count).astype(np.float64) * 0.05

        self.best_fitness = -np.inf
        self.best_theta = self.theta.copy()
        self.best_val_success_rate = -1.0
        self.best_val_fitness = -np.inf
        self.best_val_theta = self.theta.copy()
        self.generation = 0

    def ask(self) -> Tuple[List[np.ndarray], np.ndarray]:
        """Generates an antithetic population of candidate genomes (theta +/- sigma * eps)."""
        half = self.population_size // 2
        eps_half = self.rng.randn(half, self.param_count).astype(np.float64)
        epsilons = np.empty((half * 2, self.param_count), dtype=np.float64)
        epsilons[0::2] = eps_half
        epsilons[1::2] = -eps_half

        candidates = [self.theta + (self.sigma * epsilons[i]) for i in range(len(epsilons))]
        return candidates, epsilons

    def tell(self, fitnesses: np.ndarray, epsilons: np.ndarray) -> Dict[str, float]:
        """Updates master genome using Z-score normalized ES gradient estimate via SGD."""
        fitnesses = np.asarray(fitnesses, dtype=np.float64)
        num_candidates = len(fitnesses)

        mean_fit = float(np.mean(fitnesses))
        std_fit = float(np.std(fitnesses))
        safe_std = std_fit if std_fit >= 1e-6 else 1e-6
        shaped_fitness = (fitnesses - mean_fit) / safe_std

        # Record best individual before update
        epoch_best_idx = int(np.argmax(fitnesses))
        epoch_best_fit = float(fitnesses[epoch_best_idx])
        is_new_best = epoch_best_fit > self.best_fitness

        if is_new_best:
            self.best_fitness = epoch_best_fit
            self.best_theta = (self.theta + self.sigma * epsilons[epoch_best_idx]).copy()

        # Ascent gradient estimate + SGD step
        grad = np.dot(shaped_fitness, epsilons) / (num_candidates * self.sigma)
        self.theta += self.alpha * grad
        self.generation += 1

        return {
            'epoch': self.generation,
            'mean_fitness': mean_fit,
            'best_fitness_epoch': epoch_best_fit,
            'worst_fitness_epoch': float(np.min(fitnesses)),
            'global_best_fitness': self.best_fitness,
            'sigma': self.sigma,
            'alpha': self.alpha,
            'is_new_best': is_new_best,
        }

    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.save(path, {
            'theta': self.theta,
            'best_theta': self.best_theta,
            'best_fitness': self.best_fitness,
            'best_val_success_rate': self.best_val_success_rate,
            'best_val_fitness': self.best_val_fitness,
            'best_val_theta': self.best_val_theta,
            'generation': self.generation,
            'alpha': self.alpha,
            'sigma': self.sigma,
        })

    def load_checkpoint(self, path: str):
        raw = np.load(path, allow_pickle=True)
        if raw.ndim == 0 and isinstance(raw.item(), dict):
            data = raw.item()
            self.theta = data['theta'].copy()
            self.best_theta = data.get('best_theta', self.theta).copy()
            self.best_fitness = float(data.get('best_fitness', -np.inf))
            self.best_val_success_rate = float(data.get('best_val_success_rate', -1.0))
            self.best_val_fitness = float(data.get('best_val_fitness', -np.inf))
            self.best_val_theta = data.get('best_val_theta', self.best_theta).copy()
            self.generation = int(data.get('generation', 0))
            self.alpha = float(data.get('alpha', self.alpha))
            self.sigma = float(data.get('sigma', self.sigma))
        else:
            # Raw weights array (e.g. best_model_stage1_3d.npy)
            weights = raw.astype(np.float64)
            if weights.shape[0] != self.param_count:
                raise ValueError(f"Weight count mismatch in {path}: expected {self.param_count}, got {weights.shape[0]}")
            self.theta = weights.copy()
            self.best_theta = weights.copy()
            self.best_fitness = -np.inf
            self.best_val_success_rate = -1.0
            self.best_val_fitness = -np.inf
            self.best_val_theta = weights.copy()
            self.generation = 0


def _format_duration(seconds: float) -> str:
    total_s = max(0, int(round(seconds)))
    hours, rem = divmod(total_s, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def evaluate_validation_set(
    runner,
    weights: np.ndarray,
    val_scenarios: List[Dict[str, Any]],
    duration: float,
    energy_weight: float = 0.005,
    jerk_weight: float = 0.0,
    danger_zone_surf: float = 0.65,
    prox_scale: float = 1.0,
    spl_weight: float = 0.0,
    time_bonus_weight: float = 100.0,
    heading_weight: float = 0.0,
) -> Dict[str, Any]:
    """
    Evaluates a single unperturbed policy (`weights`) on the fixed validation set.
    Runs scenarios in parallel across arenas when MultiArenaRunner.run_scenarios_batch is available.
    """
    val_t0 = time.time()
    num_arenas = getattr(runner, 'num_arenas', 1)
    use_parallel = hasattr(runner, 'run_batch') and num_arenas > 1

    results: List[Dict[str, Any]] = []
    if use_parallel:
        for start in range(0, len(val_scenarios), num_arenas):
            batch = val_scenarios[start : start + num_arenas]
            batch_res = runner.run_batch(
                weights=weights,
                scenarios=batch,
                max_duration=duration,
                energy_weight=energy_weight,
                jerk_weight=jerk_weight,
                danger_zone_surf=danger_zone_surf,
                prox_scale=prox_scale,
                spl_weight=spl_weight,
                time_bonus_weight=time_bonus_weight,
                heading_weight=heading_weight,
            )
            results.extend(batch_res)
    else:
        for scen in val_scenarios:
            res = runner.run_episode(
                weights=weights,
                target_pos=scen['target'],
                obstacle_positions=scen['obstacles'],
                max_duration=duration,
                verbose=False,
                energy_weight=energy_weight,
                jerk_weight=jerk_weight,
                box_obstacles=scen.get('boxes', None),
                box_types=scen.get('box_types', None),
                floor_z=scen.get('floor_z', None),
                danger_zone_surf=danger_zone_surf,
                prox_scale=prox_scale,
                spl_weight=spl_weight,
                time_bonus_weight=time_bonus_weight,
                heading_weight=heading_weight,
            )
            results.append(res)

    total = len(results)
    if total == 0:
        return {
            'val_success_rate': 0.0,
            'val_crash_rate': 0.0,
            'val_mean_fitness': 0.0,
            'val_success_count': 0,
            'val_total': 0,
            'val_hard_ok': 0,
            'val_hard_total': 0,
            'val_std_ok': 0,
            'val_std_total': 0,
            'val_sec': time.time() - val_t0,
        }

    success_count = sum(1 for r in results if r.get('reached_target', False))
    crash_count = sum(1 for r in results if r.get('collision', False))
    mean_fitness = float(np.mean([r['total_fitness'] for r in results]))

    hard_pairs = [(s, r) for s, r in zip(val_scenarios, results) if s.get('hard', False)]
    std_pairs = [(s, r) for s, r in zip(val_scenarios, results) if not s.get('hard', False)]
    hard_ok = sum(1 for _, r in hard_pairs if r.get('reached_target', False))
    std_ok = sum(1 for _, r in std_pairs if r.get('reached_target', False))

    shallow_pairs = [(s, r) for s, r in zip(val_scenarios, results) if s.get('floor_mode') == 'shallow']
    open_pairs = [(s, r) for s, r in zip(val_scenarios, results) if s.get('floor_mode') in ('deep', 'none_3d', 'none_pillars')]
    corr_pairs = [(s, r) for s, r in zip(val_scenarios, results) if s.get('corridor', False)]
    shallow_ok = sum(1 for _, r in shallow_pairs if r.get('reached_target', False))
    open_ok = sum(1 for _, r in open_pairs if r.get('reached_target', False))
    corr_ok = sum(1 for _, r in corr_pairs if r.get('reached_target', False))

    return {
        'val_success_rate': 100.0 * success_count / total,
        'val_crash_rate': 100.0 * crash_count / total,
        'val_mean_fitness': mean_fitness,
        'val_success_count': success_count,
        'val_total': total,
        'val_hard_ok': hard_ok,
        'val_hard_total': len(hard_pairs),
        'val_std_ok': std_ok,
        'val_std_total': len(std_pairs),
        'val_shallow_ok': shallow_ok,
        'val_shallow_total': len(shallow_pairs),
        'val_open_ok': open_ok,
        'val_open_total': len(open_pairs),
        'val_corr_ok': corr_ok,
        'val_corr_total': len(corr_pairs),
        'val_sec': time.time() - val_t0,
    }


def _print_training_banner(
    es: EvolutionStrategy,
    runner,
    val_scenarios: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> None:
    """Prints the startup configuration summary banner for an ES training run."""
    num_arenas = getattr(runner, 'num_arenas', 1)
    hard_ratio = config['hard_ratio']
    val_seed = config['val_seed']

    if val_scenarios:
        n_val_hard = sum(1 for s in val_scenarios if s.get('hard', False))
        n_val_std = len(val_scenarios) - n_val_hard
        val_info_str = f"{len(val_scenarios)} fixed ({n_val_hard} Hard + {n_val_std} Std, seeds {val_seed}..{val_seed + len(val_scenarios) - 1}) on es.theta"
    else:
        val_info_str = "DISABLED (legacy training-best selection)"

    if config.get('enable_3d_obstacles', False):
        hard_pct = int(round(hard_ratio * 100))
        if config.get('randomize_floor', False):
            obstacle_mode_str = (
                f"UNIFIED 3D + FLOOR RANDOMIZATION "
                f"(50% Floor -3.5m / 25% Deep [-7.5,-4.5]m / 25% Open Ocean None | {hard_pct}% Hard)"
            )
        else:
            obstacle_mode_str = f"UNIFIED 3D (Pillars + Bars/Overhangs/Sills + Seafloor -3.5m | {hard_pct}% Hard)"
    elif hard_ratio >= 1.0:
        obstacle_mode_str = "HARD (100% Blocker + Slalom, 5-6 Pillars)"
    elif hard_ratio > 0.0:
        hard_pct = int(round(hard_ratio * 100))
        std_pct = 100 - hard_pct
        obstacle_mode_str = f"HARD MIX ({hard_pct}% Hard Blocker/Slalom, {std_pct}% Standard)"
    else:
        obstacle_mode_str = "3 to 6 Random 360° Pillars (Inter-Pillar >= 2.10m, Danger-Free Gap >= 0.20m)"

    if config.get('corridor_ratio', 0.0) > 0.0:
        obstacle_mode_str += f" + {int(round(config['corridor_ratio'] * 100))}% ENCLOSED CORRIDORS"
    if config.get('sill_bias', 0.0) > 0.0:
        obstacle_mode_str += f" | sill_bias={config['sill_bias']:.2f}"

    if getattr(runner, 'gimbal_sonar', False):
        perception_str = (
            f"2-DOF Precession Gimbal Sonar (+/-{runner.gimbal_nod_deg:.0f}deg @ {runner.gimbal_nod_freq:.2f}Hz, "
            f"mem={runner.gimbal_memory_sec:.1f}s, warmup={runner.gimbal_warmup_sec:.1f}s) -> "
            f"Spherical Grid 3x24 ({runner.nn.input_size} in, noise={config['sensor_noise_std']:.3f}m, "
            f"dropout={config['sensor_dropout_prob']:.2f})"
        )
    else:
        perception_str = (
            f"3D Synthetic PointCloud -> Spherical Grid 3x24 ({runner.nn.input_size} in, "
            f"noise={config['sensor_noise_std']:.3f}m, dropout={config['sensor_dropout_prob']:.2f})"
        )

    print("\n" + "=" * 70)
    print("   3D PERCEPTION & OBSTACLE AVOIDANCE EVOLUTION STRATEGY (ES)")
    print("=" * 70)
    print(f"  * Perception Mode:    {perception_str}")
    print(f"  * Genome Parameters:  {es.param_count:,} weights & biases")
    print(f"  * Population Size:    {es.population_size} candidates per epoch")
    print(f"  * Optimizer/Shaping:  SGD | Shaping=ZSCORE (antithetic)")
    print(f"  * ES Hyperparams:     Alpha={es.alpha:.4f}, Sigma={es.sigma:.4f}")
    print(f"  * Parallel Arenas:    {num_arenas} arena(s) | Max Duration: {config['duration']:.1f}s")
    print(f"  * Monte Carlo:        {config['mc_samples']} random target scenarios per candidate (CRN)")
    print(f"  * Validation Set:     {val_info_str}")
    print(f"  * Total Epochs:       {config['num_epochs']}")
    print(f"  * Target Range:       R in [3.0m, {config.get('max_dist', 5.0):.1f}m], Z in [-2.8m, -0.5m]")
    print(f"  * Obstacle Layout:    {obstacle_mode_str}")
    print(f"  * Control Penalties:  energy_weight={config['energy_weight']:.4f} | jerk_weight={config['jerk_weight']:.2f}")
    print(
        f"  * Fitness Shaping:    spl_weight={config.get('spl_weight', 0.0):.1f} | "
        f"time_bonus={config.get('time_bonus_weight', 100.0):.1f} | "
        f"danger_zone={config.get('danger_zone_surf', 0.65):.2f}m | "
        f"prox_scale={config.get('prox_scale', 1.0):.2f} | "
        f"heading_weight={config.get('heading_weight', 0.0):.2f}"
    )
    print(f"  * Telemetry Log:      {config['csv_log_path']}")
    print(f"  * Best Model Path:    {config['best_model_path']}")
    print(f"  * Checkpoint Out:     {config['checkpoint_save_path']}")
    print("=" * 70 + "\n")


def train_es(
    runner,
    num_epochs: int = 30,
    population_size: int = 20,
    alpha: float = 0.015,
    sigma: float = 0.06,
    duration: float = 15.0,
    mc_samples: int = 3,
    base_seed: int = 42,
    csv_log_path: str = 'training_log.csv',
    best_model_path: str = 'best_model.npy',
    checkpoint_load_path: str = '',
    hard_ratio: float = 0.0,
    checkpoint_save_path: str = 'checkpoint_latest.npy',
    val_episodes: int = 20,
    val_seed: int = 5000,
    val_hard_ratio: float = 0.80,
    sensor_noise_std: float = 0.0,
    sensor_dropout_prob: float = 0.0,
    energy_weight: float = 0.1,
    jerk_weight: float = 1.5,
    enable_3d_obstacles: bool = False,
    randomize_floor: bool = False,
    max_dist: float = 5.0,
    corridor_ratio: float = 0.0,
    danger_zone_surf: float = 0.65,
    prox_scale: float = 1.0,
    spl_weight: float = 0.0,
    time_bonus_weight: float = 100.0,
    sill_bias: float = 0.0,
    heading_weight: float = 0.0,
):
    param_count = runner.nn.get_weights_flat().shape[0]
    initial_theta = runner.nn.get_weights_flat()

    es = EvolutionStrategy(
        param_count=param_count,
        population_size=population_size,
        alpha=alpha,
        sigma=sigma,
        initial_theta=initial_theta,
    )

    start_epoch = 1
    #if there is a checkpoint it will start from the weights and last epoch of the chekpoint
    if checkpoint_load_path and os.path.exists(checkpoint_load_path):
        es.load_checkpoint(checkpoint_load_path)
        start_epoch = es.generation + 1
        print(f"  * Checkpoint Loaded:   {checkpoint_load_path} (Gen {es.generation}, Best {es.best_fitness:.2f})")
        print(f"  * Resuming Training:   Epoch {start_epoch} -> {num_epochs}")

    num_arenas = getattr(runner, 'num_arenas', 1)
    is_multi = hasattr(runner, 'run_batch') and num_arenas > 1
    hard_ratio = float(np.clip(hard_ratio, 0.0, 1.0))

    #create scenarios for the validation set
    val_scenarios = (
        sample_validation_scenarios(
            num_episodes=val_episodes,
            start_seed=val_seed,
            hard_ratio=val_hard_ratio,
            max_dist=max_dist,
            enable_3d_obstacles=enable_3d_obstacles,
            randomize_floor=randomize_floor,
            corridor_ratio=corridor_ratio,
            sill_bias=sill_bias,
        )
        if val_episodes > 0
        else []
    )

    _print_training_banner(
        es=es,
        runner=runner,
        val_scenarios=val_scenarios,
        config={
            'num_epochs': num_epochs,
            'duration': duration,
            'mc_samples': mc_samples,
            'hard_ratio': hard_ratio,
            'corridor_ratio': corridor_ratio,
            'sill_bias': sill_bias,
            'max_dist': max_dist,
            'enable_3d_obstacles': enable_3d_obstacles,
            'randomize_floor': randomize_floor,
            'val_seed': val_seed,
            'sensor_noise_std': sensor_noise_std,
            'sensor_dropout_prob': sensor_dropout_prob,
            'energy_weight': energy_weight,
            'jerk_weight': jerk_weight,
            'danger_zone_surf': danger_zone_surf,
            'prox_scale': prox_scale,
            'spl_weight': spl_weight,
            'time_bonus_weight': time_bonus_weight,
            'heading_weight': heading_weight,
            'csv_log_path': csv_log_path,
            'best_model_path': best_model_path,
            'checkpoint_save_path': checkpoint_save_path,
        },
    )
    #start or resume the csv logging
    csv_mode = 'a' if (start_epoch > 1 and os.path.exists(csv_log_path)) else 'w'
    if csv_mode == 'w':
        backup_ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        for src_path, label, default_ext in (
            (csv_log_path, 'CSV', '.csv'),
            (best_model_path, 'modello', '.npy'),
        ):
            if (
                src_path
                and os.path.exists(src_path)
                and os.path.getsize(src_path) > 0
                and not os.path.abspath(src_path).startswith('/tmp/')
            ):
                os.makedirs('results', exist_ok=True)
                stem, ext = os.path.splitext(os.path.basename(src_path))
                backup_path = os.path.join('results', f'{stem}_backup_{backup_ts}{ext or default_ext}')
                shutil.copy2(src_path, backup_path)
                print(f"[BACKUP] Precedente {label} salvato automaticamente in: {backup_path}", flush=True)

    csv_file = open(csv_log_path, mode=csv_mode, newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    if csv_mode == 'w':
        csv_writer.writerow([
            'Epoch', 'BestFitnessEpoch', 'MeanFitnessEpoch', 'WorstFitnessEpoch',
            'GlobalBestFitness', 'ValSuccessRate', 'ValFitness', 'ValCrashRate',
            'Sigma', 'Alpha', 'DurationSec'
        ])
    csv_file.flush()
    training_t0 = time.time()

    for epoch in range(start_epoch, num_epochs + 1):
        epoch_t0 = time.time()

        # Sample M deterministic scenarios (Target + Obstacles) for this epoch, each clone will run on the same M scenarios
        epoch_scenarios = sample_epoch_scenarios(
            epoch=epoch,
            num_samples=mc_samples,
            base_seed=base_seed,
            max_dist=max_dist,
            hard_ratio=hard_ratio,
            enable_3d_obstacles=enable_3d_obstacles,
            randomize_floor=randomize_floor,
            corridor_ratio=corridor_ratio,
            sill_bias=sill_bias,
        )

        # Sample population
        candidates, epsilons = es.ask()
        # Initialize fitnesses arrays
        fitnesses = np.zeros(len(candidates), dtype=np.float64)

        print(f"\n--- Inizio Epoca {epoch:2d}/{num_epochs} ({len(candidates)} candidati x {mc_samples} scenari | {num_arenas} arene) ---", flush=True)

        if is_multi:
            fitness_matrix = np.zeros((len(candidates), len(epoch_scenarios)), dtype=np.float64)
            for s_idx, scen in enumerate(epoch_scenarios):
                scen_tag = f" [{'HARD' if scen.get('hard', False) else 'STD'}]" if hard_ratio > 0.0 else ""
                if scen.get('corridor', False):
                    scen_tag += " [CORR]"

                for b_start in range(0, len(candidates), num_arenas):
                    batch_end = min(b_start + num_arenas, len(candidates))
                    batch_res = runner.run_batch(
                        weights=candidates[b_start:batch_end],
                        scenarios=scen,
                        max_duration=duration,
                        sensor_noise_std=sensor_noise_std,
                        sensor_dropout_prob=sensor_dropout_prob,
                        rng=es.rng,
                        energy_weight=energy_weight,
                        jerk_weight=jerk_weight,
                        danger_zone_surf=danger_zone_surf,
                        prox_scale=prox_scale,
                        spl_weight=spl_weight,
                        time_bonus_weight=time_bonus_weight,
                        heading_weight=heading_weight,
                    )
                    batch_fits = [r['total_fitness'] for r in batch_res]
                    for k, fit_val in enumerate(batch_fits):
                        fitness_matrix[b_start + k, s_idx] = fit_val

                    elapsed = time.time() - epoch_t0
                    
                    print(
                        f"  [Epoca {epoch:2d}/{num_epochs} | Scen {s_idx+1}/{len(epoch_scenarios)}{scen_tag}] "
                        f"Batch {b_start+1:2d}-{batch_end:2d}/{len(candidates)} | "
                        f"MaxBatch: {max(batch_fits):+7.1f} | MeanBatch: {float(np.mean(batch_fits)):+7.1f} | {elapsed:5.1f}s",
                        flush=True,
                    )

            #save the average fitnesses of each clone on all the scenarios (fitness_drone = fintesses_drone / M)
            fitnesses = np.mean(fitness_matrix, axis=1)
        else:
            for p, candidate_theta in enumerate(candidates):
                candidate_fits = []
                for scen in epoch_scenarios:
                    res = runner.run_episode(
                        weights=candidate_theta,
                        target_pos=scen['target'],
                        obstacle_positions=scen['obstacles'],
                        max_duration=duration,
                        verbose=False,
                        sensor_noise_std=sensor_noise_std,
                        sensor_dropout_prob=sensor_dropout_prob,
                        rng=es.rng,
                        energy_weight=energy_weight,
                        jerk_weight=jerk_weight,
                        box_obstacles=scen.get('boxes', None),
                        box_types=scen.get('box_types', None),
                        floor_z=scen.get('floor_z', None),
                        danger_zone_surf=danger_zone_surf,
                        prox_scale=prox_scale,
                        spl_weight=spl_weight,
                        time_bonus_weight=time_bonus_weight,
                        heading_weight=heading_weight,
                    )
                    candidate_fits.append(res['total_fitness'])

                # Arithmetic mean over M Monte Carlo scenarios
                fitnesses[p] = float(np.mean(candidate_fits))

                # Feedback visivo immediato al 1° candidato e poi ogni 4 candidati
                if (p + 1) == 1 or (p + 1) % 4 == 0 or (p + 1) == len(candidates):
                    elapsed = time.time() - epoch_t0
                    best_parz = float(np.max(fitnesses[:p+1]))
                    mean_parz = float(np.mean(fitnesses[:p+1]))
                    print(
                        f"  [Epoca {epoch:2d}/{num_epochs}] Progresso: {p+1:2d}/{len(candidates)} candidati | "
                        f"Ultimo: {fitnesses[p]:+7.1f} | Migliore parz.: {best_parz:+7.1f} | Media parz.: {mean_parz:+7.1f} | {elapsed:5.1f}s",
                        flush=True
                    )

        # Natural gradient update
        stats = es.tell(fitnesses, epsilons)

        val_sr_str = ""
        val_fit_str = ""
        val_crash_str = ""
        is_new_val_best = False
        val_stats = None

        if val_scenarios:
            # evaluate on validation set
            val_stats = evaluate_validation_set(
                runner,
                es.theta,
                val_scenarios,
                duration,
                energy_weight=energy_weight,
                jerk_weight=jerk_weight,
                danger_zone_surf=danger_zone_surf,
                prox_scale=prox_scale,
                spl_weight=spl_weight,
                time_bonus_weight=time_bonus_weight,
            )
            val_sr = val_stats['val_success_rate']
            val_fit = val_stats['val_mean_fitness']
            val_crash = val_stats['val_crash_rate']
            val_sr_str = f"{val_sr:.1f}"
            val_fit_str = f"{val_fit:.2f}"
            val_crash_str = f"{val_crash:.1f}"

            # Lexicographic selection: highest ValSuccessRate first, then highest ValFitness on ties
            is_new_val_best = (
                (val_sr > es.best_val_success_rate + 1e-9)
                or (abs(val_sr - es.best_val_success_rate) <= 1e-9 and val_fit > es.best_val_fitness)
            )
            #update best validation set
            if is_new_val_best:
                es.best_val_success_rate = val_sr
                es.best_val_fitness = val_fit
                es.best_val_theta = es.theta.copy()
                np.save(best_model_path, es.best_val_theta)
            es.best_theta = es.best_val_theta.copy()
        else:
            if stats['is_new_best']:
                np.save(best_model_path, es.best_theta)

        epoch_sec = time.time() - epoch_t0

        csv_writer.writerow([
            epoch,
            f"{stats['best_fitness_epoch']:.2f}",
            f"{stats['mean_fitness']:.2f}",
            f"{stats['worst_fitness_epoch']:.2f}",
            f"{stats['global_best_fitness']:.2f}",
            val_sr_str,
            val_fit_str,
            val_crash_str,
            f"{stats['sigma']:.4f}",
            f"{stats['alpha']:.4f}",
            f"{epoch_sec:.1f}",
        ])
        csv_file.flush()

        best_star = " [NEW BEST!]" if (not val_scenarios and stats['is_new_best']) else ""
        total_elapsed = time.time() - training_t0
        print(
            f"Epoch {epoch:3d}/{num_epochs:3d} | "
            f"Best: {stats['best_fitness_epoch']:+7.2f} | "
            f"Mean: {stats['mean_fitness']:+7.2f} | "
            f"Worst: {stats['worst_fitness_epoch']:+7.2f} | "
            f"Global: {stats['global_best_fitness']:+7.2f}{best_star} | "
            f"Sigma: {stats['sigma']:.4f} | Time: {epoch_sec:.1f}s | Total: {_format_duration(total_elapsed)}"
        )

        if val_stats is not None:
            val_star = " [NEW BEST VAL!]" if is_new_val_best else ""
            floor_breakdown = ""
            if val_stats.get('val_shallow_total', 0) > 0 and val_stats.get('val_open_total', 0) > 0:
                floor_breakdown = (
                    f" | Floor3.5 {val_stats['val_shallow_ok']}/{val_stats['val_shallow_total']}, "
                    f"Deep/Open {val_stats['val_open_ok']}/{val_stats['val_open_total']}"
                )
            if val_stats.get('val_corr_total', 0) > 0:
                floor_breakdown += f", Corr {val_stats['val_corr_ok']}/{val_stats['val_corr_total']}"
            print(
                f"  [VAL Ep {epoch:3d}] Succ: {val_stats['val_success_rate']:5.1f}% "
                f"({val_stats['val_success_count']}/{val_stats['val_total']} | "
                f"Hard {val_stats['val_hard_ok']}/{val_stats['val_hard_total']}, "
                f"Std {val_stats['val_std_ok']}/{val_stats['val_std_total']}{floor_breakdown}) | "
                f"ValFit: {val_stats['val_mean_fitness']:+7.2f} | "
                f"Crash: {val_stats['val_crash_rate']:5.1f}% | "
                f"BestVal: {es.best_val_success_rate:5.1f}% ({es.best_val_fitness:+.1f}){val_star} | "
                f"ValTime: {val_stats['val_sec']:.1f}s",
                flush=True,
            )

        es.save_checkpoint("/tmp/es_checkpoint_latest.npy")
        es.save_checkpoint(checkpoint_save_path)

    csv_file.close()
    total_training_sec = time.time() - training_t0
    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETE! Global Best Train Fitness: {es.best_fitness:.2f}")
    if val_scenarios:
        print(f"Best Validation (es.theta): {es.best_val_success_rate:.1f}% Success Rate | ValFitness: {es.best_val_fitness:+.2f}")
    print(f"Total Training Time:  {_format_duration(total_training_sec)} ({total_training_sec:.1f}s)")
    print(f"Best model weights saved to: {best_model_path}")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="OpenAI Evolution Strategy for BlueROV2 3D Obstacle Avoidance")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--pop-size", type=int, default=24, help="Population size per generation (default 24)")
    parser.add_argument("--mc-samples", type=int, default=2, help="Number of Monte Carlo target scenarios per candidate (default 2)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for Monte Carlo generation (default 42)")
    parser.add_argument("--alpha", type=float, default=0.015, help="SGD learning rate (default 0.015)")
    parser.add_argument("--sigma", type=float, default=0.06, help="Exploration noise scale (default 0.06)")
    parser.add_argument("--max-dist", type=float, default=5.0, help="Maximum radial target distance in meters during training/validation (default 5.0)")
    parser.add_argument("--duration", type=float, default=20.0, help="Max rollout duration per episode in seconds")
    parser.add_argument("--csv", type=str, default="training_log.csv", help="CSV log path")
    parser.add_argument("--output", type=str, default="best_model.npy", help="Output path for best model")
    parser.add_argument("--checkpoint", type=str, default="", help="Checkpoint path to resume")
    parser.add_argument("--checkpoint-out", type=str, default="checkpoint_latest.npy", help="Output path for periodic resume checkpoint")
    parser.add_argument("--hard", action="store_true", help="Enable hard scenario mix (default 75%% hard blocker+slalom, 25%% standard)")
    parser.add_argument("--hard-ratio", type=float, default=None, help="Fraction of hard scenarios per epoch in [0.0, 1.0] (overrides --hard default)")
    parser.add_argument("--val-episodes", type=int, default=20, help="Number of fixed validation scenarios evaluated on es.theta each epoch (0 to disable, default 20)")
    parser.add_argument("--val-seed", type=int, default=5000, help="Starting seed for fixed validation set (default 5000)")
    parser.add_argument("--val-hard-ratio", type=float, default=0.80, help="Fraction of hard scenarios in validation set (default 0.80)")
    parser.add_argument("--num-arenas", type=int, default=1, help="Number of parallel simulation arenas (default 1)")
    parser.add_argument("--arena-spacing", type=float, default=50.0, help="Spacing along X between arenas in meters")
    parser.add_argument("--sensor-noise", type=float, default=0.0, help="Gaussian range noise std (m) on synthetic 3D point cloud during training (default 0.0)")
    parser.add_argument("--sensor-dropout", type=float, default=0.0, help="Random ray/point dropout probability during training (default 0.0)")
    parser.add_argument("--energy-weight", type=float, default=0.1, help="Fitness penalty weight on sum(||u||^2) (default 0.1)")
    parser.add_argument("--jerk-weight", type=float, default=1.5, help="Fitness penalty weight on sum(||u_t - u_{t-1}||^2) (default 1.5)")
    parser.add_argument("--obstacles-3d", action="store_true", help="Enable unified 3D obstacles (vertical pillars + horizontal bars/overhangs/sills + seafloor at Z=-3.5m)")
    parser.add_argument("--randomize-floor", action="store_true", help="Domain randomization of seafloor depth with --obstacles-3d (50%% Z=-3.5m, 25%% deep [-7.5,-4.5]m, 25%% open ocean None)")
    parser.add_argument("--gimbal-sonar", action="store_true", help="Simulate 5 Hz 2-DOF precession planar sonar gimbal + sliding-window 3D memory (multi-arena)")
    parser.add_argument("--gimbal-nod-deg", type=float, default=35.0, help="Synthetic gimbal tilt/roll amplitude in degrees (default 35.0)")
    parser.add_argument("--gimbal-nod-freq", type=float, default=0.5, help="Synthetic gimbal precession frequency in Hz (default 0.5)")
    parser.add_argument("--gimbal-memory-sec", type=float, default=3.5, help="Synthetic gimbal sliding-window memory in seconds (default 3.5)")
    parser.add_argument("--gimbal-warmup-sec", type=float, default=2.0, help="Synthetic gimbal in-place warmup seconds at episode start (default 2.0)")
    parser.add_argument("--corridor-ratio", type=float, default=0.0, help="Fraction of scenarios formatted as enclosed 3D corridors in [0.0, 1.0] (default 0.0)")
    parser.add_argument("--spl-weight", type=float, default=0.0, help="Bonus weight on path efficiency (SPL) awarded on safe arrival (default 0.0)")
    parser.add_argument("--time-bonus", type=float, default=100.0, help="Maximum time bonus awarded on safe arrival (default 100.0)")
    parser.add_argument("--danger-zone", type=float, default=0.65, help="Repulsive danger-zone surface clearance in meters (default 0.65)")
    parser.add_argument("--prox-scale", type=float, default=1.0, help="Multiplier for obstacle proximity penalty (default 1.0)")
    parser.add_argument("--sill-bias", type=float, default=0.0, help="Sampling probability for 'sill' archetype when seafloor allows (default 0.0 = uniform)")
    parser.add_argument("--heading-weight", type=float, default=0.0, help="Per-step forward heading alignment penalty weight (default 0.0 = disabled)")
    args = parser.parse_args()

    hard_ratio = float(np.clip(args.hard_ratio, 0.0, 1.0)) if args.hard_ratio is not None else (0.75 if args.hard else 0.0)

    import rclpy
    from sviluppo2.episode_runner import EpisodeRunner
    from sviluppo2.multi_arena_runner import MultiArenaRunner

    rclpy.init()
    if args.num_arenas > 1:
        runner = MultiArenaRunner(
            num_arenas=args.num_arenas,
            arena_spacing=args.arena_spacing,
            gimbal_sonar=bool(args.gimbal_sonar),
            gimbal_nod_deg=float(args.gimbal_nod_deg),
            gimbal_nod_freq=float(args.gimbal_nod_freq),
            gimbal_memory_sec=float(args.gimbal_memory_sec),
            gimbal_warmup_sec=float(args.gimbal_warmup_sec),
        )
    else:
        runner = EpisodeRunner(
            teleport_gazebo_obstacles=False,
            gimbal_sonar=bool(args.gimbal_sonar),
            gimbal_nod_deg=float(args.gimbal_nod_deg),
            gimbal_nod_freq=float(args.gimbal_nod_freq),
            gimbal_memory_sec=float(args.gimbal_memory_sec),
            gimbal_warmup_sec=float(args.gimbal_warmup_sec),
        )
    try:
        train_es(
            runner=runner,
            num_epochs=args.epochs,
            population_size=args.pop_size,
            alpha=args.alpha,
            sigma=args.sigma,
            duration=args.duration,
            mc_samples=args.mc_samples,
            base_seed=args.seed,
            csv_log_path=args.csv,
            best_model_path=args.output,
            checkpoint_load_path=args.checkpoint,
            hard_ratio=hard_ratio,
            checkpoint_save_path=args.checkpoint_out,
            val_episodes=args.val_episodes,
            val_seed=args.val_seed,
            val_hard_ratio=args.val_hard_ratio,
            sensor_noise_std=max(0.0, float(args.sensor_noise)),
            sensor_dropout_prob=float(np.clip(args.sensor_dropout, 0.0, 0.99)),
            energy_weight=max(0.0, float(args.energy_weight)),
            jerk_weight=max(0.0, float(args.jerk_weight)),
            enable_3d_obstacles=bool(args.obstacles_3d),
            randomize_floor=bool(args.randomize_floor),
            max_dist=max(3.1, float(args.max_dist)),
            corridor_ratio=float(np.clip(args.corridor_ratio, 0.0, 1.0)),
            danger_zone_surf=max(0.25, float(args.danger_zone)),
            prox_scale=max(0.0, float(args.prox_scale)),
            spl_weight=max(0.0, float(args.spl_weight)),
            time_bonus_weight=max(0.0, float(args.time_bonus)),
            sill_bias=float(np.clip(args.sill_bias, 0.0, 1.0)),
            heading_weight=max(0.0, float(args.heading_weight)),
        )
    finally:
        if hasattr(runner, 'stop_all'):
            runner.stop_all()
        else:
            runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

