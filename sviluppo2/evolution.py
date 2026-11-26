#!/usr/bin/env python3
"""
Lightweight OpenAI Evolution Strategy (ES) Pipeline for BlueROV2.
Pure Target Navigation (No Obstacles, No Monte Carlo, Pure Progress Fitness).
"""

import argparse
import csv
import os
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
from sviluppo2.environment import sample_epoch_scenarios


class EvolutionStrategy:
    """
    OpenAI Evolution Strategy optimizer with antithetic sampling and Z-score normalization.
    """

    def __init__(
        self,
        param_count: int,
        population_size: int = 20,
        alpha: float = 0.02,
        sigma: float = 0.10,
        alpha_decay: float = 1.0,
        sigma_decay: float = 1.0,
        min_sigma: float = 0.02,
        antithetic: bool = True,
        initial_theta: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ):
        self.param_count = param_count
        self.population_size = max(4, population_size if population_size % 2 == 0 else population_size + 1)
        self.alpha = float(alpha)
        self.sigma = float(sigma)
        self.alpha_decay = float(alpha_decay)
        self.sigma_decay = float(sigma_decay)
        self.min_sigma = float(min_sigma)
        self.antithetic = antithetic

        self.rng = np.random.RandomState(seed)

        if initial_theta is not None:
            self.theta = initial_theta.astype(np.float64).copy()
        else:
            self.theta = self.rng.randn(param_count).astype(np.float64) * 0.05

        self.best_fitness = -np.inf
        self.best_theta = self.theta.copy()
        self.generation = 0

    def ask(self) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Generates a population of candidate genomes.
        """
        if self.antithetic:
            half = self.population_size // 2
            eps_half = self.rng.randn(half, self.param_count).astype(np.float64)
            epsilons = np.empty((half * 2, self.param_count), dtype=np.float64)
            epsilons[0::2] = eps_half
            epsilons[1::2] = -eps_half
        else:
            epsilons = self.rng.randn(self.population_size, self.param_count).astype(np.float64)

        candidates = [self.theta + (self.sigma * epsilons[i]) for i in range(len(epsilons))]
        return candidates, epsilons

    def tell(self, fitnesses: np.ndarray, epsilons: np.ndarray) -> Dict[str, float]:
        """
        Updates master genome via natural gradient step.
        """
        fitnesses = np.asarray(fitnesses, dtype=np.float64)
        num_candidates = len(fitnesses)

        mean_fit = float(np.mean(fitnesses))
        std_fit = float(np.std(fitnesses))
        if std_fit < 1e-6:
            std_fit = 1e-6

        # Z-score normalization
        norm_fitness = (fitnesses - mean_fit) / std_fit

        # Natural gradient estimate
        grad_estimate = np.dot(norm_fitness, epsilons) / num_candidates

        # Record best individual before update
        epoch_best_idx = int(np.argmax(fitnesses))
        epoch_best_fit = float(fitnesses[epoch_best_idx])
        is_new_best = epoch_best_fit > self.best_fitness

        if is_new_best:
            self.best_fitness = epoch_best_fit
            self.best_theta = (self.theta + self.sigma * epsilons[epoch_best_idx]).copy()

        # Natural gradient master update (pure ES as in controllore2)
        step = (self.alpha / self.sigma) * grad_estimate
        self.theta += step

        # Parameter annealing (constant if decay=1.0)
        self.sigma = max(self.min_sigma, self.sigma * self.sigma_decay)
        self.alpha *= self.alpha_decay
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
            self.generation = int(data.get('generation', 0))
            self.alpha = float(data.get('alpha', self.alpha))
            self.sigma = float(data.get('sigma', self.sigma))
        else:
            # Raw weights array (e.g. best_model.npy)
            weights = raw.astype(np.float64)
            if weights.shape[0] != self.param_count:
                raise ValueError(f"Weight count mismatch in {path}: expected {self.param_count}, got {weights.shape[0]}")
            self.theta = weights.copy()
            self.best_theta = weights.copy()
            self.best_fitness = -np.inf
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


def train_es(
    runner,
    num_epochs: int = 30,
    population_size: int = 20,
    alpha: float = 0.02,
    sigma: float = 0.10,
    alpha_decay: float = 1.0,
    sigma_decay: float = 1.0,
    min_sigma: float = 0.02,
    duration: float = 15.0,
    mc_samples: int = 3,
    base_seed: int = 42,
    csv_log_path: str = 'training_log.csv',
    best_model_path: str = 'best_model.npy',
    checkpoint_load_path: str = '',
    hard_ratio: float = 0.0,
    checkpoint_save_path: str = 'checkpoint_latest.npy',
):
    param_count = runner.nn.get_weights_flat().shape[0]
    initial_theta = runner.nn.get_weights_flat()

    es = EvolutionStrategy(
        param_count=param_count,
        population_size=population_size,
        alpha=alpha,
        sigma=sigma,
        alpha_decay=alpha_decay,
        sigma_decay=sigma_decay,
        min_sigma=min_sigma,
        antithetic=True,
        initial_theta=initial_theta,
    )

    start_epoch = 1
    if checkpoint_load_path and os.path.exists(checkpoint_load_path):
        es.load_checkpoint(checkpoint_load_path)
        start_epoch = es.generation + 1
        print(f"  * Checkpoint Loaded:   {checkpoint_load_path} (Gen {es.generation}, Best {es.best_fitness:.2f})")
        print(f"  * Resuming Training:   Epoch {start_epoch} -> {num_epochs}")

    num_arenas = getattr(runner, 'num_arenas', 1)
    is_multi = hasattr(runner, 'run_batch') and num_arenas > 1
    hard_ratio = float(np.clip(hard_ratio, 0.0, 1.0))

    if hard_ratio >= 1.0:
        obstacle_mode_str = "HARD (100% Blocker + Slalom, 5-6 Pillars)"
    elif hard_ratio > 0.0:
        hard_pct = int(round(hard_ratio * 100))
        std_pct = 100 - hard_pct
        obstacle_mode_str = f"HARD MIX ({hard_pct}% Hard Blocker/Slalom, {std_pct}% Standard)"
    else:
        obstacle_mode_str = "3 to 6 Random 360° Pillars (Inter-Pillar >= 2.10m, Danger-Free Gap >= 0.20m)"

    print("\n" + "=" * 70)
    print("   SONAR NAVIGATION & OBSTACLE AVOIDANCE EVOLUTION STRATEGY (ES)")
    print("=" * 70)
    print(f"  * Genome Parameters:  {param_count:,} weights & biases")
    print(f"  * Population Size:    {es.population_size} candidates per epoch")
    print(f"  * ES Schedule:        Alpha={es.alpha:.4f} (decay={alpha_decay}), Sigma={es.sigma:.4f} (decay={sigma_decay}, min={min_sigma})")
    print(f"  * Parallel Arenas:    {num_arenas} arena(s) | Max Duration: {duration:.1f}s")
    print(f"  * Monte Carlo:        {mc_samples} random target scenarios per candidate (CRN)")
    print(f"  * Total Epochs:       {num_epochs}")
    print(f"  * Target Range:       R in [3.0m, 5.0m], Z in [-2.8m, -0.5m]")
    print(f"  * Obstacle Layout:    {obstacle_mode_str}")
    print(f"  * Telemetry Log:      {csv_log_path}")
    print(f"  * Best Model Path:    {best_model_path}")
    print(f"  * Checkpoint Out:     {checkpoint_save_path}")
    print("=" * 70 + "\n")

    csv_mode = 'a' if (start_epoch > 1 and os.path.exists(csv_log_path)) else 'w'
    csv_file = open(csv_log_path, mode=csv_mode, newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    if csv_mode == 'w':
        csv_writer.writerow([
            'Epoch', 'BestFitnessEpoch', 'MeanFitnessEpoch', 'WorstFitnessEpoch',
            'GlobalBestFitness', 'Sigma', 'Alpha', 'DurationSec'
        ])
    csv_file.flush()
    training_t0 = time.time()

    for epoch in range(start_epoch, num_epochs + 1):
        epoch_t0 = time.time()

        # Sample M deterministic scenarios (Target + Obstacles) for this epoch (CRN)
        epoch_scenarios = sample_epoch_scenarios(
            epoch=epoch,
            num_samples=mc_samples,
            base_seed=base_seed,
            hard_ratio=hard_ratio,
        )

        # Sample population
        candidates, epsilons = es.ask()
        fitnesses = np.zeros(len(candidates), dtype=np.float64)

        print(f"\n--- Inizio Epoca {epoch:2d}/{num_epochs} ({len(candidates)} candidati x {mc_samples} scenari | {num_arenas} arene) ---", flush=True)

        if is_multi:
            fitness_matrix = np.zeros((len(candidates), len(epoch_scenarios)), dtype=np.float64)
            for s_idx, scen in enumerate(epoch_scenarios):
                # Teleport obstacles once across all arenas for this scenario
                runner.setup_scenario_all_arenas(scen['target'], scen['obstacles'])
                scen_tag = f" [{'HARD' if scen.get('hard', False) else 'STD'}]" if hard_ratio > 0.0 else ""

                for b_start in range(0, len(candidates), num_arenas):
                    batch_end = min(b_start + num_arenas, len(candidates))
                    batch_res = runner.run_batch(
                        weights_list=candidates[b_start:batch_end],
                        target_pos=scen['target'],
                        obstacle_positions=scen['obstacles'],
                        max_duration=duration,
                        teleport_pillars=False,
                        verbose=False,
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
        epoch_sec = time.time() - epoch_t0

        csv_writer.writerow([
            epoch,
            f"{stats['best_fitness_epoch']:.2f}",
            f"{stats['mean_fitness']:.2f}",
            f"{stats['worst_fitness_epoch']:.2f}",
            f"{stats['global_best_fitness']:.2f}",
            f"{stats['sigma']:.4f}",
            f"{stats['alpha']:.4f}",
            f"{epoch_sec:.1f}",
        ])
        csv_file.flush()

        best_star = " [NEW BEST!]" if stats['is_new_best'] else ""
        total_elapsed = time.time() - training_t0
        print(
            f"Epoch {epoch:3d}/{num_epochs:3d} | "
            f"Best: {stats['best_fitness_epoch']:+7.2f} | "
            f"Mean: {stats['mean_fitness']:+7.2f} | "
            f"Worst: {stats['worst_fitness_epoch']:+7.2f} | "
            f"Global: {stats['global_best_fitness']:+7.2f}{best_star} | "
            f"Sigma: {stats['sigma']:.4f} | Time: {epoch_sec:.1f}s | Total: {_format_duration(total_elapsed)}"
        )

        if stats['is_new_best']:
            np.save(best_model_path, es.best_theta)

        es.save_checkpoint("/tmp/es_checkpoint_latest.npy")
        es.save_checkpoint(checkpoint_save_path)

    csv_file.close()
    total_training_sec = time.time() - training_t0
    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETE! Global Best Fitness: {es.best_fitness:.2f}")
    print(f"Total Training Time:  {_format_duration(total_training_sec)} ({total_training_sec:.1f}s)")
    print(f"Best model weights saved to: {best_model_path}")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Target-Only Evolution Strategy for BlueROV2")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--pop-size", type=int, default=24, help="Population size per generation (default 24)")
    parser.add_argument("--mc-samples", type=int, default=2, help="Number of Monte Carlo target scenarios per candidate (default 2)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for Monte Carlo generation (default 42)")
    parser.add_argument("--alpha", type=float, default=0.02, help="Learning rate (default 0.02)")
    parser.add_argument("--sigma", type=float, default=0.10, help="Exploration noise scale (default 0.10)")
    parser.add_argument("--alpha-decay", type=float, default=1.0, help="Per-epoch multiplicative decay for alpha (default 1.0)")
    parser.add_argument("--sigma-decay", type=float, default=1.0, help="Per-epoch multiplicative decay for sigma (default 1.0)")
    parser.add_argument("--min-sigma", type=float, default=0.02, help="Minimum floor for sigma during annealing (default 0.02)")
    parser.add_argument("--duration", type=float, default=25.0, help="Max rollout duration per episode in seconds")
    parser.add_argument("--csv", type=str, default="training_log.csv", help="CSV log path")
    parser.add_argument("--output", type=str, default="best_model.npy", help="Output path for best model")
    parser.add_argument("--checkpoint", type=str, default="", help="Checkpoint path to resume")
    parser.add_argument("--checkpoint-out", type=str, default="checkpoint_latest.npy", help="Output path for periodic resume checkpoint")
    parser.add_argument("--hard", action="store_true", help="Enable hard scenario mix (default 75%% hard blocker+slalom, 25%% standard)")
    parser.add_argument("--hard-ratio", type=float, default=None, help="Fraction of hard scenarios per epoch in [0.0, 1.0] (overrides --hard default)")
    parser.add_argument("--num-arenas", type=int, default=1, help="Number of parallel simulation arenas (default 1)")
    parser.add_argument("--arena-spacing", type=float, default=50.0, help="Spacing along X between arenas in meters")
    args = parser.parse_args()

    hard_ratio = float(np.clip(args.hard_ratio, 0.0, 1.0)) if args.hard_ratio is not None else (0.75 if args.hard else 0.0)

    import rclpy
    from sviluppo2.episode_runner import EpisodeRunner
    from sviluppo2.multi_arena_runner import MultiArenaRunner

    rclpy.init()
    if args.num_arenas > 1:
        runner = MultiArenaRunner(num_arenas=args.num_arenas, arena_spacing=args.arena_spacing)
    else:
        runner = EpisodeRunner()

    try:
        train_es(
            runner=runner,
            num_epochs=args.epochs,
            population_size=args.pop_size,
            alpha=args.alpha,
            sigma=args.sigma,
            alpha_decay=args.alpha_decay,
            sigma_decay=args.sigma_decay,
            min_sigma=args.min_sigma,
            duration=args.duration,
            mc_samples=args.mc_samples,
            base_seed=args.seed,
            csv_log_path=args.csv,
            best_model_path=args.output,
            checkpoint_load_path=args.checkpoint,
            hard_ratio=hard_ratio,
            checkpoint_save_path=args.checkpoint_out,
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

