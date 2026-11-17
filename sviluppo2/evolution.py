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


class EvolutionStrategy:
    """
    OpenAI Evolution Strategy optimizer with antithetic sampling and Z-score normalization.
    """

    def __init__(
        self,
        param_count: int,
        population_size: int = 20,
        alpha: float = 0.05,
        sigma: float = 0.10,
        alpha_decay: float = 0.997,
        sigma_decay: float = 0.996,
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

        # Update master theta with gentle L2 weight regularization
        step = (self.alpha / self.sigma) * grad_estimate
        self.theta = (1.0 - 0.001 * self.alpha) * self.theta + step

        # Parameter annealing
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
        data = np.load(path, allow_pickle=True).item()
        self.theta = data['theta'].copy()
        self.best_theta = data['best_theta'].copy()
        self.best_fitness = float(data.get('best_fitness', -np.inf))
        self.generation = int(data.get('generation', 0))
        self.alpha = float(data.get('alpha', self.alpha))
        self.sigma = float(data.get('sigma', self.sigma))


def train_es(
    runner,
    num_epochs: int = 30,
    population_size: int = 20,
    alpha: float = 0.05,
    sigma: float = 0.10,
    duration: float = 15.0,
    csv_log_path: str = 'training_log.csv',
    best_model_path: str = 'best_model.npy',
    checkpoint_load_path: str = '',
):
    param_count = runner.nn.get_weights_flat().shape[0]
    initial_theta = runner.nn.get_weights_flat()

    es = EvolutionStrategy(
        param_count=param_count,
        population_size=population_size,
        alpha=alpha,
        sigma=sigma,
        antithetic=True,
        initial_theta=initial_theta,
    )

    start_epoch = 1
    if checkpoint_load_path and os.path.exists(checkpoint_load_path):
        es.load_checkpoint(checkpoint_load_path)
        start_epoch = es.generation + 1
        print(f"  * Checkpoint Loaded:   {checkpoint_load_path} (Gen {es.generation}, Best {es.best_fitness:.2f})")
        print(f"  * Resuming Training:   Epoch {start_epoch} -> {num_epochs}")

    print("\n" + "=" * 70)
    print("      TARGET-ONLY EVOLUTION STRATEGY (ES) PIPELINE")
    print("=" * 70)
    print(f"  * Genome Parameters:  {param_count:,} weights & biases")
    print(f"  * Population Size:    {es.population_size} candidates per epoch")
    print(f"  * Total Epochs:       {num_epochs}")
    print(f"  * Target Coordinate:  [{runner.target_world[0]:.2f}, {runner.target_world[1]:.2f}, {runner.target_world[2]:.2f}]")
    print(f"  * Telemetry Log:      {csv_log_path}")
    print(f"  * Best Model Path:    {best_model_path}")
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

    for epoch in range(start_epoch, num_epochs + 1):
        epoch_t0 = time.time()

        # Sample population
        candidates, epsilons = es.ask()
        fitnesses = np.zeros(len(candidates), dtype=np.float64)

        for p, candidate_theta in enumerate(candidates):
            res = runner.run_episode(
                weights=candidate_theta,
                max_duration=duration,
                verbose=False,
            )
            fitnesses[p] = res['total_fitness']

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
        print(
            f"Epoch {epoch:3d}/{num_epochs:3d} | "
            f"Best: {stats['best_fitness_epoch']:+7.2f} | "
            f"Mean: {stats['mean_fitness']:+7.2f} | "
            f"Worst: {stats['worst_fitness_epoch']:+7.2f} | "
            f"Global: {stats['global_best_fitness']:+7.2f}{best_star} | "
            f"Sigma: {stats['sigma']:.4f} | Time: {epoch_sec:.1f}s"
        )

        if stats['is_new_best']:
            np.save(best_model_path, es.best_theta)

        es.save_checkpoint("/tmp/es_checkpoint_latest.npy")

    csv_file.close()
    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETE! Global Best Fitness: {es.best_fitness:.2f}")
    print(f"Best model weights saved to: {best_model_path}")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Target-Only Evolution Strategy for BlueROV2")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--pop-size", type=int, default=20, help="Population size per generation")
    parser.add_argument("--alpha", type=float, default=0.05, help="Initial learning rate")
    parser.add_argument("--sigma", type=float, default=0.10, help="Initial exploration noise scale")
    parser.add_argument("--duration", type=float, default=15.0, help="Max rollout duration per episode in seconds")
    parser.add_argument("--csv", type=str, default="training_log.csv", help="CSV log path")
    parser.add_argument("--output", type=str, default="best_model.npy", help="Output path for best model")
    parser.add_argument("--checkpoint", type=str, default="", help="Checkpoint path to resume")
    args = parser.parse_args()

    import rclpy
    from sviluppo2.episode_runner import EpisodeRunner

    rclpy.init()
    runner = EpisodeRunner()

    try:
        train_es(
            runner=runner,
            num_epochs=args.epochs,
            population_size=args.pop_size,
            alpha=args.alpha,
            sigma=args.sigma,
            duration=args.duration,
            csv_log_path=args.csv,
            best_model_path=args.output,
            checkpoint_load_path=args.checkpoint,
        )
    finally:
        runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

