#!/usr/bin/env python3
"""
Visual Evaluation of Trained BlueROV2 Policy in Gazebo 3D.
Loads 'best_model.npy' and executes a closed-loop rollout towards target [3.5, 1.5, -1.5].
"""

import argparse
import os
import sys
import numpy as np
import rclpy
from sviluppo2.episode_runner import EpisodeRunner


def evaluate(model_path: str = "best_model.npy", duration: float = 15.0):
    if not os.path.exists(model_path):
        if os.path.exists("/tmp/es_checkpoint_latest.npy"):
            print(f"[INFO] '{model_path}' non trovato nella directory corrente, uso fallback: /tmp/es_checkpoint_latest.npy")
            model_path = "/tmp/es_checkpoint_latest.npy"
        else:
            print(f"[ERRORE] File modello non trovato: {model_path}")
            sys.exit(1)

    print(f"\n[MODEL] Caricamento pesi da: {model_path}")
    raw = np.load(model_path, allow_pickle=True)
    if raw.ndim == 0 and isinstance(raw.item(), dict) and 'best_theta' in raw.item():
        weights = raw.item()['best_theta']
        fit = raw.item().get('best_fitness', 'N/A')
        gen = raw.item().get('generation', 'N/A')
        print(f"        Checkpoint: Generazione {gen}, Fitness: {fit}")
    else:
        weights = raw
    print(f"        Pesi caricati con successo: {weights.shape[0]:,} parametri\n")

    rclpy.init()
    runner = EpisodeRunner()

    if weights.shape[0] != runner.nn.total_params:
        print(f"[ERRORE] Il file '{model_path}' contiene {weights.shape[0]:,} pesi, mentre la rete snella ne richiede {runner.nn.total_params}.")
        print("         Avvia prima il nuovo addestramento con: ros2 run sviluppo2 evolution --epochs 15 --pop-size 10\n")
        runner.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    try:
        print("=" * 65)
        print("   VALUTAZIONE MODELLO â€” NAVIGAZIONE TARGET IN ACQUA LIBERA")
        print("=" * 65)
        print(f"Start:  [0.00, 0.00, -1.00]")
        print(f"Target: [{runner.target_world[0]:.2f}, {runner.target_world[1]:.2f}, {runner.target_world[2]:.2f}]")
        print(f"Distanza Iniziale: {np.linalg.norm(runner.target_world - np.array([0.0, 0.0, -1.0])):.2f} metri\n")

        res = runner.run_episode(
            weights=weights,
            max_duration=duration,
            verbose=True,
        )

        print("\n" + "=" * 65)
        print("                  ESITO DEL TEST")
        print("=" * 65)
        print(f"  * Raggiunto Target:     {'SI! [SUCCESSO]' if res['reached_target'] else 'NO'}")
        print(f"  * Distanza Iniziale:    {res['initial_dist']:.2f} m")
        print(f"  * Minima Distanza:      {res['min_dist']:.2f} m")
        print(f"  * Distanza Finale:      {res['final_dist']:.2f} m")
        print(f"  * Progresso Netto:      {res['progress_m']:+.2f} m")
        print(f"  * Reward Progresso:     {res['progress_reward']:+.2f}")
        print(f"  * Step Eseguiti:        {res['steps_taken']}/{res['max_steps']}")
        print(f"  * Fitness Totale:       {res['total_fitness']:+.2f}")
        print("=" * 65 + "\n")

        # Salvataggio dati traiettoria per visualizzazione 3D
        if 'trajectory' in res and len(res['trajectory']) > 0:
            traj = res['trajectory']
            cmds = res['commands']
            # Header: time,x,y,z,dist,surge,sway,heave,yaw
            combined = np.hstack([traj, cmds])
            csv_path = "eval_trajectory.csv"
            header = "time,x,y,z,dist,surge,sway,heave,yaw"
            np.savetxt(csv_path, combined, delimiter=",", header=header, comments="", fmt="%.4f")
            print(f"[TRAJECTORY] Dati di volo salvati in: {csv_path} ({len(combined)} step)")
            print(f"[VISUALIZE]  Per visualizzare il grafico 3D: python3 visualize_trajectory.py\n")

    finally:
        runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Valuta la policy del BlueROV2 in Gazebo 3D")
    parser.add_argument("--model", type=str, default="best_model.npy", help="Percorso del file best_model.npy")
    parser.add_argument("--duration", type=float, default=15.0, help="Durata massima del rollout (secondi)")
    args = parser.parse_args()

    evaluate(model_path=args.model, duration=args.duration)


if __name__ == '__main__':
    main()

