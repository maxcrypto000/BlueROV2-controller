#!/usr/bin/env python3
"""
Visual Evaluation of Trained BlueROV2 Policy in Gazebo 3D.
Loads 'best_model.npy' and executes a closed-loop rollout towards target [3.5, 1.5, -1.5].
"""

import argparse
import os
import subprocess
import sys
import time
from typing import Any, Dict, Optional
import numpy as np
import rclpy
from sviluppo2.environment import get_arena_configs, sample_scenario
from sviluppo2.episode_runner import EpisodeRunner


def resolve_arena_config(arena_idx: int = 0) -> Dict[str, Any]:
    """
    Resolves target robot namespace and pillar prefix.
    If arena_idx == 0, auto-detects whether Gazebo is running 1-arena (/bluerov2/odom)
    or multi-arena (/bluerov2_1/odom).
    """
    if arena_idx > 0:
        configs = get_arena_configs(max(arena_idx, 2))
        return configs[arena_idx - 1]

    probe = rclpy.create_node('eval_arena_probe')
    try:
        deadline = time.time() + 1.5
        while time.time() < deadline and rclpy.ok():
            rclpy.spin_once(probe, timeout_sec=0.05)
            topics = {name for name, _ in probe.get_topic_names_and_types()}
            if '/bluerov2/odom' in topics:
                return get_arena_configs(1)[0]
            if '/bluerov2_1/odom' in topics:
                return get_arena_configs(4)[0]
            time.sleep(0.05)
    finally:
        probe.destroy_node()

    return get_arena_configs(1)[0]


def resolve_model_architecture(param_count: int):
    """Auto-detects network architecture and perception mode from flat weight count."""
    if param_count == 2724:
        return 80, 32, True
    if param_count == 1860:
        return 53, 32, False
    if param_count == 420:
        return 8, 32, False
    return 80, 32, True


def evaluate(
    model_path: str = "best_model.npy",
    duration: float = 25.0,
    seed: Optional[int] = None,
    target_override: Optional[np.ndarray] = None,
    obstacle_override: Optional[np.ndarray] = None,
    arena_idx: int = 0,
    hard: bool = False,
):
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
    arena_cfg = resolve_arena_config(arena_idx)
    input_size, hidden_size, use_synthetic = resolve_model_architecture(int(weights.shape[0]))
    teleport_obs = (not use_synthetic) or (arena_cfg['namespace'] == 'bluerov2')
    mode_desc = f"3D Synthetic ({input_size} in)" if use_synthetic else f"Sonar/Nav ({input_size} in)"
    print(f"[ARENA] Modalità rilevata: namespace='{arena_cfg['namespace']}', prefix='{arena_cfg['pillar_prefix']}', origin={arena_cfg['origin']} | Percezione: {mode_desc}")
    runner = EpisodeRunner(
        input_size=input_size,
        hidden_size=hidden_size,
        namespace=arena_cfg['namespace'],
        arena_origin=arena_cfg['origin'],
        pillar_prefix=arena_cfg['pillar_prefix'],
        subscribe_camera=False,
        use_synthetic_perception=use_synthetic,
        teleport_gazebo_obstacles=teleport_obs,
    )

    if weights.shape[0] != runner.nn.total_params:
        print(f"[ERRORE] Il file '{model_path}' contiene {weights.shape[0]:,} pesi, mentre la rete snella ne richiede {runner.nn.total_params}.")
        print("         Avvia prima il nuovo addestramento con: ros2 run sviluppo2 evolution --epochs 15 --pop-size 10\n")
        runner.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    # Determina coordinate del target e dei 4 ostacoli
    if target_override is not None:
        target = np.asarray(target_override, dtype=np.float64)
        target_info = f"Manuale [{target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}]"
        if obstacle_override is not None:
            obs_in = np.asarray(obstacle_override, dtype=np.float64)
            obstacles = obs_in if obs_in.ndim == 2 else np.array([obs_in])
            obs_info = f"Manuale ({len(obstacles)} ostacoli)"
        else:
            obstacles = np.array([
                [1.0, 0.4, -1.5],
                [1.8, -0.4, -1.5],
                [2.6, 0.4, -1.5],
                [3.4, -0.3, -1.5]
            ], dtype=np.float64)
            obs_info = "Default 4 Pilastri"
    else:
        actual_seed = seed if seed is not None else int(np.random.randint(1, 100000))
        scen = sample_scenario(seed=actual_seed, hard=hard)
        target = scen['target']
        target_info = f"Casuale [{target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}] (Seed: {actual_seed})"
        if obstacle_override is not None:
            obs_in = np.asarray(obstacle_override, dtype=np.float64)
            obstacles = obs_in if obs_in.ndim == 2 else np.array([obs_in])
            obs_info = f"Manuale ({len(obstacles)} ostacoli)"
        else:
            obstacles = scen['obstacles']
            obs_lines = [f"#{i+1}: [{o[0]:.2f}, {o[1]:.2f}, {o[2]:.2f}]" for i, o in enumerate(obstacles)]
            mode_tag = "[HARD Bloccante+Slalom]" if scen.get('hard', False) else "a 360°"
            obs_info = f"{len(obstacles)} Pilastri {mode_tag}: " + ", ".join(obs_lines)

    start_pos = np.array([0.0, 0.0, -1.0])
    initial_dist = float(np.linalg.norm(target - start_pos))

    try:
        print("=" * 65)
        print("   VALUTAZIONE MODELLO — NAVIGAZIONE & EVITAMENTO MULTI-OSTACOLO")
        print("=" * 65)
        print(f"Start:    [{start_pos[0]:.2f}, {start_pos[1]:.2f}, {start_pos[2]:.2f}]")
        print(f"Target:   {target_info}")
        print(f"Ostacoli: {obs_info}")
        print(f"Distanza Iniziale Target: {initial_dist:.2f} metri\n")

        res = runner.run_episode(
            weights=weights,
            target_pos=target,
            obstacle_positions=obstacles,
            max_duration=duration,
            verbose=True,
        )

        print("\n" + "=" * 65)
        print("                  ESITO DEL TEST")
        print("=" * 65)
        crash_label = 'NO [PULITO]'
        if res.get('surface_breach', False):
            crash_label = 'SI [SURFACE BREACH!]'
        elif res.get('collision', False):
            crash_label = 'SI [CRASH!]'
        print(f"  * Raggiunto Target:     {'SI! [SUCCESSO]' if res['reached_target'] else 'NO'}")
        print(f"  * Collisione Ostacolo:  {crash_label}")
        print(f"  * Distanza Iniziale:    {res['initial_dist']:.2f} m")
        print(f"  * Minima Distanza:      {res['min_dist']:.2f} m")
        print(f"  * Distanza Finale:      {res['final_dist']:.2f} m")
        print(f"  * Progresso Netto:      {res['progress_m']:+.2f} m")
        print(f"  * Reward Progresso:     {res['progress_reward']:+.2f}")
        print(f"  * Penalità Prossimità:  {res.get('proximity_penalty', 0.0):.2f}")
        print(f"  * Penalità Collisione:  {res.get('collision_penalty', 0.0):.2f}")
        print(f"  * Step Eseguiti:        {res['steps_taken']}/{res['max_steps']}")
        print(f"  * Fitness Totale:       {res['total_fitness']:+.2f}")
        print("=" * 65 + "\n")

        # Salvataggio dati traiettoria per visualizzazione 3D
        if 'trajectory' in res and len(res['trajectory']) > 0:
            traj = res['trajectory']
            cmds = res['commands']
            target_cols = np.tile(target, (len(traj), 1))

            # Matrice per fino a 6 pilastri (shape: len(traj), 18)
            padded_obs = np.full((6, 3), -100.0, dtype=np.float64)
            n_obs = min(len(obstacles), 6)
            padded_obs[:n_obs] = obstacles[:n_obs]
            obs_cols = np.tile(padded_obs.flatten(), (len(traj), 1))
            legacy_obs = np.tile(padded_obs[0], (len(traj), 1))

            combined = np.hstack([traj, cmds, target_cols, obs_cols, legacy_obs])
            csv_path = "eval_trajectory.csv"
            header = "time,x,y,z,dist,surge,sway,heave,yaw,target_x,target_y,target_z,obs1_x,obs1_y,obs1_z,obs2_x,obs2_y,obs2_z,obs3_x,obs3_y,obs3_z,obs4_x,obs4_y,obs4_z,obs5_x,obs5_y,obs5_z,obs6_x,obs6_y,obs6_z,obs_x,obs_y,obs_z"
            np.savetxt(csv_path, combined, delimiter=",", header=header, comments="", fmt="%.4f")
            print(f"[TRAJECTORY] Dati di volo salvati in: {csv_path} ({len(combined)} step)")
            print(f"[VISUALIZE]  Per visualizzare il grafico 3D: python3 visualize_trajectory.py")
            if os.path.exists("make_html.py"):
                subprocess.run([sys.executable, "make_html.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print(f"[SIMULATORE] File 3D aggiornato: bluerov2_3d_viewer.html (apribile in browser)\n")

    finally:
        runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Valuta la policy del BlueROV2 su target fisso o casuale")
    parser.add_argument("--model", type=str, default="best_model.npy", help="Percorso del file best_model.npy")
    parser.add_argument("--duration", type=float, default=25.0, help="Durata massima del rollout (secondi)")
    parser.add_argument("--seed", type=int, default=None, help="Seed casuale per la posizione del target")
    parser.add_argument("--target", type=float, nargs=3, default=None, metavar=('X', 'Y', 'Z'), help="Target manuale X Y Z")
    parser.add_argument("--obstacle", type=float, nargs=3, default=None, metavar=('X', 'Y', 'Z'), help="Ostacolo manuale X Y Z")
    parser.add_argument("--arena", type=int, default=0, help="0=auto-rileva 1/4 arene, 1..4=forza arena specifica")
    parser.add_argument("--hard", action="store_true", help="Genera scenario difficile (ostacolo bloccante + slalom frontale)")
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        duration=args.duration,
        seed=args.seed,
        target_override=args.target,
        obstacle_override=args.obstacle,
        arena_idx=args.arena,
        hard=args.hard,
    )


if __name__ == '__main__':
    main()

