#!/usr/bin/env python3
"""
Visual Evaluation of Trained BlueROV2 Policy in Gazebo 3D.
Loads 'best_model.npy' and executes a closed-loop rollout towards target [3.5, 1.5, -1.5].
"""

import argparse
import os
import sys
import time
from typing import Any, Dict, Optional
import numpy as np
import rclpy
from sviluppo2.environment import get_arena_configs, load_map_file, sample_scenario
from sviluppo2.episode_runner import EpisodeRunner
from sviluppo2.neural_network import load_policy_weights
from sviluppo2.real_runner import save_trajectory_csv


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


def evaluate(
    model_path: str = "best_model.npy",
    duration: float = 25.0,
    seed: Optional[int] = None,
    target_override: Optional[np.ndarray] = None,
    obstacle_override: Optional[np.ndarray] = None,
    arena_idx: int = 0,
    hard: bool = False,
    map_path: Optional[str] = None,
    max_pillars: int = 6,
    obstacles_3d: bool = False,
    gimbal_sonar: bool = False,
    gimbal_nod_deg: float = 35.0,
    gimbal_nod_freq: float = 0.5,
    gimbal_memory_sec: float = 3.5,
    gimbal_warmup_sec: float = 2.0,
):
    if not os.path.exists(model_path):
        if os.path.exists("/tmp/es_checkpoint_latest.npy"):
            print(f"[INFO] '{model_path}' non trovato nella directory corrente, uso fallback: /tmp/es_checkpoint_latest.npy")
            model_path = "/tmp/es_checkpoint_latest.npy"
        else:
            print(f"[ERRORE] File modello non trovato: {model_path}")
            sys.exit(1)

    print(f"\n[MODEL] Caricamento pesi da: {model_path}")
    weights, weight_info = load_policy_weights(model_path, return_info=True)
    print(f"        {weight_info}: {weights.shape[0]:,} parametri\n")

    try:
        custom_map = load_map_file(map_path) if map_path else None
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERRORE] {exc}")
        sys.exit(1)
    if custom_map is not None and custom_map['duration'] is not None and duration == 25.0:
        duration = custom_map['duration']

    rclpy.init()
    arena_cfg = resolve_arena_config(arena_idx)
    input_size, hidden_size = 80, 32
    teleport_obs = (arena_cfg['namespace'] == 'bluerov2')
    effective_max_pillars = max(int(max_pillars), len(custom_map['obstacles']) if custom_map is not None else 6)
    percep_label = (
        f"2-DOF Gimbal (+/-{gimbal_nod_deg:.0f}deg@{gimbal_nod_freq:.2f}Hz, "
        f"mem={gimbal_memory_sec:.1f}s, warm={gimbal_warmup_sec:.1f}s)"
        if gimbal_sonar
        else f"3D Synthetic ({input_size} in)"
    )
    print(
        f"[ARENA] Modalità rilevata: namespace='{arena_cfg['namespace']}', "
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
        max_pillars=effective_max_pillars,
        gimbal_sonar=gimbal_sonar,
        gimbal_nod_deg=gimbal_nod_deg,
        gimbal_nod_freq=gimbal_nod_freq,
        gimbal_memory_sec=gimbal_memory_sec,
        gimbal_warmup_sec=gimbal_warmup_sec,
    )

    if weights.shape[0] != runner.nn.total_params:
        print(f"[ERRORE] Il file '{model_path}' contiene {weights.shape[0]:,} pesi, mentre la rete snella ne richiede {runner.nn.total_params}.")
        print("         Avvia prima il nuovo addestramento con: ros2 run sviluppo2 evolution --epochs 15 --pop-size 10\n")
        runner.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    # Determine coordinates of obstacles and target
    boxes = np.empty((0, 7), dtype=np.float64)
    box_types = []
    floor_z = None
    if custom_map is not None:
        target = np.asarray(target_override, dtype=np.float64) if target_override is not None else custom_map['target']
        obstacles = (
            np.asarray(obstacle_override, dtype=np.float64).reshape(-1, 3)
            if obstacle_override is not None
            else custom_map['obstacles']
        )
        boxes = custom_map.get('boxes', np.empty((0, 7), dtype=np.float64))
        box_types = custom_map.get('box_types', [])
        floor_z = custom_map.get('floor_z', None)
        target_info = f"Mappa '{custom_map['name']}' [{target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}]"
        obs_info = f"{len(obstacles)} Pilastri + {len(boxes)} Box 3D da mappa '{custom_map['name']}'"
    elif target_override is not None:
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
        scen = sample_scenario(seed=actual_seed, hard=hard, enable_3d_obstacles=obstacles_3d)
        target = scen['target']
        boxes = scen.get('boxes', np.empty((0, 7), dtype=np.float64))
        box_types = scen.get('box_types', [])
        floor_z = scen.get('floor_z', None)
        target_info = f"Casuale [{target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}] (Seed: {actual_seed})"
        if obstacle_override is not None:
            obs_in = np.asarray(obstacle_override, dtype=np.float64)
            obstacles = obs_in if obs_in.ndim == 2 else np.array([obs_in])
            obs_info = f"Manuale ({len(obstacles)} ostacoli)"
        else:
            obstacles = scen['obstacles']
            obs_lines = [f"#{i+1}: [{o[0]:.2f}, {o[1]:.2f}, {o[2]:.2f}]" for i, o in enumerate(obstacles)]
            mode_tag = "[HARD 3D]" if (scen.get('hard', False) and obstacles_3d) else (
                "[STD 3D]" if obstacles_3d else ("[HARD Bloccante+Slalom]" if scen.get('hard', False) else "a 360°")
            )
            box_summary = f" + {len(boxes)} Box3D ({', '.join(box_types)})" if len(boxes) > 0 else ""
            obs_info = f"{len(obstacles)} Pilastri{box_summary} {mode_tag}: " + ", ".join(obs_lines)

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
            box_obstacles=boxes,
            box_types=box_types,
            floor_z=floor_z,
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
            csv_path = "eval_trajectory.csv"
            save_trajectory_csv(
                csv_path,
                res['trajectory'],
                res['commands'],
                target,
                obstacles=obstacles,
                boxes=boxes,
                box_types=box_types,
                floor_z=floor_z,
                scene_3d_path="eval_scene_3d.json",
            )
            print(f"[TRAJECTORY] Dati di volo salvati in: {csv_path} ({len(res['trajectory'])} step)")
            print(f"[VISUALIZE]  Per visualizzare il grafico 3D: python3 visualize_trajectory.py\n")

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
    parser.add_argument(
        "--obstacle",
        type=float,
        nargs=3,
        action="append",
        default=None,
        metavar=('X', 'Y', 'Z'),
        help="Ostacolo manuale X Y Z (ripetibile piu' volte: --obstacle x1 y1 z1 --obstacle x2 y2 z2)",
    )
    parser.add_argument("--map", type=str, default=None, help="File JSON con mappa personalizzata (target, obstacles, duration opzionale)")
    parser.add_argument("--max-pillars", type=int, default=6, help="Numero massimo di pilastri visivi spawnati in Gazebo (default 6)")
    parser.add_argument("--arena", type=int, default=0, help="0=auto-rileva 1/4 arene, 1..4=forza arena specifica")
    parser.add_argument("--hard", action="store_true", help="Genera scenario difficile (ostacolo bloccante + slalom frontale)")
    parser.add_argument("--obstacles-3d", action="store_true", help="Abilita ostacoli 3D unificati (pilastri + barre/overhang/sill + fondale -3.5m)")
    parser.add_argument("--gimbal-sonar", action="store_true", help="Valuta con simulatore gimbal 2-DOF a 5 Hz + finestra mobile")
    parser.add_argument("--gimbal-nod-deg", type=float, default=35.0, help="Ampiezza tilt/roll gimbal sintetico in gradi (default 35.0)")
    parser.add_argument("--gimbal-nod-freq", type=float, default=0.5, help="Frequenza precessione gimbal in Hz (default 0.5)")
    parser.add_argument("--gimbal-memory-sec", type=float, default=3.5, help="Finestra memoria point cloud in secondi (default 3.5)")
    parser.add_argument("--gimbal-warmup-sec", type=float, default=2.0, help="Secondi di warmup iniziale sul posto (default 2.0)")
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        duration=args.duration,
        seed=args.seed,
        target_override=args.target,
        obstacle_override=args.obstacle,
        arena_idx=args.arena,
        hard=args.hard,
        map_path=args.map,
        max_pillars=args.max_pillars,
        obstacles_3d=args.obstacles_3d,
        gimbal_sonar=bool(args.gimbal_sonar),
        gimbal_nod_deg=float(args.gimbal_nod_deg),
        gimbal_nod_freq=float(args.gimbal_nod_freq),
        gimbal_memory_sec=float(args.gimbal_memory_sec),
        gimbal_warmup_sec=float(args.gimbal_warmup_sec),
    )


if __name__ == '__main__':
    main()

