#!/usr/bin/env python3
"""
Visual Evaluation of Trained BlueROV2 Policy in Gazebo 3D.
Loads 'best_model.npy' and executes a closed-loop rollout towards target [3.5, 1.5, -1.5].
"""

import argparse
import json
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
    """Returns the standard 3D synthetic policy topology (80 -> 32 -> 4, 2,724 params)."""
    return 80, 32, True


def load_custom_map(map_path: str) -> Dict[str, Any]:
    """
    Loads a custom JSON scenario map with keys:
      - 'target': [x, y, z]
      - 'obstacles': [[x, y, z], ...]  (z defaults to -1.5 if only [x, y] is provided)
      - 'duration' (optional): max rollout duration in seconds
    """
    if not os.path.exists(map_path):
        print(f"[ERRORE] File mappa non trovato: {map_path}")
        sys.exit(1)
    with open(map_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if 'target' not in data or 'obstacles' not in data:
        print(f"[ERRORE] La mappa '{map_path}' deve contenere le chiavi 'target' e 'obstacles'.")
        sys.exit(1)

    target = np.asarray(data['target'], dtype=np.float64).reshape(3)
    raw_obs = data['obstacles']
    obs_rows = []
    for item in raw_obs:
        if len(item) == 2:
            obs_rows.append([float(item[0]), float(item[1]), -1.5])
        elif len(item) >= 3:
            obs_rows.append([float(item[0]), float(item[1]), float(item[2])])
    obstacles = np.asarray(obs_rows, dtype=np.float64) if obs_rows else np.empty((0, 3), dtype=np.float64)
    return {
        'name': str(data.get('name', os.path.basename(map_path))),
        'target': target,
        'obstacles': obstacles,
        'boxes': np.asarray(data['boxes'], dtype=np.float64).reshape(-1, 7) if data.get('boxes') else np.empty((0, 7), dtype=np.float64),
        'box_types': list(data.get('box_types', [])),
        'floor_z': float(data['floor_z']) if data.get('floor_z') is not None else None,
        'duration': float(data['duration']) if 'duration' in data else None,
    }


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

    custom_map = load_custom_map(map_path) if map_path else None
    if custom_map is not None and custom_map['duration'] is not None and duration == 25.0:
        duration = custom_map['duration']

    rclpy.init()
    arena_cfg = resolve_arena_config(arena_idx)
    input_size, hidden_size, _ = resolve_model_architecture(int(weights.shape[0]))
    teleport_obs = (arena_cfg['namespace'] == 'bluerov2')
    effective_max_pillars = max(int(max_pillars), len(custom_map['obstacles']) if custom_map is not None else 6)
    print(
        f"[ARENA] Modalità rilevata: namespace='{arena_cfg['namespace']}', "
        f"prefix='{arena_cfg['pillar_prefix']}', origin={arena_cfg['origin']} | "
        f"Percezione: 3D Synthetic ({input_size} in)"
    )
    runner = EpisodeRunner(
        input_size=input_size,
        hidden_size=hidden_size,
        namespace=arena_cfg['namespace'],
        arena_origin=arena_cfg['origin'],
        pillar_prefix=arena_cfg['pillar_prefix'],
        teleport_gazebo_obstacles=teleport_obs,
        max_pillars=effective_max_pillars,
    )

    if weights.shape[0] != runner.nn.total_params:
        print(f"[ERRORE] Il file '{model_path}' contiene {weights.shape[0]:,} pesi, mentre la rete snella ne richiede {runner.nn.total_params}.")
        print("         Avvia prima il nuovo addestramento con: ros2 run sviluppo2 evolution --epochs 15 --pop-size 10\n")
        runner.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    # Determina coordinate del target e degli ostacoli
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
            traj = res['trajectory']
            cmds = res['commands']
            target_cols = np.tile(target, (len(traj), 1))

            # Matrice pilastri (almeno 6 colonne per retrocompatibilita', espandibile a N pilastri)
            n_obs_slots = max(6, len(obstacles))
            padded_obs = np.full((n_obs_slots, 3), -100.0, dtype=np.float64)
            if len(obstacles) > 0:
                padded_obs[:len(obstacles)] = obstacles
            obs_cols = np.tile(padded_obs.flatten(), (len(traj), 1))
            legacy_obs = np.tile(padded_obs[0], (len(traj), 1))

            combined = np.hstack([traj, cmds, target_cols, obs_cols, legacy_obs])
            csv_path = "eval_trajectory.csv"
            obs_hdr = ",".join(f"obs{i}_x,obs{i}_y,obs{i}_z" for i in range(1, n_obs_slots + 1))
            header = f"time,x,y,z,dist,surge,sway,heave,yaw,target_x,target_y,target_z,{obs_hdr},obs_x,obs_y,obs_z"
            np.savetxt(csv_path, combined, delimiter=",", header=header, comments="", fmt="%.4f")
            # Save optional 3D box & seafloor metadata for visualize_trajectory.py
            scene_3d_path = "eval_scene_3d.json"
            if len(boxes) > 0 or floor_z is not None:
                with open(scene_3d_path, 'w', encoding='utf-8') as f3d:
                    json.dump(
                        {'boxes': boxes.tolist(), 'box_types': box_types, 'floor_z': floor_z},
                        f3d,
                        indent=2,
                    )
            elif os.path.exists(scene_3d_path):
                os.remove(scene_3d_path)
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
    )


if __name__ == '__main__':
    main()

