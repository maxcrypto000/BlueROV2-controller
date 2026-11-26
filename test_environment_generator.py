#!/usr/bin/env python3
"""
Test & Live Visualizer for BlueROV2 Multi-Pillar Slalom Environment Scenario Generator.
Tests:
  1. Geometric constraints: Target in 360°, 4 Obstacles in staged slalom corridor.
  2. Safety clearances: Pillars never spawn on top of robot (>0.70m), target (>0.70m), or each other (>0.85m).
  3. Live Gazebo Teleportation: Dynamically moves the 4 Obstacle Pillars in Gazebo Fortress.

Usage:
  python3 test_environment_generator.py --no-live
  python3 test_environment_generator.py --live --interval 3.0 --cycles 10
"""

import argparse
import sys
import time
import numpy as np
from sviluppo2.environment import sample_scenario, sample_epoch_scenarios
from sviluppo2.episode_runner import teleport_target, teleport_obstacles, teleport_bluerov2


def test_geometric_constraints(num_trials: int = 500) -> bool:
    print("\n" + "=" * 70)
    print("      VERIFICA GEOMETRICA GENERATORE SCENARI (3-6 PILASTRI A 360°)")
    print("=" * 70)

    start_pos = np.array([0.0, 0.0, -1.0])

    for i in range(num_trials):
        scen = sample_scenario()

        target = scen['target']
        obstacles = scen['obstacles']
        r_t = scen['r_target']

        assert 3 <= len(obstacles) <= 6, f"Trial {i}: Deve generare tra 3 e 6 pilastri, trovati: {len(obstacles)}"

        # 1. Target distance & depth
        assert 2.99 <= r_t <= 5.01, f"Trial {i}: r_target out of range: {r_t}"
        assert -2.81 <= target[2] <= -0.49, f"Trial {i}: target Z out of range: {target[2]}"

        # 2. Check each pillar clearances
        for idx, obs in enumerate(obstacles):
            d_start = np.linalg.norm(obs[:2] - start_pos[:2])
            d_target = np.linalg.norm(obs[:2] - target[:2])
            assert d_start >= 1.09, f"Trial {i}, Obs {idx}: Troppo vicino alla partenza ({d_start:.2f}m < 1.10m)"
            assert d_target >= 0.99, f"Trial {i}, Obs {idx}: Troppo vicino al target ({d_target:.2f}m < 1.00m)"

        # 3. Check inter-pillar distance (danger-free corridor >= 0.20m -> center dist >= 2.10m)
        for j in range(len(obstacles)):
            for k in range(j + 1, len(obstacles)):
                d_inter = np.linalg.norm(obstacles[j][:2] - obstacles[k][:2])
                assert d_inter >= 2.09, f"Trial {i}: Pilastri {j} e {k} troppo vicini ({d_inter:.2f}m < 2.10m)"

    print(f"[PASS] {num_trials}/{num_trials} scenari casuali rispettano rigorosamente le specifiche:")
    print(f"       - Target: R in [3.0m, 5.0m], Quota Z in [-2.8m, -0.5m] a 360°")
    print(f"       - Numero di ostacoli casuale: N in [3, 6] distribuiti a 360°")
    print(f"       - Clearances garantite: drone >= 1.10m, target >= 1.00m, inter-pilastro >= 2.10m (corridoio danger-free >= 0.20m)")

    # Test CRN determinism
    s1 = sample_epoch_scenarios(epoch=7, num_samples=3, base_seed=42)
    s2 = sample_epoch_scenarios(epoch=7, num_samples=3, base_seed=42)
    for k in range(3):
        assert np.allclose(s1[k]['target'], s2[k]['target']), "CRN target non deterministico"
        assert np.allclose(s1[k]['obstacles'], s2[k]['obstacles']), "CRN ostacoli non deterministico"
    print("[PASS] Determinismo Common Random Numbers (CRN) confermato al 100%")
    print("=" * 70 + "\n")
    return True


def run_live_gazebo_teleport(cycles: int = 10, interval: float = 3.0):
    print("=" * 70)
    print("     TEST LIVE IN GAZEBO — TELETRASPORTO 4 PILASTRI SLALOM")
    print("=" * 70)
    print(f"  * Intervallo di aggiornamento: {interval:.1f} secondi")
    print(f"  * Numero di cicli previsti:    {'Infiniti (Ctrl+C per fermare)' if cycles <= 0 else cycles}")
    print("  * Osserva la simulazione Gazebo Fortress per vedere i 4 pilastri muoversi!")
    print("=" * 70 + "\n")

    # Reset BlueROV2 at origin
    teleport_bluerov2(0.0, 0.0, -1.0, 0.0)

    count = 0
    try:
        while cycles <= 0 or count < cycles:
            count += 1
            scen = sample_scenario()
            target = scen['target']
            obstacles = scen['obstacles']

            print(f"[{count}/{cycles}] Nuova configurazione slalom:")
            print(f"       Target:    [{target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}] (R={scen['r_target']:.2f}m)")
            for idx, obs in enumerate(obstacles):
                print(f"       Pilastro {idx+1}: [{obs[0]:.2f}, {obs[1]:.2f}, {obs[2]:.2f}]")

            teleport_target(target[0], target[1], target[2])
            teleport_obstacles(obstacles)

            print(f"       -> Teletrasporto inviato a Gazebo. Attesa {interval}s...\n")
            time.sleep(interval)

    except KeyboardInterrupt:
        print("\n[INFO] Test live interrotto dall'utente.")

    print("[COMPLETO] Test di teletrasporto concluso.")


def main():
    parser = argparse.ArgumentParser(description="Test per il generatore di scenari multi-ostacolo")
    parser.add_argument("--live", action="store_true", help="Esegue il teletrasporto live in Gazebo")
    parser.add_argument("--no-live", action="store_true", help="Esegue solo i test unitari geometrici matematici")
    parser.add_argument("--interval", type=float, default=3.0, help="Secondi tra un cambio di scenario live")
    parser.add_argument("--cycles", type=int, default=10, help="Numero di cambi di scenario live")
    args = parser.parse_args()

    if args.live:
        run_live_gazebo_teleport(cycles=args.cycles, interval=args.interval)
    else:
        success = test_geometric_constraints(num_trials=500)
        sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
