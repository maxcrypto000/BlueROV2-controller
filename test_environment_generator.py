#!/usr/bin/env python3
"""
Test & Live Visualizer for BlueROV2 Environment Scenario Generator.
Tests:
  1. Geometric constraints: Target sampled in 360°, Obstacle strictly inside +-30° cone.
  2. Safety clearances: Obstacle never spawns on top of robot or target.
  3. Live Gazebo Teleportation: Dynamically moves the Obstacle Pillar and Green Target Sphere
     in Gazebo Fortress every N seconds to visually inspect the cone in 3D simulation.

Usage:
  # Run geometric validation tests only:
  python3 test_environment_generator.py --no-live

  # Run live Gazebo visualizer (teleports target and obstacle every 3.0 seconds):
  python3 test_environment_generator.py --live --interval 3.0 --cycles 15
"""

import argparse
import sys
import time
import numpy as np
from sviluppo2.environment import sample_scenario, sample_epoch_scenarios
from sviluppo2.episode_runner import teleport_target, teleport_obstacle, teleport_bluerov2


def test_geometric_constraints(num_trials: int = 500) -> bool:
    print("\n" + "=" * 70)
    print("      VERIFICA GEOMETRICA GENERATORE SCENARI (TARGET + CONO OSTACOLO)")
    print("=" * 70)

    cone_deg = 30.0
    for i in range(num_trials):
        scen = sample_scenario(cone_angle_deg=cone_deg, min_dist=2.5, max_dist=4.5)

        target = scen['target']
        obs = scen['obstacle']
        r_t = scen['r_target']
        r_o = scen['r_obs']
        delta_deg = scen['delta_theta_deg']
        d_start_obs = scen['dist_start_obs']
        d_obs_target = scen['dist_obs_target']

        # 1. Target distance & depth
        assert 2.49 <= r_t <= 4.51, f"Trial {i}: r_target out of range: {r_t}"
        assert -2.81 <= target[2] <= -0.29, f"Trial {i}: target Z out of range: {target[2]}"

        # 2. Obstacle inside +-30 deg cone
        assert abs(delta_deg) <= cone_deg + 1e-4, f"Trial {i}: delta_theta out of cone: {delta_deg}° > {cone_deg}°"

        # 3. Obstacle fractional distance alpha in [0.4, 0.7]
        assert 0.39 <= scen['alpha'] <= 0.71, f"Trial {i}: alpha out of range: {scen['alpha']}"

        # 4. Clearances
        assert d_start_obs >= 0.95, f"Trial {i}: Obstacle too close to start ({d_start_obs:.2f}m < 1.0m)"
        assert d_obs_target >= 0.70, f"Trial {i}: Obstacle too close to target ({d_obs_target:.2f}m < 0.75m)"

    print(f"[PASS] {num_trials}/{num_trials} scenari casuali rispettano rigorosamente le specifiche:")
    print(f"       - Target: R in [2.5m, 4.5m], Quota Z in [-2.8m, -0.3m] a 360°")
    print(f"       - Ostacolo: sempre all'interno del cono di ±{cone_deg}° rispetto al target")
    print(f"       - Distanza ostacolo: 40%-70% del percorso (spazio libero minimo drone: 1.0m, target: 0.75m)")

    # Test CRN determinism
    s1 = sample_epoch_scenarios(epoch=7, num_samples=3, base_seed=42)
    s2 = sample_epoch_scenarios(epoch=7, num_samples=3, base_seed=42)
    for k in range(3):
        assert np.allclose(s1[k]['target'], s2[k]['target']), "CRN target non deterministico"
        assert np.allclose(s1[k]['obstacle'], s2[k]['obstacle']), "CRN ostacolo non deterministico"
    print("[PASS] Determinismo Common Random Numbers (CRN) confermato al 100%")
    print("=" * 70 + "\n")
    return True


def run_live_gazebo_teleport(cycles: int = 10, interval: float = 3.0, cone_deg: float = 30.0):
    print("=" * 70)
    print("     TEST LIVE IN GAZEBO — TELETRASPORTO SCENARI NEL CONO")
    print("=" * 70)
    print(f"  * Intervallo di aggiornamento: {interval:.1f} secondi")
    print(f"  * Numero di cicli previsti:    {'Infiniti (Ctrl+C per fermare)' if cycles <= 0 else cycles}")
    print(f"  * Apertura cono:               ±{cone_deg:.1f}°")
    print("  * Osserva la finestra di Gazebo Fortress per vedere pilastro e sfera muoversi!")
    print("=" * 70 + "\n")

    # Reset BlueROV2 at origin
    teleport_bluerov2(0.0, 0.0, -1.0, 0.0)

    count = 0
    try:
        while cycles <= 0 or count < cycles:
            count += 1
            scen = sample_scenario(cone_angle_deg=cone_deg)
            t = scen['target']
            o = scen['obstacle']

            # Teleport models live in Gazebo
            res_t = teleport_target(t[0], t[1], t[2])
            res_o = teleport_obstacle(o[0], o[1], o[2])
            teleport_bluerov2(0.0, 0.0, -1.0, 0.0)

            status_str = "OK" if (res_t and res_o) else "Gazebo non raggiungibile (avvia prima Gazebo!)"

            print(
                f"[Ciclo {count:02d}] Target=[{t[0]:+5.2f}, {t[1]:+5.2f}, {t[2]:+5.2f}] (Angolo: {scen['theta_target_deg']:+6.1f}°, Dist: {scen['r_target']:.2f}m) | "
                f"Ostacolo=[{o[0]:+5.2f}, {o[1]:+5.2f}] (Offset Cono: {scen['delta_theta_deg']:+5.1f}°, Dist: {scen['r_obs']:.2f}m) | "
                f"Teleport: {status_str}"
            )

            time.sleep(interval)

    except KeyboardInterrupt:
        print("\n[INFO] Test live interrotto dall'utente.")

    # Ripristina posizione standard di default al termine
    teleport_target(3.5, 1.5, -1.5)
    teleport_obstacle(1.8, 0.7, -2.0)
    teleport_bluerov2(0.0, 0.0, -1.0, 0.0)
    print("[INFO] Ripristinata posizione standard [Target=[3.5, 1.5, -1.5], Ostacolo=[1.8, 0.7]].\n")


def main():
    parser = argparse.ArgumentParser(description="Verifica e test live in Gazebo del generatore di ambienti nel cono")
    parser.add_argument("--no-live", action="store_true", help="Esegui solo la validazione geometrica matematica senza Gazebo")
    parser.add_argument("--live", action="store_true", default=True, help="Esegui il teletrasporto live in Gazebo (default)")
    parser.add_argument("--cycles", type=int, default=12, help="Numero di cicli di teletrasporto (0 per infinito)")
    parser.add_argument("--interval", type=float, default=3.0, help="Secondi di attesa tra un teletrasporto e il successivo")
    parser.add_argument("--cone", type=float, default=30.0, help="Apertura del cono in gradi (default: 30.0)")
    args = parser.parse_args()

    # 1. Test geometrico matematico
    test_geometric_constraints(num_trials=500)

    # 2. Test live in Gazebo
    if not args.no_live:
        run_live_gazebo_teleport(cycles=args.cycles, interval=args.interval, cone_deg=args.cone)


if __name__ == '__main__':
    main()

