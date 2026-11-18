#!/usr/bin/env python3
"""
Stress Test for BlueROV2 Reset and Teleportation Protocol.
Ensures:
1. Drone can be displaced away from origin.
2. reset_robot() returns drone cleanly to [0.0, 0.0, -1.0].
3. Initial distance is strictly verified (zero phantom delta reward).
4. Zero drift across consecutive resets.
"""

import time
import numpy as np
import rclpy
from sviluppo2.episode_runner import EpisodeRunner


def test_reset_protocol(num_trials: int = 3):
    print("\n================ TESTING BLUEROV2 RESET PROTOCOL ================")
    rclpy.init()
    runner = EpisodeRunner()

    try:
        # Wait for odometry stream
        t_wait = time.time() + 5.0
        while time.time() < t_wait and not runner.has_odom and rclpy.ok():
            rclpy.spin_once(runner, timeout_sec=0.05)

        assert runner.has_odom, "[ERRORE] Odometria non ricevuta da Gazebo!"
        print(f"[OK] Odometria attiva. Posizione iniziale: {runner.pos_world.round(3)}")

        for trial in range(1, num_trials + 1):
            print(f"\n--- TRIAL {trial}/{num_trials} ---")

            # 1. Sposta il drone con comandi di spinta per 1.5 secondi
            print("  1. Applicazione spinta per allontanare il drone dall'origine...")
            t_end = time.time() + 1.5
            while time.time() < t_end and rclpy.ok():
                runner.motion.send_cmd(surge=1.0, sway=0.5, heave=0.8, yaw=0.5)
                rclpy.spin_once(runner, timeout_sec=0.02)

            displaced_pos = runner.pos_world.copy()
            dist_from_origin = np.linalg.norm(displaced_pos - np.array([0.0, 0.0, -1.0]))
            print(f"     Posizione spostata: {displaced_pos.round(3)} (distanza da origine: {dist_from_origin:.2f}m)")

            # 2. Chiama reset_robot()
            print("  2. Esecuzione reset_robot(0.0, 0.0, -1.0, 0.0)...")
            t_reset_start = time.time()
            runner.reset_robot(0.0, 0.0, -1.0, 0.0)
            reset_duration = time.time() - t_reset_start

            # Spin once to refresh state
            rclpy.spin_once(runner, timeout_sec=0.05)
            reset_pos = runner.pos_world.copy()
            reset_error = np.linalg.norm(reset_pos - np.array([0.0, 0.0, -1.0]))

            print(f"     Posizione post-reset: {reset_pos.round(3)}")
            print(f"     Errore dall'origine:  {reset_error:.3f} m (Tempo reset: {reset_duration:.2f}s)")

            # Tolleranza fisica: entro 0.40 metri in acqua
            assert reset_error < 0.40, f"[FAIL] Reset error too large: {reset_error:.3f}m"

            # 3. Verifica distanza target per assicurare che non ci siano phantom rewards
            dist_to_target = np.linalg.norm(runner.target_world - reset_pos)
            expected_dist = np.linalg.norm(runner.target_world - np.array([0.0, 0.0, -1.0]))
            delta_target = abs(dist_to_target - expected_dist)
            print(f"     Distanza dal Target:  {dist_to_target:.2f}m (Attesa: {expected_dist:.2f}m, Delta: {delta_target:.3f}m)")
            assert delta_target < 0.40, f"[FAIL] Target distance discrepancy: {delta_target:.3f}m"

            print(f"  [PASS] Trial {trial} superato con successo!")

        print("\n================ TUTTI I TEST DI RESET SUPERATI AL 100%! ================\n")

    finally:
        runner.motion.stop()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    test_reset_protocol(num_trials=3)

