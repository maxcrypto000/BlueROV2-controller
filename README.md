# BlueROV2 3D Autonomous Navigation Controller (`sviluppo2`)

Controllore neurale leggero (`80 -> 32 -> 4`, `2.724` parametri) per la navigazione autonoma e l'evitamento di ostacoli 3D del **BlueROV2** in ROS 2 Humble + Ignition Gazebo Fortress, addestrato con **OpenAI Evolution Strategies (ES)** su una rappresentazione *sensor-agnostic* a point cloud sferica (`3 × 24` celle + cinematica).

## Prestazioni del modello attuale (`best_model.npy`)

Addestrato con curriculum a 2 stadi (`50` epoche 3D da zero + `30` epoche di fine-tuning con Domain Randomization del fondale) e valutato su `N = 800` episodi *out-of-sample*:

| Scenario (`N = 200` ciascuno) | Success Rate | SPL | Surface Breach | Timeout |
| :--- | :---: | :---: | :---: | :---: |
| **Standard 3D** (con fondale `-3.5 m`) | **97.5%** | `0.917` | `0.0%` | `0.0%` |
| **Hard 3D** (con fondale `-3.5 m`) | **92.0%** | `0.819` | `0.0%` | `0.0%` |
| **Standard senza fondale** (`floor = None`) | **99.5%** | `0.821` | `0.0%` | `0.0%` |
| **Hard senza fondale** (`floor = None`) | **97.5%** | `0.663` | `0.0%` | `0.0%` |

---

## Struttura del repository

- `sviluppo2/` — Pacchetto ROS 2 core:
  - `point_cloud.py` — Encoder sferico `3 × 24` (pure NumPy, *sensor-agnostic*) e raycast analitico 3D.
  - `neural_network.py` — MLP feedforward `80 -> 32 -> 4` + caricamento pesi `.npy`.
  - `environment.py` — Generatore di scenari 3D (pilastri, `bar`, `overhang`, `sill`, fondale) e loader mappe JSON.
  - `episode_runner.py` — Runner di simulazione Gazebo + salvataggio traiettorie.
  - `multi_arena_runner.py` — Valutazione parallela su `4` arene Gazebo.
  - `evolution.py` — Addestramento OpenAI-ES (antithetic sampling, z-score shaping, curriculum).
  - `real_runner.py` — Classe base leggera per sensori reali e deployment hardware (zero dipendenze Gazebo).
  - `sensor_node.py`, `motion_controller.py` — Nodi ROS 2 ausiliari.
- `launch/open_ocean.launch.py` — Launch file Gazebo (headless multi-arena o GUI singola).
- `maps/` — Mappe JSON personalizzate (`long_forest_18m.json`, `dense_forest_360.json`, `labirinto_3d.json`, `percorso_3d_misto.json`, `muri_dal_basso.json`).
- `examples/` — Esempi per deployment con sensori reali (`bluerov2_sonar_example.py`, `custom_sensor_template.py`).
- `tests/` — Suite di test automatici offline (`test_regression.py` + `golden_baseline.npz`, `test_obstacles_3d.py`, `test_point_cloud.py`, `test_real_runner.py`).
- Script di valutazione e analisi: `evaluate_model.py`, `benchmark_model.py`, `visualize_trajectory.py`, `plot_training.py`.
- Modelli salvati: `best_model.npy` (modello finale universale 3D), `best_model_stage1_3d.npy` (checkpoint intermedio Stadio 1).

---

## Quickstart (Simulazione, Training, Valutazione, Benchmark)

### 1. Build dell'ambiente completo (ROS 2 + Gazebo Fortress)
```bash
docker compose build
```

### 2. Avvio simulazione headless (`4` arene parallele, `RTF 4.0x`)
```bash
docker compose up -d simulation
```

### 3. Addestramento riproducibile a 2 stadi
- **Stadio 1 (`50` epoche da zero su scenari 3D con fondale `-3.5 m` -> `best_model_stage1_3d.npy`):**
  ```bash
  docker compose up evolution
  ```
- **Stadio 2 (`30` epoche con Domain Randomization del fondale -> `best_model.npy`):**
  ```bash
  docker compose up evolution_3d_universal
  ```
- Grafico curve di apprendimento:
  ```bash
  docker exec bluerov2_sim python3 plot_training.py --csv training_log.csv
  ```

### 4. Valutazione su singolo episodio o mappa personalizzata (anche in GUI)
Con simulazione headless (`bluerov2_sim`) oppure GUI (`docker compose up -d simulation_gui`):
```bash
# Episodio casuale Hard 3D
docker compose run --rm evaluate

# Mappa personalizzata su Gazebo GUI (es. percorso_3d_misto.json)
docker exec -it bluerov2_sim_gui bash -c \
  'source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash && \
   PYTHONPATH=/ros2_ws/src/sviluppo2:$PYTHONPATH \
   python3 evaluate_model.py --model best_model.npy --map maps/percorso_3d_misto.json --arena 1'

# Visualizzazione 3D + grafici della traiettoria salvata
python3 visualize_trajectory.py eval_trajectory.csv
```

### 5. Benchmark statistico multi-episodio
```bash
docker compose run --rm benchmark \
  python3 benchmark_model.py --model best_model.npy -n 200 --obstacles-3d --hard --csv results/bench_hard_3d.csv
```

---

## Deployment leggero su ROV reale / sensori reali

Per eseguire solo il controllore (`RealEpisodeRunner`) senza Gazebo, X11, Matplotlib o codice di training (`Dockerfile.deploy`, ~`1.1 GB`), vedi [DEPLOY.md](DEPLOY.md).

---

## Test automatici offline

Tutti i test core sono offline (non richiedono Gazebo attivo):
```bash
python3 tests/test_regression.py
python3 tests/test_obstacles_3d.py
python3 tests/test_point_cloud.py
python3 tests/test_real_runner.py
```
