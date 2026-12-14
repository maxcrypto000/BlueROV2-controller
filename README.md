# BlueROV2 3D Autonomous Navigation Controller (`sviluppo2`)

A lightweight, **sensor-agnostic** neural controller (`80 -> 32 -> 4` MLP, **2,724 parameters**) for autonomous 3D point-to-point navigation and obstacle avoidance on the **BlueROV2** in **ROS 2 Humble** and **Ignition Gazebo Fortress**, trained end-to-end with **OpenAI Evolution Strategies (ES)**.

---

## Model Performance (`best_model.npy`)

Evaluated across **`N = 800` out-of-sample episodes** (`200` per suite) covering both cluttered 3D environments (vertical pillars + horizontal bars, overhangs, floor sills, and seafloor) and floorless open-ocean pillar fields:

| Benchmark Suite (`N = 200` each) | Success Rate | SPL |
| :--- | :---: | :---: |
| **Standard 3D** (seafloor at `Z = -3.5 m`) | **97.5%** | `0.917` |
| **Hard 3D** (blocker + slalom + 3D boxes, seafloor `-3.5 m`) | **92.0%** | `0.819` |
| **Standard Open Ocean** (`floor_z = None`) | **99.5%** | `0.821` |
| **Hard Open Ocean** (`floor_z = None`) | **97.5%** | `0.663` |

![3D Mixed Obstacle Course Trajectory](assets/trajectory_3d_mixed.png)
*Closed-loop rollout on `maps/percorso_3d_misto.json` (15 mixed obstacles): the BlueROV2 climbs over floor-up sills, weaves between vertical pillars, and dives under the final overhang with zero collisions.*

![3D Universal Benchmark Dashboard](assets/benchmark_3d_universal.png)
*Out-of-sample 3D benchmark summary (`best_model.npy`): success rate, SPL, obstacle clearance, and control smoothness.*

---

## How Training Works

### 1. Sensor-Agnostic 3D Perception & Policy Architecture
Instead of binding the policy to a specific simulated sensor, perception is decoupled into two stages (`sviluppo2/point_cloud.py`, pure NumPy):
1. **3D Point Cloud Input (`base_link` frame)**: during training, a vectorized analytical 3D raycaster (`432` rays with true line-of-sight occlusion) generates obstacle hits in `< 1 ms`; at deployment time, **any real sensor** (3D sonar, depth camera, underwater LiDAR, or extruded 2D sonar) simply provides `(K, 3)` points in `base_link` (`+X` forward, `+Y` left, `+Z` up).
2. **Spherical Proximity Encoder (`3 × 24 = 72` features)**: points are projected into `3` elevation bands (`[-45°, -12°]`, `[-12°, +12°]`, `[+12°, +45°]`) × `24` azimuth sectors (`15°` each). Each cell keeps the closest range `d_min` mapped through a continuous hyperbolic proximity function `1 / (1 + d_min / 1.5)` (permutation-invariant).
3. **Policy MLP (`80 -> 32 -> 4`, `2,724` params)**: concatenates the `72` spherical cells with `8` body-frame navigation features (unit target direction, normalized distance, body linear velocity, yaw rate) and outputs `4` clamped `tanh` commands `[surge, sway, heave, yaw]` at **`10 Hz`**, converted to `/bluerov2/wrench` with buoyancy trim (`-1.1 N`).

### 2. OpenAI Evolution Strategies (ES) in Parallel Gazebo Arenas
- **Parallel Simulation**: `4` spatially separated BlueROV2 arenas run simultaneously in a single headless Ignition Gazebo Fortress world at **`RTF 4.0x`** (`sensors:=false`, `obstacle:=false`), synchronized via `/clock` and reset in milliseconds through `/world/ocean/set_pose` with active counter-thrust braking.
- **Optimization**: each epoch evaluates `64` candidates (`32` antithetic mirrored pairs `theta +/- sigma * eps`) across `8` deterministic **Common Random Numbers (CRN)** Monte Carlo scenarios (`50%` Standard / `50%` Hard), normalizes fitnesses via **Z-score**, and updates the central genome `es.theta` via **SGD**.
- **Fitness Function**: rewards dense progress toward the target (`+150/m`), clean arrival (`+1000` + time bonus), and penalizes obstacle/surface/seafloor proximity, hard collisions (`-500`), thrust energy (`energy_weight = 0.1`), and command jerk (`jerk_weight = 1.5`).
- **Validation Selection**: at the end of every epoch, the unperturbed central policy `es.theta` is evaluated on a fixed `20`-scenario validation set; `best_model.npy` is updated lexicographically by `(ValSuccessRate, ValFitness)`.

### 3. Reproducible 2-Stage Curriculum
Training is split into two stages configured in `docker-compose.yml`:
1. **Stage 1 — `evolution` (`50` epochs from scratch -> `best_model_stage1_3d.npy`)**: learns 3D obstacle avoidance (pillars + `bar`, `overhang`, `sill` OBBs) with a fixed seafloor at `Z = -3.5 m` (`alpha = 0.015`, `sigma = 0.06`).
2. **Stage 2 — `evolution_3d_universal` (`30` epochs fine-tuning -> `best_model.npy`)**: introduces stratified **seafloor Domain Randomization** (`50%` shallow `-3.5 m`, `25%` deep `[-7.5, -4.5] m`, `25%` open ocean `None`, `alpha = 0.010`, `sigma = 0.045`), eliminating Band-0 seafloor shortcut learning while preserving 3D avoidance.

| Stage 1: From Scratch (`50` epochs, fixed seafloor `-3.5 m`) | Stage 2: Seafloor Domain Randomization (`30` epochs fine-tuning) |
| :---: | :---: |
| ![Stage 1 Training Curves](assets/training_stage1_3d.png) | ![Stage 2 Training Curves](assets/training_stage2_universal.png) |

---

## Repository Structure

```text
├── sviluppo2/                     # Core ROS 2 Python package
│   ├── point_cloud.py             # Pure-NumPy 3D raycaster & 3x24 spherical encoder
│   ├── neural_network.py          # 80->32->4 MLP & weight loader
│   ├── environment.py             # 3D scenario generator & JSON map loader
│   ├── episode_runner.py          # Single-arena Gazebo runner (eval/benchmark/GUI)
│   ├── multi_arena_runner.py      # 4-arena parallel Gazebo runner (training/validation)
│   ├── evolution.py               # OpenAI-ES trainer (antithetic SGD + Z-score)
│   ├── real_runner.py             # Sensor-agnostic deployment runner (zero Gazebo deps)
│   ├── sensor_node.py             # Odometry subscriber & 8-dim nav observation
│   └── motion_controller.py       # 4-DOF Wrench publisher with buoyancy trim
├── launch/open_ocean.launch.py    # Gazebo Fortress world & multi-arena/GUI launcher
├── maps/                          # Custom JSON test maps (5 scenarios)
├── examples/                      # Real-sensor examples (Ping360 sonar + custom template)
├── tests/                         # Automated offline test suites (4 suites + golden baseline)
├── assets/                        # Documentation figures (trajectories, benchmark, training curves)
├── evaluate_model.py              # Single-episode / custom-map evaluator
├── benchmark_model.py             # Multi-episode statistical benchmark (CSV + PNG dashboard)
├── visualize_trajectory.py        # 3D trajectory & command plotter from CSV
├── plot_training.py               # Training convergence plotter from training_log.csv
├── Dockerfile / docker-compose.yml              # Full simulation & training environment (~5.9 GB)
└── Dockerfile.deploy / docker-compose.deploy.yml # Lightweight deploy image (1.13 GB, amd64/arm64)
```

---

## 1. Training Guide (Docker, Linux)

### Step 1 — Build the full simulation image
```bash
docker compose build
```

### Step 2 — Start the headless 4-arena Gazebo simulator (`RTF 4.0x`)
```bash
docker compose up -d simulation
```

### Step 3 — Run the 2-stage training pipeline
```bash
# Stage 1: 50 epochs from scratch -> best_model_stage1_3d.npy
docker compose up evolution

# Stage 2: 30 epochs seafloor domain randomization -> best_model.npy
docker compose up evolution_3d_universal
```
*(If a run is interrupted, resume by changing `--checkpoint` in `docker-compose.yml` to `checkpoint_stage1_3d_latest.npy` or `checkpoint_latest.npy`.)*

### Step 4 — Plot training convergence curves
```bash
docker exec bluerov2_sim python3 plot_training.py --csv training_log.csv --out training_curves.png
```

---

## 2. Testing & Evaluation Guide

### A. Headless Mode (Fast `4x` Evaluation & Benchmarks)
With the headless simulator running (`docker compose up -d simulation`):

```bash
# Single Hard 3D episode (generates eval_trajectory.csv + eval_scene_3d.json)
docker compose run --rm evaluate

# Single episode with custom seed or open-ocean mode (omit --obstacles-3d)
docker compose run --rm evaluate \
  python3 evaluate_model.py --model best_model.npy --seed 10042 --hard --arena 1

# Full 200-episode statistical benchmark (Hard 3D, saves CSV + 2x2 PNG dashboard)
docker compose run --rm benchmark \
  python3 benchmark_model.py --model best_model.npy -n 200 --obstacles-3d --hard \
  --csv results/bench_hard_3d.csv --plot results/bench_hard_3d.png

# Full 200-episode benchmark without seafloor (open ocean)
docker compose run --rm benchmark \
  python3 benchmark_model.py --model best_model.npy -n 200 --hard \
  --csv results/bench_hard_open.csv --plot results/bench_hard_open.png
```

### B. Gazebo GUI Mode (Live 3D Visualization)
Stop headless `simulation` first (to avoid ROS topic collisions), then launch the visual GUI (`1` arena, `RTF 1.0x`, `30` visual pillar slots + 3D OBB slots + seafloor):

```bash
docker compose stop simulation
xhost +local:docker   # allow local Docker X11 display access (once per session)
docker compose up -d simulation_gui
```

Run a live episode inside the GUI container:
```bash
docker exec -it bluerov2_sim_gui bash -c '
  source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash &&
  PYTHONPATH=/ros2_ws/src/sviluppo2:$PYTHONPATH \
  python3 evaluate_model.py --model best_model.npy --obstacles-3d --hard --seed 11111
'
```
*(In `docker-compose.yml`, `simulation_gui` automatically forwards `${DISPLAY:-:0}` and `${XAUTHORITY:-${HOME}/.Xauthority}` on any Linux host.)*

### C. Testing on Custom JSON Maps (`maps/`)
Five ready-to-use maps are included in `maps/`:
- `maps/long_forest_18m.json` — 18 m long pillar corridor (open ocean, `floor_z: null`)
- `maps/dense_forest_360.json` — dense pillar forest (open ocean, `floor_z: null`)
- `maps/labirinto_3d.json` — 3D corridor maze with walls, overhangs, and sills (`floor_z: -3.5`)
- `maps/percorso_3d_misto.json` — 15 mixed obstacles (6 pillars + 3 sills + 3 bars + 1 overhang + 2 walls, `floor_z: -3.5`)
- `maps/muri_dal_basso.json` — 3 rows of floor-up sill walls + pillars forcing vertical climb-over maneuvers (`floor_z: -3.5`)

**Run a single custom map in Gazebo GUI:**
```bash
docker exec -it bluerov2_sim_gui bash -c '
  source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash &&
  PYTHONPATH=/ros2_ws/src/sviluppo2:$PYTHONPATH \
  python3 evaluate_model.py --model best_model.npy --map maps/percorso_3d_misto.json --max-pillars 30
'
```

**Run all 5 maps sequentially (works on `bluerov2_sim_gui` or fast `4x` on `bluerov2_sim` with `--arena 1`):**
```bash
docker exec -it bluerov2_sim_gui bash -c '
  source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash &&
  export PYTHONPATH=/ros2_ws/src/sviluppo2:$PYTHONPATH
  for m in maps/*.json; do
    echo "================ TESTING $m ================"
    python3 evaluate_model.py --model best_model.npy --map "$m" --max-pillars 30
  done
'
```

**Plot the saved 3D trajectory (`eval_trajectory.csv` + `eval_scene_3d.json`):**
```bash
python3 visualize_trajectory.py eval_trajectory.csv --out eval_trajectory.png
```

**Custom JSON map schema** (create your own file in `maps/`):
```json
{
  "name": "my_custom_map",
  "target": [10.0, 0.0, -1.5],
  "duration": 45.0,
  "floor_z": -3.5,
  "obstacles": [[2.5, 0.4, -1.5], [5.0, -0.6, -1.5]],
  "boxes": [[3.8, 0.0, -2.825, 0.45, 3.40, 1.95, 0.0]],
  "box_types": ["sill"]
}
```
Supported `box_types` in Gazebo GUI: `bar`, `overhang`, `sill`, `wall` (each box is `[cx, cy, cz, sx, sy, sz, yaw]`). Set `"floor_z": null` for open-ocean runs.

---

## 3. Real Sensors & Hardware Deployment

### A. Lightweight Deployment Image (`1.13 GB`, `amd64` / `arm64`)
For running the controller on a physical **BlueROV2** companion computer (Raspberry Pi 4/5, NVIDIA Jetson) or any external ROS 2 robot without Gazebo, X11, Matplotlib, or training code, use `Dockerfile.deploy` and `docker-compose.deploy.yml` (see also [DEPLOY.md](DEPLOY.md)):

```bash
docker compose -f docker-compose.deploy.yml build controller
```

### B. Connecting Your Own Real Sensor
`sviluppo2/real_runner.py` (`RealEpisodeRunner`) is completely decoupled from Gazebo and synthetic ground truth. It subscribes to `/<namespace>/odom` (`nav_msgs/Odometry`), publishes `/<namespace>/wrench` (`geometry_msgs/Wrench`) at `10 Hz`, and encodes any 3D point cloud automatically.

1. Copy the template:
   ```bash
   cp examples/custom_sensor_template.py examples/my_sensor.py
   ```
2. Subclass `RealEpisodeRunner` and implement `get_point_cloud()` (plus optionally `is_sensor_ready()`):
   ```python
   class MySensorRunner(RealEpisodeRunner):
       def get_point_cloud(self) -> np.ndarray:
           # Return (K, 3) float32 obstacle hits in robot `base_link` frame:
           # +X forward, +Y left, +Z up (in meters).
           # Filter out NaN/Inf, max-range returns, and ROV hull self-reflections.
           return self._latest_points
   ```
3. Launch it in the lightweight container with `--real-hardware` (uses wall-clock time instead of `/clock`):
   ```bash
   docker compose -f docker-compose.deploy.yml run --rm controller \
     python3 examples/my_sensor.py --model best_model.npy --target 3.5 1.5 -1.5 --real-hardware
   ```

### C. Testing with the Built-in BlueROV2 Ping360 Sonar Example
`examples/bluerov2_sonar_example.py` (`BlueROV2SonarRunner`) is a complete working adapter that converts `sensor_msgs/LaserScan` from the BlueROV2 Ping360 sonar (`/bluerov2/sonar`) into `base_link` points (applying the exact URDF mount offset and hull reflection filtering).

**1. Test in Gazebo GUI with the real simulated Ping360 (`gpu_ray`) sensor:**
Launch Gazebo with `sensors:=true` and visual pillars enabled:
```bash
docker compose stop simulation simulation_gui
docker compose run --rm --name bluerov2_sonar_gui simulation_gui \
  ros2 launch sviluppo2 open_ocean.launch.py \
  gui:=true rtf:=1.0 num_arenas:=1 camera:=false sensors:=true obstacle:=true num_pillars:=30
```
In a second terminal, run the sonar controller on a fixed target or a pillar map (`long_forest_18m.json` / `dense_forest_360.json`):
```bash
docker exec -it bluerov2_sonar_gui bash -c '
  source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash &&
  PYTHONPATH=/ros2_ws/src/sviluppo2:$PYTHONPATH \
  python3 examples/bluerov2_sonar_example.py \
    --model best_model.npy \
    --map maps/long_forest_18m.json \
    --max-pillars 30 \
    --extrude-3d \
    --save-csv eval_trajectory.csv
'
```
*(Or run the lightweight `controller` container directly against the running Gazebo GUI with `--no-reset`:)*
```bash
docker compose -f docker-compose.deploy.yml run --rm controller \
  python3 examples/bluerov2_sonar_example.py \
  --model best_model.npy --target 3.5 1.5 -1.5 --extrude-3d --no-reset
```

**2. Run on a real BlueROV2 with Ping360 (`LaserScan`):**
```bash
docker compose -f docker-compose.deploy.yml run --rm controller \
  python3 examples/bluerov2_sonar_example.py \
  --model best_model.npy --sonar-topic /bluerov2/sonar \
  --target 3.5 1.5 -1.5 --extrude-3d --real-hardware
```

> **Note on `--extrude-3d`**: the Ping360 is a **2D planar** sonar. Passing `--extrude-3d` projects planar hits into the upper and lower elevation bands (`±28.5°`) so the 3-band policy treats detected pillars as full-height vertical obstacles. Full 3D avoidance of suspended overhangs/sills requires a true 3D sensor (3D sonar, stereo/depth camera, or underwater LiDAR) via `CustomSensorRunner`.

---

## 4. Automated Offline Test Suite

All `4` core test suites run completely offline (no Gazebo required):
```bash
docker run --rm -v "$(pwd):/ros2_ws/src/sviluppo2" -w /ros2_ws/src/sviluppo2 bluerov2_sviluppo2:latest bash -c '
  source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash &&
  export PYTHONPATH=/ros2_ws/src/sviluppo2:$PYTHONPATH
  python3 tests/test_regression.py
  python3 tests/test_obstacles_3d.py
  python3 tests/test_point_cloud.py
  python3 tests/test_real_runner.py
'
```
