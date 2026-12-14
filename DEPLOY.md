# Lightweight Deployment Guide (`RealEpisodeRunner`)

This setup runs the trained neural controller (`best_model.npy`, `2,724` parameters) on a **physical BlueROV2** or an external ROS 2 simulator using only `Dockerfile.deploy` (`ros:humble-ros-base` + `numpy`, **`1.13 GB`**, **zero Gazebo, X11, OpenCV, Matplotlib, or training code**, native `amd64` and `arm64`).

---

## 1. Build the Lightweight Image
```bash
docker compose -f docker-compose.deploy.yml build controller
```

## 2. Run on a Real BlueROV2 (or External ROS 2 Source)
The controller node expects:
- **Odometry**: `/<namespace>/odom` (`nav_msgs/Odometry`, default `/bluerov2/odom`)
- **Obstacle sensor**: `LaserScan` topic (default `/bluerov2/sonar` in the Ping360 example) or any custom 3D sensor via a `RealEpisodeRunner` subclass
- **Actuation output**: `/<namespace>/wrench` (`geometry_msgs/Wrench`)

**Launch with the built-in Ping360 (`LaserScan`) example:**
```bash
docker compose -f docker-compose.deploy.yml run --rm controller \
  python3 examples/bluerov2_sonar_example.py \
  --model best_model.npy \
  --sonar-topic /bluerov2/sonar \
  --target 3.5 1.5 -1.5 \
  --extrude-3d \
  --real-hardware
```

**Launch with your own custom sensor:**
1. Copy `examples/custom_sensor_template.py` (e.g. to `examples/my_sensor.py`) and implement `get_point_cloud() -> np.ndarray (K, 3)` in the robot's `base_link` frame (`+X` forward, `+Y` left, `+Z` up).
2. Run it inside the lightweight container:
```bash
docker compose -f docker-compose.deploy.yml run --rm controller \
  python3 examples/my_sensor.py --model best_model.npy --target 3.5 1.5 -1.5 --real-hardware
```

---

## 3. Quick Test Against Gazebo GUI with Simulated Ping360 + `--map`
To test `bluerov2_sonar_example.py` in simulation with Gazebo's Ping360 (`gpu_ray`) sonar and a custom JSON pillar map:

1. Start Gazebo GUI with `sensors:=true` and visual pillars enabled:
```bash
docker compose run --rm --name bluerov2_sonar_gui simulation_gui \
  ros2 launch sviluppo2 open_ocean.launch.py \
  gui:=true rtf:=1.0 num_arenas:=1 camera:=false sensors:=true obstacle:=true num_pillars:=30
```
2. Run the Ping360 example on a pillar map (e.g. `maps/long_forest_18m.json`):
```bash
docker exec -it bluerov2_sonar_gui bash -c \
  'source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash && \
   PYTHONPATH=/ros2_ws/src/sviluppo2:$PYTHONPATH \
   python3 examples/bluerov2_sonar_example.py --model best_model.npy --map maps/long_forest_18m.json --max-pillars 30 --extrude-3d --save-csv eval_trajectory.csv'
```
*(Or run the lightweight `controller` container directly against a running Gazebo GUI with `--no-reset`: `docker compose -f docker-compose.deploy.yml run --rm controller python3 examples/bluerov2_sonar_example.py --model best_model.npy --target 3.5 1.5 -1.5 --extrude-3d --no-reset`.)*
