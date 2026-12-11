# Guida al Deployment Leggero (`RealEpisodeRunner`)

Questa configurazione permette di eseguire il controllore neurale addestrato (`best_model.npy`, `2.724` parametri) su un **BlueROV2 reale** o su un simulatore ROS 2 esterno usando solo `Dockerfile.deploy` (`ros:humble-ros-base` + `numpy`, **senza Gazebo, X11, OpenCV, Matplotlib o codice di training**).

---

## 1. Build dell'immagine leggera
```bash
docker compose -f docker-compose.deploy.yml build controller
```

## 2. Esecuzione su ROV reale (o sorgente ROS 2 esterna)
Il nodo si aspetta:
- Odometria: `/<namespace>/odom` (`nav_msgs/Odometry`, default `/bluerov2/odom`)
- Sensore ostacoli: topic `LaserScan` (nell'esempio `/bluerov2/sonar`) oppure il tuo sensore custom tramite sottoclasse di `RealEpisodeRunner`
- Attuazione in uscita: `/<namespace>/wrench` (`geometry_msgs/Wrench`)

**Avvio con l'esempio Ping360 (`LaserScan`):**
```bash
docker compose -f docker-compose.deploy.yml run --rm controller \
  python3 examples/bluerov2_sonar_example.py \
  --model best_model.npy \
  --sonar-topic /bluerov2/sonar \
  --target 3.5 1.5 -1.5 \
  --extrude-3d \
  --real-hardware
```

**Avvio con il tuo sensore custom:**
1. Copia `examples/custom_sensor_template.py` (es. in `examples/my_sensor.py`) e implementa `get_point_cloud() -> np.ndarray (K, 3)` nel frame `base_link` (`+X` avanti, `+Y` sinistra, `+Z` alto).
2. Lancialo nel container leggero:
```bash
docker compose -f docker-compose.deploy.yml run --rm controller \
  python3 examples/my_sensor.py --model best_model.npy --target 3.5 1.5 -1.5
```

---

## 3. Prova rapida in Gazebo GUI con sensore reale + `--map`
Se vuoi testare `bluerov2_sonar_example.py` in simulazione con il sonar Ping360 (`gpu_ray`) e una mappa JSON personalizzata, avvia `simulation_gui` dal `docker-compose.yml` principale:

1. Avvia la GUI con sensori attivi:
```bash
docker compose up -d simulation_gui
```
2. Esegui l'esempio su una mappa (ricorda di avviare `open_ocean.launch.py` con `num_pillars:=16` se la mappa ha più di `6` pilastri!):
```bash
docker exec -it bluerov2_sim_gui bash -c \
  'source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash && \
   PYTHONPATH=/ros2_ws/src/sviluppo2:$PYTHONPATH \
   python3 examples/bluerov2_sonar_example.py --model best_model.npy --map maps/percorso_3d_misto.json --extrude-3d --save-csv eval_trajectory.csv'
```
*(Per usare invece il container `controller` leggero contro Gazebo GUI già acceso, lancia `docker compose -f docker-compose.deploy.yml run --rm controller python3 examples/bluerov2_sonar_example.py --model best_model.npy --target 3.5 1.5 -1.5 --extrude-3d --no-reset`.)*
