# Diario di Bordo — Progetto BlueROV2 Autonomo

> **Progetto**: Controllo Autonomo e Obstacle Avoidance per Drone Sottomarino BlueROV2  
> **Tecnologie**: ROS 2 Humble, Gazebo Fortress (Ignition), Python (`rclpy`, `numpy`, `OpenCV`), Evolution Strategy (OpenAI-ES)  
> **Workspace**: `C:\Users\maxbu\Desktop\uni\Tirocinio\sviluppo2` (symlinked in `~/ros2_ws/src/sviluppo2`)

---

## 1. Genesi del Progetto e Cambio di Paradigma

Il progetto nasce come evoluzione del precedente controllore (`controllore2`), originariamente basato su un modello fisico matematico isolato in C con standard FMI 2.0 (FMU).

### Il Salto a Gazebo & ROS 2
Per rendere il sistema realistico e aderente agli standard della moderna robotica marina, è stato adottato il modello digitale del **Blue Robotics BlueROV2** (manutenuto dall'École Centrale de Nantes), integrato con:
- Idrodinamica sottomarina completa (matrice di massa aggiunta, attrito viscoso lineare/quadratico, spinta idrostatica di galleggiamento).
- Ambiente fisico 3D simulato con gravità e densità dell'acqua.
- Percezione multimodale reale (sensore acustico Sonar + Fotocamera frontale RGB).

---

## 2. Configurazione dell'Ambiente di Sviluppo

Per garantire massime prestazioni grafiche e computazionali senza la latenza delle macchine virtuali tradizionali:

1. **WSL 2 con Ubuntu 22.04 LTS**: Ambiente Linux ad alte prestazioni integrato nativamente in Windows.
2. **Accelerazione Hardware WSLg**: Verificata con `glxgears` per il pass-through diretto della scheda video host nelle finestre 3D di Gazebo e RViz.
3. **ROS 2 Humble Hawksbill (Desktop)**: Installato con strumenti `colcon`, `rosdep` e librerie di computer vision (`ros-humble-cv-bridge`, `python3-opencv`).
4. **Gazebo Fortress (Ignition)**: Installato con bridge ROS (`ros_gz_bridge`).
   - *Risoluzione crash grafico WSL2*: Risolta l'eccezione `Ogre::UnimplementedException in GL3PlusTextureGpu::copyTo` forzando il rendering engine stabile:
     ```bash
     export IGN_RENDERING_ENGINE=ogre
     ```
5. **Workflow Ibrido Windows/WSL**: I file sorgente risiedono su Windows in `C:\Users\maxbu\Desktop\uni\Tirocinio\sviluppo2` e sono collegati simbolicamente a `~/ros2_ws/src/sviluppo2` per modifiche istantanee da editor Windows.

---

## 3. Caratterizzazione dei Sensori e Percezione Multimodale

Dall'ispezione dei topic e dei file di descrizione cinematica (`sensors.xacro`) del BlueROV2:

### A. Sonar Ping360 (`/bluerov2/sonar`)
- **Geometria**: Montato sulla prua superiore del drone (`z = +0.118 m` rispetto al baricentro).
- **Piano di Scansione**: Giace sul **piano orizzontale $XY$ locale** del robot (solidale al drone, segue roll/pitch/yaw).
- **Apertura**: Ventaglio a $360^\circ$ ($0.0 \to 2\pi$ rad in senso antiorario a partire dalla prua) con spessore verticale di $\pm 5.7^\circ$.
- **Risoluzione nativa Gazebo**: 360 raggi (1 per grado), portata massima $20.0\text{ m}$.
- **Pre-elaborazione per la Rete Neurale**:
  - Pulizia dei valori `inf` e `nan` $\to$ spazio libero normalizzato a `1.0`.
  - Soglia critica di collisione impostata a **$< 0.4\text{ m}$**.
  - **Min-Pooling a 45 raggi**: Raggruppamento di 8 raggi per settore prendendo il minimo, per un'obstacle avoidance conservativa ed efficiente.

### B. Fotocamera Frontale (`/bluerov2/image`)
- **Specifiche native**: Risoluzione $640 \times 400$, 3 canali colore RGB ($768.000$ valori per frame).
- **Compressione Spaziale**: Conversione in scala di grigi (`mono8`) e ridimensionamento con interpolazione ad area (`cv2.INTER_AREA`) a **$16 \times 16$ pixel** ($256$ valori normalizzati in $[0.0, 1.0]$).
- **Sliding Window Temporale (Frame Stacking)**:
  - Buffer circolare `deque(maxlen=3)` degli ultimi 3 fotogrammi consecutivi: $[t-2, t-1, t]$.
  - Fornisce alla rete la percezione del **flusso ottico (velocità relativa ed espansione ostacoli)** senza richiedere reti ricorrenti (LSTM).
  - Vettore visivo totale: $3 \times 256 = \mathbf{768\text{ float}}$.

---

## 4. Attuazione e Controllo del Moto (Step 3)

### La Geometria delle 6 Eliche e il Ruolo di `thruster_manager`
Il BlueROV2 monta 4 eliche orizzontali a $45^\circ$ e 2 eliche verticali. Invece di far apprendere alla rete la complessa matrice geometrica delle 6 eliche:
1. La rete produce **4 comandi ad alto livello** in $[-1.0, +1.0]$: Surge (avanti/dietro), Sway (destra/sinistra), Heave (salita/discesa), Yaw (rotazione).
2. Il modulo **`motion_controller.py`** converte questi comandi in un messaggio fisico **`Wrench`** (forze in Newton e coppie in $\text{N}\cdot\text{m}$) inviato a `/bluerov2/wrench`:
   - $F_x = u_{\text{surge}} \times 25\text{ N}$
   - $F_y = u_{\text{sway}} \times 25\text{ N}$
   - $F_z = u_{\text{heave}} \times 25\text{ N}$
   - $\tau_z = u_{\text{yaw}} \times 10\text{ N}\cdot\text{m}$
3. Il nodo C++ **`thruster_manager_node`** (basato su Eigen) calcola la cinematica inversa e ripartisce le spinte esatte su ciascuna delle 6 eliche del simulatore.

---

## 5. Il Cervello: Rete Neurale MLP (Step 4A)

### Perché solo NumPy (Senza PyTorch)
L'Evolution Strategy non fa uso di backpropagation (nessun calcolo di gradienti matematici $\nabla L$). Usare PyTorch aggiungerebbe solo overhead e grafi di calcolo inutili. **NumPy** lavora direttamente con librerie SIMD C a basso livello:
- Forward pass in **$20.92$ microsecondi** (>47.000 inferenze al secondo su CPU).
- Il "Cromosoma" è un semplice array 1D di float manipolabile istantaneamente.

### Topologia e Xavier Initialization
```text
[ INPUT: 820 ]  --->  [ HIDDEN: 64 (tanh) ]  --->  [ OUTPUT: 4 (tanh) ]
```
- **820 Input**: 45 Sonar + 768 Visione (3 frame) + 3 Target $(\Delta x, \Delta y, \Delta z)$ + 4 Dinamica IMU.
- **52.804 Parametri**: $W_1$ ($820 \times 64 = 52.480$) + $b_1$ ($64$) + $W_2$ ($64 \times 4 = 256$) + $b_2$ ($4$).
- **Inizializzazione Xavier / Glorot**: $\text{limit} = \sqrt{6 / (fan\_in + fan\_out)}$. Evita la saturazione immediata della $\tanh$ con 820 ingressi.
- **Metodi di Serializzazione**: `get_weights_flat()`, `set_weights_flat()`, `save()` e `load()` per la persistenza su file binari `.npy`.

---

## 6. Struttura del Software e Suite di Test Automatizzati

### Albero del Progetto `sviluppo2`:
```text
sviluppo2/
├── package.xml             # Manifesto ROS 2 (dipendenze: rclpy, sensor_msgs, geometry_msgs, cv_bridge)
├── setup.py                # Configurazione setuptools ed entry points dei nodi
├── setup.cfg               # Destinazione script in lib/sviluppo2
├── resource/sviluppo2      # Marcatore indice ament_index
├── diario_di_bordo.md      # Questo logbook completo
├── test_sensors.py         # Test automatico pipeline sensoriale (Sonar + Camera)
├── test_motion.py          # Test automatico modulo di comando e clamping Wrench
├── test_neural_network.py  # Test automatico MLP (dimensioni, Xavier, flattening, benchmark)
├── test_episode_runner.py  # Test automatico loop di episodio e osservazione a 820 dimensioni
└── sviluppo2/
    ├── __init__.py
    ├── test_node.py        # Nodo Hello World di verifica ambiente
    ├── sensor_node.py      # Nodo multimodale (Sonar min-pooling 45 + Visione 3-frame 768)
    ├── motion_controller.py# Nodo di comando 4-DOF Wrench verso thruster_manager
    ├── neural_network.py   # Classe MLP con inferenza e manipolazione genoma NumPy
    └── episode_runner.py   # Runner di episodio a ciclo chiuso (820 input -> 4 output a 10 Hz)
```

### Sintesi dei Collaudi Eseguiti (Tutti Superati al 100%):
1. **`test_node`**: Verifica bootstrapping ROS 2 e symlink WSL2.
2. **`sensor_node` (Live Gazebo)**: Rilevato cilindro a $10^\circ$ di prua a $2.73\text{ m}$ con `Min Norm: 0.14` e soglia `COLLISION!` su $0.4\text{ m}$.
3. **`test_sensors.py`**: Validata compressione video ($640 \times 400 \times 3 \to 16 \times 16 \times 3 = 768$), pooling sonar ($360 \to 45$) e fusione parziale a **813 dimensioni**.
4. **`test_motion.py`**: Verificata saturazione di sicurezza su valori fuori scala (clamping $[-1, 1]$) e scalatura in Newton su `/bluerov2/wrench`.
5. **`test_neural_network.py`**: Verificata precisione del flattening/unflattening dei $52.804$ pesi, serializzazione su file e benchmark di latenza di **$20.92\ \mu\text{s}$**.

---

## 7. Tabella di Marcia (Roadmap)

| Fase | Descrizione | Stato |
| :--- | :--- | :---: |
| **Step 1** | Struttura pacchetto ROS 2 Python (`ament_python`) | ✅ Completato |
| **Step 2** | Pipeline sensoriale (Sonar 360° + Visione Sliding Window) | ✅ Completato |
| **Step 3** | Interfaccia comandi moto (Wrench 4-DOF $\to$ `thruster_manager`) | ✅ Completato |
| **Step 4A** | Rete Neurale MLP ($820 \to 64 \to 4$) in NumPy puro | ✅ Completato |
| **Step 4B** | Algoritmo di Evolution Strategy (OpenAI-ES) | 🔄 In partenza |
| **Step 5** | Automazione Reset Episodi e Gazebo Headless | ⏳ Pianificato |
| **Step 6** | Loop di Addestramento e Validazione Finale 3D | ⏳ Pianificato |
