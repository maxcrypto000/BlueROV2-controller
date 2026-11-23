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
| **Step 4B** | Algoritmo di Evolution Strategy (OpenAI-ES) & Riduzione Snella ($53 \to 32 \to 4$) | ✅ Completato |
| **Step 5** | Automazione Reset Episodi, Container Docker & Gazebo Headless | ✅ Completato |
| **Step 6** | Ambiente Dinamico 360° (3–6 Pilastri Emergenti) + Barriera Superficie | ✅ Completato |
| **Step 7** | Parallelizzazione Multi-Arena ($K=4$ Arene simultanee su branch `multi-arena`) | ✅ Completato |

---

## 8. Evoluzione dell'Ambiente e Mitigazione del *Reward Hacking*

Durante la fase sperimentale su Intel NUC si è passati dall'architettura visiva completa (`820` input) a una **rete neurale snella orientata al Sonar (`53` $\to$ `32` $\to$ `4`, $1.860$ parametri)**, riducendo drasticamente lo spazio di ricerca dell'Evolution Strategy (`pop_size` $= 24 \div 32$, campioni Monte Carlo deterministici tramite *Common Random Numbers*).

### A. Ambiente Multi-Ostacolo a 360° (3–6 Pilastri)
Per evitare scorciatoie esterne osservate con i 4 pilastri in linea ("slalom aggirato dall'esterno"):
- **Campionamento Target**: sfera subacquea a $360^\circ$, distanza radiale $R \in [3.0, 5.0]\text{ m}$, profondità $Z \in [-2.8, -0.5]\text{ m}$.
- **Ostacoli Dinamici**: numero casuale $N \in [3, 6]$ di cilindri ($r = 0.30\text{ m}$) posizionati attorno all'origine entro $0.95 \cdot R_{\text{target}}$.
- **Clearances garantite via Rejection Sampling** ([environment.py](sviluppo2/environment.py)):
  - Distanza dalla partenza: $\ge 0.85\,\text{m}$.
  - Distanza dal target: $\ge 0.80\,\text{m}$.
  - Distanza centro-centro tra pilastri: $\ge 1.60\,\text{m}$ (poiché il BlueROV2 ha larghezza $\approx 0.34\,\text{m}$ e i pilastri raggio $0.30\,\text{m}$, garantisce sempre un **varco navigabile libero $\ge 1.00\,\text{m}$**).
- I pilastri inutilizzati ($6 - N$) vengono teletrasportati negli abissi a $Z = -100\,\text{m}$ per azzerare collisioni e riflessi sonar.

### B. Analisi e Correzione della Fuga in Superficie (*Reward Hacking*)
Dai test su NUC con 3–6 pilastri fitti, l'algoritmo evolutivo aveva scoperto una scappatoia: spingere l'heave al massimo verso l'alto (`+1.0`) per galleggiare a pelo d'acqua ($Z \approx -0.01\,\text{m}$), rendendo cieco il sonar planare sopra i pilastri e accumulando comunque reward di avvicinamento orizzontale senza mai schiantarsi.

Per chiudere definitivamente questa scappatoia e prevenire la cavitazione delle eliche ([episode_runner.py](sviluppo2/episode_runner.py) e [open_ocean.launch.py](launch/open_ocean.launch.py)):
1. **Barriera di Superficie Software**:
   - **Fascia di allerta ($Z > -0.25\,\text{m}$)**: penalità repulsiva quadratica continua (fino a $+15.0$ per step).
   - **Hard Surface Breach ($Z \ge -0.05\,\text{m}$)**: interruzione immediata dell'episodio con penalità di collisione ($-500.0$) e blocco di ogni bonus di arrivo.
2. **Pilastri Emergenti ($+1.0\,\text{m}$ sopra l'acqua)**: altezza dei cilindri aumentata da $4.0\,\text{m}$ a $5.0\,\text{m}$ (centro a $Z = -1.5\,\text{m}$, estensione $Z \in [-4.0, +1.0]\text{ m}$), trasformandoli in barriere fisiche non scavalcabili.
3. **Ribilanciamento del Campo Repulsivo**: con interasse minimo tra pilastri pari a $1.60\,\text{m}$ (punto medio a $0.80\,\text{m}$), `danger_zone_radius` è stato calibrato a **$0.70\,\text{m}$** (creando un corridoio centrale a penalità zero largo $\approx 20\,\text{cm}$) e il guadagno di avvicinamento dinamico (`step_obs_closing`) è stato ridotto da $100.0$ a **$50.0$** per evitare l'effetto di *reward drowning* rispetto al progresso verso il target.

---

## 9. Architettura Parallela Multi-Arena (Branch `multi-arena`)

### A. Motivazione Prestazionale
Nell'addestramento sequenziale su NUC (con `--pop-size 32 --mc-samples 4`, cioè $128$ episodi da $20\text{ s}$ per epoca $= 2.560\text{ s}$ simulati), un singolo rollout per volta rappresentava il principale collo di bottiglia. Inoltre, la telecamera di bordo (`160x100 @ 10 Hz`, `<always_on>1</always_on>`) continuava a essere renderizzata internamente da OGRE2 anche se la rete a `53` ingressi non legge pixel.

### B. Topologia delle 4 Arene e Isolamento dei Namespace
In [open_ocean.launch.py](launch/open_ocean.launch.py) e `get_arena_configs` ([environment.py](sviluppo2/environment.py)):
- **Spaziatura**: $K = 4$ arene disposte lungo l'asse $+X$ ogni **$50.0\text{ m}$** (`[0, 0]`, `[50, 0]`, `[100, 0]`, `[150, 0]`), con piano acqua espanso a $500 \times 500\text{ m}$. Poiché il sonar ha portata massima $20.0\text{ m}$ e il bersaglio è entro $5.0\text{ m}$, le arene sono fisicamente e acusticamente isolate.
- **Namespace e Pilastri**:
  - Modalità `num_arenas:=1` (default, 100% retrocompatibile per `evaluate_model.py` e `simulation_gui`): robot `bluerov2`, pilastri `obstacle_pillar_1..6`.
  - Modalità `num_arenas:=4`: robot `bluerov2_1` ... `bluerov2_4` e 24 pilastri `arena{1..4}_obstacle_pillar_{1..6}`.
- **Override dinamico di `thruster_manager`**: poiché `bluerov2_control/config/thruster_manager.yaml` ha la chiave radice `/bluerov2/thruster_manager` hardcodata, il launch file inietta i parametri espliciti (`control_frame: '{ns}/base_link'`, parametri `tam.*`, `use_sim_time: True`) dentro ogni gruppo namespace `bluerov2_{i}`.

### C. Coordinamento Batch su Nodo Unico e Gestione Telecamera
- **`MultiArenaRunner`** ([multi_arena_runner.py](sviluppo2/multi_arena_runner.py)): un **singolo nodo ROS 2** (`use_sim_time=True`) gestisce `K` `ArenaSlot` indipendenti. Ogni slot sottrae automaticamente l'offset della propria arena dalle coordinate `/odom` globali, lavorando in un sistema di riferimento locale centrato in `[0, 0, -1]`.
- **Strategia a Doppio Loop** ([evolution.py](sviluppo2/evolution.py)):
  1. *Loop esterno sugli scenari Monte Carlo*: i $24$ pilastri vengono teletrasportati in parallelo (`teleport_models_batch`) **una sola volta per scenario** su tutte le 4 arene.
  2. *Loop interno a batch di 4 candidati*: ad ogni tick a $10\text{ Hz}$ sincronizzato sul `/clock` condiviso, il nodo legge i sensori e calcola le azioni per tutti i 4 robot in parallelo. I robot che terminano anticipatamente (target raggiunto, collisione o *surface breach*) azzerano i motori e attendono la chiusura del batch (chiusura immediata quando tutti e 4 hanno finito).
- **Fotocamera Modulare (pronta per la futura visione)**:
  - Nel [Dockerfile](Dockerfile) una patch `sed` mirata imposta `<always_on>0</always_on>` **esclusivamente** sul blocco `<sensor name="camera">` di `sensors.xacro` (lasciando intatti IMU e sonar).
  - In [docker-compose.yml](docker-compose.yml): `simulation` avvia `num_arenas:=4 camera:=false` (zero render video sprecati in training sonar) insieme a `evolution` con `--num-arenas 4`; `simulation_gui` mantiene `num_arenas:=1 camera:=true` così la telecamera resta immediatamente utilizzabile per debug visivo e futuri addestramenti multimodali (`820` input).

### D. Comandi Operativi sul NUC (Branch `multi-arena`)
1. Alla prima esecuzione (per applicare la patch `<always_on>0</always_on>` della telecamera nell'immagine):
   ```bash
   docker compose build
   ```
2. Avvio addestramento parallelo a 4 arene:
   ```bash
   docker compose down
   docker compose up -d simulation
   docker compose up evolution
   ```
3. Valutazione modello addestrato (da eseguire in single-arena con `evaluate` o dopo aver avviato con `num_arenas:=1`, oppure caricando `best_model.npy` sul branch `main`):
   ```bash
   docker compose run --rm evaluate
   ```
