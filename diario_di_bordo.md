# Diario di Bordo — Progetto BlueROV2 Autonomo

> **Progetto**: Controllo Autonomo e Obstacle Avoidance per Drone Sottomarino BlueROV2  
> **Tecnologie**: ROS 2 Humble, Gazebo Fortress (Ignition), Python (`rclpy`, `numpy`, `OpenCV`), Evolution Strategy (OpenAI-ES)  
> **Workspace**: `C:\Users\maxbu\Desktop\uni\Tirocinio\sviluppo2` (symlinked in `~/ros2_ws/src/sviluppo2`)

---

## 1. Genesi del Progetto e Cambio di Paradigma

Il progetto nasce come evoluzione del precedente controllore (`controllore2`), basato su un modello fisico matematico isolato in C con standard FMI 2.0 (FMU).

### Il Salto a Gazebo & ROS 2
Per rendere il sistema realistico e allineato con gli standard della robotica marina moderna, è stato adottato il modello digitale del **Blue Robotics BlueROV2** (manutenuto dall'École Centrale de Nantes), integrato con:
- Idrodinamica sottomarina completa (matrice di massa aggiunta, attrito viscoso lineare/quadratico, spinta idrostatica di galleggiamento).
- Ambiente fisico 3D simulato con gravità e densità dell'acqua.
- Percezione multimodale reale (sensore acustico Sonar + Fotocamera frontale RGB).

---

## 2. Configurazione dell'Ambiente di Sviluppo

Per garantire massime prestazioni senza la latenza delle macchine virtuali tradizionali:

1. **WSL 2 con Ubuntu 22.04 LTS**: Ambiente Linux ad alte prestazioni integrato in Windows.
2. **Accelerazione Hardware WSLg**: Verificata con `glxgears` per il pass-through della scheda video host direttamente nelle finestre grafiche di Gazebo e RViz.
3. **ROS 2 Humble Hawksbill (Desktop)**: Installato con strumenti `colcon`, `rosdep` e librerie di percezione (`ros-humble-cv-bridge`, `python3-opencv`).
4. **Gazebo Fortress (Ignition)**: Installato con bridge ROS (`ros_gz_bridge`).
   - *Fix grafico WSL2*: Risolta l'eccezione `Ogre::UnimplementedException in GL3PlusTextureGpu::copyTo` impostando il rendering engine stabile:
     ```bash
     export IGN_RENDERING_ENGINE=ogre
     ```
5. **Workflow Ibrido Windows/WSL**: I file sorgente risiedono su Windows in `C:\Users\maxbu\Desktop\uni\Tirocinio\sviluppo2` e sono collegati simbolicamente a `~/ros2_ws/src/sviluppo2` per modifiche istantanee da editor Windows.

---

## 3. Caratterizzazione dei Sensori di Bordo

Tramite l'ispezione dei topic e dei file Xacro (`sensors.xacro`) del BlueROV2, sono state ricavate le specifiche fisiche e geometriche dei sensori:

### A. Sonar Ping360 (`/bluerov2/sonar`)
- **Geometria**: Montato sulla prua superiore del drone (`z = +0.118 m` rispetto al baricentro).
- **Piano di Scansione**: Giace sul **piano orizzontale $XY$ locale** del robot (solidale al drone, segue roll/pitch/yaw).
- **Apertura**: Ventaglio a $360^\circ$ ($0.0 \to 2\pi$ rad in senso antiorario a partire dalla prua) con spessore verticale di $\pm 5.7^\circ$.
- **Risoluzione nativa Gazebo**: 360 raggi (1 per grado), portata massima $20.0\text{ m}$.
- **Pre-elaborazione per la Rete Neurale**:
  - Pulizia dei valori `inf` e `nan` $\to$ spazio libero normalizzato a `1.0`.
  - Soglia critica di collisione impostata a **$< 0.4\text{ m}$**.
  - **Min-Pooling a 45 raggi**: Raggruppamento di 8 raggi per settore prendendo il minimo, per un'obstacle avoidance prudente ed efficiente.

### B. Fotocamera Frontale (`/bluerov2/image`)
- **Specifiche native**: Risoluzione $640 \times 400$, 3 canali colore RGB ($768.000$ valori per frame).
- **Compressione Spaziale**: Conversione in scala di grigi (`mono8`) e ridimensionamento con interpolazione ad area (`cv2.INTER_AREA`) a **$16 \times 16$ pixel** ($256$ valori normalizzati in $[0.0, 1.0]$).
- **Sliding Window Temporale (Frame Stacking)**:
  - Buffer circolare `deque(maxlen=3)` degli ultimi 3 fotogrammi consecutivi: $[t-2, t-1, t]$.
  - Fornisce alla rete la percezione del **flusso ottico (velocità relativa)** senza richiedere reti ricorrenti (LSTM).
  - Vettore visivo totale: $3 \times 256 = \mathbf{768\text{ float}}$.

---

## 4. Architettura del Pacchetto `sviluppo2` (100% Python)

Si è scelto di sviluppare il controllore in Python nativo (`ament_python`) per massimizzare la velocità di sviluppo, sfruttare le operazioni matriciali SIMD di NumPy ed eliminare i tempi morti di ricompilazione C++.

### Struttura dei File Creata:
```text
sviluppo2/
├── package.xml             # Manifesto ROS 2 con dipendenze (rclpy, sensor_msgs, cv_bridge)
├── setup.py                # Configurazione di installazione ed entry points
├── setup.cfg               # Destinazione script eseguibili in lib/sviluppo2
├── resource/sviluppo2      # Marcatore per l'indice ament_index
├── test_sensors.py         # Suite di test unitari automatizzati
├── diario_di_bordo.md      # Questo documento di sintesi e logbook
└── sviluppo2/
    ├── __init__.py
    ├── test_node.py        # Nodo minimale di verifica installazione ROS 2
    └── sensor_node.py      # Nodo di acquisizione, pooling sonar e sliding window video
```

---

## 5. Validazione Sperimentale e Test Eseguiti

### Test 1: Riconoscimento ed Esecuzione Pacchetto
- Compilazione tramite `colcon build --symlink-install --packages-select sviluppo2` completata con successo in $1.92$ secondi.
- Esecuzione del nodo di test:
  ```bash
  ros2 run sviluppo2 test_node
  ```
  Confermata la piena operatività dell'ambiente ROS 2 Python.

### Test 2: Rilevamento Sonar dal vivo in Gazebo
- Inserito un ostacolo (cilindro) nel mondo Gazebo e verificata la risposta del sonar:
  - **Collision Trigger**: Con ostacolo a $40\text{ cm}$ a sinistra, rilevato stato `COLLISION!` coerente con il rumore gaussiano simulato.
  - **Rilevamento Angolare a $10^\circ$**: Rimosso l'ostacolo dal percorso cardinale, il sonar ha rilevato il cilindro a $10^\circ$ con distanza $2.73\text{ m}$ registrando esattamente `Min Norm: 0.14` ($2.73 / 20.0$), confermando che nessun angolo sfugge alla scansione a $360^\circ$.

### Test 3: Suite Unitaria Multimodale (`test_sensors.py`)
- Eseguito collaudo automatico della pipeline completa:
  - *Compressione video*: $640 \times 400 \times 3 \to 16 \times 16$ grayscale $\to$ stacking a 3 frame = **768 dimensioni**.
  - *Pooling sonar*: 360 raggi raw $\to$ **45 raggi normalizzati**.
  - *Dimensione vettore fuso parziale*: $45 + 768 = \mathbf{813\text{ dimensioni}}$.
  - Risultato: **Tutti i test unitari superati al 100%**.

---

## 6. Prossimi Passi Pianificati

| Fase | Descrizione | Stato |
| :--- | :--- | :---: |
| **Step 1** | Creazione pacchetto ROS 2 Python (`sviluppo2`) | ✅ Completato |
| **Step 2** | Pipeline sensoriale (Sonar 360° + Visione Sliding Window) | ✅ Completato |
| **Step 3** | Interfaccia comandi moto (Wrench 4-DOF $\to$ `thruster_manager`) | ✅ Completato |
| **Step 4** | Rete Neurale MLP ($820 \to 64 \to 4$) ed Evolution Strategy (OpenAI-ES) | 🔄 In corso (Rete completata, ES in arrivo) |
| **Step 5** | Automazione Reset Episodi e Gazebo Headless | ⏳ Pianificato |
| **Step 6** | Loop di Addestramento e Validazione Finale 3D | ⏳ Pianificato |

