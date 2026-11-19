# Guida all'uso con Docker e Docker Compose

Questa configurazione permette di eseguire la simulazione Gazebo e l'addestramento **su qualsiasi computer Linux (incluso l'Intel NUC)** senza dover installare ROS 2, Gazebo Fortress o librerie esterne sull'host.

---

## 1. Prerequisiti sul computer Linux / NUC

Sulla macchina Linux (Ubuntu/Debian) è sufficiente che siano installati Docker e il plugin Compose:

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-v2

# Assicurati che il tuo utente possa usare docker senza sudo:
sudo usermod -aG docker $USER
# (dopo questo comando, effettua il logout e login o riavvia la sessione SSH)
```

---

## 2. Primo Avvio (Build dell'immagine)

Nel computer Linux / NUC, entra nella cartella del repository ed esegui la build dell'immagine:

```bash
cd ~/ros2_ws/src/sviluppo2   # o il percorso in cui hai clonato la cartella
docker compose build
```

La build scaricherà l'immagine base ROS 2 Humble Desktop, installerà Gazebo Fortress, scaricherà i pacchetti del BlueROV2 (`auv_control`, `thruster_manager`, `pose_to_tf`, `bluerov2`) e compilerà l'intero workspace.

---

## 3. Come Avviare la Simulazione e l'Addestramento

### Opzione A: Avvio consigliato (Simulazione in background + Training in primo piano)

1. **Avvia la simulazione Gazebo headless in background:**
   ```bash
   docker compose up -d simulation
   ```

2. **Avvia l'addestramento Evolution Strategy (con output a schermo in tempo reale):**
   ```bash
   docker compose up evolution
   ```

3. **Per fermare tutto e ripulire:**
   ```bash
   docker compose down
   ```

---

### Opzione B: Avviare tutto contemporaneamente

```bash
docker compose up
```
Questo comando avvia sia `simulation` sia `evolution` e mostra i log aggregati sul terminale. Con `Ctrl+C` entrambi i container vengono interrotti in modo pulito.

---

### Opzione C: Valutare il miglior modello (`evaluate_model.py`)

Con la simulazione attiva in background (`docker compose up -d simulation`), lancia la valutazione:

```bash
docker compose run --rm evaluate
```
Verranno generati direttamente sulla cartella dell'host i file `eval_trajectory.csv` ed `eval_trajectory.png`.

---

### Opzione D: Aprire una Shell interattiva all'interno del Container

Se vuoi eseguire comandi ROS 2 manuali (es. `ros2 topic list`, `ros2 topic echo /bluerov2/sonar`), verificare i nodi o lanciare test:

```bash
docker compose run --rm shell
```

---

## 4. Come funziona la sincronizzazione con Git (`git pull`)

Grazie al volume montato nel `docker-compose.yml`:
```yaml
volumes:
  - ./:/ros2_ws/src/sviluppo2
```
* **Nessun bisogno di ricostruire l'immagine (`docker build`):**  
  Quando fai modifiche ai file Python dal tuo portatile, fai il push e poi sul NUC dai `git pull`, il container legge **immediatamente** i file aggiornati dall'host, perché il pacchetto è collegato in modalità `--symlink-install`.
* **Salvataggio automatico dei risultati:**  
  I file generati durante l'addestramento (`best_model.npy`, `training_log.csv`) vengono scritti direttamente sul disco della macchina host, pronti per essere letti o copiati.

