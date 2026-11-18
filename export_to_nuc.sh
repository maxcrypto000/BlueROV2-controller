#!/usr/bin/env bash
# ==============================================================================
# Script di sincronizzazione del codice dal Laptop al NUC remoto
# ==============================================================================

set -e

REMOTE_HOST="${1:-max@100.124.87.35}"
LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "======================================================================"
echo "   Sincronizzazione Codice verso il NUC: ${REMOTE_HOST}"
echo "======================================================================"

echo -n "[1/3] Test connessione SSH... "
if ! ssh -o ConnectTimeout=5 "${REMOTE_HOST}" "echo OK" >/dev/null 2>&1; then
    echo "FALLITO!"
    echo "Assicurati che Tailscale sia attivo sul laptop e sul NUC."
    exit 1
fi
echo "OK."

echo "[2/3] Invio file sorgente al NUC (~/ros2_ws/src/sviluppo2/)..."
rsync -avz --delete \
    --exclude '.git' \
    --exclude '__pycache__' \
    --exclude '*.pyc' \
    --exclude 'best_model.npy' \
    --exclude 'training_log.csv' \
    --exclude 'eval_trajectory.csv' \
    --exclude 'eval_trajectory.png' \
    "${LOCAL_DIR}/" "${REMOTE_HOST}:~/ros2_ws/src/sviluppo2/"

echo "[3/3] Ricompilazione pacchetto sul NUC con colcon..."
ssh "${REMOTE_HOST}" "bash -c 'source /opt/ros/humble/setup.bash && cd ~/ros2_ws && colcon build --symlink-install --packages-select sviluppo2'"

echo "======================================================================"
echo "SINCRONIZZAZIONE COMPLETATA CON SUCCESSO!"
echo "Per avviare l'addestramento sul NUC (consigliato con tmux o nohup):"
echo "  ssh ${REMOTE_HOST}"
echo "  tmux new -s training"
echo "  source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash"
echo "  ros2 launch sviluppo2 open_ocean.launch.py gui:=false &"
echo "  ros2 run sviluppo2 evolution --epochs 30 --pop-size 10 --mc-samples 3 --duration 10.0"
echo "======================================================================"

