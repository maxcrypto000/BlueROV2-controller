#!/usr/bin/env bash
# ==============================================================================
# Script di download automatico del modello dal NUC remoto
# ==============================================================================

set -e

REMOTE_HOST="${1:-max@100.124.87.35}"
TARGET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "======================================================================"
echo "   Importazione Modello Migliore dal NUC: ${REMOTE_HOST}"
echo "======================================================================"

echo -n "[1/3] Test connessione SSH... "
if ! ssh -o ConnectTimeout=5 "${REMOTE_HOST}" "echo OK" >/dev/null 2>&1; then
    echo "FALLITO!"
    echo "Assicurati che Tailscale sia attivo e la connessione SSH funzioni."
    exit 1
fi
echo "OK."

echo "[2/3] Download best_model.npy e training_log.csv..."
scp "${REMOTE_HOST}:~/ros2_ws/src/sviluppo2/best_model.npy" "${TARGET_DIR}/best_model.npy" 2>/dev/null || \
scp "${REMOTE_HOST}:~/ros2_ws/best_model.npy" "${TARGET_DIR}/best_model.npy" 2>/dev/null || \
ssh "${REMOTE_HOST}" "docker cp \$(docker ps -q | head -n 1):/ros2_ws/best_model.npy /tmp/best_model.npy" && \
scp "${REMOTE_HOST}:/tmp/best_model.npy" "${TARGET_DIR}/best_model.npy"

scp "${REMOTE_HOST}:~/ros2_ws/src/sviluppo2/training_log.csv" "${TARGET_DIR}/training_log.csv" 2>/dev/null || \
scp "${REMOTE_HOST}:~/ros2_ws/training_log.csv" "${TARGET_DIR}/training_log.csv" 2>/dev/null || true

echo "[3/3] Verifica integrita pesi..."
python3 -c "
import numpy as np
raw = np.load('${TARGET_DIR}/best_model.npy', allow_pickle=True)
weights = raw.item()['best_theta'] if (raw.ndim == 0 and isinstance(raw.item(), dict) and 'best_theta' in raw.item()) else raw
print(f'Parametri caricati: {weights.shape[0]:,} pesi | Min: {weights.min():.4f} | Max: {weights.max():.4f} | Std: {weights.std():.4f}')
"

echo "======================================================================"
echo "DOWNLOAD COMPLETATO! Per visualizzare il drone in Gazebo 3D:"
echo "  Terminale 1: ros2 launch sviluppo2 open_ocean.launch.py gui:=true"
echo "  Terminale 2: python3 evaluate_model.py --model best_model.npy"
echo "======================================================================"

