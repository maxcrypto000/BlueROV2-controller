# ==============================================================================
# Script PowerShell di download del modello dal NUC remoto
# ==============================================================================

param(
    [string]$RemoteHost = "max@100.124.87.35"
)

$TargetDir = $PSScriptRoot
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "   Importazione Modello Migliore dal NUC (PowerShell)" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

Write-Host "Download best_model.npy..." -ForegroundColor Yellow
scp "${RemoteHost}:~/ros2_ws/src/sviluppo2/best_model.npy" "$TargetDir\best_model.npy" 2>$null
if ($LASTEXITCODE -ne 0) {
    scp "${RemoteHost}:~/ros2_ws/best_model.npy" "$TargetDir\best_model.npy"
}

scp "${RemoteHost}:~/ros2_ws/src/sviluppo2/training_log.csv" "$TargetDir\training_log.csv" 2>$null

python -c "
import numpy as np
raw = np.load(r'$TargetDir\best_model.npy', allow_pickle=True)
weights = raw.item()['best_theta'] if (raw.ndim == 0 and isinstance(raw.item(), dict) and 'best_theta' in raw.item()) else raw
print(f'Parametri caricati: {weights.shape[0]:,} | Min: {weights.min():.4f} | Max: {weights.max():.4f}')
"
Write-Host "Download completato con successo!" -ForegroundColor Green

