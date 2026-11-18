# ==============================================================================
# Script PowerShell di invio codice dal Laptop al NUC remoto
# ==============================================================================

param(
    [string]$RemoteHost = "max@100.124.87.35"
)

$LocalDir = $PSScriptRoot
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "   Sincronizzazione Codice verso il NUC (PowerShell)" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

Write-Host "Test connessione SSH verso $RemoteHost..." -ForegroundColor Yellow
ssh -o ConnectTimeout=5 $RemoteHost "echo OK"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Connessione fallita. Assicurati che Tailscale sia attivo." -ForegroundColor Red
    exit 1
}

Write-Host "Sincronizzazione file sorgente sviluppo2..." -ForegroundColor Yellow
# Invio file sorgente escludendo binari e log
scp "$LocalDir\sviluppo2\*.py" "${RemoteHost}:~/ros2_ws/src/sviluppo2/sviluppo2/"
scp "$LocalDir\launch\*.py" "${RemoteHost}:~/ros2_ws/src/sviluppo2/launch/"
scp "$LocalDir\*.py" "${RemoteHost}:~/ros2_ws/src/sviluppo2/"
scp "$LocalDir\package.xml" "${RemoteHost}:~/ros2_ws/src/sviluppo2/"
scp "$LocalDir\setup.py" "${RemoteHost}:~/ros2_ws/src/sviluppo2/"

Write-Host "Compilazione remota su NUC..." -ForegroundColor Yellow
ssh $RemoteHost "bash -c 'source /opt/ros/humble/setup.bash && cd ~/ros2_ws && colcon build --symlink-install --packages-select sviluppo2'"

Write-Host "Sincronizzazione completata con successo!" -ForegroundColor Green
Write-Host "Ora puoi collegarti al NUC con: ssh $RemoteHost" -ForegroundColor Cyan

