#!/usr/bin/env bash
# ==============================================================================
# BlueROV2 Pre/Post-Cleanup Regression & Smoke Test Suite
#
# Usage:
#   ./run_regression_suite.sh            # Full suite (Offline + Live Gazebo ~2 min)
#   ./run_regression_suite.sh --offline  # Fast offline golden + unit tests (~5 sec)
#
# Runs inside isolated ephemeral Docker containers (--network none) without
# touching production files (best_model.npy, training_log.csv) or live containers.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="bluerov2_sviluppo2:latest"
OFFLINE_ONLY=false

if [[ "${1:-}" == "--offline" ]]; then
  OFFLINE_ONLY=true
fi

echo "======================================================================"
echo "  PHASE 1: OFFLINE GOLDEN BASELINE & UNIT TEST SUITE"
echo "======================================================================"

docker run --rm --network none \
  -u "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "${SCRIPT_DIR}":/ros2_ws/src/sviluppo2 \
  -w /ros2_ws/src/sviluppo2 \
  "${IMAGE}" bash -c '
set -eo pipefail
source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash
set -u

export PYTHONPATH=".:${PYTHONPATH:-}"
python3 tests/test_regression.py
python3 tests/test_point_cloud.py
python3 tests/test_neural_network.py
python3 tests/test_environment_generator.py --no-live
python3 tests/test_episode_runner.py
python3 tests/test_multi_arena.py
python3 -c "import yaml; d = yaml.safe_load(open(\"docker-compose.yml\")); assert \"simulation\" in d[\"services\"] and \"evolution\" in d[\"services\"]; print(\"[PASS] docker-compose.yml valid YAML\")"
ros2 run sviluppo2 evolution --help >/dev/null && echo "[PASS] evolution CLI --help OK"
python3 evaluate_model.py --help >/dev/null && echo "[PASS] evaluate_model CLI --help OK"
python3 benchmark_model.py --help >/dev/null && echo "[PASS] benchmark_model CLI --help OK"
'

echo ""
echo "[OK] PHASE 1 PASSED!"

if [[ "${OFFLINE_ONLY}" == "true" ]]; then
  echo "Skipping Phase 2 (--offline specified)."
  exit 0
fi

echo ""
echo "======================================================================"
echo "  PHASE 2: LIVE GAZEBO TRAINING + RESUME + BENCHMARK SMOKE TEST"
echo "======================================================================"

docker run --rm --network none \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e IGN_IP=127.0.0.1 \
  -e ROS_LOCALHOST_ONLY=1 \
  -v "${SCRIPT_DIR}":/ros2_ws/src/sviluppo2 \
  -w /ros2_ws/src/sviluppo2 \
  "${IMAGE}" bash -c '
set -eo pipefail
source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash
set -u

cleanup() {
  if [[ -n "${LAUNCH_PID:-}" ]]; then
    kill "${LAUNCH_PID}" 2>/dev/null || true
    wait "${LAUNCH_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "[1/4] Launching headless Gazebo (rtf:=4.0, 4 arenas, sensors:=false, obstacle:=false)..."
ros2 launch sviluppo2 open_ocean.launch.py \
  gui:=false rtf:=4.0 num_arenas:=4 camera:=false sensors:=false obstacle:=false \
  >/tmp/gz_smoke.log 2>&1 &
LAUNCH_PID=$!

# Wait up to 20s for /world/ocean/set_pose ROS 2 service bridge and SDF
READY=0
for _ in $(seq 1 20); do
  if [[ -f /tmp/open_ocean_target.sdf ]] && ros2 service list 2>/dev/null | grep -q "/world/ocean/set_pose"; then
    READY=1
    break
  fi
  sleep 1
done
if [[ "${READY}" -ne 1 ]]; then
  echo "[FAIL] Gazebo /world/ocean/set_pose did not come up in 20s! Last log lines:"
  tail -n 30 /tmp/gz_smoke.log || true
  exit 1
fi
if grep -qE "sensors-system|imu-system|obstacle_pillar" /tmp/open_ocean_target.sdf; then
  echo "[FAIL] Unexpected sensors/imu/pillars found in headless SDF!"
  exit 1
fi
echo "[PASS] Headless SDF clean & /world/ocean/set_pose ROS 2 service bridge active"

echo "[2/4] Running 2-epoch live ES training smoke test (outputs in /tmp)..."
ros2 run sviluppo2 evolution \
  --epochs 2 --pop-size 8 --mc-samples 2 --val-episodes 4 --duration 8.0 \
  --num-arenas 4 --hard-ratio 0.5 \
  --optimizer sgd --fitness-shaping zscore --weight-decay 0.0 \
  --alpha 0.015 --alpha-decay 1.0 --sigma 0.06 --sigma-decay 1.0 \
  --sensor-noise 0.0 --sensor-dropout 0.0 \
  --output /tmp/smoke_best.npy \
  --csv /tmp/smoke_log.csv \
  --checkpoint-out /tmp/smoke_ckpt.npy

echo "[3/4] Testing checkpoint resume (epoch 2 -> epoch 3)..."
ros2 run sviluppo2 evolution \
  --epochs 3 --pop-size 8 --mc-samples 2 --val-episodes 4 --duration 8.0 \
  --num-arenas 4 --hard-ratio 0.5 \
  --optimizer sgd --fitness-shaping zscore --weight-decay 0.0 \
  --alpha 0.015 --alpha-decay 1.0 --sigma 0.06 --sigma-decay 1.0 \
  --sensor-noise 0.0 --sensor-dropout 0.0 \
  --checkpoint /tmp/smoke_ckpt.npy \
  --output /tmp/smoke_best.npy \
  --csv /tmp/smoke_log.csv \
  --checkpoint-out /tmp/smoke_ckpt.npy

python3 - <<PY
import csv, math, numpy as np

w = np.load("/tmp/smoke_best.npy")
assert w.shape == (2724,) and np.all(np.isfinite(w)), f"Invalid saved weights: {w.shape}"

with open("/tmp/smoke_log.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 3, f"Expected 3 epochs in resumed CSV, got {len(rows)}"
epochs = [int(r["Epoch"]) for r in rows]
val_srs = [r["ValSuccessRate"] for r in rows]
assert epochs == [1, 2, 3], f"Unexpected epochs: {epochs}"
for r in rows:
    for col in ("BestFitnessEpoch", "MeanFitnessEpoch", "ValSuccessRate", "ValFitness", "DurationSec"):
        val = float(r[col])
        assert math.isfinite(val), f"Non-finite value in {col}: {val}"
print(f"[PASS] Training + checkpoint resume verified: 3 epochs logged, weights shape={w.shape}, ValSR={val_srs}")
PY

HOST_UNREACHABLE=$(grep -c "Host unreachable" /tmp/gz_smoke.log || true)
if [[ "${HOST_UNREACHABLE}" -ne 0 ]]; then
  echo "[FAIL] Found ${HOST_UNREACHABLE} Ignition Host unreachable errors in Gazebo log!"
  exit 1
fi
echo "[PASS] Zero Ignition Transport Host unreachable errors"

echo "[4/4] Running benchmark parity check on best_model_v4_80.npy (6 Std + 6 Hard)..."
python3 benchmark_model.py \
  --model best_model_v4_80.npy \
  -n 6 --mode both --start-seed 10000 --duration 25.0 \
  --csv /tmp/smoke_bench.csv --no-plot

python3 - <<PY
import csv, numpy as np

with open("/tmp/smoke_bench.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
std_rows = [r for r in rows if r["mode"] == "standard"]
hrd_rows = [r for r in rows if r["mode"] == "hard"]
std_sr = 100.0 * sum(1 for r in std_rows if r["outcome"] == "success") / len(std_rows)
hrd_sr = 100.0 * sum(1 for r in hrd_rows if r["outcome"] == "success") / len(hrd_rows)
succ_effs = [float(r["path_efficiency_pct"]) for r in rows if r["outcome"] == "success"]
mean_eff = float(np.mean(succ_effs)) if succ_effs else 0.0
first2_breach = sum(1 for r in std_rows[:2] if r["outcome"] == "surface_breach")

print(f"[INFO] Parity summary -> Std SR={std_sr:.1f}% | Hard SR={hrd_sr:.1f}% | Mean Path Eff={mean_eff:.1f}% | First-2 Breach={first2_breach}")
assert first2_breach == 0, "False surface breach detected on initial benchmark episodes!"
assert std_sr >= 66.0, f"Standard benchmark SR regressed too low: {std_sr:.1f}%"
assert hrd_sr >= 50.0, f"Hard benchmark SR regressed too low: {hrd_sr:.1f}%"
assert mean_eff >= 55.0, f"Path efficiency regressed too low: {mean_eff:.1f}%"
print("[PASS] Benchmark parity check passed within expected tolerances!")
PY
'

echo ""
echo "======================================================================"
echo "  ALL REGRESSION & SMOKE TESTS PASSED!"
echo "======================================================================"
