#!/usr/bin/env bash
# Wait for the currently running B2W evaluation (PID $1) to release the GPU, then start the unified
# Go2W v1.6 run.
#
# The unified task `Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0` uses the B2W navigation environment
# (`Go2WNavigationEnvCfg_PathAwareV1p6` -> `Go2WNavigationEnvCfg_Paper` -> `B2WNavigationEnvCfg`):
# terrain, rewards, events, observation noise, the path-aware v2 layer and the 90 s horizon are all
# B2W's; only the robot, its low-level locomotion controller, the contact body names and the camera
# (deployment RealSense D435) differ. The runner is also the B2W v1.6 MDPO recipe unchanged.
set -uo pipefail

WAIT_PID="${1:?usage: $0 <pid-to-wait-for>}"
ROOT=/home/yichangfeng/sru-path-aware
ENV_DIR=/home/yichangfeng/miniforge3/envs/sru-pathaware
LOG="$ROOT/logs/go2w_pathaware_v1p6_unified_train.log"

say() { echo "[autostart-unified $(date -Is)] $*"; }

say "waiting for pid $WAIT_PID"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 15; done
say "pid exited; waiting for the GPU to be released"

used=""
for _ in $(seq 1 120); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  if [ -n "$used" ] && [ "$used" -lt 2000 ]; then
    break
  fi
  sleep 10
done
say "GPU used=${used:-unknown} MiB; running the 8-env smoke test first"
if [ -z "$used" ] || [ "$used" -ge 2000 ]; then
  say "GPU is still busy (${used:-unknown} MiB); NOT starting (another sim is running)"
  exit 1
fi

cd "$ROOT"
SMOKE_LOG="$ROOT/logs/go2w_pathaware_v1p6_unified_smoke.log"
CONDA_ENV_DIR="$ENV_DIR" ./train_go2w_pathaware.sh \
  --task Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0 \
  --num_envs 8 --max_iterations 1 --seed 60 \
  --run_name go2w_pathaware_v1p6_unified_smoke \
  --headless --no_debug_vis >"$SMOKE_LOG" 2>&1
SMOKE_RC=$?
if [ "$SMOKE_RC" -ne 0 ]; then
  say "smoke test failed rc=$SMOKE_RC; NOT starting the full run (see $SMOKE_LOG)"
  exit 1
fi
say "smoke test passed; starting the full 1046-env run"
sleep 15  # let the smoke run's Isaac Sim process release the GPU

CONDA_ENV_DIR="$ENV_DIR" setsid nohup ./train_go2w_pathaware.sh \
  --task Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0 \
  --num_envs 1046 --max_iterations 6000 --seed 60 \
  --run_name go2w_pathaware_v1p6_unified \
  --headless --no_debug_vis >>"$LOG" 2>&1 &
say "Go2W unified training launched pid $!"
