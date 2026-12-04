#!/usr/bin/env bash
# Wait for the current B2W v1.6 tail run to finish, then start the Go2W v1.6 RealSense training.
#
# The caller passes the B2W launcher PID. The launcher owns the whole eval suite too, so waiting on
# it (not just the training child) means the GPU is free before the next sim starts. A second
# guard waits until the GPU memory actually drops, because the driver can take a few seconds to
# release an exited sim.
#
# The Go2W run uses the task `Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0`: the B2W v1.6 MDPO runner
# (near/far attention, 2 m / 5 point local path, path dropout 0.2, sigma fix + 4000->5500 tail,
# seed 60) with the deployment RealSense D435 depth model (0.15-10 m, 64x40).
set -uo pipefail

B2W_PID="${1:?usage: $0 <b2w-launcher-pid>}"
ROOT=/home/yichangfeng/sru-path-aware
ENV_DIR=/home/yichangfeng/miniforge3/envs/sru-pathaware
TRAIN_LOG="$ROOT/logs/go2w_pathaware_v1p6_realsense_train.log"
B2W_CKPT="$ROOT/IsaacLab/logs/rsl_rl/b2w_navigation_mdpo/2026-12-02_14-24-10_b2w_pathfix_v1p6_sigfix/model_6000.pt"

say() { echo "[autostart $(date -Is)] $*"; }

say "waiting for B2W launcher pid $B2W_PID"
while kill -0 "$B2W_PID" 2>/dev/null; do sleep 30; done
say "B2W launcher exited"
say "B2W model_6000 present: $([ -f "$B2W_CKPT" ] && echo yes || echo no)"

# The launcher waits for its eval children, but the driver may still hold memory for a moment.
used=""
for _ in $(seq 1 120); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  if [ -n "$used" ] && [ "$used" -lt 2000 ]; then
    break
  fi
  sleep 10
done
say "GPU used=${used:-unknown} MiB; starting Go2W v1.6"

cd "$ROOT"
CONDA_ENV_DIR="$ENV_DIR" setsid nohup ./train_go2w_pathaware.sh \
  --task Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0 \
  --num_envs 1046 --max_iterations 6000 --seed 60 \
  --run_name go2w_pathaware_v1p6_realsense \
  --headless --no_debug_vis >>"$TRAIN_LOG" 2>&1 &
say "Go2W training launched pid $!"
