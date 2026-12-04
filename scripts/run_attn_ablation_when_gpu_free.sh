#!/usr/bin/env bash
# Wait for the user's interactive play session to exit and the GPU to go idle, then run the
# Go2W v1.6 cross-attention query ablation evaluations.
set -uo pipefail
ROOT=/home/yichangfeng/sru-path-aware
LOG="$ROOT/logs/go2w_v1p6_4000_attn_2026-12-04.log"
say() { echo "[attn-waiter $(date -Is)] $*" | tee -a "$LOG"; }

say "waiting for pid 29461 (user play session) to exit"
while kill -0 29461 2>/dev/null; do sleep 15; done
say "play session exited; waiting for an idle GPU"
for _ in $(seq 1 60); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  if [ -n "$used" ] && [ "$used" -lt 2000 ]; then break; fi
  sleep 10
done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
if [ -z "$used" ] || [ "$used" -ge 2000 ]; then
  say "GPU still busy (${used:-unknown} MiB); not starting the ablation evals"
  exit 1
fi
say "GPU used=${used} MiB; starting the ablation evals"
"$ROOT/scripts/eval_go2w_v1p6_attn_ablation.sh" >>"$LOG" 2>&1
say "ablation evals exited with $?"
