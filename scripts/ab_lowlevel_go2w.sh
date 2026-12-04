#!/usr/bin/env bash
# A/B the available Go2W low-level locomotion checkpoints on the v1.6 (0.15-0.18 m) staircase.
# The env cfg currently loads policy_go2w_dreamwaq_adapted.pt; this reruns the same probe with the
# other two Go2W checkpoints to see whether one of them climbs at lower speeds.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${CONDA_ENV_DIR:-/home/yichangfeng/miniforge3/envs/sru-pathaware}"
POL="$ROOT/sru-navigation-sim/isaaclab_nav_task/navigation/assets/data/Policies/locomotion/go2w"
LOG="$ROOT/logs/ab_lowlevel_go2w_$(date +%Y-%m-%d).log"
say() { echo "[ab-lowlevel $(date -Is)] $*" | tee -a "$LOG"; }
cd "$ROOT/IsaacLab"
for ckpt in "$POL/policy_go2w_adapted.pt" "$POL/policy_go2w.pt"; do
  tag="$(basename "$ckpt" .pt)"
  say "probe with $tag"
  PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
  PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
  ./isaaclab.sh -p "$ROOT/scripts/probe_go2w_v1p6_stairs_lowlevel.py" \
    --low_level_policy "$ckpt" --speeds 0.8 1.0 1.2 --headless \
    --out "$ROOT/docs/evals/go2w_v1p6_stairs_lowlevel_${tag}.json" >>"$LOG" 2>&1
  say "$tag exited with $?"
done
say "done"
