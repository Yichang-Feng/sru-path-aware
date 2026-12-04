#!/usr/bin/env bash
# v1.6 cross-attention query ablation on the Go2W long-stairs/doors model_4000.
#
# Four runs, same protocol (200 episodes x 48 envs x 90 s, Play terrain):
#   none       baseline
#   near_goal  every near token receives the goal query  -> removes near-field specialisation
#   far_local  the far (goal) query is the nearest local path point
#   no_near    near branch output zeroed (far/goal branch only)
#
# Each run regenerates the terrain, so compare per-tile / dir_z buckets, not raw `all`.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${CONDA_ENV_DIR:-/home/yichangfeng/miniforge3/envs/sru-pathaware}"
RUN_DIR="$ROOT/IsaacLab/logs/rsl_rl/go2w_navigation_mdpo_pathaware_v1p6/2026-12-03_16-31-03_go2w_pathaware_v1p6_unified_longstairs_doors"
CKPT="${CKPT:-$RUN_DIR/model_4000.pt}"
TASK="Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0"
TAG="go2w_v1p6_4000_attn"
LOG="$ROOT/logs/${TAG}_$(date +%Y-%m-%d).log"
mkdir -p "$ROOT/docs/evals" "$ROOT/logs"

say() { echo "[attn-ablation $(date -Is)] $*" | tee -a "$LOG"; }

[[ -f "$CKPT" ]] || { say "FATAL: missing $CKPT"; exit 1; }
nvidia-smi >/dev/null 2>&1 || { say "FATAL: driver not ready"; exit 1; }

for mode in none near_goal far_local no_near; do
  say "eval mode=$mode"
  (
    cd "$ROOT/IsaacLab" &&
      PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
      PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
      ./isaaclab.sh -p "$ROOT/sru-navigation-sim/scripts/eval_policy.py" \
        --task "$TASK" --checkpoint "$CKPT" \
        --episodes 200 --num_envs 48 --episode_length_s 90 \
        --ablate_attn "$mode" --headless \
        --out "$ROOT/docs/evals/${TAG}_${mode}.md" \
        --dump_json "$ROOT/docs/evals/${TAG}_${mode}.json"
  ) >>"$LOG" 2>&1
  say "mode=$mode exited with $?"
done
say "done"
