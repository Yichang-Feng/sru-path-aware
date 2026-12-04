#!/usr/bin/env bash
# Path ablation on the B2W v1.6 model_4000 (the checkpoint trained after the near/far query change),
# to compare its path dependence with the Go2W v1.6 result (SR 0.005 / freeze 0.97 without path).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${CONDA_ENV_DIR:-/home/yichangfeng/miniforge3/envs/sru-pathaware}"
CKPT="${CKPT:-$ROOT/IsaacLab/logs/rsl_rl/b2w_navigation_mdpo/2026-12-01_21-04-02_b2w_pathfix_v1p6_sigfix/model_4000.pt}"
TASK="Isaac-Nav-MDPO-B2W-Play-v0"
TAG="b2w_v1p6_4000_path"
LOG="$ROOT/logs/${TAG}_$(date +%Y-%m-%d).log"
mkdir -p "$ROOT/docs/evals" "$ROOT/logs"
say() { echo "[b2w-path-ablation $(date -Is)] $*" | tee -a "$LOG"; }
[[ -f "$CKPT" ]] || { say "FATAL: missing $CKPT"; exit 1; }
nvidia-smi >/dev/null 2>&1 || { say "FATAL: driver not ready"; exit 1; }
for mode in none zero; do
  say "eval mode=$mode"
  (
    cd "$ROOT/IsaacLab" &&
      PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
      PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
      ./isaaclab.sh -p "$ROOT/sru-navigation-sim/scripts/eval_policy.py" \
        --task "$TASK" --checkpoint "$CKPT" \
        --episodes 200 --num_envs 48 --episode_length_s 90 \
        --ablate_path "$mode" --headless \
        --out "$ROOT/docs/evals/${TAG}_${mode}.md" \
        --dump_json "$ROOT/docs/evals/${TAG}_${mode}.json"
  ) >>"$LOG" 2>&1
  say "mode=$mode exited with $?"
done
say "done"
