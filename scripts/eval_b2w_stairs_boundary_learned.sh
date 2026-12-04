#!/usr/bin/env bash
# B2W v1.6 model_4000 (trained on the old 5 x 0.2 m stairs) evaluated on the v1.6 long-stair
# geometry with a fixed step height, to see how the learned policy transfers to 15 / 18 / 20 cm.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${CONDA_ENV_DIR:-/home/yichangfeng/miniforge3/envs/sru-pathaware}"
CKPT="$ROOT/IsaacLab/logs/rsl_rl/b2w_navigation_mdpo/2026-12-01_21-04-02_b2w_pathfix_v1p6_sigfix/model_4000.pt"
TASK="Isaac-Nav-MDPO-B2W-Play-v0"
LOG="$ROOT/logs/b2w_stairs_boundary_learned_$(date +%Y-%m-%d).log"
say() { echo "[b2w-learned $(date -Is)] $*" | tee -a "$LOG"; }
mkdir -p "$ROOT/docs/evals"
for h in 0.15 0.18 0.20; do
  tag="$(echo "$h" | tr -d '.')"
  say "eval step height $h m"
  (
    cd "$ROOT/IsaacLab" &&
      PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
      PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
      ./isaaclab.sh -p "$ROOT/sru-navigation-sim/scripts/eval_policy.py" \
        --task "$TASK" --checkpoint "$CKPT" --episodes 200 --num_envs 48 --episode_length_s 90 \
        --stair_step_min "$h" --stair_step_max "$h" --headless \
        --out "$ROOT/docs/evals/b2w_v1p6_4000_stair_h${tag}.md" \
        --dump_json "$ROOT/docs/evals/b2w_v1p6_4000_stair_h${tag}.json"
  ) >>"$LOG" 2>&1
  say "step $h exited with $?"
done
say "done"
