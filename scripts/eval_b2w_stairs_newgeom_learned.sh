#!/usr/bin/env bash
# B2W v1.6 model_4000 evaluated on the v1.6 *new* long-stair geometry (10 x 0.30 m tread, side
# walls, 1.35 m clear width) at fixed step heights 0.15 / 0.18 / 0.20 m.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${CONDA_ENV_DIR:-/home/yichangfeng/miniforge3/envs/sru-pathaware}"
CKPT="$ROOT/IsaacLab/logs/rsl_rl/b2w_navigation_mdpo/2026-12-01_21-04-02_b2w_pathfix_v1p6_sigfix/model_4000.pt"
TASK="Isaac-Nav-MDPO-B2W-Play-v0"
LOG="$ROOT/logs/b2w_stairs_newgeom_learned_$(date +%Y-%m-%d).log"
say() { echo "[b2w-newgeom $(date -Is)] $*" | tee -a "$LOG"; }
mkdir -p "$ROOT/docs/evals"
for h in 0.15 0.18 0.20; do
  tag="$(echo "$h" | tr -d '.')"
  say "eval new-geometry step height $h m"
  (
    cd "$ROOT/IsaacLab" &&
      PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
      PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
      ./isaaclab.sh -p "$ROOT/sru-navigation-sim/scripts/eval_policy.py" \
        --task "$TASK" --checkpoint "$CKPT" --episodes 200 --num_envs 48 --episode_length_s 90 \
        --stair_num_steps 10 --stair_cell_pixels 30 --stair_side_walls --stair_width_m 1.35 \
        --stair_step_min "$h" --stair_step_max "$h" --headless \
        --out "$ROOT/docs/evals/b2w_v1p6_4000_newgeom_h${tag}.md" \
        --dump_json "$ROOT/docs/evals/b2w_v1p6_4000_newgeom_h${tag}.json"
  ) >>"$LOG" 2>&1
  say "step $h exited with $?"
done
say "done"
