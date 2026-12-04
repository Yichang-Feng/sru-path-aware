#!/usr/bin/env bash
# B2W stair-capability boundary: same 10 x 0.30 m long-stair geometry as Go2W v1.6, step height
# swept over 0.15 / 0.18 / 0.20 / 0.25 m, constant forward command 0.6-1.2 m/s.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${CONDA_ENV_DIR:-/home/yichangfeng/miniforge3/envs/sru-pathaware}"
LOG="$ROOT/logs/b2w_stairs_boundary_$(date +%Y-%m-%d).log"
say() { echo "[b2w-boundary $(date -Is)] $*" | tee -a "$LOG"; }
cd "$ROOT/IsaacLab"
for h in 0.15 0.18 0.20 0.25; do
  tag="$(echo "$h" | tr -d '.')"
  say "step height $h m"
  PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
  PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
  ./isaaclab.sh -p "$ROOT/scripts/probe_go2w_v1p6_stairs_lowlevel.py" \
    --task Isaac-Nav-MDPO-B2W-Play-v0 \
    --stair_num_steps 10 --stair_cell_pixels 30 \
    --stair_step_min "$h" --stair_step_max "$h" \
    --stair_side_walls --stair_width_m 1.35 \
    --speeds 0.6 0.8 1.0 1.2 --staircases 1 --headless \
    --out "$ROOT/docs/evals/b2w_stairs_boundary_h${tag}.json" >>"$LOG" 2>&1
  say "step $h exited with $?"
done
say "done"
