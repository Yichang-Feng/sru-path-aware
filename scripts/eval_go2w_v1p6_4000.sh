#!/usr/bin/env bash
# Evaluate the 4000-iteration checkpoint of the unified Go2W v1.6 run
# (`go2w_pathaware_v1p6_unified_longstairs_doors`) on the full 4x12 eval terrain.
#
# The Play task keeps the v1.6 environment (long stairs 10 x 0.30 m with side walls, 1.1 m doors,
# measured RealSense) but drops the actor-side hole replay and every observation corruption, so this
# measures the clean policy. `eval_policy.py` classifies tiles by the generator's recorded platform
# mask (stairs) and door centreline nodes (doors); the remaining tiles fall back to the height-field
# heuristic (pits / maze / non_maze).
#
# Stages (each ~10-30 min):
#   1. 400 episodes x 48 envs, 90 s            -> main per-terrain result (all four/five buckets)
#   2. 200 episodes x 20 envs, 90 s            -> same protocol as the B2W launcher
#   3. 200 episodes x 20 envs, 60 s, depth shuffled -> is the depth channel still load-bearing
#   4. per-terrain + dir_z breakdown of stage 1
#
# Usage: ./scripts/eval_go2w_v1p6_4000.sh            (all stages)
#        SKIP_DEPTH=1 ./scripts/eval_go2w_v1p6_4000.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${CONDA_ENV_DIR:-/home/yichangfeng/miniforge3/envs/sru-pathaware}"
RUN_DIR="$ROOT/IsaacLab/logs/rsl_rl/go2w_navigation_mdpo_pathaware_v1p6/2026-12-03_16-31-03_go2w_pathaware_v1p6_unified_longstairs_doors"
CKPT="${CKPT:-$RUN_DIR/model_4000.pt}"
TASK="Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0"
TAG="go2w_pathaware_v1p6_longstairs_doors_4000"
OUT_DIR="$ROOT/docs/evals"
LOG="$ROOT/logs/${TAG}_eval_$(date +%Y-%m-%d).log"
SKIP_DEPTH="${SKIP_DEPTH:-0}"
mkdir -p "$OUT_DIR" "$ROOT/logs"

say() { echo "[eval-go2w-v1p6 $(date -Is)] $*" | tee -a "$LOG"; }

if [[ ! -f "$CKPT" ]]; then
  say "FATAL: checkpoint not found: $CKPT"
  exit 1
fi
if ! nvidia-smi >/dev/null 2>&1; then
  say "FATAL: nvidia-smi cannot talk to the driver (reboot needed after the driver upgrade)"
  exit 1
fi
say "checkpoint: $CKPT"

run_eval() {
  local episodes="$1" envs="$2" horizon="$3" ablate="$4" tag="$5"
  say "eval $tag (${episodes} ep x ${envs} envs, ${horizon}s, depth=$ablate)"
  (
    cd "$ROOT/IsaacLab" &&
      PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
      PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
      ./isaaclab.sh -p "$ROOT/sru-navigation-sim/scripts/eval_policy.py" \
        --task "$TASK" --checkpoint "$CKPT" \
        --episodes "$episodes" --num_envs "$envs" --episode_length_s "$horizon" \
        --ablate_depth "$ablate" --headless \
        --out "$OUT_DIR/${tag}.md" --dump_json "$OUT_DIR/${tag}.json"
  ) >>"$LOG" 2>&1
  say "eval $tag exited with $?"
}

run_eval 400 48 90  none     "${TAG}_90s_48env"
run_eval 200 20 90  none     "${TAG}_90s_20env"
if [[ "$SKIP_DEPTH" != "1" ]]; then
  run_eval 200 20 60  shuffle  "${TAG}_60s_depthshuffle"
fi

# Stage 4: per-terrain / steepness breakdown of the 400-episode run.
if [[ -f "$OUT_DIR/${TAG}_90s_48env.json" ]]; then
  PATH="$ENV_DIR/bin:$PATH" "$ENV_DIR/bin/python" "$ROOT/scripts/analyze_eval_buckets.py" \
    "$OUT_DIR/${TAG}_90s_48env.json" \
    --label "Go2W v1.6 longstairs+doors model_4000, 400 ep x 48 envs, 90 s" \
    --out "$ROOT/docs/reports/${TAG}_per_terrain.md" >>"$LOG" 2>&1
  say "bucket analysis -> docs/reports/${TAG}_per_terrain.md (exit $?)"
fi
say "done"
