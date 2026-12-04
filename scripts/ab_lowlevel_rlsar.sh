#!/usr/bin/env bash
# Fair A/B of the two Go2W locomotion checkpoints on the SAME v1.6 staircases (seed-pinned).
#
#   dreamwaq        policy_go2w_dreamwaq_adapted.pt  under its own contract (Kp 50 / Kd 1.0, 0.40 m stance)
#   rlsar_native    policy_go2w_adapted.pt.bak_rl_sar under rl_sar's contract (Kp 20 / Kd 0.5, 0.5/0.8/-1.5)
#   rlsar_dwaq      the same rl_sar checkpoint dropped into today's DreamWaQ contract (what "just swap the
#                   file" would actually do)
#
# Why `bak_rl_sar` and not `policy_go2w.pt`: the latter holds the same rl_sar weights WITHOUT the adapter
# (no deg->rad-ish ang_vel/dof_vel scaling of 0.25 / 0.05, no joint reorder, no 0.125/0.25/5.0 action
# scale), so feeding it this env's 57-dim group is a contract violation. Also NOT `policy_go2w_adapted.pt`:
# that file is byte-identical to `policy_go2w_dreamwaq_adapted.pt` (same md5), i.e. the earlier "3-checkpoint
# A/B" compared DreamWaQ against itself and never ran rl_sar at all.
#
# Options:
#   CONDA_ENV_DIR=...   python env (default sru-pathaware)
#   WAIT_PID=<pid>      block until that process exits before starting (GPU is single-tenant, 24 GB)
#   SEED=<int>          terrain seed (default 7) - identical staircases for all three runs
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${CONDA_ENV_DIR:-/home/yichangfeng/miniforge3/envs/sru-pathaware}"
POL_DIR="$ROOT/sru-navigation-sim/isaaclab_nav_task/navigation/assets/data/Policies/locomotion/go2w"
RLSAR="$POL_DIR/policy_go2w_adapted.pt.bak_rl_sar"
DWAQ="$POL_DIR/policy_go2w_dreamwaq_adapted.pt"
SEED="${SEED:-7}"
LOG="$ROOT/logs/ab_lowlevel_rlsar_$(date +%Y-%m-%d).log"
say() { echo "[ab-rlsar $(date -Is)] $*" | tee -a "$LOG"; }

if [[ -n "${WAIT_PID:-}" ]]; then
  say "waiting for pid $WAIT_PID to exit (single-GPU workspace)"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
  say "gpu clear, starting"
fi

cd "$ROOT/IsaacLab"

COMMON=(
  --stair_num_steps 10 --stair_cell_pixels 30
  --stair_step_min 0.15 --stair_step_max 0.18
  --stair_side_walls --stair_width_m 1.35
  --terrain_rows 4 --terrain_cols 12 --terrain_seed "$SEED"
  --speeds 0.6 0.8 1.0 1.2 --staircases 2 --num_envs 4 --headless
)

run() {
  local tag="$1"; shift
  say "=== $tag ==="
  PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
  PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
  ./isaaclab.sh -p "$ROOT/scripts/probe_go2w_v1p6_stairs_lowlevel.py" \
    "${COMMON[@]}" "$@" --out "$ROOT/docs/evals/go2w_v1p6_stairs_lowlevel_${tag}.json" >>"$LOG" 2>&1
  say "$tag exited with $?"
}

run rlsar_native      --low_level_policy "$RLSAR" --rlsar_native
run rlsar_dwaq        --low_level_policy "$RLSAR"
run dreamwaq          --low_level_policy "$DWAQ"
say "done"
