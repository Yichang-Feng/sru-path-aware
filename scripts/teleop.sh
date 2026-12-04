#!/usr/bin/env bash
# Keyboard teleop on the v1.6 staircase geometry. Everything is passed through to scripts/teleop_stairs.py.
#
#   ./scripts/teleop.sh                          Go2W, DreamWaQ low-level (today's training contract)
#   ./scripts/teleop.sh --low_level rlsar        Go2W, rl_sar locomotion at its own Kp 20
#   ./scripts/teleop.sh --task Isaac-Nav-MDPO-B2W-Play-v0
#   ./scripts/teleop.sh --stair_step_max 0.15    flatter stairs
#
# Needs a display: the keyboard is read from the Isaac Sim window, so run it where DISPLAY works.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${CONDA_ENV_DIR:-/home/yichangfeng/miniforge3/envs/sru-pathaware}"
cd "$ROOT/IsaacLab"
PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
exec ./isaaclab.sh -p "$ROOT/scripts/teleop_stairs.py" "$@"
