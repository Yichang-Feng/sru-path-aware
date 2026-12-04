#!/usr/bin/env bash
# Resume b2w_pathfix_v1p3 to 4000 iterations, then evaluate the checkpoints unattended.
#
# Why one script: the eval must not run while the training sim holds the GPU (24 GB, one sim at a
# time), so the two stages have to be sequenced inside one process tree that outlives a turn.
# Run it detached (`setsid nohup ... &`) so an app restart does not kill 13 h of training.
#
# Stages
#   1. train from scratch to 4000 (or resume, if RESUME_CKPT is set: train.py then treats
#      --max_iterations as the absolute target and keeps every schedule on the original curve)
#   2. evaluate model_2000 and model_3000 at 90 s -- the clean success rate at two mid-run points
#   3. evaluate the final checkpoint three ways: 60 s baseline (comparable with the older evals),
#      90 s baseline (comparable with training), 60 s depth shuffle (is the depth channel still
#      load-bearing once sigma has dropped?)
#   4. write a one-page summary next to the JSON dumps
#
# Everything lands under docs/evals/ plus logs/ in the workspace root. Nothing here changes training
# code or configuration.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_NAME="${RUN_NAME:-b2w_pathfix_v1p4}"
# Warm start: point RESUME_RUN at the run directory *regex* and RESUME_CKPT at the checkpoint
# *file-name regex* inside it. Both are regexes resolved under `IsaacLab/logs/rsl_rl/<experiment>/`
# (an absolute path in RESUME_CKPT does not work: `get_checkpoint_path` matches file names inside
# the run dir). Empty RESUME_RUN = fresh run.
RESUME_RUN="${RESUME_RUN:-}"
RESUME_CKPT="${RESUME_CKPT:-model_3999\\.pt}"
# 1 (default) = warm start: weights load but the schedules (LR / entropy / log_std ceiling) restart
# at 0, which re-opens the log_std clamp and inflates sigma. 0 = plain resume: the iteration counter
# comes from the checkpoint, so every schedule continues from where the run left off. Use 0 to
# extend a run's budget; use 1 when the distribution under the policy has changed.
WARM_START="${WARM_START:-1}"
TARGET_ITERATIONS="${TARGET_ITERATIONS:-4000}"   # absolute target: warm start ends here, resume too
MID_CHECKPOINTS="${MID_CHECKPOINTS:-2000 3000}"  # clean evals at these checkpoints
EPISODES="${EPISODES:-200}"
STAMP="$(date +%Y-%m-%d)"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR" "$ROOT/docs/evals"
if [[ -n "$RESUME_RUN" ]]; then
  TRAIN_LOG="$LOG_DIR/${RUN_NAME}_resume_${STAMP}.log"
  MODE_DESC="resume run=$RESUME_RUN ckpt=$RESUME_CKPT warm_start=$WARM_START"
else
  TRAIN_LOG="$LOG_DIR/${RUN_NAME}_train_${STAMP}.log"
  MODE_DESC="fresh (from scratch)"
fi
EVAL_LOG="$LOG_DIR/${RUN_NAME}_eval_${STAMP}.log"

ENV_DIR="${CONDA_ENV_DIR:-/home/yichangfeng/miniforge3/envs/sru-pathaware}"
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo "[post_train_eval] FATAL: no python at $ENV_DIR/bin/python" >&2
  exit 1
fi

say() { echo "[post_train_eval $(date -Is)] $*" | tee -a "$EVAL_LOG"; }

say "start (run_name=$RUN_NAME, mode=$MODE_DESC, target=$TARGET_ITERATIONS)"

# --- 1. training ------------------------------------------------------------
say "training -> $TRAIN_LOG"
if [[ -n "$RESUME_RUN" ]]; then
  # Warm start: weights load, the schedules (LR / entropy / log_std ceiling) restart at 0, and a
  # fresh run directory is used so the old curve is not overwritten. WARM_START=0 instead keeps the
  # checkpoint's iteration counter, so the schedules continue (and the LR cosine is re-spread over
  # the new target).
  WARM_FLAG=""
  [[ "$WARM_START" == "1" ]] && WARM_FLAG="--warm_start"
  "$ROOT/train_b2w_pathaware.sh" \
    --task Isaac-Nav-MDPO-B2W-v0 --num_envs 1046 --max_iterations "$TARGET_ITERATIONS" --seed 60 \
    --run_name "$RUN_NAME" --resume $WARM_FLAG \
    --load_run "$RESUME_RUN" --load_checkpoint "$RESUME_CKPT" \
    --headless --no_debug_vis >>"$TRAIN_LOG" 2>&1
else
  "$ROOT/train_b2w_pathaware.sh" \
    --task Isaac-Nav-MDPO-B2W-v0 --num_envs 1046 --max_iterations "$TARGET_ITERATIONS" --seed 60 \
    --run_name "$RUN_NAME" --headless --no_debug_vis >>"$TRAIN_LOG" 2>&1
fi
TRAIN_RC=$?
say "training exited with $TRAIN_RC"

RUN_DIR="$(ls -dt "$ROOT"/IsaacLab/logs/rsl_rl/b2w_navigation_mdpo/*"$RUN_NAME" 2>/dev/null | head -1)"
if [[ -z "$RUN_DIR" ]]; then
  say "FATAL: no run dir for $RUN_NAME, nothing to evaluate"
  exit 1
fi
say "run dir: $RUN_DIR"

LATEST_CKPT="$(ls -1 "$RUN_DIR"/model_*.pt 2>/dev/null | sort -V | tail -1)"
say "latest checkpoint: ${LATEST_CKPT:-none}"

# --- 2/3. evaluation --------------------------------------------------------
run_eval() {
  local ckpt="$1" tag="$2" horizon="$3" ablate="${4:-none}"
  if [[ ! -f "$ckpt" ]]; then
    say "skip $tag: $ckpt missing"
    return 0
  fi
  say "eval $tag (horizon ${horizon}s, depth=$ablate) on $(basename "$ckpt")"
  (
    cd "$ROOT/IsaacLab" &&
      PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
      PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
      ./isaaclab.sh -p "$ROOT/sru-navigation-sim/scripts/eval_policy.py" \
        --task Isaac-Nav-MDPO-B2W-Play-v0 \
        --checkpoint "$ckpt" --episodes "$EPISODES" --num_envs 20 \
        --episode_length_s "$horizon" --ablate_depth "$ablate" --headless \
        --out "$ROOT/docs/evals/${tag}.md" --dump_json "$ROOT/docs/evals/${tag}.json"
  ) >>"$EVAL_LOG" 2>&1
  say "eval $tag exited with $?"
}

# Clean success rate at two mid-run checkpoints: the training metric runs with action noise and
# random pushes, and on v1p3 that hid a 5.4x overstatement by the end. These are the points where a
# human would otherwise only find out after the fact.
for ck in $MID_CHECKPOINTS; do
  run_eval "$RUN_DIR/model_${ck}.pt" "${RUN_NAME}_${ck}_90s" 90
done
[[ -n "$LATEST_CKPT" ]] && run_eval "$LATEST_CKPT" "${RUN_NAME}_final_60s" 60
[[ -n "$LATEST_CKPT" ]] && run_eval "$LATEST_CKPT" "${RUN_NAME}_final_90s" 90
[[ -n "$LATEST_CKPT" ]] && run_eval "$LATEST_CKPT" "${RUN_NAME}_final_depthshuffle" 60 shuffle

# --- 4. summary -------------------------------------------------------------
say "writing summary"
"$ENV_DIR/bin/python" - "$ROOT" "$RUN_NAME" "$STAMP" "$MID_CHECKPOINTS" <<'PY' >>"$EVAL_LOG" 2>&1
import json, statistics as st, sys
from pathlib import Path

root, run, stamp = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
mids = sys.argv[4].split() if len(sys.argv) > 4 else []
rows = []
tags = [f"{run}_{m}_90s" for m in mids] + [
    f"{run}_final_60s", f"{run}_final_90s", f"{run}_final_depthshuffle"
]
for tag in tags:
    p = root / "docs" / "evals" / f"{tag}.json"
    if not p.is_file():
        continue
    rec = json.loads(p.read_text())
    n = len(rec)
    # Bucket "reached" with the radius the dwell enforces, not a hard-coded 0.5 m: with the v1.4
    # 0.8 m radius the two disagree and the conversion column reads above 1.
    radius = float(rec[0].get("dwell_radius", 0.8)) if rec else 0.8
    reached = [r for r in rec if r["min_dist"] < radius]
    comp = [r for r in rec if r["success"]]
    fail = [r for r in reached if not r["success"]]

    def med(rs, k):
        xs = [r[k] for r in rs if r[k] == r[k]]
        return st.median(xs) if xs else float("nan")

    runs = [r["max_dwell_run"] for r in rec]
    # The modal dwell run is taken over the episodes that *entered* the radius: with a third to a
    # half of episodes never arriving, the raw mode is always 0 and says nothing about the terminal.
    entered = [x for x in runs if x > 0]
    rows.append(
        dict(
            tag=tag, n=n,
            sr=len(comp) / n,
            reached=len(reached) / n,
            conversion=len(comp) / max(len(reached), 1),
            speed_ok=med(comp, "in_goal_speed_p50"),
            speed_fail=med(fail, "in_goal_speed_p50"),
            d_path=med(rec, "d_path_median"),
            paid_ratio=st.median([r["paid_m"] / max(r["path_len"], 1e-6) for r in rec]),
            timeout=sum(1 for r in rec if not r["ended_early"]) / n,
            dwell_mode=max(set(entered), key=entered.count) if entered else 0,
            step_med=med(rec, "steps"),
        )
    )

lines = [
    f"# {run} 自动评估（{stamp}）",
    "",
    "由 `post_train_eval_b2w.sh` 在续训结束后自动生成。全部 200 局、Play 协议（无噪声、无外扰）、actor 1。",
    "",
    "| 组 | n | 完成率 | 到达率 | 转化率 | 圈内速度(完成) | 圈内速度(未完成) | d_path | 支付比例 | timeout | 连击众数 | 回合步数 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in rows:
    lines.append(
        f"| {r['tag']} | {r['n']} | {r['sr']:.3f} | {r['reached']:.3f} | {r['conversion']:.2f} | "
        f"{r['speed_ok']:.2f} | {r['speed_fail']:.2f} | {r['d_path']:.2f} | {r['paid_ratio']:.2f} | "
        f"{r['timeout']:.2f} | {r['dwell_mode']} | {r['step_med']:.0f} |"
    )
lines += [
    "",
    "判据（90 s 口径见 docs/reports/v1p3_model1000_eval_2026-11-27.md §4）：",
    "- 转化率 ≥ 0.6 且 圈内速度(未完成) ≤ 0.8 → 终端问题随 σ 下降自愈，可以开始障碍物方案；",
    "- 转化率停在 0.3 附近而圈内速度不动 → 缺的是刹车梯度，下一轮改 `velocity_at_goal` 或加速度势函数。",
    "",
    "原始数据：`docs/evals/*.json`；训练曲线：`logs/` 与 TensorBoard 同一个 run 目录。",
]
out = root / "docs" / "reports" / f"{run}_post_training_eval_{stamp}.md"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
PY

say "done; summary at docs/reports/${RUN_NAME}_post_training_eval_${STAMP}.md"
