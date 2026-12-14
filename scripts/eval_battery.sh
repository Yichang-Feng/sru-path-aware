#!/usr/bin/env bash
# Standardized post-training evaluation battery.
#   Normative spec: docs/ops/eval_protocol.md
#   Usage: scripts/eval_battery.sh --checkpoint <abs>.pt --tag <tag> [--tests A1,A2,B1,B2,C1]
#                                  [--parallel 2|3] [--num_envs 48] [--seed 7]
#                                  [--ref <ref-tag>] [--allow-with-training] [--dry-run]
#
# Concurrency (measured 2026-12-14 on the 24 GB card): mixed/maze tests peak at ~7.6-7.8 GiB,
# stairs tests at ~11.9 GiB. The gate takes the next test's declared peak and this battery's
# measured per-job footprint (plus margin) and waits instead of OOMing; stairs tests therefore
# serialize while mixed/maze tests share the card. Never run alongside training unless
# --allow-with-training (forces --parallel 1).
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${ENV_DIR:-/home/yichangfeng/miniforge3/envs/sru-pathaware}"
TASK="Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0"
EVALS="${EVALS_DIR:-$ROOT/docs/evals}"
LOGS="${LOGS_DIR:-$ROOT/logs}"
LAUNCHER="${LAUNCHER:-./isaaclab.sh}"   # test hook: override to stub the sim out
ORDER="C1 A1 A2 B1 B2"          # longest first so the tail of the battery is short
# Measured 2026-12-14 on the 24 GB card (peak nvidia-smi used, minus a concurrent 11.5 GiB play):
#   mixed/maze-style tests ~7.6-7.8 GiB; stairs tests ~11.9 GiB (large position tables).
# The gate takes the max of the declared want for the next test and the measured per-job footprint
# of this battery's own processes, so small tests share the card and stairs tests serialize.
PER_JOB_MIN_MIB=7000
GPU_MARGIN_MIB=1500

SEED=7
NUM_ENVS=48
PARALLEL=2
CHECKPOINT=""
TAG=""
TESTS="A1,A2,B1,B2,C1"
REF=""
DRY=0
ALLOW_TRAIN=0

usage() {
  sed -n '2,6p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --tests) TESTS="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --num_envs) NUM_ENVS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --ref) REF="$2"; shift 2 ;;
    --allow-with-training) ALLOW_TRAIN=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[ -n "$CHECKPOINT" ] && [ -n "$TAG" ] || { usage >&2; exit 2; }
[ -f "$CHECKPOINT" ] || { echo "FATAL: checkpoint not found: $CHECKPOINT" >&2; exit 2; }
case "$SEED" in *[!0-9]*) echo "FATAL: --seed must be an integer" >&2; exit 2 ;; esac
case "$PARALLEL" in 1|2|3) ;; *) echo "FATAL: --parallel must be 1, 2 or 3" >&2; exit 2 ;; esac

test_name() {
  case "$1" in
    A1) echo mixed_deploy200 ;;
    A2) echo mixed_h010_200 ;;
    B1) echo stairs_h010_200 ;;
    B2) echo stairs_deploy200 ;;
    C1) echo prop_maze400 ;;
    *) return 1 ;;
  esac
}

test_args() {
  case "$1" in
    A1) echo "--episodes 200" ;;
    A2) echo "--episodes 200 --stair_step_min 0.1 --stair_step_max 0.12" ;;
    B1) echo "--episodes 200 --terrain_only stairs --stair_step_min 0.1 --stair_step_max 0.12" ;;
    B2) echo "--episodes 200 --terrain_only stairs" ;;
    C1) echo "--episodes 400 --terrain_only maze" ;;
    *) return 1 ;;
  esac
}

test_extra_env() {
  case "$1" in
    C1) echo "GO2W_BLOCKER_MODE=episode_prop GO2W_BLOCKER_PROB_START=1 GO2W_BLOCKER_PROB_END=1 GO2W_BLOCKER_CURRICULUM_ITERS=1" ;;
    *) echo "" ;;
  esac
}

# Peak GPU footprint each test needs (MiB), measured 2026-12-14; see the header comment.
test_gpu_want() {
  case "$1" in
    A1|A2) echo 8000 ;;
    B1|B2) echo 12000 ;;
    C1) echo 8500 ;;
    *) echo 12000 ;;
  esac
}

# ---- resolve requested tests -------------------------------------------------
PENDING=()
for id in $(echo "$TESTS" | tr ',' ' '); do
  test_args "$id" >/dev/null || { echo "FATAL: unknown test id '$id'" >&2; exit 2; }
done
for id in $ORDER; do
  case ",$TESTS," in *",$id,"*) PENDING+=("$id") ;; esac
done
[ ${#PENDING[@]} -gt 0 ] || { echo "FATAL: no tests selected" >&2; exit 2; }

# ---- GPU helpers -------------------------------------------------------------
gpu_free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '
}
# GPU memory held by *this battery's* eval processes only (their cmdline carries the --out tag).
# External users (training, play.py, another session's eval) must not inflate the per-job estimate.
our_gpu_used_mib() {
  local total=0 pid mem
  while IFS=, read -r pid mem; do
    pid="${pid// /}"; mem="${mem// /}"
    [ -n "$pid" ] || continue
    if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -qF -- "$TAG"; then
      total=$((total + mem))
    fi
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
  echo "$total"
}
training_running() {
  pgrep -f "sru-navigation-sim/scripts/train.py" >/dev/null 2>&1
}

if training_running; then
  if [ "$ALLOW_TRAIN" -eq 0 ]; then
    echo "FATAL: a training process is running (13.6-15.7 GiB). Stop it first, or pass" >&2
    echo "       --allow-with-training to run the battery one job at a time." >&2
    exit 3
  fi
  echo "[battery] training detected; --allow-with-training set -> forcing --parallel 1"
  PARALLEL=1
fi

# ---- plan --------------------------------------------------------------------
echo "[battery] tag=$TAG seed=$SEED num_envs=$NUM_ENVS parallel=$PARALLEL tests=${PENDING[*]}"
echo "[battery] checkpoint=$CHECKPOINT"
for id in "${PENDING[@]}"; do
  echo "  $id $(test_name "$id"): $(test_args "$id")"
done

if [ "$DRY" -eq 1 ]; then
  echo "[battery] dry run: nothing launched"
  exit 0
fi

mkdir -p "$EVALS" "$LOGS"
RCDIR="$(mktemp -d)"
declare -A TEST_PID TEST_RC TEST_START TEST_END

launch_one() {
  local id="$1" name extra args out js log
  name="$(test_name "$id")"
  extra="$(test_extra_env "$id")"
  args="$(test_args "$id")"
  out="$EVALS/${TAG}_${name}_seed${SEED}.md"
  js="$EVALS/${TAG}_${name}_seed${SEED}.json"
  log="$LOGS/eval_${TAG}_${name}.log"
  TEST_START[$id]=$(date +%s)
  echo "[battery] $(date +%H:%M:%S) launch $id -> $log"
  # shellcheck disable=SC2086  # $extra / $args are intentional word lists
  (
    cd "$ROOT/IsaacLab" || exit 9
    env $extra PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
        GO2W_ASTAR_MODE=grid_fallback GO2W_DETOUR_REWARD=1 \
        PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
        "$LAUNCHER" -p "$ROOT/sru-navigation-sim/scripts/eval_policy.py" \
        --task "$TASK" --checkpoint "$CHECKPOINT" --num_envs "$NUM_ENVS" \
        --episode_length_s 90 --headless --goal_dwell_steps 3 --terrain_seed "$SEED" \
        $args --out "$out" --dump_json "$js" > "$log" 2>&1
    echo $? > "$RCDIR/$id.rc"
  ) &
  TEST_PID[$id]=$!
}

# Wait until a just-launched job has actually taken GPU memory, so the next gate check sees it.
settle_job() {
  local pre="$1" pid="$2" now
  local i
  for i in $(seq 1 90); do
    kill -0 "$pid" 2>/dev/null || return 0
    now=$(gpu_free_mib)
    [ $((pre - now)) -ge 3000 ] && return 0
    sleep 4
  done
}

# Gate: free memory must fit the next test's declared peak and the measured footprint of the jobs
# already running (whichever is larger), plus a margin. This lets 7-8 GiB tests share the card
# while 12 GiB stairs tests serialize, without ever trusting a static number.
gate_ok() {
  local tid="$1" n_running="$2" need free used per
  need=$(test_gpu_want "$tid")
  if [ "$n_running" -gt 0 ]; then
    used=$(our_gpu_used_mib)
    per=$((used / n_running))
    [ "$per" -lt "$PER_JOB_MIN_MIB" ] && per="$PER_JOB_MIN_MIB"
    [ "$per" -gt "$need" ] && need="$per"
  fi
  need=$((need + GPU_MARGIN_MIB))
  local i
  for i in $(seq 1 360); do
    free=$(gpu_free_mib)
    [ "$free" -ge "$need" ] && return 0
    # Report once a minute, not every poll.
    [ $((i % 12)) -eq 1 ] && echo "[battery] gpu free=${free}MiB < need=${need}MiB, waiting..."
    sleep 5
  done
  return 1
}

BASE_FREE=$(gpu_free_mib)
echo "[battery] gpu free at start: ${BASE_FREE}MiB"
RUNNING=()   # entries "pid:id"
FAILED_TESTS=()

while [ ${#PENDING[@]} -gt 0 ] || [ ${#RUNNING[@]} -gt 0 ]; do
  while [ ${#PENDING[@]} -gt 0 ] && [ ${#RUNNING[@]} -lt "$PARALLEL" ]; do
    if training_running && [ "$ALLOW_TRAIN" -eq 0 ]; then
      echo "FATAL: a training process started mid-battery; aborting remaining tests" >&2
      exit 3
    fi
    if ! gate_ok "${PENDING[0]}" "${#RUNNING[@]}"; then
      id="${PENDING[0]}"; PENDING=("${PENDING[@]:1}")
      echo "[battery] gate timed out before $id; marking as failed" >&2
      TEST_RC[$id]=3
      echo 3 > "$RCDIR/$id.rc"
      FAILED_TESTS+=("$id")
      continue
    fi
    id="${PENDING[0]}"; PENDING=("${PENDING[@]:1}")
    pre=$(gpu_free_mib)
    launch_one "$id"
    settle_job "$pre" "${TEST_PID[$id]}"
    RUNNING+=("${TEST_PID[$id]}:$id")
  done

  [ ${#RUNNING[@]} -gt 0 ] || continue
  wait -n || true
  STILL=()
  for entry in "${RUNNING[@]}"; do
    pid="${entry%%:*}"; id="${entry##*:}"
    # A reaped-but-not-waited child is a zombie; `kill -0` still succeeds on it, so also check state.
    state="$(ps -o stat= -p "$pid" 2>/dev/null | cut -c1)"
    if kill -0 "$pid" 2>/dev/null && [ "$state" != "Z" ]; then
      STILL+=("$entry")
    else
      TEST_END[$id]=$(date +%s)
      TEST_RC[$id]=$(cat "$RCDIR/$id.rc" 2>/dev/null || echo 1)
      # isaaclab.sh can exit 0 even when the sim crashed (e.g. CUDA OOM mid-run). A run only
      # counts when its per-episode JSON actually exists.
      json="$EVALS/${TAG}_$(test_name "$id")_seed${SEED}.json"
      if [ "${TEST_RC[$id]}" -eq 0 ] && [ ! -s "$json" ]; then
        echo "[battery] $id exited 0 but produced no JSON (sim crash?) -> treated as failed"
        TEST_RC[$id]=4
      fi
      if [ "${TEST_RC[$id]}" -eq 0 ]; then
        echo "[battery] $(date +%H:%M:%S) done $id ($(( TEST_END[$id] - TEST_START[$id] ))s)"
      else
        echo "[battery] $(date +%H:%M:%S) FAILED $id rc=${TEST_RC[$id]} (see $LOGS/eval_${TAG}_$(test_name "$id").log)"
        FAILED_TESTS+=("$id")
      fi
    fi
  done
  RUNNING=("${STILL[@]}")
done

# ---- manifest ----------------------------------------------------------------
python3 - "$EVALS/${TAG}_manifest.json" "$TAG" "$CHECKPOINT" "$SEED" "$NUM_ENVS" "$TESTS" "$PARALLEL" "$RCDIR" <<'PY'
import hashlib, json, os, sys, time
manifest, tag, ckpt, seed, nenv, tests, par, rcdir = sys.argv[1:]
md5 = hashlib.md5(open(ckpt, "rb").read()).hexdigest()
def read_rc(path):
    try:
        return int(open(path).read().strip())
    except Exception:
        return None
record = {
    "tag": tag,
    "checkpoint": ckpt,
    "checkpoint_md5": md5,
    "seed": int(seed),
    "num_envs": int(nenv),
    "parallel": int(par),
    "requested_tests": [t for t in tests.split(",") if t],
    "finished_at": time.strftime("%F %T"),
    "runs": {},
}
for f in sorted(os.listdir(rcdir)):
    if not f.endswith(".rc"):
        continue
    tid = f[:-3]
    record["runs"][tid] = {"rc": read_rc(os.path.join(rcdir, f))}
json.dump(record, open(manifest, "w"), indent=2)
print("[battery] manifest:", manifest)
PY
rm -rf "$RCDIR"

# ---- scoreboard --------------------------------------------------------------
if [ -f "$ROOT/scripts/summarize_eval_battery.py" ]; then
  if [ -n "$REF" ]; then
    python3 "$ROOT/scripts/summarize_eval_battery.py" --tag "$TAG" --seed "$SEED" \
      --evals-dir "$EVALS" --ref "$REF" || true
  else
    python3 "$ROOT/scripts/summarize_eval_battery.py" --tag "$TAG" --seed "$SEED" \
      --evals-dir "$EVALS" || true
  fi
fi

if [ ${#FAILED_TESTS[@]} -gt 0 ]; then
  echo "[battery] FAILED tests: ${FAILED_TESTS[*]}" >&2
  exit 1
fi
echo "[battery] all requested tests completed"
