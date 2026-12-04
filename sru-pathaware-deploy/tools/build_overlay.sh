#!/usr/bin/env bash
# ==============================================================================
# build_overlay.sh —— 在隔离的 colcon overlay 里编译 path-aware 部署包
#
# 不会改动 ~/sru-local：脚本把 rl_nav_controller 的**原始包**复制到一个临时工作区，
# 再把本目录里的 path_obs.py / 节点 / launch / config / 模型放进去、给 setup.py 打两处补丁，
# 然后 colcon build。编译产物留在临时目录里（默认保留路径并打印；--clean 删除）。
#
# 这样验证的是"把这些文件作为 sru-local 的一个分支提交之后"会得到的结果，
# 而 sru-local 的工作区始终是干净的。
#
# 用法：
#   tools/build_overlay.sh                       # 默认从 ~/sru-local 取原始包
#   tools/build_overlay.sh --sru-local /path/to/sru-local
#   tools/build_overlay.sh --work /tmp/my_overlay --clean
# ==============================================================================
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRU_LOCAL="${SRU_LOCAL:-$HOME/sru-local}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
WORK=""
CLEAN=0

usage() {
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sru-local) SRU_LOCAL="$2"; shift 2 ;;
        --work)      WORK="$2"; shift 2 ;;
        --ros-setup) ROS_SETUP="$2"; shift 2 ;;
        --clean)     CLEAN=1; shift ;;
        -h|--help)   usage 0 ;;
        *) echo "unknown argument: $1" >&2; usage 1 ;;
    esac
done

PKG_SRC="$SRU_LOCAL/go2w_nav_ros2_ws/src/rl_nav_controller"
if [[ ! -d "$PKG_SRC" ]]; then
    echo "[build_overlay] rl_nav_controller not found at $PKG_SRC" >&2
    exit 1
fi
if [[ -z "$WORK" ]]; then
    WORK="$(mktemp -d /tmp/pathaware_ws.XXXXXX)"
fi
mkdir -p "$WORK/src"

echo "[build_overlay] source package : $PKG_SRC"
echo "[build_overlay] overlay        : $WORK"

# --- 1) 原始包 + 我们的文件 ---------------------------------------------------
cp -a "$PKG_SRC" "$WORK/src/rl_nav_controller"
PKG="$WORK/src/rl_nav_controller"
cp "$DEPLOY_DIR/path_obs.py"                     "$PKG/rl_nav_controller/"
cp "$DEPLOY_DIR/ros2/rl_nav_controller_pathaware.py" "$PKG/rl_nav_controller/"
cp "$DEPLOY_DIR/ros2/path_aware.launch.py"       "$PKG/launch/"
cp "$DEPLOY_DIR/ros2/path_aware.yaml"            "$PKG/config/"
cp "$DEPLOY_DIR/models/policy.onnx" \
   "$DEPLOY_DIR/models/policy_meta.json"           "$PKG/deployment_policies/"
# The Go2W package already ships a numerically identical vae_encoder.onnx; only add one if absent.
if [[ ! -f "$PKG/deployment_policies/vae_encoder.onnx" ]]; then
    cp "$DEPLOY_DIR/models/vae_encoder.onnx" "$PKG/deployment_policies/"
fi

# --- 2) setup.py：入口 + policy_meta.json 安装项（幂等） ----------------------
python3 - "$PKG/setup.py" <<'PY'
import sys

path = sys.argv[1]
text = open(path).read()
changed = False

entry = "'rl_nav_controller_pathaware = rl_nav_controller.rl_nav_controller_pathaware:main',"
if "rl_nav_controller_pathaware" not in text:
    anchor = "'rl_nav_controller_stairs = rl_nav_controller.rl_nav_controller_stairs:main',"
    if anchor not in text:
        raise SystemExit("setup.py: cannot find the entry_points anchor")
    text = text.replace(anchor, anchor + "\n            " + entry)
    changed = True

json_line = "(os.path.join('share', package_name, 'deployment_policies'), glob('deployment_policies/*.json')),"
if "deployment_policies/*.json" not in text:
    anchor = "(os.path.join('share', package_name, 'deployment_policies'), glob('deployment_policies/*.onnx')),"
    if anchor not in text:
        raise SystemExit("setup.py: cannot find the data_files anchor")
    text = text.replace(anchor, anchor + "\n        " + json_line)
    changed = True

if changed:
    open(path, "w").write(text)
    print("[build_overlay] patched setup.py")
else:
    print("[build_overlay] setup.py already patched")
PY

# --- 3) 编译 ----------------------------------------------------------------
# ROS 2's setup.bash dereferences unset variables; `set -u` would abort it.
set +u
# shellcheck disable=SC1090
source "$ROS_SETUP"
cd "$WORK"
colcon build --packages-select rl_nav_controller --event-handlers console_cohesion+
# shellcheck disable=SC1091
source install/setup.bash
set -u

echo "[build_overlay] executables:"
ros2 pkg executables rl_nav_controller

if ! /usr/bin/python3 -c 'import onnxruntime' >/dev/null 2>&1; then
    echo "[build_overlay] WARNING: this Python has no onnxruntime; the node will only run where it is installed (the robot's sru_ws provides it)." >&2
fi

echo "[build_overlay] overlay ready: $WORK"
if [[ "$CLEAN" == "1" ]]; then
    cd /
    rm -rf "$WORK"
    echo "[build_overlay] removed $WORK"
fi
