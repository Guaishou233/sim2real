#!/usr/bin/env bash
# 一键创建 Isaac Lab 3 的 uv 环境，并安装本仓库。
#
# 默认结果：
#   虚拟环境  ~/.venvs/lab3     （Python 3.12，uv 管理）
#   Isaac Lab v3.0.0         （已有源码则复用，否则克隆到 third_party/IsaacLab）
#   依赖      Isaac Sim 6.2、录像、Robomimic、RLinf、软体四面体、pytest
#   本仓库    可编辑安装（含 dev extra）
#   RLinf     复用已有检出，否则克隆到 third_party/RLinf 后 --no-deps 安装
#
# 用法（仓库根，或任意目录）:
#   ./scripts/setup_lab3.sh
#   ISAACLAB_PATH=/path/to/IsaacLab ./scripts/setup_lab3.sh
#   ./scripts/setup_lab3.sh --force
#
# 环境变量:
#   LAB3_VENV         虚拟环境目录，默认 $HOME/.venvs/lab3
#   ISAACLAB_PATH     已有 Isaac Lab 源码根（内含 source/isaaclab）
#   ISAACLAB_GIT_URL  克隆地址，默认 https://github.com/isaac-sim/IsaacLab.git
#   ISAACLAB_REV      克隆修订，默认 v3.0.0
#   LAB3_EXTRAS       逗号分隔的 uv extra，默认 isaacsim,video,mimic,rlinf,tetrahedralization
#   LAB3_FROZEN       1（默认）按 uv.lock 安装；0 允许 uv 更新锁文件
#   RLINF_DIR         已有 RLinf 源码；未设置时探测仓库旁的 RLinf，再否则克隆
#   RLINF_REV         克隆提交，默认与当前可用检出一致
#   UV_HTTP_TIMEOUT   下载超时秒数，默认 600
set -euo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAB3_VENV="${LAB3_VENV:-${HOME}/.venvs/lab3}"
ISAACLAB_GIT_URL="${ISAACLAB_GIT_URL:-https://github.com/isaac-sim/IsaacLab.git}"
ISAACLAB_REV="${ISAACLAB_REV:-v3.0.0}"
LAB3_EXTRAS="${LAB3_EXTRAS:-isaacsim,video,mimic,rlinf,tetrahedralization}"
FORCE="${FORCE:-0}"
LAB3_FROZEN="${LAB3_FROZEN:-1}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"

usage() {
  cat <<EOF
用法: ./scripts/setup_lab3.sh [选项]

创建 Isaac Lab 3（${ISAACLAB_REV}）的 uv 环境，并装上本仓库用到的依赖：
Isaac Sim、录像、Robomimic、RLinf、软体四面体网格、pytest。
默认环境目录: \$HOME/.venvs/lab3

选项:
  --venv PATH       虚拟环境目录（也可用 LAB3_VENV）
  --isaaclab PATH   已有 Isaac Lab 源码根（也可用 ISAACLAB_PATH）
  --force           环境里已有 Isaac Lab 时仍按锁定版本重装依赖
  -h, --help        显示本说明

首次运行会下载 uv 管理的 Python 3.12 和 Isaac Sim 轮子，需要网络，耗时和磁盘占用都比较大。
系统要求: Ubuntu 22.04+（glibc >= 2.35）、NVIDIA 驱动 580.65.06+。
建议预先安装: sudo apt install git git-lfs build-essential cmake
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --force) FORCE=1; shift ;;
    --venv)
      [[ $# -ge 2 ]] || { echo "缺少 --venv 的路径" >&2; exit 2; }
      LAB3_VENV="$2"
      shift 2
      ;;
    --isaaclab)
      [[ $# -ge 2 ]] || { echo "缺少 --isaaclab 的路径" >&2; exit 2; }
      ISAACLAB_PATH="$2"
      shift 2
      ;;
    *)
      echo "未知参数: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

is_isaaclab_root() {
  [[ -d "$1/source/isaaclab" ]]
}

die() {
  echo "[setup] $*" >&2
  exit 1
}

echo "[setup] 仓库: $SIMRL_ROOT"
echo "[setup] 环境: $LAB3_VENV"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  die "当前在 conda 环境中（$CONDA_PREFIX）。请先 conda deactivate，再运行本脚本。"
fi

glibc_ver="$(ldd --version 2>&1 | awk 'NR==1 { print $NF }')"
if [[ -n "$glibc_ver" ]]; then
  glibc_ok="$(awk -v v="$glibc_ver" 'BEGIN { split(v, a, "."); print (a[1] > 2 || (a[1] == 2 && a[2] >= 35)) ? "yes" : "no" }')"
  if [[ "$glibc_ok" != "yes" ]]; then
    die "glibc ${glibc_ver} 低于 Isaac Sim 6.2 要求的 2.35。请使用 Ubuntu 22.04 或更新的系统。"
  fi
fi

avail_kb="$(df -Pk "$HOME" 2>/dev/null | awk 'NR==2 { print $4 }')"
if [[ -n "$avail_kb" && "$avail_kb" -lt 26214400 ]]; then
  echo "[setup] 主目录所在分区剩余空间不足约 25 GB。Isaac Sim 轮子较大，安装可能中途失败。" >&2
fi

missing_tools=()
command -v git >/dev/null 2>&1 || missing_tools+=(git)
command -v cmake >/dev/null 2>&1 || missing_tools+=(cmake)
command -v gcc >/dev/null 2>&1 || missing_tools+=(build-essential)
if [[ ${#missing_tools[@]} -gt 0 ]]; then
  echo "[setup] 建议先安装系统包: sudo apt install git git-lfs ${missing_tools[*]}" >&2
fi
command -v git >/dev/null 2>&1 || die "未找到 git。"

if ! command -v uv >/dev/null 2>&1; then
  if [[ -x "${HOME}/.local/bin/uv" ]]; then
    export PATH="${HOME}/.local/bin:${PATH}"
  else
    echo "[setup] 安装 uv ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
fi
command -v uv >/dev/null 2>&1 || die "uv 安装后仍不在 PATH 中。请把 ~/.local/bin 加入 PATH 后重试。"
echo "[setup] $(uv --version)"

if [[ -n "${ISAACLAB_PATH:-}" ]]; then
  ISAACLAB_PATH="$(cd "$ISAACLAB_PATH" && pwd)"
  is_isaaclab_root "$ISAACLAB_PATH" || die "ISAACLAB_PATH 不是 Isaac Lab 源码根: $ISAACLAB_PATH"
else
  found=""
  for candidate in \
    "$SIMRL_ROOT/third_party/IsaacLab" \
    "$SIMRL_ROOT/../platform/IsaacLab" \
    "$SIMRL_ROOT/../IsaacLab" \
    "$SIMRL_ROOT/.."
  do
    if is_isaaclab_root "$candidate"; then
      found="$(cd "$candidate" && pwd)"
      break
    fi
  done
  if [[ -n "$found" ]]; then
    ISAACLAB_PATH="$found"
  else
    ISAACLAB_PATH="$SIMRL_ROOT/third_party/IsaacLab"
    if [[ -e "$ISAACLAB_PATH" ]]; then
      die "$ISAACLAB_PATH 已存在，但不是 Isaac Lab 源码。请移走该目录，或设置 ISAACLAB_PATH。"
    fi
    echo "[setup] 克隆 Isaac Lab ${ISAACLAB_REV} -> $ISAACLAB_PATH"
    if ! command -v git-lfs >/dev/null 2>&1; then
      echo "[setup] 未找到 git-lfs。源码会继续克隆；仓库里的 LFS 文件会保持指针。运行时资产走 Nucleus。" >&2
      export GIT_LFS_SKIP_SMUDGE=1
    fi
    mkdir -p "$(dirname "$ISAACLAB_PATH")"
    git clone --depth 1 --branch "$ISAACLAB_REV" "$ISAACLAB_GIT_URL" "$ISAACLAB_PATH"
  fi
fi
echo "[setup] Isaac Lab: $ISAACLAB_PATH"

if [[ ! -x "$LAB3_VENV/bin/python" ]]; then
  echo "[setup] 创建虚拟环境（Python 3.12）..."
  mkdir -p "$(dirname "$LAB3_VENV")"
  uv venv --python 3.12 --seed "$LAB3_VENV"
fi
py_ok="$("$LAB3_VENV/bin/python" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
[[ "$py_ok" == "3.12" ]] || die "$LAB3_VENV 的 Python 是 ${py_ok}，需要 3.12。请换一个 LAB3_VENV，或删除该目录后重跑。"

export VIRTUAL_ENV="$LAB3_VENV"
export PATH="$LAB3_VENV/bin:${PATH}"
hash -r || true

python_has() {
  "$LAB3_VENV/bin/python" -c 'import importlib.util, sys
need = sys.argv[1:]
missing = [n for n in need if importlib.util.find_spec(n) is None]
sys.exit(0 if not missing else 1)' "$@"
}

extras=()
IFS=',' read -r -a extra_names <<< "$LAB3_EXTRAS"
for name in "${extra_names[@]}"; do
  name="${name//[[:space:]]/}"
  [[ -n "$name" ]] && extras+=(--extra "$name")
done

# 这几项由 Isaac Lab 的 extra 提供。缺任何一个就同步；已齐则只补本仓库和 RLinf。
heavy_ok=0
if [[ "$FORCE" != "1" ]] && python_has isaaclab isaacsim robomimic ray pytetwild; then
  heavy_ok=1
fi

if [[ "$heavy_ok" == "1" ]]; then
  echo "[setup] Isaac Sim、Robomimic、RLinf 依赖和软体网格已在环境中，跳过 uv sync。要重装请加 --force。"
else
  sync_cmd=(uv sync --active)
  if [[ "$FORCE" != "1" ]] && python_has isaaclab; then
    # 保留环境里多出来的包，只补上缺少的 extra。
    sync_cmd+=(--inexact)
  fi
  if [[ "$LAB3_FROZEN" == "1" && -f "$ISAACLAB_PATH/uv.lock" ]]; then
    sync_cmd+=(--frozen)
  fi
  if [[ ${#extras[@]} -gt 0 ]]; then
    sync_cmd+=("${extras[@]}")
  fi
  echo "[setup] 在 Isaac Lab 中安装依赖: ${sync_cmd[*]}"
  (
    cd "$ISAACLAB_PATH"
    "${sync_cmd[@]}"
  )
fi

echo "[setup] 可编辑安装 simulation-rl-infra（含 pytest）..."
uv pip install --python "$LAB3_VENV/bin/python" -e "${SIMRL_ROOT}[dev]"
if ! python_has moviepy; then
  echo "[setup] 安装录像依赖 moviepy ..."
  uv pip install --python "$LAB3_VENV/bin/python" "moviepy>=1.0.3,<2.0.0.dev0"
fi

echo "[setup] 准备 RLinf 源码 ..."
"$SIMRL_ROOT/scripts/setup_rlinf.sh"

"$LAB3_VENV/bin/python" -c 'import importlib.util, sys
need = ("isaaclab", "isaacsim", "robomimic", "ray", "moviepy", "pytetwild", "pytest", "rlinf", "simulation_rl_infra")
missing = [n for n in need if importlib.util.find_spec(n) is None]
if missing:
    sys.exit("缺少模块: " + ", ".join(missing))
print("[setup] 导入检查通过: " + ", ".join(need))'

cat <<EOF

[setup] 完成。
  LAB3_VENV=$LAB3_VENV
  ISAACLAB_PATH=$ISAACLAB_PATH

下一步:
  source "$LAB3_VENV/bin/activate"
  source "$SIMRL_ROOT/scripts/env_paths.sh"
  export OMNI_KIT_ACCEPT_EULA=yes
  "\$SIMRL_PYTHON" -m pytest -q "\$SIMRL_ROOT/tests/test_joint_actions.py" "\$SIMRL_ROOT/tests/test_robot_asset_adapter.py" "\$SIMRL_ROOT/tests/test_box_flip.py"
EOF
