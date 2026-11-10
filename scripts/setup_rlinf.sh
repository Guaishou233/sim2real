#!/usr/bin/env bash
# 准备 RLinf 源码，并以 --no-deps 装进 lab3。
# 算法依赖由 setup_lab3.sh 的 Isaac Lab rlinf extra 提供，避免改写 torch / hydra。
set -euo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RLINF_GIT_URL="${RLINF_GIT_URL:-https://github.com/RLinf/RLinf.git}"
# 与当前可用的 RLinf 检出一致。
RLINF_REV="${RLINF_REV:-f6c0dafbf321cbd876ffe1c90b378bfd33ddd594}"

if [[ -n "${RLINF_DIR:-}" && -d "${RLINF_DIR}/rlinf" ]]; then
  RLINF_DIR="$(cd "$RLINF_DIR" && pwd)"
elif [[ -d "$SIMRL_ROOT/../RLinf/rlinf" ]]; then
  RLINF_DIR="$(cd "$SIMRL_ROOT/../RLinf" && pwd)"
elif [[ -d "$SIMRL_ROOT/third_party/RLinf/rlinf" ]]; then
  RLINF_DIR="$(cd "$SIMRL_ROOT/third_party/RLinf" && pwd)"
else
  RLINF_DIR="$SIMRL_ROOT/third_party/RLinf"
  if [[ -e "$RLINF_DIR" ]]; then
    echo "[rlinf] $RLINF_DIR 已存在，但不是 RLinf 源码。" >&2
    exit 1
  fi
  echo "[rlinf] 克隆 $RLINF_REV -> $RLINF_DIR"
  mkdir -p "$(dirname "$RLINF_DIR")"
  git init "$RLINF_DIR"
  git -C "$RLINF_DIR" remote add origin "$RLINF_GIT_URL"
  git -C "$RLINF_DIR" fetch --depth 1 origin "$RLINF_REV"
  git -C "$RLINF_DIR" checkout --detach FETCH_HEAD
fi
echo "[rlinf] 源码: $RLINF_DIR"

DST_ENV="$RLINF_DIR/examples/embodiment/config/env"
if [[ -d "$DST_ENV" ]]; then
  for f in pick_place bimanual_box soft_lift nut_thread; do
    ln -sfn "$SIMRL_ROOT/simulation_rl_infra/rlinf/configs/env/${f}.yaml" "$DST_ENV/l_infra_${f}.yaml"
    echo "[rlinf] linked env/l_infra_${f}.yaml"
  done
fi

# shellcheck disable=SC1091
source "$SIMRL_ROOT/scripts/lab3_env.sh"
if [[ -n "${SIMRL_PYTHON:-}" && -x "$SIMRL_PYTHON" ]] && command -v uv >/dev/null 2>&1; then
  echo "[rlinf] 可编辑安装 rlinf（不改写已有依赖）..."
  uv pip install --python "$SIMRL_PYTHON" -e "$RLINF_DIR" --no-deps
else
  echo "[rlinf] 尚未找到 lab3 Python。先运行 ./scripts/setup_lab3.sh，再执行本脚本。" >&2
fi
