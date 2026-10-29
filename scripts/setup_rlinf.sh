#!/usr/bin/env bash
# 拉取 / 链接 RLinf，并注册一期业务任务扩展模块
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RLINF_DIR="${RLINF_DIR:-$ROOT/third_party/RLinf}"
L_INFRA="$ROOT/simulation_rl_infra"

if [[ ! -d "$RLINF_DIR/.git" ]]; then
  echo "[setup] cloning RLinf into $RLINF_DIR ..."
  mkdir -p "$(dirname "$RLINF_DIR")"
  GIT_HTTP_VERSION=1.1 git clone --depth 1 https://github.com/RLinf/RLinf.git "$RLINF_DIR"
else
  echo "[setup] RLinf already present: $RLINF_DIR"
fi

# 将业务 env yaml 软链到 RLinf embodiment config（若目录存在）
DST_ENV="$RLINF_DIR/examples/embodiment/config/env"
if [[ -d "$DST_ENV" ]]; then
  for f in pick_place bimanual_box soft_lift nut_thread; do
    ln -sfn "$L_INFRA/simulation_rl_infra/rlinf/configs/env/${f}.yaml" "$DST_ENV/l_infra_${f}.yaml"
    echo "[setup] linked env/l_infra_${f}.yaml"
  done
fi

echo
echo "使用方式："
echo "  export RLINF_EXT_MODULE=simulation_rl_infra.rlinf.extension"
echo "  cd $RLINF_DIR"
echo "  # 按官方 embodiment 脚本启动，env 选择 l_infra_pick_place 等"
echo
echo "本地也可直接："
echo "  python -c 'from simulation_rl_infra.rlinf import register; print(register())'"
echo "  ./scripts/train_rlinf.sh mlp pick_place piper"
echo "  ./scripts/train_rlinf.sh va pick_place piper"
echo "  ./scripts/train_rlinf.sh val pick_place piper"
echo "  MODEL_PATH=/path/to/gr00t-checkpoint ./scripts/train_rlinf.sh gr00t pick_place openarm"
