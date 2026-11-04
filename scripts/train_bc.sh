#!/usr/bin/env bash
# Robomimic BC Offline（本仓任务，关节动作空间）
# 用法:
#   ./scripts/train_bc.sh pick_place openarm
#   EPOCHS=20 ./scripts/train_bc.sh soft_lift piper
set -euo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${ISAACLAB_PATH:-}" ]]; then
  if [[ -x "$SIMRL_ROOT/../isaaclab.sh" ]]; then
    ISAACLAB_PATH="$(cd "$SIMRL_ROOT/.." && pwd)"
  fi
fi
if [[ -z "${ISAACLAB_PATH:-}" || ! -x "$ISAACLAB_PATH/isaaclab.sh" ]]; then
  echo "未找到 Isaac Lab。请设置 ISAACLAB_PATH。" >&2
  exit 1
fi

TASK="${1:-pick_place}"
ROBOT="${2:-openarm}"
shift $(( $# >= 2 ? 2 : $# )) || true

lookup() {
  case "$1:$2" in
    pick_place:openarm) echo "SimRL-Infra-PickPlace-OpenArm-v0" ;;
    pick_place:piper) echo "SimRL-Infra-PickPlace-Piper-v0" ;;
    bimanual_box:openarm) echo "SimRL-Infra-BimanualBox-OpenArm-v0" ;;
    bimanual_box:piper) echo "SimRL-Infra-BimanualBox-Piper-v0" ;;
    soft_lift:openarm) echo "SimRL-Infra-SoftLift-OpenArm-v0" ;;
    soft_lift:piper) echo "SimRL-Infra-SoftLift-Piper-v0" ;;
    nut_thread:openarm) echo "SimRL-Infra-NutThread-OpenArm-v0" ;;
    nut_thread:piper) echo "SimRL-Infra-NutThread-Piper-v0" ;;
    *) echo "" ;;
  esac
}

GYM_ID="$(lookup "$TASK" "$ROBOT")"
if [[ -z "$GYM_ID" ]]; then
  echo "未知 task/robot: $TASK $ROBOT" >&2
  exit 2
fi

DATASET="${DATASET:-$SIMRL_ROOT/outputs/robomimic/${TASK}_${ROBOT}/dataset.hdf5}"
if [[ ! -f "$DATASET" ]]; then
  echo "缺少数据集: $DATASET （先跑 demos_to_robomimic_hdf5.py）" >&2
  exit 1
fi

export TERM="${TERM:-xterm-256color}"
if [[ "$TERM" == "dumb" ]]; then export TERM=xterm-256color; fi
export SIMRL_ROOT ISAACLAB_PATH
export PYTHONPATH="$SIMRL_ROOT:$ISAACLAB_PATH/source/isaaclab:$ISAACLAB_PATH/source/isaaclab_tasks:$ISAACLAB_PATH/source/isaaclab_assets:$ISAACLAB_PATH/source/isaaclab_rl${PYTHONPATH:+:$PYTHONPATH}"
export SIMRL_REGISTER_TASKS=1

# Lab train.py 在 import 后才读 gym；通过包装脚本先注册本仓任务
EPOCH_ARGS=()
if [[ -n "${EPOCHS:-}" ]]; then
  EPOCH_ARGS=(--epochs "$EPOCHS")
fi

cd "$SIMRL_ROOT"
LOG_ROOT="$SIMRL_ROOT/logs/robomimic/${TASK}_${ROBOT}"
mkdir -p "$LOG_ROOT"
START_TS="$(date +%s)"
set +e
"$ISAACLAB_PATH/isaaclab.sh" -p "$SIMRL_ROOT/scripts/launch_robomimic_train.py" \
  --task "$GYM_ID" --algo bc --dataset "$DATASET" \
  --log_dir "robomimic/${TASK}_${ROBOT}" \
  "${EPOCH_ARGS[@]}" "$@"
BC_RC=$?
set -e
# isaaclab.sh 偶发对 Python 异常仍返回 0；用新 ckpt mtime 再门禁
NEW_CKPT="$(find "$LOG_ROOT" -name '*.pth' -newermt "@${START_TS}" 2>/dev/null | head -1 || true)"
if [[ -z "$NEW_CKPT" ]]; then
  echo "[train_bc] 未产生新的 .pth（start=$START_TS rc=$BC_RC）。检查 overwrite 提示或训练崩溃。" >&2
  exit 1
fi
echo "[train_bc] new ckpt=$NEW_CKPT"
exit "$BC_RC"
