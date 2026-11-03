#!/usr/bin/env bash
# 单组合串通：scripted 满轨 → HDF5 → Robomimic BC → export RSL init → 短 PPO
# 用法:
#   NUM_DEMOS=3 EPOCHS=20 MAX_ITERS=20 NUM_ENVS=16 ./scripts/run_bc_rsl_pipeline.sh pick_place openarm
set -euo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$SIMRL_ROOT/scripts/env_paths.sh"
TASK="${1:-pick_place}"
ROBOT="${2:-openarm}"
NUM_DEMOS="${NUM_DEMOS:-3}"
EPOCHS="${EPOCHS:-20}"
MAX_ITERS="${MAX_ITERS:-20}"
NUM_ENVS="${NUM_ENVS:-16}"
export TERM=xterm-256color

cd "$SIMRL_ROOT"
echo "[pipe] demos $TASK $ROBOT x$NUM_DEMOS"
NUM_DEMOS="$NUM_DEMOS" TASKS="$TASK" ROBOTS="$ROBOT" bash scripts/generate_scripted_demos.sh

echo "[pipe] hdf5"
"$ISAACLAB_PATH/isaaclab.sh" -p -c "pass" >/dev/null 2>&1 || true
python scripts/demos_to_robomimic_hdf5.py --task "$TASK" --robot "$ROBOT"

DATASET="$SIMRL_ROOT/outputs/robomimic/${TASK}_${ROBOT}/dataset.hdf5"
echo "[pipe] bc train"
EPOCHS="$EPOCHS" ./scripts/train_bc.sh "$TASK" "$ROBOT"

# 找最新 robomimic checkpoint
CKPT="$(find "$SIMRL_ROOT/logs/robomimic/${TASK}_${ROBOT}" -name '*.pth' 2>/dev/null | sort | tail -n 1 || true)"
if [[ -z "$CKPT" ]]; then
  CKPT="$(find "$SIMRL_ROOT/logs/robomimic" -path "*${TASK}*${ROBOT}*" -name '*.pth' 2>/dev/null | sort | tail -n 1 || true)"
fi
echo "[pipe] bc ckpt=${CKPT:-<none>}"

BC_OUT="$SIMRL_ROOT/logs/rsl_rl/bc_init/${TASK}_${ROBOT}/model_bc_init.pt"
mkdir -p "$(dirname "$BC_OUT")"
EXPORT_ARGS=(--dataset "$DATASET" --out "$BC_OUT" --task "$TASK" --robot "$ROBOT" --epochs 40)
if [[ -n "$CKPT" ]]; then
  EXPORT_ARGS+=(--bc_checkpoint "$CKPT")
fi
python scripts/export_bc_to_rsl.py "${EXPORT_ARGS[@]}"

if [[ -n "$CKPT" ]]; then
  echo "[pipe] play_bc"
  GYM_ID=$("$ISAACLAB_PATH/isaaclab.sh" -p -c "print('ok')" >/dev/null; true)
  case "$TASK:$ROBOT" in
    pick_place:openarm) GYM=SimRL-Infra-PickPlace-OpenArm-v0 ;;
    pick_place:piper) GYM=SimRL-Infra-PickPlace-Piper-v0 ;;
    bimanual_box:openarm) GYM=SimRL-Infra-BimanualBox-OpenArm-v0 ;;
    bimanual_box:piper) GYM=SimRL-Infra-BimanualBox-Piper-v0 ;;
    soft_lift:openarm) GYM=SimRL-Infra-SoftLift-OpenArm-v0 ;;
    soft_lift:piper) GYM=SimRL-Infra-SoftLift-Piper-v0 ;;
    nut_thread:openarm) GYM=SimRL-Infra-NutThread-OpenArm-v0 ;;
    nut_thread:piper) GYM=SimRL-Infra-NutThread-Piper-v0 ;;
  esac
  "$ISAACLAB_PATH/isaaclab.sh" -p "$SIMRL_ROOT/scripts/play_bc.py" \
    --task "$GYM" --checkpoint "$CKPT" --num_rollouts 2 --horizon 200 --headless \
    --out "$SIMRL_ROOT/outputs/eval_bc_${TASK}_${ROBOT}.json" || true
fi

echo "[pipe] rsl short train with BC_INIT"
BC_INIT="$BC_OUT" NUM_ENVS="$NUM_ENVS" MAX_ITERS="$MAX_ITERS" \
  ./scripts/train_rsl_rl.sh "$TASK" "$ROBOT" --run_name "bc_ft_${ROBOT}"

echo "[pipe] done $TASK $ROBOT"
