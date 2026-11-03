#!/usr/bin/env bash
# 四任务 × 双机型批量 scripted 满轨（供 Robomimic BC / RSL）
# 用法:
#   NUM_DEMOS=5 bash scripts/generate_scripted_demos.sh
#   NUM_DEMOS=5 TASKS=pick_place ROBOTS=openarm bash scripts/generate_scripted_demos.sh
set -uo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${ISAACLAB_PATH:-}" ]]; then
  if [[ -x "$SIMRL_ROOT/../isaaclab.sh" ]]; then
    ISAACLAB_PATH="$(cd "$SIMRL_ROOT/.." && pwd)"
  else
    ISAACLAB_PATH=""
  fi
fi

OUT="${OUT_DIR:-$SIMRL_ROOT/outputs/demos/full}"
FAILED="${FAILED_DIR:-$SIMRL_ROOT/outputs/demos/failed}"
NUM_DEMOS="${NUM_DEMOS:-5}"
SEED0="${SEED0:-0}"
export TERM=xterm-256color
export PYTHONUNBUFFERED=1
export SIMRL_ROOT
export ISAACLAB_PATH

PY_PATH="$SIMRL_ROOT"
if [[ -n "$ISAACLAB_PATH" ]]; then
  PY_PATH="$SIMRL_ROOT:$ISAACLAB_PATH/source/isaaclab:$ISAACLAB_PATH/source/isaaclab_tasks:$ISAACLAB_PATH/source/isaaclab_assets:$ISAACLAB_PATH/source/isaaclab_rl"
fi
export PYTHONPATH="$PY_PATH${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$OUT" "$FAILED"
cd "$SIMRL_ROOT"

if [[ -n "$ISAACLAB_PATH" && -x "$ISAACLAB_PATH/isaaclab.sh" ]]; then
  PY=("$ISAACLAB_PATH/isaaclab.sh" -p)
else
  PY=(python -u)
fi

if [[ -n "${TASKS:-}" ]]; then
  read -r -a TASK_ARR <<< "$TASKS"
else
  TASK_ARR=(pick_place bimanual_box soft_lift nut_thread)
fi
if [[ -n "${ROBOTS:-}" ]]; then
  read -r -a ROBOT_ARR <<< "$ROBOTS"
else
  ROBOT_ARR=(openarm piper)
fi

FAIL=0
PASS=0
for task in "${TASK_ARR[@]}"; do
  for robot in "${ROBOT_ARR[@]}"; do
    for ((i = 0; i < NUM_DEMOS; i++)); do
      seed=$((SEED0 + i))
      echo "======== ${task} / ${robot} seed=${seed} ========"
      set +e
      "${PY[@]}" "$SIMRL_ROOT/scripts/teleop_demo.py" \
        --task "$task" --robot "$robot" --policy scripted \
        --seed "$seed" --out_dir "$OUT" --failed_dir "$FAILED" \
        --headless --no-record
      rc=$?
      set +e
      if [[ "$rc" -ne 0 ]]; then
        echo "[fail] ${task}_${robot}_seed${seed} (exit=${rc})"
        FAIL=$((FAIL + 1))
      else
        echo "[pass] ${task}_${robot}_seed${seed}"
        PASS=$((PASS + 1))
      fi
    done
  done
done

echo "======== demos done pass=${PASS} fail=${FAIL} ========"
ls -la "$OUT" | tail -n 30
# 有成功轨即不因个别失败使整批失败码非零到不可用；报告失败数
exit 0
