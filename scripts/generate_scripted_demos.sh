#!/usr/bin/env bash
# 四任务 × 双机型批量 scripted 满轨（供 Robomimic BC / RSL）
# 用法:
#   NUM_DEMOS=5 bash scripts/generate_scripted_demos.sh
#   NUM_DEMOS=5 TASKS=pick_place ROBOTS=openarm bash scripts/generate_scripted_demos.sh
set -uo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$SIMRL_ROOT/scripts/lab3_env.sh"

OUT="${OUT_DIR:-$SIMRL_ROOT/outputs/demos/full}"
FAILED="${FAILED_DIR:-$SIMRL_ROOT/outputs/demos/failed}"
NUM_DEMOS="${NUM_DEMOS:-5}"
SEED0="${SEED0:-0}"
# 至少保留多少条 success&&physics_ok；不足则非零退出（A13）
MIN_KEPT="${MIN_KEPT:-1}"
export TERM=xterm-256color
export PYTHONUNBUFFERED=1

mkdir -p "$OUT" "$FAILED"
cd "$SIMRL_ROOT"

PY=("$SIMRL_PYTHON" -u)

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
      # 以落盘 kept 为准（A13）
      log_one="$SIMRL_ROOT/outputs/_demo_${task}_${robot}_${seed}.log"
      "${PY[@]}" "$SIMRL_ROOT/scripts/teleop_demo.py" \
        --task "$task" --robot "$robot" --policy scripted \
        --seed "$seed" --out_dir "$OUT" --failed_dir "$FAILED" \
        --no-record >"$log_one" 2>&1
      rc=$?
      set +e
      kept_line="$(grep -E 'kept=(True|False)' "$log_one" | tail -1 || true)"
      if echo "$kept_line" | grep -q 'kept=True'; then
        echo "[pass] ${task}_${robot}_seed${seed} (exit=${rc}) ${kept_line}"
        PASS=$((PASS + 1))
      else
        echo "[fail] ${task}_${robot}_seed${seed} (exit=${rc}) ${kept_line:-no kept= line}"
        FAIL=$((FAIL + 1))
      fi
    done
  done
done

echo "======== demos done pass=${PASS} fail=${FAIL} ========"
ls -la "$OUT" | tail -n 30
if [[ "$PASS" -lt "$MIN_KEPT" ]]; then
  echo "[fail] kept=${PASS} < MIN_KEPT=${MIN_KEPT}" >&2
  exit 1
fi
# 个别失败可接受，但报告失败数；整批 kept 不足才非零
exit 0
