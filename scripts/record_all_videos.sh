#!/usr/bin/env bash
# 四任务 × OpenArm/Piper = 8 个视频（每个独立子进程）
# 支持嵌套于 IsaacLab 或独立仓库 + ISAACLAB_PATH
set -uo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$SIMRL_ROOT/scripts/lab3_env.sh"

OUT="${OUT_DIR:-$SIMRL_ROOT/outputs/videos}"
DEMO="${DEMO_DIR:-$SIMRL_ROOT/outputs/demos}"
# 未设 STEPS 时不传 --steps，由 record_one_video.py 按任务×机型自动拉满
STEPS="${STEPS:-}"
FPS="${FPS:-30}"
WIDTH="${WIDTH:-1440}"
HEIGHT="${HEIGHT:-840}"
REQUIRE_PHYSICS="${REQUIRE_PHYSICS:-1}"

export TERM="xterm-256color"
export PYTHONUNBUFFERED=1

mkdir -p "$OUT" "$DEMO"
cd "$SIMRL_ROOT"

PY=("$SIMRL_PYTHON" -u)

TASKS=(pick_place bimanual_box soft_lift nut_thread)
ROBOTS=(openarm piper)
FAIL=0
PHYS_ARGS=(--require_physics)
if [[ "$REQUIRE_PHYSICS" == "0" ]]; then
  PHYS_ARGS=(--no-require_physics)
fi
STEP_ARGS=()
if [[ -n "$STEPS" ]]; then
  STEP_ARGS=(--steps "$STEPS")
fi

for task in "${TASKS[@]}"; do
  for robot in "${ROBOTS[@]}"; do
    echo "======== ${task} / ${robot} ========"
    set +e
    "${PY[@]}" "$SIMRL_ROOT/scripts/record_one_video.py" \
      --task "$task" --robot "$robot" --policy scripted \
      --out_dir "$OUT" --demo_dir "$DEMO" --fps "$FPS" \
      --width "$WIDTH" --height "$HEIGHT" \
      "${STEP_ARGS[@]}" \
      "${PHYS_ARGS[@]}"
    rc=$?
    set +e
    if [[ "$rc" -ne 0 ]]; then
      echo "[fail] ${task}_${robot} (exit=${rc})"
      FAIL=$((FAIL + 1))
    else
      echo "[pass] ${task}_${robot}"
    fi
  done
done

echo "======== all done (failures=${FAIL}) ========"
ls -la "$OUT"
exit "$FAIL"
