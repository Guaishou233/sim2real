#!/usr/bin/env bash
# 四任务 × OpenArm/Piper = 8 个视频（每个独立子进程）
# 支持嵌套于 IsaacLab 或独立仓库 + ISAACLAB_PATH
set -uo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 若设了 ISAACLAB_PATH 用它；否则若上一级有 isaaclab.sh 则视为嵌套布局
if [[ -z "${ISAACLAB_PATH:-}" ]]; then
  if [[ -x "$SIMRL_ROOT/../isaaclab.sh" ]]; then
    ISAACLAB_PATH="$(cd "$SIMRL_ROOT/.." && pwd)"
  else
    ISAACLAB_PATH=""
  fi
fi

OUT="${OUT_DIR:-$SIMRL_ROOT/outputs/videos}"
DEMO="${DEMO_DIR:-$SIMRL_ROOT/outputs/demos}"
# 未设 STEPS 时不传 --steps，由 record_one_video.py 按任务×机型自动拉满
STEPS="${STEPS:-}"
FPS="${FPS:-30}"
WIDTH="${WIDTH:-1440}"
HEIGHT="${HEIGHT:-840}"
REQUIRE_PHYSICS="${REQUIRE_PHYSICS:-1}"

# isaaclab.sh 开头会执行 `tabs 4`；dumb TERM 会报错干扰日志
export TERM="xterm-256color"
export PYTHONUNBUFFERED=1
export SIMRL_ROOT
export ISAACLAB_PATH

PY_PATH="$SIMRL_ROOT"
if [[ -n "$ISAACLAB_PATH" ]]; then
  PY_PATH="$SIMRL_ROOT:$ISAACLAB_PATH/source/isaaclab:$ISAACLAB_PATH/source/isaaclab_tasks:$ISAACLAB_PATH/source/isaaclab_assets:$ISAACLAB_PATH/source/isaaclab_rl"
fi
export PYTHONPATH="$PY_PATH${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$OUT" "$DEMO"
cd "$SIMRL_ROOT"

if [[ -n "$ISAACLAB_PATH" && -x "$ISAACLAB_PATH/isaaclab.sh" ]]; then
  PY=("$ISAACLAB_PATH/isaaclab.sh" -p)
elif [[ -x "$SIMRL_ROOT/../isaaclab.sh" ]]; then
  PY=("$SIMRL_ROOT/../isaaclab.sh" -p)
else
  PY=(python -u)
fi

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
      "${PHYS_ARGS[@]}" \
      --headless --enable_cameras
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
