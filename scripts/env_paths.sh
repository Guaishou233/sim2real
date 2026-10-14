#!/usr/bin/env bash
# source 本脚本以设置 SIMRL_ROOT / ISAACLAB_PATH / PYTHONPATH
# 用法: source scripts/env_paths.sh

_SIMRL_THIS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SIMRL_ROOT="${SIMRL_ROOT:-$_SIMRL_THIS}"

if [[ -z "${ISAACLAB_PATH:-}" ]]; then
  if [[ -x "$SIMRL_ROOT/../isaaclab.sh" ]]; then
    export ISAACLAB_PATH="$(cd "$SIMRL_ROOT/.." && pwd)"
  fi
fi

_PY="$SIMRL_ROOT"
if [[ -n "${ISAACLAB_PATH:-}" ]]; then
  _PY="$SIMRL_ROOT:$ISAACLAB_PATH/source/isaaclab:$ISAACLAB_PATH/source/isaaclab_tasks:$ISAACLAB_PATH/source/isaaclab_assets:$ISAACLAB_PATH/source/isaaclab_rl"
fi
export PYTHONPATH="$_PY${PYTHONPATH:+:$PYTHONPATH}"

echo "[env] SIMRL_ROOT=$SIMRL_ROOT"
echo "[env] ISAACLAB_PATH=${ISAACLAB_PATH:-<unset>}"
