#!/usr/bin/env bash
# source 本脚本以设置 SIMRL_ROOT / ISAACLAB_PATH / SIMRL_PYTHON / PYTHONPATH
# 用法: source scripts/env_paths.sh

# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lab3_env.sh"

echo "[env] SIMRL_ROOT=$SIMRL_ROOT"
echo "[env] ISAACLAB_PATH=${ISAACLAB_PATH:-<unset>}"
echo "[env] SIMRL_PYTHON=${SIMRL_PYTHON:-<unset>}"
