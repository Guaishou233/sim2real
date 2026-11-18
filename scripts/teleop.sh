#!/usr/bin/env bash
# Select the simulated robot; keyboard input is the task default.
set -eo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/lab3_env.sh"
if [[ $# -eq 0 && -t 0 ]]; then
  read -r -p '遥操机型（piper / lemo）: ' model
  set -- "${model:?请输入机型}"
fi
if [[ $# -gt 0 && $1 != -* ]]; then
  model=$1
  shift
  set -- --robot "$model" "$@"
fi
exec "$SIMRL_PYTHON" "$script_dir/teleop_demo.py" "$@"
