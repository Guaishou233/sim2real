#!/usr/bin/env bash
# Isaac Lab 3 运行时。source 之后得到：
#   SIMRL_ROOT、ISAACLAB_PATH、SIMRL_PYTHON、PYTHONPATH
#
# 解释器默认是 uv 环境 ~/.venvs/lab3（可用 LAB3_VENV 覆盖）。
# 已激活的虚拟环境优先；也可用 SIMRL_PYTHON / ISAACLAB_PATH 覆盖。
# 创建环境：./scripts/setup_lab3.sh

_simrl_lab3_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SIMRL_ROOT="${SIMRL_ROOT:-$(cd "$_simrl_lab3_here/.." && pwd)}"
_simrl_lab3_venv="${LAB3_VENV:-$HOME/.venvs/lab3}"

if [[ -z "${ISAACLAB_PATH:-}" ]]; then
  _simrl_lab3_candidate=""
  for _simrl_lab3_candidate in \
    "$SIMRL_ROOT/third_party/IsaacLab" \
    "$SIMRL_ROOT/../platform/IsaacLab" \
    "$SIMRL_ROOT/../IsaacLab" \
    "$SIMRL_ROOT/.."
  do
    if [[ -d "$_simrl_lab3_candidate/source/isaaclab" ]]; then
      ISAACLAB_PATH="$(cd "$_simrl_lab3_candidate" && pwd)"
      break
    fi
  done
  unset _simrl_lab3_candidate
fi
if [[ -n "${ISAACLAB_PATH:-}" ]]; then
  export ISAACLAB_PATH
fi

if [[ -n "${SIMRL_PYTHON:-}" && -x "${SIMRL_PYTHON}" ]]; then
  :
elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
  SIMRL_PYTHON="${VIRTUAL_ENV}/bin/python"
elif [[ -x "$_simrl_lab3_venv/bin/python" ]]; then
  SIMRL_PYTHON="$_simrl_lab3_venv/bin/python"
else
  SIMRL_PYTHON="$(command -v python3)"
fi
export SIMRL_PYTHON

case ":${PYTHONPATH:-}:" in
  *":${SIMRL_ROOT}:"*) ;;
  *) export PYTHONPATH="${SIMRL_ROOT}${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

# 已装上当前 Isaac Lab 与 isaacsim 的解释器。lab3 优先，找不到再扫 conda。
simrl_python_for_isaaclab() {
  local root="${1:-${ISAACLAB_PATH:-}}"
  if [[ -n "${SIMRL_PYTHON:-}" && -x "${SIMRL_PYTHON}" ]]; then
    if "${SIMRL_PYTHON}" -c "import isaaclab, isaacsim" >/dev/null 2>&1; then
      echo "${SIMRL_PYTHON}"
      return 0
    fi
  fi
  [[ -n "$root" ]] || return 1
  local env site finder
  local -a roots=()
  [[ -n "${VIRTUAL_ENV:-}" ]] && roots+=("$VIRTUAL_ENV")
  [[ -d "$_simrl_lab3_venv" ]] && roots+=("$_simrl_lab3_venv")
  [[ -n "${CONDA_PREFIX:-}" ]] && roots+=("$CONDA_PREFIX")
  shopt -s nullglob
  roots+=("$HOME"/miniconda3/envs/* "$HOME"/anaconda3/envs/* "$HOME"/miniforge3/envs/* "$HOME"/mambaforge/envs/*)
  shopt -u nullglob
  local seen=" "
  for env in "${roots[@]}"; do
    [[ -x "$env/bin/python" ]] || continue
    [[ "$seen" == *" $env "* ]] && continue
    seen+=" $env "
    for site in "$env"/lib/python*/site-packages; do
      [[ -d "$site/isaacsim" ]] || continue
      for finder in "$site"/__editable___isaaclab_*_finder.py; do
        [[ -f "$finder" ]] || continue
        if grep -q "${root}/source/isaaclab" "$finder"; then
          echo "$env/bin/python"
          return 0
        fi
      done
    done
  done
  return 1
}
