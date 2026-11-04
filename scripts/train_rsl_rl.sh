#!/usr/bin/env bash
# 四任务 × 双机型的 RSL-RL PPO 训练 / 回放。
# 训练:
#   ./scripts/train_rsl_rl.sh pick_place openarm
#   ./scripts/train_rsl_rl.sh nut_thread piper --max_iterations 100
# 回放最近一次同名实验（或自己传 --checkpoint）:
#   ./scripts/play_rsl_rl.sh pick_place openarm --checkpoint logs/rsl_rl/l_infra_pick_place/<run>/model_1499.pt
#
# 环境变量:
#   NUM_ENVS   覆盖并行环境数。软体任务默认用配置里的 8/16，不要一下子开到 64。
#   MAX_ITERS  覆盖 PPO 迭代次数。不设则用任务配置（pick 1500 / 搬箱与软体 2000 / 拧螺丝 3000）。
#   HEADLESS=0 打开查看器。默认无头。
#   BC_INIT    export_bc_to_rsl.py 产出的 model_bc_init.pt（actor.mlp 热启动）。
# 训练时会在 logs/rsl_rl/<实验>/<时间>_<机型>/train.log 再存一份终端输出。
set -euo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<EOF
用法:
  ./scripts/train_rsl_rl.sh [task] [robot] [额外参数]
  ./scripts/train_rsl_rl.sh <Gym ID> [额外参数]
  ./scripts/play_rsl_rl.sh  [task] [robot] [--checkpoint ...]

task:  pick_place | bimanual_box | soft_lift | nut_thread
robot: openarm | piper
EOF
}

MODE=train
if [[ "${1:-}" == "--play" ]]; then
  MODE=play
  shift
fi
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ -z "${ISAACLAB_PATH:-}" ]]; then
  if [[ -x "$SIMRL_ROOT/../isaaclab.sh" ]]; then
    ISAACLAB_PATH="$(cd "$SIMRL_ROOT/.." && pwd)"
  elif [[ -x "$SIMRL_ROOT/../IsaacLab/isaaclab.sh" ]]; then
    ISAACLAB_PATH="$(cd "$SIMRL_ROOT/../IsaacLab" && pwd)"
  fi
fi
if [[ -z "${ISAACLAB_PATH:-}" || ! -x "$ISAACLAB_PATH/isaaclab.sh" ]]; then
  echo "未找到 Isaac Lab。请设置 ISAACLAB_PATH。" >&2
  exit 1
fi
# isaaclab.sh 在已激活的 conda/venv 里找 Python。未激活时，用能 import isaaclab 的 conda 环境。
if [[ -z "${CONDA_PREFIX:-}" && -z "${VIRTUAL_ENV:-}" ]]; then
  for _py in "${HOME}/miniconda3/envs/"*/bin/python "${HOME}/anaconda3/envs/"*/bin/python; do
    if [[ -x "${_py}" ]] && "${_py}" -c "import isaaclab" >/dev/null 2>&1; then
      export CONDA_PREFIX="$(cd "$(dirname "${_py}")/.." && pwd)"
      export PATH="${CONDA_PREFIX}/bin:${PATH}"
      echo "[rsl] 使用 ${CONDA_PREFIX}"
      break
    fi
  done
fi
export SIMRL_ROOT ISAACLAB_PATH

PY_PATH="$SIMRL_ROOT:$ISAACLAB_PATH/source/isaaclab:$ISAACLAB_PATH/source/isaaclab_tasks:$ISAACLAB_PATH/source/isaaclab_assets:$ISAACLAB_PATH/source/isaaclab_rl"
export PYTHONPATH="$PY_PATH${PYTHONPATH:+:$PYTHONPATH}"

if [[ $# -eq 0 ]]; then
  set -- pick_place openarm
fi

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
    *)
      echo "未知任务/机型: $1 $2" >&2
      usage >&2
      exit 2
      ;;
  esac
}

if [[ "$1" == SimRL-* ]]; then
  GYM_ID="$1"
  shift
else
  TASK="$1"
  if [[ $# -ge 2 && "$2" != -* ]]; then
    ROBOT="$2"
    shift 2
  else
    ROBOT=openarm
    shift
  fi
  GYM_ID="$(lookup "$TASK" "$ROBOT")"
fi

if [[ "$MODE" == "play" && "$GYM_ID" != *Play* ]]; then
  GYM_ID="${GYM_ID%-v0}-Play-v0"
fi
if [[ "$GYM_ID" == *Piper* ]]; then
  ROBOT_TAG=piper
else
  ROBOT_TAG=openarm
fi

# 与 tasks/agents/rsl_rl_ppo_cfg.py 里的 experiment_name 一致。
experiment_for() {
  case "$1" in
    *pick_place*|*PickPlace*) echo l_infra_pick_place ;;
    *bimanual_box*|*BimanualBox*) echo l_infra_bimanual_box ;;
    *soft_lift*|*SoftLift*) echo l_infra_soft_lift ;;
    *nut_thread*|*NutThread*) echo l_infra_nut_thread ;;
    *) echo "" ;;
  esac
}

RUN_NAME="$ROBOT_TAG"
_prev=""
for _arg in "$@"; do
  if [[ "$_prev" == "--run_name" ]]; then
    RUN_NAME="$_arg"
  fi
  _prev="$_arg"
done

cd "$SIMRL_ROOT"
# isaaclab.sh 开头会执行 tabs；非交互终端的 TERM=dumb 会让它直接退出。
if [[ -z "${TERM:-}" || "$TERM" == "dumb" ]]; then
  export TERM=xterm
fi
if [[ -n "${BC_INIT:-}" ]]; then
  if [[ ! -f "$BC_INIT" ]]; then
    echo "BC_INIT 文件不存在: $BC_INIT" >&2
    exit 1
  fi
  export SIMRL_BC_INIT="$(cd "$(dirname "$BC_INIT")" && pwd)/$(basename "$BC_INIT")"
  echo "[rsl] BC_INIT=$SIMRL_BC_INIT"
fi
# play 默认有限步，避免 Isaac Lab play.py 无限循环（A3）
if [[ "$MODE" == "play" ]]; then
  export SIMRL_PLAY_STEPS="${SIMRL_PLAY_STEPS:-300}"
  echo "[rsl] SIMRL_PLAY_STEPS=$SIMRL_PLAY_STEPS"
fi
cmd=("$ISAACLAB_PATH/isaaclab.sh" -p "$SIMRL_ROOT/scripts/launch_rsl_rl.py" "$MODE" --task "$GYM_ID")
if [[ "${HEADLESS:-1}" == "1" ]]; then
  cmd+=(--headless)
fi
if [[ -n "${NUM_ENVS:-}" ]]; then
  cmd+=(--num_envs "$NUM_ENVS")
fi
if [[ -n "${MAX_ITERS:-}" && "$MODE" == "train" ]]; then
  cmd+=(--max_iterations "$MAX_ITERS")
fi
if [[ "$MODE" == "train" && " $* " != *" --run_name "* ]]; then
  cmd+=(--run_name "$ROBOT_TAG")
fi
cmd+=("$@")

LOGFILE=""
if [[ "$MODE" == "train" ]]; then
  _exp="$(experiment_for "${TASK:-$GYM_ID}")"
  if [[ -n "$_exp" ]]; then
    _stamp="$(date +%Y-%m-%d_%H-%M-%S)"
    RUN_DIR="$SIMRL_ROOT/logs/rsl_rl/${_exp}/${_stamp}_${RUN_NAME}"
    mkdir -p "$RUN_DIR"
    export SIMRL_RSL_LOG_DIR="$RUN_DIR"
    LOGFILE="$RUN_DIR/train.log"
  fi
fi

{
  echo "[rsl] $MODE $GYM_ID"
  if [[ -n "$LOGFILE" ]]; then
    echo "[rsl] 日志目录: $RUN_DIR"
    echo "[rsl] 文本日志: $LOGFILE"
  else
    echo "[rsl] 日志目录: $SIMRL_ROOT/logs/rsl_rl/"
  fi
  if [[ "$GYM_ID" == *SoftLift* && -z "${NUM_ENVS:-}" ]]; then
    echo "[rsl] 软体任务使用配置里的环境数（OpenArm 16 / Piper 8）。可变形体不要默认开 64 个环境。"
  fi
} | if [[ -n "$LOGFILE" ]]; then tee "$LOGFILE"; else cat; fi

if [[ -n "$LOGFILE" ]]; then
  export PYTHONUNBUFFERED=1
  if command -v stdbuf >/dev/null 2>&1; then
    stdbuf -oL -eL "${cmd[@]}" 2>&1 | tee -a "$LOGFILE"
  else
    "${cmd[@]}" 2>&1 | tee -a "$LOGFILE"
  fi
else
  exec "${cmd[@]}"
fi
