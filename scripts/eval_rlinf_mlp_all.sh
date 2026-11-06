#!/usr/bin/env bash
# 四任务 × 双机型的 RLinf MLP 评测。每个组合单独占 Isaac，上一个结束后再开下一个。
# 每个组合默认 1 个环境、连续 100 局。看日志里的 eval/success_at_end。
# eval/success_once 只表示出现过正奖励，不是任务成功率。
#
#   ./scripts/eval_rlinf_mlp_all.sh before
#   ./scripts/eval_rlinf_mlp_all.sh after
#
# before 不加载权重。after 读取该组合训练目录里步数最大的 full_weights.pt。
# ONLY、ROLLOUTS、NUM_ENVS 可覆盖。NUM_ENVS 必须能整除 ROLLOUTS。
set -uo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${LOG_DIR:-$SIMRL_ROOT/outputs/rlinf/mlp_eval}"

usage() {
  cat <<EOF
用法:
  ./scripts/eval_rlinf_mlp_all.sh <before|after> [Hydra 覆盖...]

before  随机初始化的 MLP，各评 100 局。
after   加载 outputs/rlinf/simrl_mlp_<任务>_<机型>/checkpoints 里最新的
        actor/model_state_dict/full_weights.pt，再评 100 局。

环境变量:
  ONLY       只跑列出的组合，空格分隔，例如 pick_place:piper
  ROLLOUTS   每个组合的局数，默认 100
  NUM_ENVS   并行环境数，默认 1。局数必须能被它整除
  LOG_DIR    日志目录，默认 outputs/rlinf/mlp_eval

示例:
  ./scripts/eval_rlinf_mlp_all.sh before
  ./scripts/eval_rlinf_mlp_all.sh after
  ONLY="nut_thread:piper" ./scripts/eval_rlinf_mlp_all.sh before
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || -z "${1:-}" ]]; then
  usage
  exit 0
fi

STAGE="$1"
shift
if [[ "$STAGE" != "before" && "$STAGE" != "after" ]]; then
  echo "第一参数只能是 before 或 after，当前是: $STAGE" >&2
  usage >&2
  exit 2
fi
EXTRA=("$@")

yaml_key() {
  grep -E "^[[:space:]]*$2:" "$1" | head -1 | awk '{print $2}' | tr -d '"'
}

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
    *) echo "未知任务或机型: $1 $2" >&2; return 2 ;;
  esac
}

latest_ckpt() {
  local task="$1" robot="$2"
  local dir="$SIMRL_ROOT/outputs/rlinf/simrl_mlp_${task}_${robot}/checkpoints"
  local path step best="" best_step=-1
  shopt -s nullglob
  for path in "$dir"/global_step_*/actor/model_state_dict/full_weights.pt; do
    step="${path#*global_step_}"
    step="${step%%/*}"
    if [[ "$step" =~ ^[0-9]+$ ]] && (( step > best_step )); then
      best_step=$step
      best=$path
    fi
  done
  shopt -u nullglob
  printf '%s' "$best"
}

COMBOS=(
  pick_place:openarm
  pick_place:piper
  bimanual_box:openarm
  bimanual_box:piper
  soft_lift:openarm
  soft_lift:piper
  nut_thread:openarm
  nut_thread:piper
)
if [[ -n "${ONLY:-}" ]]; then
  read -r -a COMBOS <<< "$ONLY"
fi

ROLLOUTS="${ROLLOUTS:-100}"
NUM_ENVS="${NUM_ENVS:-1}"
if (( ROLLOUTS < 1 || NUM_ENVS < 1 || ROLLOUTS % NUM_ENVS != 0 )); then
  echo "ROLLOUTS=$ROLLOUTS 必须是正整数，且能被 NUM_ENVS=$NUM_ENVS 整除" >&2
  exit 2
fi
EPOCHS=$((ROLLOUTS / NUM_ENVS))

if [[ -z "${RLINF_DIR:-}" ]]; then
  if [[ -d "$SIMRL_ROOT/third_party/RLinf/rlinf" ]]; then
    RLINF_DIR="$SIMRL_ROOT/third_party/RLinf"
  elif [[ -d "$SIMRL_ROOT/../RLinf/rlinf" ]]; then
    RLINF_DIR="$(cd "$SIMRL_ROOT/../RLinf" && pwd)"
  else
    echo "未找到 RLinf。请设置 RLINF_DIR，或运行 ./scripts/setup_rlinf.sh" >&2
    exit 1
  fi
fi
export SIMRL_ROOT RLINF_DIR
export SIMRL_RLINF_CONFIG="$SIMRL_ROOT/simulation_rl_infra/rlinf/configs"
export EMBODIED_PATH="${EMBODIED_PATH:-$RLINF_DIR/examples/embodiment}"
export RLINF_EXT_MODULE=simulation_rl_infra.rlinf.extension

if [[ -z "${ISAACLAB_PATH:-}" ]]; then
  if [[ -x "$SIMRL_ROOT/../IsaacLab/isaaclab.sh" ]]; then
    ISAACLAB_PATH="$(cd "$SIMRL_ROOT/../IsaacLab" && pwd)"
  elif [[ -x "$SIMRL_ROOT/../isaaclab.sh" ]]; then
    ISAACLAB_PATH="$(cd "$SIMRL_ROOT/.." && pwd)"
  fi
fi

PY_PATH="$SIMRL_ROOT:$RLINF_DIR"
if [[ -n "${ISAACLAB_PATH:-}" ]]; then
  PY_PATH="$PY_PATH:$ISAACLAB_PATH/source/isaaclab:$ISAACLAB_PATH/source/isaaclab_tasks:$ISAACLAB_PATH/source/isaaclab_assets:$ISAACLAB_PATH/source/isaaclab_rl"
fi
export PYTHONPATH="$PY_PATH${PYTHONPATH:+:$PYTHONPATH}"
export ISAACLAB_PATH="${ISAACLAB_PATH:-}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export TERM="${TERM:-xterm-256color}"

python_for_isaaclab() {
  local root="$1"
  [[ -n "$root" ]] || return 1
  local env site finder
  local -a roots=()
  [[ -n "${CONDA_PREFIX:-}" ]] && roots+=("$CONDA_PREFIX")
  [[ -n "${VIRTUAL_ENV:-}" ]] && roots+=("$VIRTUAL_ENV")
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

TRAIN_PYTHON="${ISAACLAB_PYTHON:-}"
if [[ -z "$TRAIN_PYTHON" ]]; then
  TRAIN_PYTHON="$(python_for_isaaclab "${ISAACLAB_PATH:-}")" || true
fi
if [[ -z "$TRAIN_PYTHON" && -x "$RLINF_DIR/.venv/bin/python" ]]; then
  if "$RLINF_DIR/.venv/bin/python" -c 'import isaacsim' >/dev/null 2>&1; then
    TRAIN_PYTHON="$RLINF_DIR/.venv/bin/python"
  fi
fi
if [[ -z "$TRAIN_PYTHON" ]]; then
  echo "没有找到带这份 Isaac Lab 和 isaacsim 的 Python。" >&2
  echo "Isaac Lab: ${ISAACLAB_PATH:-未设置}" >&2
  echo "可以设置 ISAACLAB_PYTHON=/path/to/python 后重试。" >&2
  exit 1
fi

mkdir -p "$LOG_DIR"
SUMMARY="$LOG_DIR/summary_${STAGE}.txt"
: > "$SUMMARY"

echo "[mlp-eval] stage=$STAGE 组合=${#COMBOS[@]} 每组 ${ROLLOUTS} 局 (envs=$NUM_ENVS epochs=$EPOCHS)"
echo "[mlp-eval] python=$TRAIN_PYTHON"
echo "[mlp-eval] 日志目录 $LOG_DIR"

FAIL=0
cd "$SIMRL_ROOT"
for combo in "${COMBOS[@]}"; do
  task="${combo%%:*}"
  robot="${combo##*:}"
  if [[ "$task" == "$combo" || -z "$robot" ]]; then
    echo "组合格式应为 task:robot，当前是: $combo" >&2
    exit 2
  fi
  case "$robot" in
    openarm) env_name="$task" ;;
    piper) env_name="${task}_piper" ;;
    *)
      echo "未知机型: $robot" >&2
      exit 2
      ;;
  esac
  env_file="$SIMRL_RLINF_CONFIG/env/${env_name}.yaml"
  if [[ ! -f "$env_file" ]]; then
    echo "缺少环境配置: $env_file" >&2
    exit 2
  fi
  env_id="$(lookup "$task" "$robot")"
  steps="$(yaml_key "$env_file" max_episode_steps)"
  ckpt=""
  if [[ "$STAGE" == "after" ]]; then
    ckpt="$(latest_ckpt "$task" "$robot")"
    if [[ -z "$ckpt" ]]; then
      echo "[fail] ${task}_${robot} 没有找到 full_weights.pt"
      printf '%s %s fail missing_checkpoint\n' "$task" "$robot" >> "$SUMMARY"
      FAIL=$((FAIL + 1))
      continue
    fi
  fi

  log="$LOG_DIR/${STAGE}_${task}_${robot}.log"
  echo "======== ${STAGE} ${task} / ${robot}  episodes=$ROLLOUTS steps=$steps ========"
  if [[ -n "$ckpt" ]]; then
    echo "[mlp-eval] ckpt=$ckpt"
  fi
  cmd=(
    "$TRAIN_PYTHON" "$RLINF_DIR/evaluations/eval_embodied_agent.py"
    --config-path "$SIMRL_RLINF_CONFIG/train"
    --config-name simrl_ppo_mlp
    "runner.logger.experiment_name=eval_${STAGE}_mlp_${task}_${robot}"
    "env.eval.total_num_envs=$NUM_ENVS"
    "env.eval.rollout_epoch=$EPOCHS"
    "env.eval.max_episode_steps=$steps"
    "env.eval.max_steps_per_rollout_epoch=$steps"
    "env.eval.init_params.num_envs=$NUM_ENVS"
    "env.eval.init_params.id=$env_id"
    "env.eval.enable_cameras=false"
  )
  if [[ -n "$ckpt" ]]; then
    cmd+=("runner.ckpt_path=$ckpt")
  fi
  if ((${#EXTRA[@]})); then
    cmd+=("${EXTRA[@]}")
  fi

  set +e
  "${cmd[@]}" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  set -e
  metric="$(grep -E 'eval/success_at_end|eval/num_trajectories' "$log" | tail -1 || true)"
  if [[ "$rc" -ne 0 ]]; then
    echo "[fail] ${task}_${robot} exit=$rc  log=$log"
    printf '%s %s fail %s\n' "$task" "$robot" "$rc" >> "$SUMMARY"
    FAIL=$((FAIL + 1))
  else
    echo "[pass] ${task}_${robot} ${metric}"
    printf '%s %s pass %s\n' "$task" "$robot" "$metric" >> "$SUMMARY"
  fi
done

echo "======== mlp-eval ${STAGE} 结束：失败 $FAIL / ${#COMBOS[@]}，汇总 $SUMMARY ========"
if [[ "$FAIL" -ne 0 ]]; then
  exit 1
fi
