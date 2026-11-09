#!/usr/bin/env bash
# 用当前 RLinf 环境适配跑 PPO。
# 训练配置三份：MLP（simrl_ppo_mlp.yaml）、VA（simrl_ppo_va.yaml）、VAL（simrl_ppo_val.yaml）。
# MLP 用 RLinf 自带的 mlp_policy，只读 7 维本体状态。
# VA / VAL 的骨干写在各自模板里。VAL 当前是 GR00T，要换模型就改那份 yaml。
#
#   ./scripts/train_rlinf.sh mlp pick_place piper
#   ./scripts/train_rlinf.sh va pick_place piper
#   ./scripts/train_rlinf.sh val pick_place openarm
#
# 只检查配置和一条 PPO 反传，不启动 Isaac：
#   ./scripts/train_rlinf.sh mlp pick_place piper --dry-run
#
# NUM_ENVS、MAX_EPOCHS、MAX_STEPS、NUM_ACTION_CHUNKS、IMAGE_SIZE 可覆盖。
# 未设置时沿用模板里的值。MAX_STEPS 必须能被动作块长度整除。
# global batch 会设成 环境数 × 每个 rollout 的决策步数。
set -euo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<EOF
用法:
  ./scripts/train_rlinf.sh <mlp|va|val> [task] [robot] [--dry-run] [Hydra 覆盖...]

task:  pick_place | bimanual_box | soft_lift | nut_thread
robot: openarm | piper

mlp  加载 MLP 模板 simrl_ppo_mlp.yaml。只读 7 维本体状态，不启相机。
     网络是 RLinf 的 mlp_policy。MODEL_PATH 可选，指向 .pt 权重。
va   加载 VA 模板 simrl_ppo_va.yaml。当前是主相机 + 腕相机 + 本体状态。
val  加载 VAL 模板 simrl_ppo_val.yaml。vla 相同。骨干在 model/val.yaml，
     默认用仓库里的 GR00T checkpoint。MODEL_PATH 可改成别的目录。

示例:
  ./scripts/train_rlinf.sh mlp pick_place piper --dry-run
  ./scripts/train_rlinf.sh mlp pick_place piper
  ./scripts/train_rlinf.sh va pick_place piper
  ./scripts/train_rlinf.sh val pick_place openarm
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

DRY=0
ARGS_IN=()
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    DRY=1
  else
    ARGS_IN+=("$arg")
  fi
done

KIND="${ARGS_IN[0]:-va}"
if [[ "$KIND" == "pick_place" || "$KIND" == "bimanual_box" || "$KIND" == "soft_lift" || "$KIND" == "nut_thread" ]]; then
  KIND="va"
  TASK="${ARGS_IN[0]}"
  ROBOT="${ARGS_IN[1]:-openarm}"
  EXTRA=("${ARGS_IN[@]:2}")
else
  if [[ "$KIND" == "gr00t" ]]; then
    echo "GR00T 不是单独的训练配置。它写在 VAL 模板里：" >&2
    echo "  simulation_rl_infra/rlinf/configs/train/simrl_ppo_val.yaml" >&2
    echo "  MODEL_PATH=/path/to/gr00t-checkpoint ./scripts/train_rlinf.sh val ${ARGS_IN[1]:-pick_place} ${ARGS_IN[2]:-openarm}" >&2
    exit 2
  fi
  if [[ "$KIND" != "mlp" && "$KIND" != "va" && "$KIND" != "val" && "$KIND" != "vla" ]]; then
    echo "未知模板: $KIND" >&2
    usage >&2
    exit 2
  fi
  TASK="${ARGS_IN[1]:-pick_place}"
  ROBOT="${ARGS_IN[2]:-openarm}"
  EXTRA=("${ARGS_IN[@]:3}")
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
    *) echo "未知任务或机型: $1 $2" >&2; exit 2 ;;
  esac
}

instruction() {
  case "$1" in
    pick_place) echo "Pick the object and place it into the bin." ;;
    bimanual_box) echo "Use both arms to lift the box and place it at the target." ;;
    soft_lift) echo "Pinch and lift the deformable box with both hands." ;;
    nut_thread) echo "Align the nut and thread it onto the bolt." ;;
  esac
}

case "$KIND" in
  mlp)
    CONFIG_NAME="simrl_ppo_mlp"
    ;;
  va)
    CONFIG_NAME="simrl_ppo_va"
    ;;
  val|vla)
    CONFIG_NAME="simrl_ppo_val"
    KIND="val"
    ;;
esac

CONFIG_FILE="$SIMRL_ROOT/simulation_rl_infra/rlinf/configs/train/${CONFIG_NAME}.yaml"
yaml_value() {
  grep -E "^[[:space:]]*$1:" "$CONFIG_FILE" | tail -1 | awk '{print $2}' | tr -d '"'
}

MODEL_TYPE="$(yaml_value model_type)"
CHUNK="${NUM_ACTION_CHUNKS:-$(yaml_value num_action_chunks)}"
NUM_ENVS="${NUM_ENVS:-$(yaml_value total_num_envs)}"
MAX_EPOCHS="${MAX_EPOCHS:-$(yaml_value max_epochs)}"
MAX_STEPS="${MAX_STEPS:-$(yaml_value max_episode_steps)}"

if [[ "$MODEL_TYPE" == "gr00t" ]]; then
  if [[ -z "${MODEL_PATH:-}" ]]; then
    MODEL_PATH="$SIMRL_ROOT/assets/model/RLinf-Gr00t-SFT-Stack-cube"
  fi
  if [[ ! -d "$MODEL_PATH" || ! -f "$MODEL_PATH/config.json" ]]; then
    echo "VAL 模板当前骨干是 GR00T，需要本地 checkpoint 目录（含 config.json）。" >&2
    echo "  默认: $SIMRL_ROOT/assets/model/RLinf-Gr00t-SFT-Stack-cube" >&2
    echo "  MODEL_PATH=/path/to/gr00t-checkpoint ./scripts/train_rlinf.sh val ${TASK} ${ROBOT}" >&2
    exit 1
  fi
fi

if (( MAX_STEPS % CHUNK != 0 )); then
  echo "MAX_STEPS=$MAX_STEPS 不能被动作块长度 ${CHUNK} 整除" >&2
  exit 2
fi

ENV_ID="$(lookup "$TASK" "$ROBOT")"
TEXT="$(instruction "$TASK")"
DECISIONS=$((MAX_STEPS / CHUNK))
BATCH=$((NUM_ENVS * DECISIONS))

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

# 选用已经装上这份 Isaac Lab，并且带 isaacsim 的解释器。
# RLinf 自带的 .venv 只有算法依赖，没有这套仿真器。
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

HYDRA=(
  --config-path "$SIMRL_RLINF_CONFIG/train"
  --config-name "$CONFIG_NAME"
  "runner.logger.experiment_name=simrl_${KIND}_${TASK}_${ROBOT}"
  "runner.max_epochs=$MAX_EPOCHS"
  "actor.micro_batch_size=$BATCH"
  "actor.global_batch_size=$BATCH"
  "env.train.total_num_envs=$NUM_ENVS"
  "env.eval.total_num_envs=$NUM_ENVS"
  "env.train.max_episode_steps=$MAX_STEPS"
  "env.eval.max_episode_steps=$MAX_STEPS"
  "env.train.max_steps_per_rollout_epoch=$MAX_STEPS"
  "env.eval.max_steps_per_rollout_epoch=$MAX_STEPS"
  "env.train.init_params.id=$ENV_ID"
  "env.eval.init_params.id=$ENV_ID"
  "env.train.init_params.task_description=$TEXT"
  "env.eval.init_params.task_description=$TEXT"
)

if [[ -n "${NUM_ACTION_CHUNKS:-}" ]]; then
  HYDRA+=("actor.model.num_action_chunks=$CHUNK")
fi

if [[ -n "${MODEL_PATH:-}" ]]; then
  if [[ "$MODEL_TYPE" == "gr00t" ]]; then
    HYDRA+=(
      "actor.model.model_path=$MODEL_PATH"
      "rollout.model.model_path=$MODEL_PATH"
    )
  elif [[ ! -f "$MODEL_PATH" ]]; then
    echo "当前模板的 MODEL_PATH 需要是 .pt 权重文件，当前不是文件: $MODEL_PATH" >&2
    exit 1
  elif [[ "$MODEL_TYPE" == "mlp_policy" ]]; then
    # RLinf 的 mlp_policy 不读 model_path，权重在 worker 初始化后从 runner.ckpt_path 载入。
    HYDRA+=("runner.ckpt_path=$MODEL_PATH")
  else
    HYDRA+=("actor.model.model_path=$MODEL_PATH" "rollout.model.model_path=$MODEL_PATH")
  fi
fi

if [[ -n "${IMAGE_SIZE:-}" && "$MODEL_TYPE" == "mlp_policy" ]]; then
  echo "[rlinf] MLP 不读图像，忽略 IMAGE_SIZE=$IMAGE_SIZE" >&2
elif [[ -n "${IMAGE_SIZE:-}" ]]; then
  HYDRA+=(
    "actor.model.image_size=$IMAGE_SIZE"
    "env.train.init_params.front_camera.height=$IMAGE_SIZE"
    "env.train.init_params.front_camera.width=$IMAGE_SIZE"
    "env.eval.init_params.front_camera.height=$IMAGE_SIZE"
    "env.eval.init_params.front_camera.width=$IMAGE_SIZE"
  )
fi

TRAIN_PYTHON="${ISAACLAB_PYTHON:-}"
if [[ -z "$TRAIN_PYTHON" ]]; then
  TRAIN_PYTHON="$(python_for_isaaclab "${ISAACLAB_PATH:-}")" || true
fi
if [[ -z "$TRAIN_PYTHON" && -x "$RLINF_DIR/.venv/bin/python" ]]; then
  if "$RLINF_DIR/.venv/bin/python" -c 'import isaacsim' >/dev/null 2>&1; then
    TRAIN_PYTHON="$RLINF_DIR/.venv/bin/python"
  elif [[ "$DRY" == "1" ]]; then
    TRAIN_PYTHON="$RLINF_DIR/.venv/bin/python"
  fi
fi

echo "[rlinf] template=$KIND model=$MODEL_TYPE task=$TASK robot=$ROBOT env=$ENV_ID"
echo "[rlinf] envs=$NUM_ENVS steps=$MAX_STEPS chunk=$CHUNK batch=$BATCH epochs=$MAX_EPOCHS"
if [[ -n "$TRAIN_PYTHON" ]]; then
  echo "[rlinf] python=$TRAIN_PYTHON"
  echo "[rlinf] isaaclab=${ISAACLAB_PATH:-unset}"
fi
if [[ "$DRY" == "1" ]]; then
  echo "[rlinf] dry-run：检查配置并做一次 PPO 反传，不启动 Isaac"
fi

cd "$SIMRL_ROOT"
LAUNCH=( "$SIMRL_ROOT/scripts/launch_rlinf_train.py" )
if [[ "$DRY" == "1" ]]; then
  LAUNCH+=( --dry-run )
fi
LAUNCH+=( "${HYDRA[@]}" )
if ((${#EXTRA[@]})); then
  LAUNCH+=( "${EXTRA[@]}" )
fi

if [[ -n "$TRAIN_PYTHON" ]]; then
  exec "$TRAIN_PYTHON" "${LAUNCH[@]}"
fi
if [[ "$DRY" == "1" && -x "$RLINF_DIR/.venv/bin/python" ]]; then
  exec "$RLINF_DIR/.venv/bin/python" "${LAUNCH[@]}"
fi
if [[ -n "${ISAACLAB_PATH:-}" && -x "$ISAACLAB_PATH/isaaclab.sh" ]]; then
  exec "$ISAACLAB_PATH/isaaclab.sh" -p "${LAUNCH[@]}"
fi
echo "没有找到带这份 Isaac Lab 和 isaacsim 的 Python。" >&2
echo "Isaac Lab: ${ISAACLAB_PATH:-未设置}" >&2
echo "可以设置 ISAACLAB_PYTHON=/path/to/python 后重试。" >&2
exit 1
