#!/usr/bin/env bash
# 用当前 RLinf 环境适配跑传送带翻箱 PPO。
# MLP 用 RLinf 自带的 mlp_policy，只读 7 维快递盒状态。场景是 ConveyorBelt.usd。
#
#   ./scripts/train_rlinf.sh mlp box_flip piper
#
# 只检查配置和一条 PPO 反传，不启动 Isaac：
#   ./scripts/train_rlinf.sh mlp box_flip piper --dry-run
# 在本机图形桌面打开 Kit 窗口：
#   ./scripts/train_rlinf.sh mlp box_flip piper --viz
#
# NUM_ENVS、MAX_EPOCHS、MAX_STEPS、NUM_ACTION_CHUNKS、IMAGE_SIZE 可覆盖。
# 未设置时沿用模板里的值。MAX_STEPS 必须能被动作块长度整除。
# global batch 会设成 环境数 × 每个 rollout 的决策步数。
set -euo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$SIMRL_ROOT/scripts/lab3_env.sh"

usage() {
  cat <<EOF
用法:
  ./scripts/train_rlinf.sh mlp|speed_rlt box_flip [机型或资产ID] [--dry-run] [--viz] [Hydra 覆盖...]

只打开 assets/Sences/ConveyorBelt.usd，由任务配置 robot.asset_id 选择机械臂。
机型可选 lemo / piper / openarm 或已注册资产 ID；省略时直接读取任务配置。
场景 USD、物理、机器人写在同一份任务配置里，遥操和策略脚本也读它。
mlp 加载 simrl_ppo_mlp.yaml，只读 7 维快递盒状态，不启相机。
speed_rlt 加载 simrl_ppo_speed_rlt.yaml，本仓移植的原始 Speed-RLtoken Actor + PPO 适配。
--viz 在本机图形桌面打开 Kit 窗口。画面在环境步进时刷新。
PhysX 可视训练同时启用碰撞显示菜单及 Window > Physics > Debug 面板。

物理后端和解析器默认取自 simulation_rl_infra/rlinf/configs/env/box_flip_piper.yaml 的 physics 段。
也可以在命令后覆盖：
  physics_backend=physx|newton
  physics_parser=physx|newton|mujoco_warp

物理后端和解析器写在 simulation_rl_infra/rlinf/configs/physics.yaml。
也可以在命令后覆盖，train 和 eval 一起换：
  physics_backend=physx|newton
  physics_parser=physx|newton|mujoco_warp
  physx+physx 用任务原有 PhysX。
  newton+newton 用 Newton 自己的 USD 解析器（Kamino）。
  newton+mujoco_warp 用 Newton 后端的 MuJoCo Warp。

示例:
<<<<<<< HEAD
  ./scripts/train_rlinf.sh mlp box_flip piper --dry-run
  ./scripts/train_rlinf.sh mlp box_flip piper
  ./scripts/train_rlinf.sh mlp box_flip piper --viz
=======
  ./scripts/train_rlinf.sh mlp pick_place piper --dry-run
  ./scripts/train_rlinf.sh mlp pick_place piper physics_backend=newton physics_parser=newton
  ./scripts/train_rlinf.sh mlp pick_place piper
  ./scripts/train_rlinf.sh va pick_place piper
  ./scripts/train_rlinf.sh val pick_place openarm
>>>>>>> 575071c (修复openarm的urdf补上夹爪的质量和惯量。多后端接通rsl库)
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

DRY=0
VIZ=0
ARGS_IN=()
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    DRY=1
  elif [[ "$arg" == "--viz" ]]; then
    VIZ=1
  else
    ARGS_IN+=("$arg")
  fi
done

KIND="${ARGS_IN[0]:-mlp}"
if [[ "$KIND" != "mlp" && "$KIND" != "speed_rlt" ]]; then
  echo "训练命令的第一个位置参数应为 mlp 或 speed_rlt，收到 $KIND" >&2
  usage >&2
  exit 2
fi
TASK="${ARGS_IN[1]:-box_flip}"
ROBOT="${ARGS_IN[2]:-}"
EXTRA=("${ARGS_IN[@]:3}")
if [[ "$ROBOT" == *=* ]]; then
  EXTRA=("$ROBOT" "${EXTRA[@]}")
  ROBOT=""
fi
if [[ "$TASK" != "box_flip" ]]; then
  echo "未知任务: $TASK。只接受 box_flip。" >&2
  exit 2
fi

lookup() {
  "$SIMRL_PYTHON" - "$TASK" "$ROBOT" <<'PY'
import sys
from simulation_rl_infra.envs.scene import load_task_config
raw = load_task_config(sys.argv[1], sys.argv[2] or None)
print(raw["init_params"]["id"])
PY
}

instruction() {
  "$SIMRL_PYTHON" - "$TASK" "$ROBOT" <<'PY'
import sys
from simulation_rl_infra.envs.scene import load_task_config
raw = load_task_config(sys.argv[1], sys.argv[2] or None)
print(raw.get("init_params", {}).get("task_description", "Flip the parcels on the conveyor."))
PY
}

ASSET_ID="$("$SIMRL_PYTHON" - "$TASK" "$ROBOT" <<'PY'
import sys
from simulation_rl_infra.envs.scene.catalog import TASK_CONFIG_DIR, load_task_config
from simulation_rl_infra.robots import resolve_robot_asset_id
task, robot = sys.argv[1:]
raw = load_task_config(task, robot or None)
asset = raw["robot"]["asset_id"]
if robot and not (TASK_CONFIG_DIR / f"{task}_{robot}.yaml").is_file():
    asset = robot
print(resolve_robot_asset_id(asset))
PY
)"
ROBOT_LABEL="${ROBOT:-$ASSET_ID}"

CONFIG_NAME="simrl_ppo_${KIND}"

CONFIG_FILE="$SIMRL_ROOT/simulation_rl_infra/rlinf/configs/train/${CONFIG_NAME}.yaml"
yaml_value() {
  grep -E "^[[:space:]]*$1:" "$CONFIG_FILE" | tail -1 | awk '{print $2}' | tr -d '"'
}

MODEL_TYPE="$(yaml_value model_type)"
CHUNK="${NUM_ACTION_CHUNKS:-$(yaml_value num_action_chunks)}"
if [[ "$KIND" == "speed_rlt" ]]; then
  NUM_ENVS="${NUM_ENVS:-1}"
elif [[ "$TASK" == "box_flip" ]]; then
  if [[ -n "${NUM_ENVS:-}" && "$NUM_ENVS" != "1" ]]; then
    echo "[rlinf] box_flip 只打开一份 ConveyorBelt.usd，环境数改为 1（请求的是 $NUM_ENVS）" >&2
  fi
  NUM_ENVS=1
else
  NUM_ENVS="${NUM_ENVS:-$(yaml_value total_num_envs)}"
fi
MAX_EPOCHS="${MAX_EPOCHS:-$(yaml_value max_epochs)}"
if [[ "$TASK" == "box_flip" && -z "${MAX_STEPS:-}" ]]; then
  MAX_STEPS=240
else
  MAX_STEPS="${MAX_STEPS:-$(yaml_value max_episode_steps)}"
fi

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

export PYTHONPATH="$SIMRL_ROOT:$RLINF_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"

# 选用已经装上这份 Isaac Lab，并且带 isaacsim 的解释器。
# RLinf 自带的 .venv 只有算法依赖，没有这套仿真器。
python_for_isaaclab() {
  local picked
  picked="$(simrl_python_for_isaaclab "${1:-}")" && { echo "$picked"; return 0; }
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
  "runner.logger.experiment_name=simrl_${KIND}_${TASK}_${ROBOT_LABEL}"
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
  "env.train.robot.asset_id=$ASSET_ID"
  "env.eval.robot.asset_id=$ASSET_ID"
  "++env.train.init_params.robot_asset_id=$ASSET_ID"
  "++env.eval.init_params.robot_asset_id=$ASSET_ID"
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

if [[ -n "${IMAGE_SIZE:-}" && "$KIND" == "speed_rlt" ]]; then
  for camera in head_rgb left_wrist_rgb right_wrist_rgb; do
    HYDRA+=("camera_observations.$camera.height=$IMAGE_SIZE" "camera_observations.$camera.width=$IMAGE_SIZE")
  done
elif [[ -n "${IMAGE_SIZE:-}" && "$MODEL_TYPE" == "mlp_policy" ]]; then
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

echo "[rlinf] template=$KIND model=$MODEL_TYPE task=$TASK robot=$ASSET_ID env=$ENV_ID"
echo "[rlinf] envs=$NUM_ENVS steps=$MAX_STEPS chunk=$CHUNK batch=$BATCH epochs=$MAX_EPOCHS"
if [[ -n "$TRAIN_PYTHON" ]]; then
  echo "[rlinf] python=$TRAIN_PYTHON"
  echo "[rlinf] isaaclab=${ISAACLAB_PATH:-unset}"
fi
if [[ "$VIZ" == "1" ]]; then
  HYDRA+=("env.train.show_viewport=true")
  echo "[rlinf] Kit 视口：环境步进时能看到传送带，策略更新时画面会停住"
  if [[ -z "${DISPLAY:-}" ]]; then
    echo "[rlinf] 当前终端没有 DISPLAY，窗口不会出现。请在本机图形桌面的终端里运行。" >&2
  fi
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
if [[ -n "${SIMRL_PYTHON:-}" && -x "$SIMRL_PYTHON" ]]; then
  exec "$SIMRL_PYTHON" "${LAUNCH[@]}"
fi
echo "没有找到带这份 Isaac Lab 和 isaacsim 的 Python。" >&2
echo "Isaac Lab: ${ISAACLAB_PATH:-未设置}" >&2
echo "可以设置 ISAACLAB_PYTHON=/path/to/python 后重试。" >&2
exit 1
