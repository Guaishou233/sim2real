#!/usr/bin/env bash
# 串行启动四任务 × 双机型的 RLinf MLP PPO。
# 每个组合单独占 Isaac，上一个结束后再开下一个。
#
#   ./scripts/train_rlinf_mlp_all.sh
#   ./scripts/train_rlinf_mlp_all.sh --dry-run
#   ONLY="pick_place:piper bimanual_box:openarm" ./scripts/train_rlinf_mlp_all.sh
#   MAX_EPOCHS=100 ./scripts/train_rlinf_mlp_all.sh
#
# 未设置 NUM_ENVS / MAX_STEPS 时，按该组合 env yaml 的 total_num_envs、
# max_episode_steps 取值，并把 Isaac 的 init_params.num_envs 对齐到同一数字。
# 任务和机型由 train_rlinf.sh 写入 Gym ID。MLP 不读相机。
# 未设置 MAX_EPOCHS 时，用 simrl_ppo_mlp.yaml 的 runner.max_epochs。
# 其余参数原样交给 scripts/train_rlinf.sh。
set -uo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLP_YAML="$SIMRL_ROOT/simulation_rl_infra/rlinf/configs/train/simrl_ppo_mlp.yaml"
LOG_DIR="${LOG_DIR:-$SIMRL_ROOT/outputs/rlinf/mlp_all}"

usage() {
  cat <<EOF
用法:
  ./scripts/train_rlinf_mlp_all.sh [--dry-run] [Hydra 覆盖...]

按顺序训练 8 个组合：
  pick_place bimanual_box soft_lift nut_thread
  × openarm piper

环境变量:
  ONLY        只跑列出的组合，空格分隔，例如 pick_place:piper
  NUM_ENVS    所有组合共用的并行环境数。未设置时读各自 env yaml
  MAX_STEPS   所有组合共用的回合步数。未设置时读各自 env yaml
  MAX_EPOCHS  训练轮数。未设置时用 simrl_ppo_mlp.yaml 的 runner.max_epochs
  LOG_DIR     每个组合的日志目录，默认 outputs/rlinf/mlp_all

示例:
  ./scripts/train_rlinf_mlp_all.sh --dry-run
  MAX_EPOCHS=100 ./scripts/train_rlinf_mlp_all.sh
  ONLY="nut_thread:piper" NUM_ENVS=4 ./scripts/train_rlinf_mlp_all.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ ! -f "$MLP_YAML" ]]; then
  echo "缺少 MLP 训练配置: $MLP_YAML" >&2
  exit 1
fi

DRY=0
EXTRA=()
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    DRY=1
  else
    EXTRA+=("$arg")
  fi
done

yaml_key() {
  local file="$1" key="$2"
  grep -E "^[[:space:]]*${key}:" "$file" | head -1 | awk '{print $2}' | tr -d '"'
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

NUM_ENVS_OVERRIDE="${NUM_ENVS:-}"
MAX_STEPS_OVERRIDE="${MAX_STEPS:-}"
MAX_EPOCHS_OVERRIDE="${MAX_EPOCHS:-}"
if [[ -n "$MAX_EPOCHS_OVERRIDE" ]]; then
  EPOCHS="$MAX_EPOCHS_OVERRIDE"
else
  EPOCHS="$(yaml_key "$MLP_YAML" max_epochs)"
fi

mkdir -p "$LOG_DIR"
SUMMARY="$LOG_DIR/summary.txt"
: > "$SUMMARY"

echo "[mlp-all] 串行训练 ${#COMBOS[@]} 个组合，epochs=$EPOCHS"
echo "[mlp-all] 日志目录 $LOG_DIR"
if [[ "$DRY" == "1" ]]; then
  echo "[mlp-all] dry-run：只检查配置并做一次 PPO 反传"
fi

FAIL=0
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
  env_file="$SIMRL_ROOT/simulation_rl_infra/rlinf/configs/env/${env_name}.yaml"
  if [[ ! -f "$env_file" ]]; then
    echo "缺少环境配置: $env_file" >&2
    exit 2
  fi

  if [[ -n "$NUM_ENVS_OVERRIDE" ]]; then
    envs="$NUM_ENVS_OVERRIDE"
  else
    envs="$(yaml_key "$env_file" total_num_envs)"
  fi
  if [[ -n "$MAX_STEPS_OVERRIDE" ]]; then
    steps="$MAX_STEPS_OVERRIDE"
  else
    steps="$(yaml_key "$env_file" max_episode_steps)"
  fi
  scene_envs="$(yaml_key "$env_file" num_envs)"
  if [[ -n "$scene_envs" && "$scene_envs" != "$envs" && -z "$NUM_ENVS_OVERRIDE" ]]; then
    echo "[mlp-all] ${task} ${robot}: env yaml total_num_envs=$envs，init_params.num_envs=$scene_envs，按 total_num_envs 对齐"
  fi

  log="$LOG_DIR/${task}_${robot}.log"
  echo "======== ${task} / ${robot}  envs=$envs steps=$steps epochs=$EPOCHS ========"
  cmd=(bash "$SIMRL_ROOT/scripts/train_rlinf.sh" mlp "$task" "$robot")
  if [[ "$DRY" == "1" ]]; then
    cmd+=(--dry-run)
  fi
  cmd+=(
    "env.train.init_params.num_envs=$envs"
    "env.eval.init_params.num_envs=$envs"
    "env.train.enable_cameras=false"
    "env.eval.enable_cameras=false"
  )
  if ((${#EXTRA[@]})); then
    cmd+=("${EXTRA[@]}")
  fi

  set +e
  NUM_ENVS="$envs" MAX_STEPS="$steps" MAX_EPOCHS="$EPOCHS" \
    "${cmd[@]}" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  set -e
  if [[ "$rc" -ne 0 ]]; then
    echo "[fail] ${task}_${robot} exit=$rc  log=$log"
    FAIL=$((FAIL + 1))
    printf '%s %s fail %s\n' "$task" "$robot" "$rc" >> "$SUMMARY"
  else
    echo "[pass] ${task}_${robot}"
    printf '%s %s pass\n' "$task" "$robot" >> "$SUMMARY"
  fi
done

echo "======== mlp-all 结束：失败 $FAIL / ${#COMBOS[@]}，汇总 $SUMMARY ========"
if [[ "$FAIL" -ne 0 ]]; then
  exit 1
fi
