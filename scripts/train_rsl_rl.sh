#!/usr/bin/env bash
# 使用 Isaac Lab 官方 rsl_rl 训练脚本跑一期任务（Online RL）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK="${1:-SimRL-Infra-PickPlace-OpenArm-v0}"
NUM_ENVS="${NUM_ENVS:-64}"
MAX_ITERS="${MAX_ITERS:-500}"

export PYTHONPATH="$ROOT/simulation_rl_infra:${PYTHONPATH:-}"

# 确保任务注册
python -c "import simulation_rl_infra; simulation_rl_infra.register_tasks(); print('tasks ready')"

cd "$ROOT"
# 直接调用 conda 环境 Python，避免非交互终端下 isaaclab.sh 的 tabs 失败
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task "$TASK" \
  --num_envs "$NUM_ENVS" \
  --max_iterations "$MAX_ITERS" \
  --headless \
  "${@:2}"
