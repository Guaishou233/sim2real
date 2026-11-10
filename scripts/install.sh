#!/usr/bin/env bash
# 把本仓库装进当前（或已有的 lab3）解释器。
# 从零创建 Isaac Lab 3 的 uv 环境请用 ./scripts/setup_lab3.sh。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/lab3_env.sh"
PY="${SIMRL_PYTHON:-python3}"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY" -e "$ROOT"
else
  "$PY" -m pip install -e "$ROOT"
fi
# shellcheck disable=SC1091
source "$ROOT/scripts/env_paths.sh"
if ! "$PY" -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("isaaclab") and importlib.util.find_spec("isaacsim") else 1)'; then
  echo "当前解释器还没有 Isaac Lab 3 / Isaac Sim。请先运行 ./scripts/setup_lab3.sh" >&2
fi
echo "installed simulation-rl-infra from $ROOT into $PY"
echo "docs: $ROOT/docs/INDEX.md | skills: $ROOT/docs/SKILLS.md | standalone: $ROOT/docs/STANDALONE.md"
