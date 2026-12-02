#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lab3_env.sh"
exec "$SIMRL_PYTHON" "$SIMRL_ROOT/scripts/calibrate_lemo.py" --viz none "$@"
