#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lab3_env.sh"
exec "$SIMRL_PYTHON" -u "$SIMRL_ROOT/scripts/lemo_reach.py" --viz kit --task atom_medicine "$@"
