#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lab3_env.sh"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec "$SIMRL_PYTHON" "$SIMRL_ROOT/scripts/eval_az1_dit.py" \
  --random-parcel --episodes 1 --device cuda:0 --viz kit "$@"
