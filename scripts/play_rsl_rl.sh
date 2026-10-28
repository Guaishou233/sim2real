#!/usr/bin/env bash
# 回放 RSL-RL checkpoint。参数与 train_rsl_rl.sh 相同，会自动切到 *-Play-v0。
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/train_rsl_rl.sh" --play "$@"
