#!/usr/bin/env bash
# Compatibility entry for the RK3588S Piper-X station.
set -eo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$script_dir/teleop.sh" --teleop-station piperx_leaders --teleop-mode real_robot "$@"
