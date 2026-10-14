#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pip install -e "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/env_paths.sh"
echo "installed simulation-rl-infra from $ROOT"
echo "docs: $ROOT/docs/INDEX.md | skills: $ROOT/docs/SKILLS.md | standalone: $ROOT/docs/STANDALONE.md"
