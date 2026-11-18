#!/usr/bin/env bash
# Full original-model test, random initialization only, no model weights/checkpoints.
set -euo pipefail
SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SIMRL_ROOT"
source "$SIMRL_ROOT/scripts/env_paths.sh"
export PYTHONPATH="$SIMRL_ROOT:$SIMRL_ROOT/third_party/RLinf${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
TEST_OUTPUT="$(mktemp -d /tmp/simrl-dit-test.XXXXXX)"
echo "[test] results: $TEST_OUTPUT"
trap 'echo "[test] failed; inspect logs in $TEST_OUTPUT" >&2' ERR
"$SIMRL_PYTHON" -m pytest -q tests/test_dit_reference.py > "$TEST_OUTPUT/unit.log" 2>&1
echo "[test] unit checks passed; running full-size original models with random initialization"
"$SIMRL_PYTHON" -m simulation_rl_infra.rlinf.check_speed_rlt_models \
  --device cuda --report "$TEST_OUTPUT/models.json" > "$TEST_OUTPUT/models.log" 2>&1
echo "[test] full model inference and PPO gradients passed; starting 2-env simulation"
NUM_ENVS=2 MAX_EPOCHS=2 MAX_STEPS=120 ISAACLAB_PYTHON="$SIMRL_PYTHON" \
  MODEL_PATH="" ./scripts/train_rlinf.sh speed_rlt box_flip \
  actor.model.features.factory=simulation_rl_infra.rlinf.models.duo_reference:build_random_features \
  actor.model.features.allow_test_features=true \
  actor.model.model_path=null actor.model.actor_checkpoint=null \
  runner.save_interval=-1 runner.resume_dir=null runner.ckpt_path=null \
  runner.logger.log_path="$TEST_OUTPUT" runner.logger.experiment_name=simulation \
  > "$TEST_OUTPUT/simulation.log" 2>&1
echo "[test] PASS: original Duo + RL-token + Actor, 2 environments x 2 epochs x 120 control steps"
echo "[test] No model weights loaded or training checkpoints saved. Reports: $TEST_OUTPUT"
