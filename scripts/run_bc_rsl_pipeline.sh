#!/usr/bin/env bash
# 单组合串通：scripted 满轨 → HDF5 → Robomimic BC → export RSL init → 短 PPO → 有限步 play
# 用法:
#   NUM_DEMOS=20 EPOCHS=100 MAX_ITERS=100 NUM_ENVS=16 ./scripts/run_bc_rsl_pipeline.sh pick_place openarm
#   PIPELINE_MODE=smoke NUM_DEMOS=3 EPOCHS=15 MAX_ITERS=20 ./scripts/run_bc_rsl_pipeline.sh pick_place openarm
set -euo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$SIMRL_ROOT/scripts/env_paths.sh"
TASK="${1:-pick_place}"
ROBOT="${2:-openarm}"
PIPELINE_MODE="${PIPELINE_MODE:-full}"  # full | smoke
NUM_DEMOS="${NUM_DEMOS:-3}"
EPOCHS="${EPOCHS:-20}"
MAX_ITERS="${MAX_ITERS:-20}"
NUM_ENVS="${NUM_ENVS:-16}"
MIN_TRAIN_DEMOS="${MIN_TRAIN_DEMOS:-1}"
MIN_KEPT="${MIN_KEPT:-$MIN_TRAIN_DEMOS}"
export TERM=xterm-256color
export SIMRL_BC_PREFER_ROBOMIMIC_MAP="${SIMRL_BC_PREFER_ROBOMIMIC_MAP:-1}"
# 仅锚点 pick_place×openarm 在 full 下默认 STRICT_BC；其余组合 BC 为 soft 指标
if [[ "$PIPELINE_MODE" == "full" && "$TASK" == "pick_place" && "$ROBOT" == "openarm" ]]; then
  STRICT_BC="${STRICT_BC:-1}"
  BC_ROLLOUTS="${BC_ROLLOUTS:-5}"
elif [[ "$PIPELINE_MODE" == "full" ]]; then
  STRICT_BC="${STRICT_BC:-0}"
  BC_ROLLOUTS="${BC_ROLLOUTS:-3}"
else
  STRICT_BC="${STRICT_BC:-0}"
  BC_ROLLOUTS="${BC_ROLLOUTS:-2}"
fi

horizon_for() {
  case "$1" in
    pick_place) echo 700 ;;
    bimanual_box) echo 450 ;;
    soft_lift) echo 400 ;;
    nut_thread) echo 500 ;;
    *) echo 500 ;;
  esac
}
HORIZON="${BC_HORIZON:-$(horizon_for "$TASK")}"

gym_for() {
  case "$1:$2" in
    pick_place:openarm) echo "SimRL-Infra-PickPlace-OpenArm-v0" ;;
    pick_place:piper) echo "SimRL-Infra-PickPlace-Piper-v0" ;;
    bimanual_box:openarm) echo "SimRL-Infra-BimanualBox-OpenArm-v0" ;;
    bimanual_box:piper) echo "SimRL-Infra-BimanualBox-Piper-v0" ;;
    soft_lift:openarm) echo "SimRL-Infra-SoftLift-OpenArm-v0" ;;
    soft_lift:piper) echo "SimRL-Infra-SoftLift-Piper-v0" ;;
    nut_thread:openarm) echo "SimRL-Infra-NutThread-OpenArm-v0" ;;
    nut_thread:piper) echo "SimRL-Infra-NutThread-Piper-v0" ;;
    *) echo "" ;;
  esac
}
GYM="$(gym_for "$TASK" "$ROBOT")"
if [[ -z "$GYM" ]]; then
  echo "未知 task/robot: $TASK $ROBOT" >&2
  exit 2
fi

# 选最新 BC ckpt：优先解析 epoch 数值，否则 mtime（A10）
pick_bc_ckpt() {
  python3 - <<'PY' "$1" "$2" "$3"
import re, sys
from pathlib import Path
root = Path(sys.argv[1])
task, robot = sys.argv[2], sys.argv[3]
base = root / "logs" / "robomimic" / f"{task}_{robot}"
cands = []
if base.is_dir():
    for p in base.rglob("*.pth"):
        m = re.search(r"epoch_(\d+)", p.name)
        epoch = int(m.group(1)) if m else -1
        cands.append((epoch, p.stat().st_mtime, p))
if not cands:
    print("")
else:
    cands.sort(key=lambda t: (t[0], t[1]))
    print(cands[-1][2])
PY
}

cd "$SIMRL_ROOT"
PIPE_META="$SIMRL_ROOT/outputs/pipeline_meta_${TASK}_${ROBOT}.json"
mkdir -p "$SIMRL_ROOT/outputs"

# 清理本组合旧满轨，避免 seed 混杂导致 HDF5 计数漂移
if [[ "${CLEAR_OLD_DEMOS:-1}" == "1" ]]; then
  rm -f "$SIMRL_ROOT/outputs/demos/full/scripted_${TASK}_${ROBOT}_"*.json
  rm -f "$SIMRL_ROOT/outputs/demos/failed/scripted_${TASK}_${ROBOT}_"*.json
fi

echo "[pipe] demos $TASK $ROBOT x$NUM_DEMOS MIN_KEPT=$MIN_KEPT mode=$PIPELINE_MODE"
NUM_DEMOS="$NUM_DEMOS" MIN_KEPT="$MIN_KEPT" TASKS="$TASK" ROBOTS="$ROBOT" \
  bash scripts/generate_scripted_demos.sh

echo "[pipe] hdf5"
python scripts/demos_to_robomimic_hdf5.py --task "$TASK" --robot "$ROBOT"

DATASET="$SIMRL_ROOT/outputs/robomimic/${TASK}_${ROBOT}/dataset.hdf5"
if [[ ! -f "$DATASET" ]]; then
  echo "[pipe] missing dataset $DATASET" >&2
  exit 1
fi

# min train demos gate
python3 - <<PY
import h5py, json, sys
from pathlib import Path
p = Path("$DATASET")
with h5py.File(p, "r") as f:
    train = len(f["mask"]["train"]) if "mask" in f and "train" in f["mask"] else 0
    n = int(f["data"].attrs.get("total", 0))
meta = {"dataset": str(p), "num_episodes": n, "train_demos": train}
Path("$PIPE_META").write_text(json.dumps(meta, indent=2))
print(meta)
if train < int("$MIN_TRAIN_DEMOS"):
    raise SystemExit(f"train_demos={train} < MIN_TRAIN_DEMOS=$MIN_TRAIN_DEMOS")
PY

echo "[pipe] bc train"
EPOCHS="$EPOCHS" ./scripts/train_bc.sh "$TASK" "$ROBOT"

CKPT="$(pick_bc_ckpt "$SIMRL_ROOT" "$TASK" "$ROBOT")"
echo "[pipe] bc ckpt=${CKPT:-<none>}"
if [[ -z "$CKPT" ]]; then
  echo "[pipe] no BC checkpoint" >&2
  exit 1
fi

BC_OUT="$SIMRL_ROOT/logs/rsl_rl/bc_init/${TASK}_${ROBOT}/model_bc_init.pt"
mkdir -p "$(dirname "$BC_OUT")"
EXPORT_ARGS=(
  --dataset "$DATASET" --out "$BC_OUT" --task "$TASK" --robot "$ROBOT"
  --epochs 40 --bc_checkpoint "$CKPT" --prefer_robomimic_map
)
python scripts/export_bc_to_rsl.py "${EXPORT_ARGS[@]}"

EVAL_BC="$SIMRL_ROOT/outputs/eval_bc_${TASK}_${ROBOT}.json"
echo "[pipe] play_bc horizon=$HORIZON rollouts=$BC_ROLLOUTS"
PLAY_BC_ARGS=(
  --task "$GYM" --checkpoint "$CKPT" --num_rollouts "$BC_ROLLOUTS"
  --horizon "$HORIZON" --headless --out "$EVAL_BC"
)
if [[ "$STRICT_BC" == "1" ]]; then
  PLAY_BC_ARGS+=(--strict_success_term)
fi
set +e
"$ISAACLAB_PATH/isaaclab.sh" -p "$SIMRL_ROOT/scripts/play_bc.py" "${PLAY_BC_ARGS[@]}"
PLAY_BC_RC=$?
set -e

BC_RATE=$(python3 - <<PY
import json
from pathlib import Path
p = Path("$EVAL_BC")
if not p.is_file():
    print("0")
else:
    print(json.load(p.open()).get("success_rate", 0.0))
PY
)
EXPORT_MSE=$(python3 - <<PY
import json
from pathlib import Path
p = Path("$BC_OUT").with_suffix(".meta.json")
if p.is_file():
    print(json.load(p.open()).get("export_mse", 1e9))
else:
    print(1e9)
PY
)
EXPORT_SRC=$(python3 - <<PY
import json
from pathlib import Path
p = Path("$BC_OUT").with_suffix(".meta.json")
print(json.load(p.open()).get("source", "unknown") if p.is_file() else "unknown")
PY
)

POLICY_OK=0
set +e
python3 - <<PY
rate = float("$BC_RATE")
mse = float("$EXPORT_MSE")
# policy_ok: >=1 success in rollouts (rate>0) OR export_mse < 0.05
ok = (rate > 0.0) or (mse < 0.05)
print(f"[pipe] bc_rate={rate} export_mse={mse} export_source=$EXPORT_SRC policy_gate={ok}")
raise SystemExit(0 if ok else 1)
PY
POLICY_GATE_RC=$?
set -e
if [[ "$POLICY_GATE_RC" -eq 0 ]]; then POLICY_OK=1; fi

if [[ "$STRICT_BC" == "1" && "$POLICY_OK" -ne 1 ]]; then
  echo "[pipe] STRICT_BC=1 and policy gate failed; skip RSL" >&2
  python3 - <<PY
import json, time
from pathlib import Path
meta = {}
mp = Path("$PIPE_META")
if mp.is_file():
    meta = json.loads(mp.read_text())
meta.update({
  "task": "$TASK", "robot": "$ROBOT", "mode": "$PIPELINE_MODE",
  "bc_checkpoint": "$CKPT", "bc_success_rate": float("$BC_RATE"),
  "export_source": "$EXPORT_SRC", "export_mse": float("$EXPORT_MSE"),
  "policy_ok": False, "wire_status": "ok", "policy_status": "policy_fail",
  "play_bc_rc": $PLAY_BC_RC, "rsl_skipped": True,
  "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
})
mp.write_text(json.dumps(meta, indent=2))
PY
  exit 3
fi

echo "[pipe] rsl short train with BC_INIT source=$EXPORT_SRC"
RSL_EXP=""
case "$TASK" in
  pick_place) RSL_EXP=l_infra_pick_place ;;
  bimanual_box) RSL_EXP=l_infra_bimanual_box ;;
  soft_lift) RSL_EXP=l_infra_soft_lift ;;
  nut_thread) RSL_EXP=l_infra_nut_thread ;;
esac
BC_INIT="$BC_OUT" NUM_ENVS="$NUM_ENVS" MAX_ITERS="$MAX_ITERS" \
  ./scripts/train_rsl_rl.sh "$TASK" "$ROBOT" --run_name "bc_ft_${ROBOT}"

# 仅在本任务 experiment 目录下找 bc_ft ckpt（避免跨任务误匹配）
RSL_CKPT=""
if [[ -n "$RSL_EXP" && -d "$SIMRL_ROOT/logs/rsl_rl/$RSL_EXP" ]]; then
  RSL_CKPT=$(find "$SIMRL_ROOT/logs/rsl_rl/$RSL_EXP" -path "*bc_ft_${ROBOT}*" -name 'model_*.pt' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)
fi
EVAL_RSL="$SIMRL_ROOT/outputs/eval_rsl_${TASK}_${ROBOT}.json"
RSL_PLAY_OK=0
if [[ -n "$RSL_CKPT" ]]; then
  echo "[pipe] play_rsl ckpt=$RSL_CKPT"
  set +e
  SIMRL_PLAY_STEPS="${SIMRL_PLAY_STEPS:-300}" HEADLESS=1 NUM_ENVS=1 \
    ./scripts/play_rsl_rl.sh "$TASK" "$ROBOT" --checkpoint "$RSL_CKPT"
  RSL_PLAY_RC=$?
  set -e
  if [[ "$RSL_PLAY_RC" -eq 0 ]]; then RSL_PLAY_OK=1; fi
  python3 - <<PY
import json, time
from pathlib import Path
Path("$EVAL_RSL").write_text(json.dumps({
  "checkpoint": "$RSL_CKPT",
  "play_rc": $RSL_PLAY_RC,
  "simrl_play_steps": int("${SIMRL_PLAY_STEPS:-300}"),
  "rsl_play_ok": bool($RSL_PLAY_OK),
  "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}, indent=2))
PY
else
  echo "[pipe] no RSL ckpt found" >&2
  RSL_PLAY_RC=1
fi

python3 - <<PY
import json, time
from pathlib import Path
meta = {}
mp = Path("$PIPE_META")
if mp.is_file():
    meta = json.loads(mp.read_text())
meta.update({
  "task": "$TASK", "robot": "$ROBOT", "mode": "$PIPELINE_MODE",
  "bc_checkpoint": "$CKPT", "bc_success_rate": float("$BC_RATE"),
  "export_source": "$EXPORT_SRC", "export_mse": float("$EXPORT_MSE"),
  "policy_ok": bool($POLICY_OK),
  "wire_status": "ok",
  "policy_status": "policy_ok" if $POLICY_OK else "policy_soft_fail",
  "rsl_checkpoint": "$RSL_CKPT" or None,
  "rsl_play_ok": bool($RSL_PLAY_OK),
  "eval_bc": "$EVAL_BC",
  "eval_rsl": "$EVAL_RSL" if Path("$EVAL_RSL").is_file() else None,
  "bc_init": "$BC_OUT",
  "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
})
mp.write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
PY

echo "[pipe] done $TASK $ROBOT policy_ok=$POLICY_OK rsl_play_ok=$RSL_PLAY_OK"
# wire 成功即可 0；锚点 STRICT 已在上面 exit 3
exit 0
