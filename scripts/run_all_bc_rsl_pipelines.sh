#!/usr/bin/env bash
# 八组合短跑串通，汇总 outputs/pipeline_report.json
# 用法:
#   NUM_DEMOS=3 EPOCHS=15 MAX_ITERS=20 NUM_ENVS=16 bash scripts/run_all_bc_rsl_pipelines.sh
#   ONLY="pick_place:piper soft_lift:openarm" bash scripts/run_all_bc_rsl_pipelines.sh
set -uo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$SIMRL_ROOT/scripts/env_paths.sh"
export TERM=xterm-256color PYTHONUNBUFFERED=1
NUM_DEMOS="${NUM_DEMOS:-3}"
EPOCHS="${EPOCHS:-15}"
MAX_ITERS="${MAX_ITERS:-20}"
NUM_ENVS="${NUM_ENVS:-16}"
REPORT="$SIMRL_ROOT/outputs/pipeline_report.json"
mkdir -p "$SIMRL_ROOT/outputs"

COMBOS=(
  pick_place:openarm
  pick_place:piper
  bimanual_box:openarm
  bimanual_box:piper
  soft_lift:openarm
  soft_lift:piper
  nut_thread:openarm
  nut_thread:piper
)
if [[ -n "${ONLY:-}" ]]; then
  read -r -a COMBOS <<< "$ONLY"
fi

python3 - <<'PY' "$REPORT"
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1])
if p.is_file():
    data = json.loads(p.read_text())
else:
    data = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "combos": {}}
data.setdefault("combos", {})
p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
print(p)
PY

for combo in "${COMBOS[@]}"; do
  task="${combo%%:*}"
  robot="${combo##*:}"
  echo "######## PIPELINE $task $robot ########"
  log="$SIMRL_ROOT/outputs/pipeline_${task}_${robot}.log"
  set +e
  NUM_DEMOS="$NUM_DEMOS" EPOCHS="$EPOCHS" MAX_ITERS="$MAX_ITERS" NUM_ENVS="$NUM_ENVS" \
    bash "$SIMRL_ROOT/scripts/run_bc_rsl_pipeline.sh" "$task" "$robot" >"$log" 2>&1
  rc=$?
  set -e
  # 抽查 action / obs 维
  demo_json=$(ls -t "$SIMRL_ROOT/outputs/demos/full/scripted_${task}_${robot}_"*.json 2>/dev/null | head -1 || true)
  dims=$(python3 - <<PY
import json
from pathlib import Path
p = Path("$demo_json") if "$demo_json" else None
if not p or not p.is_file():
    print("n/a")
else:
    d = json.loads(p.read_text())
    steps = d.get("steps") or d.get("trajectory") or d.get("frames") or []
    meta = d.get("metrics") or {}
    if steps:
        s0 = steps[0]
        act = s0.get("action") or []
        obs = (s0.get("observation") or {}).get("policy") or []
        print(
            f"act={len(act)} policy={len(obs)} "
            f"success={meta.get('success')} physics_ok={meta.get('physics_ok')}"
        )
    else:
        print(f"summary_only success={meta.get('success')} physics_ok={meta.get('physics_ok')}")
PY
)
  hdf5="$SIMRL_ROOT/outputs/robomimic/${task}_${robot}/dataset.hdf5"
  bc_init="$SIMRL_ROOT/logs/rsl_rl/bc_init/${task}_${robot}/model_bc_init.pt"
  eval_bc="$SIMRL_ROOT/outputs/eval_bc_${task}_${robot}.json"
  status="ok"
  if [[ "$rc" -ne 0 ]]; then status="failed"; fi
  if [[ ! -f "$hdf5" ]]; then status="failed_no_hdf5"; fi
  python3 - <<PY
import json, time
from pathlib import Path
p = Path("$REPORT")
data = json.loads(p.read_text())
combo = "${task}_${robot}"
entry = {
  "task": "$task",
  "robot": "$robot",
  "exit_code": $rc,
  "status": "$status",
  "dims_check": """$dims""",
  "dataset": "$hdf5" if Path("$hdf5").is_file() else None,
  "bc_init": "$bc_init" if Path("$bc_init").is_file() else None,
  "eval_bc": json.loads(Path("$eval_bc").read_text()) if Path("$eval_bc").is_file() else None,
  "log": "$log",
  "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
data.setdefault("combos", {})[combo] = entry
data["updated_at"] = entry["updated_at"]
p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(entry, ensure_ascii=False))
PY
done

echo "======== all pipelines done; report=$REPORT ========"
