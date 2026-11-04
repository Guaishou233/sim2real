#!/usr/bin/env bash
# 八组合串通汇总 → outputs/pipeline_report.json
# 用法:
#   PIPELINE_MODE=full bash scripts/run_all_bc_rsl_pipelines.sh
#   PIPELINE_MODE=smoke NUM_DEMOS=3 EPOCHS=15 MAX_ITERS=20 bash scripts/run_all_bc_rsl_pipelines.sh
#   ONLY="pick_place:openarm pick_place:piper" bash scripts/run_all_bc_rsl_pipelines.sh
set -uo pipefail

SIMRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$SIMRL_ROOT/scripts/env_paths.sh"
export TERM=xterm-256color PYTHONUNBUFFERED=1
PIPELINE_MODE="${PIPELINE_MODE:-full}"
REPORT="$SIMRL_ROOT/outputs/pipeline_report.json"
ANOMALIES_MD="$SIMRL_ROOT/outputs/pipeline_anomalies.md"
mkdir -p "$SIMRL_ROOT/outputs"

if [[ "$PIPELINE_MODE" == "full" ]]; then
  ANCHOR_DEMOS="${ANCHOR_DEMOS:-20}"
  ANCHOR_EPOCHS="${ANCHOR_EPOCHS:-100}"
  ANCHOR_ITERS="${ANCHOR_ITERS:-100}"
  OTHER_DEMOS="${OTHER_DEMOS:-10}"
  OTHER_EPOCHS="${OTHER_EPOCHS:-50}"
  OTHER_ITERS="${OTHER_ITERS:-50}"
  MIN_TRAIN_DEMOS="${MIN_TRAIN_DEMOS:-3}"
  SKIP_SOFT_SMOKE="${SKIP_SOFT_SMOKE:-0}"
else
  ANCHOR_DEMOS="${ANCHOR_DEMOS:-3}"
  ANCHOR_EPOCHS="${ANCHOR_EPOCHS:-15}"
  ANCHOR_ITERS="${ANCHOR_ITERS:-20}"
  OTHER_DEMOS="${OTHER_DEMOS:-3}"
  OTHER_EPOCHS="${OTHER_EPOCHS:-15}"
  OTHER_ITERS="${OTHER_ITERS:-20}"
  MIN_TRAIN_DEMOS="${MIN_TRAIN_DEMOS:-1}"
  SKIP_SOFT_SMOKE="${SKIP_SOFT_SMOKE:-1}"
fi
NUM_ENVS="${NUM_ENVS:-16}"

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

# A15: soft_lift 冒烟前置
if [[ "$SKIP_SOFT_SMOKE" != "1" ]]; then
  echo "######## soft_lift smoke record_one_video ########"
  for robot in openarm piper; do
    set +e
    "$ISAACLAB_PATH/isaaclab.sh" -p "$SIMRL_ROOT/scripts/record_one_video.py" \
      --task soft_lift --robot "$robot" --policy scripted \
      --headless --enable_cameras --require_physics \
      >"$SIMRL_ROOT/outputs/smoke_soft_lift_${robot}.log" 2>&1
    rc=$?
    set -e
    echo "[smoke] soft_lift $robot rc=$rc"
    if [[ "$rc" -ne 0 ]]; then
      echo "[smoke] soft_lift $robot FAILED — continue but mark anomaly" >&2
    fi
  done
fi

python3 - <<PY
import json, time
from pathlib import Path
p = Path("$REPORT")
data = {
  "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
  "mode": "$PIPELINE_MODE",
  "note": "wire_ok != policy_ok; joint OpenArm16/Piper14; prefer robomimic_mapped export",
  "combos": {},
  "anomalies": [],
}
p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
print(p)
PY

for combo in "${COMBOS[@]}"; do
  task="${combo%%:*}"
  robot="${combo##*:}"
  echo "######## PIPELINE $task $robot ########"
  log="$SIMRL_ROOT/outputs/pipeline_${task}_${robot}.log"
  if [[ "$task" == "pick_place" && "$robot" == "openarm" ]]; then
    ND="$ANCHOR_DEMOS"; EP="$ANCHOR_EPOCHS"; IT="$ANCHOR_ITERS"; MT="$MIN_TRAIN_DEMOS"
  else
    ND="$OTHER_DEMOS"; EP="$OTHER_EPOCHS"; IT="$OTHER_ITERS"; MT="$MIN_TRAIN_DEMOS"
  fi
  # soft_lift 并行宜小
  NE="$NUM_ENVS"
  if [[ "$task" == "soft_lift" ]]; then
    NE="${SOFT_NUM_ENVS:-8}"
  fi
  set +e
  PIPELINE_MODE="$PIPELINE_MODE" NUM_DEMOS="$ND" EPOCHS="$EP" MAX_ITERS="$IT" \
    NUM_ENVS="$NE" MIN_TRAIN_DEMOS="$MT" MIN_KEPT="$MT" \
    SIMRL_BC_PREFER_ROBOMIMIC_MAP=1 \
    bash "$SIMRL_ROOT/scripts/run_bc_rsl_pipeline.sh" "$task" "$robot" >"$log" 2>&1
  rc=$?
  set -e

  python3 - <<PY
import json, time, h5py
from pathlib import Path
root = Path("$SIMRL_ROOT")
report_path = Path("$REPORT")
data = json.loads(report_path.read_text())
task, robot = "$task", "$robot"
combo = f"{task}_{robot}"
meta_path = root / "outputs" / f"pipeline_meta_{task}_{robot}.json"
meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
eval_bc_path = root / "outputs" / f"eval_bc_{task}_{robot}.json"
eval_rsl_path = root / "outputs" / f"eval_rsl_{task}_{robot}.json"
hdf5 = root / "outputs" / "robomimic" / f"{task}_{robot}" / "dataset.hdf5"
bc_init = root / "logs" / "rsl_rl" / "bc_init" / f"{task}_{robot}" / "model_bc_init.pt"
bc_meta = bc_init.with_suffix(".meta.json")

demo_full = list((root / "outputs" / "demos" / "full").glob(f"scripted_{task}_{robot}_*.json"))
demo_fail = list((root / "outputs" / "demos" / "failed").glob(f"scripted_{task}_{robot}_*.json"))
dims = "n/a"
if demo_full:
    d = json.loads(sorted(demo_full)[-1].read_text())
    steps = d.get("steps") or []
    m = d.get("metrics") or {}
    if steps:
        s0 = steps[0]
        act = s0.get("action") or []
        pol = (s0.get("observation") or {}).get("policy") or []
        dims = f"act={len(act)} policy={len(pol)} success={m.get('success')} physics_ok={m.get('physics_ok')}"

train_demos = meta.get("train_demos")
num_ep = meta.get("num_episodes")
if hdf5.is_file() and train_demos is None:
    with h5py.File(hdf5, "r") as f:
        train_demos = len(f["mask"]["train"]) if "mask" in f and "train" in f["mask"] else 0
        num_ep = int(f["data"].attrs.get("total", 0))

export_source = meta.get("export_source")
export_mse = meta.get("export_mse")
anoms = list(meta.get("anomalies") or [])
if bc_meta.is_file():
    bm = json.loads(bc_meta.read_text())
    export_source = bm.get("source", export_source)
    export_mse = bm.get("export_mse", export_mse)
    anoms.extend(bm.get("anomalies") or [])

eval_bc = json.loads(eval_bc_path.read_text()) if eval_bc_path.is_file() else None
eval_rsl = json.loads(eval_rsl_path.read_text()) if eval_rsl_path.is_file() else None
bc_rate = (eval_bc or {}).get("success_rate", meta.get("bc_success_rate", 0.0)) or 0.0
policy_ok = bool(meta.get("policy_ok", False)) or (bc_rate > 0) or (export_mse is not None and float(export_mse) < 0.05)
rsl_play_ok = bool((eval_rsl or {}).get("rsl_play_ok", meta.get("rsl_play_ok", False)))

wire_status = "wire_ok"
if $rc not in (0, 3) or not hdf5.is_file() or not bc_init.is_file():
    wire_status = "wire_fail"
policy_status = "policy_ok" if policy_ok else ("policy_fail" if $rc == 3 else "policy_soft_fail")

expect_act = 16 if robot == "openarm" else 14
action_dim_ok = f"act={expect_act}" in dims

if not action_dim_ok:
    anoms.append("action_dim_mismatch")
if bc_rate == 0:
    anoms.append("bc_success_rate_zero")
if export_source == "hdf5_bc_clone":
    anoms.append("export_used_hdf5_clone")
if not rsl_play_ok and wire_status == "wire_ok":
    anoms.append("rsl_play_not_ok")

entry = {
  "task": task,
  "robot": robot,
  "exit_code": $rc,
  "wire_status": wire_status,
  "policy_status": policy_status,
  "status": wire_status if wire_status != "wire_ok" else policy_status,
  "dims_check": dims,
  "action_dim_ok": action_dim_ok,
  "demo_kept": len(demo_full),
  "demo_failed": len(demo_fail),
  "demo_attempted": len(demo_full) + len(demo_fail),
  "num_episodes": num_ep,
  "train_demos": train_demos,
  "dataset": str(hdf5) if hdf5.is_file() else None,
  "bc_init": str(bc_init) if bc_init.is_file() else None,
  "export_source": export_source,
  "export_mse": export_mse,
  "eval_bc": eval_bc,
  "eval_rsl": eval_rsl,
  "bc_success_rate": bc_rate,
  "rsl_play_ok": rsl_play_ok,
  "anomalies": sorted(set(anoms)),
  "log": str(Path("$log")),
  "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
data.setdefault("combos", {})[combo] = entry
data.setdefault("anomalies", [])
for a in entry["anomalies"]:
    data["anomalies"].append({"combo": combo, "id": a})
data["updated_at"] = entry["updated_at"]
# summary
combos = data["combos"]
data["summary"] = {
  "n_combos": len(combos),
  "n_wire_ok": sum(1 for c in combos.values() if c.get("wire_status") == "wire_ok"),
  "n_policy_ok": sum(1 for c in combos.values() if c.get("policy_status") == "policy_ok"),
  "n_bc_nonzero": sum(1 for c in combos.values() if (c.get("bc_success_rate") or 0) > 0),
  "n_rsl_play_ok": sum(1 for c in combos.values() if c.get("rsl_play_ok")),
}
report_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"combo": combo, **{k: entry[k] for k in ("wire_status","policy_status","bc_success_rate","export_source","rsl_play_ok")}}, ensure_ascii=False))
PY
done

python3 - <<PY
import json, time
from pathlib import Path
report = json.loads(Path("$REPORT").read_text())
lines = [
  "# Pipeline anomalies snapshot",
  "",
  f"- mode: {report.get('mode')}",
  f"- updated: {report.get('updated_at')}",
  f"- summary: {json.dumps(report.get('summary'), ensure_ascii=False)}",
  "",
  "| combo | wire | policy | bc_rate | export | rsl_play | anomalies |",
  "| --- | --- | --- | --- | --- | --- | --- |",
]
for k, c in sorted(report.get("combos", {}).items()):
    lines.append(
      f"| {k} | {c.get('wire_status')} | {c.get('policy_status')} | {c.get('bc_success_rate')} | "
      f"{c.get('export_source')} | {c.get('rsl_play_ok')} | {','.join(c.get('anomalies') or []) or '-'} |"
    )
lines.append("")
Path("$ANOMALIES_MD").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", "$ANOMALIES_MD")
PY

echo "======== all pipelines done; report=$REPORT ========"
