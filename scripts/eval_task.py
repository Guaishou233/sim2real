#!/usr/bin/env python3
"""统一评测 CLI（stub 基线 + 物理门禁校验）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation_rl_infra.eval import (
    assert_physics_ok,
    evaluate_physics,
    evaluate_random_baseline,
    write_eval_report,
)
from simulation_rl_infra.protocol.metrics import TASK_METRIC_KEYS
from simulation_rl_infra.tasks.registry import TASK_ENV_IDS


def _physics_from_demo_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    pre = int(metrics.get("precontact_moves", 0))
    air = int(metrics.get("airborne_frames", 0))
    step = float(metrics.get("max_obj_step", 0.0))
    ok, reasons = evaluate_physics(precontact_moves=pre, airborne_frames=air, max_obj_step=step)
    return {
        "path": str(path),
        "physics_ok": ok,
        "reasons": reasons,
        "metrics": {"precontact_moves": pre, "airborne_frames": air, "max_obj_step": step},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SimRL-Infra task evaluation")
    parser.add_argument("--task", required=True, choices=list(TASK_ENV_IDS.keys()))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", default="stub", choices=["stub", "physics"])
    parser.add_argument("--demo_json", type=str, default="", help="physics 模式：校验 demo JSON 指标")
    parser.add_argument("--out", type=str, default="simulation_rl_infra/outputs/eval_report.json")
    args = parser.parse_args()

    if args.mode == "stub":
        summary = evaluate_random_baseline(args.task, num_episodes=args.episodes, seed=args.seed)
    elif args.mode == "physics":
        if not args.demo_json:
            # 内建红灯用例：证明门禁可失败
            class _R:
                precontact_moves = 99
                airborne_frames = 1
                max_obj_step = 0.2
                physics_ok = False

            try:
                assert_physics_ok(_R(), hard_fail=True)
                summary = {"task": args.task, "physics_gate": "unexpected_pass"}
                print(summary)
                return 1
            except AssertionError as e:
                summary = {
                    "task": args.task,
                    "physics_gate": "hard_fail_ok",
                    "message": str(e),
                }
        else:
            summary = _physics_from_demo_json(Path(args.demo_json))
            if not summary["physics_ok"]:
                path = write_eval_report(summary, args.out)
                print(f"eval report -> {path}")
                print(summary)
                return 1
    else:
        raise ValueError(args.mode)

    summary["metric_keys"] = TASK_METRIC_KEYS.get(args.task, TASK_METRIC_KEYS["pick_place"])
    path = write_eval_report(summary, args.out)
    print(f"eval report -> {path}")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
