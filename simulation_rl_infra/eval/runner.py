"""统一评测入口（训练与评测共用 Policy / Obs / Action 接口）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from simulation_rl_infra.policy.adapter import DummyPolicy, PolicyAdapter
from simulation_rl_infra.protocol.metrics import EpisodeMetrics, aggregate_metrics
from simulation_rl_infra.tasks.registry import TASK_ENV_IDS


def evaluate_random_baseline(
    task_key: str,
    num_episodes: int = 10,
    seed: int = 0,
) -> dict[str, Any]:
    """不启动仿真的指标管线冒烟（用于 CI / 无 GPU 环境）。"""
    if task_key not in TASK_ENV_IDS:
        raise KeyError(f"Unknown task {task_key}, expect one of {list(TASK_ENV_IDS)}")
    rng = np.random.default_rng(seed)
    episodes: list[EpisodeMetrics] = []
    for _ in range(num_episodes):
        length = int(rng.integers(20, 120))
        episodes.append(
            EpisodeMetrics(
                success=bool(rng.random() > 0.7),
                grasp_success=bool(rng.random() > 0.5),
                drop=bool(rng.random() > 0.8),
                episode_length=length,
                timeout=length >= 100,
                return_sum=float(rng.normal(0, 1)),
            )
        )
    summary = aggregate_metrics(episodes)
    summary.update({"task": task_key, "env_id": TASK_ENV_IDS[task_key], "mode": "random_baseline_stub"})
    return summary


def write_eval_report(summary: dict[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def build_policy(kind: str = "dummy", **kwargs: Any) -> PolicyAdapter:
    if kind == "dummy":
        return DummyPolicy(**kwargs)
    if kind == "vla_reserved":
        from simulation_rl_infra.policy.adapter import ReservedVLAPolicyAdapter

        return ReservedVLAPolicyAdapter(**kwargs)
    if kind in {"va", "val", "vla"}:
        from simulation_rl_infra.policy.adapter import VALPolicyAdapter, VAPolicyAdapter

        adapter_cls = VAPolicyAdapter if kind == "va" else VALPolicyAdapter
        return adapter_cls(**kwargs)
    raise ValueError(f"Unknown policy kind: {kind}")
