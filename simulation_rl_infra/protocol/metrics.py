"""统一评测指标字典。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EpisodeMetrics:
    success: bool = False
    grasp_success: bool = False
    drop: bool = False
    episode_length: int = 0
    timeout: bool = False
    return_sum: float = 0.0
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        extras = d.pop("extras", {})
        d.update(extras)
        return d


# 各任务核心指标（方案文档 §4）
TASK_METRIC_KEYS = {
    "pick_place": [
        "success_rate",
        "grasp_success_rate",
        "drop_rate",
        "episode_length",
        "timeout_rate",
    ],
    "bimanual_box": [
        "success_rate",
        "dual_grasp_rate",
        "tilt_fail_rate",
        "episode_length",
        "timeout_rate",
    ],
    "soft_lift": [
        "success_rate",
        "grasp_success_rate",
        "episode_length",
        "timeout_rate",
    ],
    "nut_thread": [
        "success_rate",
        "contact_penalty",
        "episode_length",
        "timeout_rate",
    ],
}


def aggregate_metrics(episodes: list[EpisodeMetrics]) -> dict[str, float]:
    if not episodes:
        return {}
    n = float(len(episodes))
    return {
        "success_rate": sum(e.success for e in episodes) / n,
        "grasp_success_rate": sum(e.grasp_success for e in episodes) / n,
        "drop_rate": sum(e.drop for e in episodes) / n,
        "timeout_rate": sum(e.timeout for e in episodes) / n,
        "mean_episode_length": sum(e.episode_length for e in episodes) / n,
        "mean_return": sum(e.return_sum for e in episodes) / n,
        "num_episodes": n,
    }
