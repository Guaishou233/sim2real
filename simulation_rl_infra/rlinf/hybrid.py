"""Hybrid RL（Offline Dataset + Online Rollout）编排接口。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class HybridRLConfig:
    """Offline + Online 联合训练配置占位（算法实现复用 RLinf）。"""

    offline_dataset_path: str = "./data/trajectories"
    online_env_id: str = "SimRL-Infra-PickPlace-OpenArm-IK-Rel-v0"
    offline_ratio: float = 0.5
    online_ratio: float = 0.5
    replay_buffer_size: int = 100_000
    include_failures: bool = True
    algorithm: str = "rlpd"  # 或 sim_real_cotrain
    extras: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if abs(self.offline_ratio + self.online_ratio - 1.0) > 1e-6:
            raise ValueError("offline_ratio + online_ratio must equal 1.0")
        Path(self.offline_dataset_path).mkdir(parents=True, exist_ok=True)

    def to_rlinf_overrides(self) -> dict[str, Any]:
        return {
            "algorithm.mode": "hybrid",
            "algorithm.offline_ratio": self.offline_ratio,
            "algorithm.online_ratio": self.online_ratio,
            "data.dataset_path": self.offline_dataset_path,
            "env.train.init_params.id": self.online_env_id,
            "algorithm.name": self.algorithm,
            "data.include_failures": self.include_failures,
            "replay.buffer_size": self.replay_buffer_size,
            **self.extras,
        }
