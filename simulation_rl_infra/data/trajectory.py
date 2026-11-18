"""轨迹存储：Observation / Action / Reward / Success / Episode。

字段组织参考 i4h teleop/mimic 阶段划分（joint / EE / gripper / camera / success），
落盘格式仍为本仓 JSON（不引入 I4H HDF5/医疗资产）。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class TrajectoryStep:
    observation: dict[str, Any]
    action: list[float]  # joint targets in EpisodeRecord.action_config units/order
    reward: float
    done: bool
    success: bool = False
    info: dict[str, Any] = field(default_factory=dict)
    # 完整演示轨（采集→训练）
    joint_pos: list[float] | None = None
    ee_pose_left: list[float] | None = None
    ee_pose_right: list[float] | None = None
    gripper: list[float] | None = None  # per-arm openings in action_config.gripper_range
    camera_keys: list[str] | None = None


@dataclass
class EpisodeRecord:
    task_name: str
    env_id: str
    robot_asset_id: str
    instruction: str
    seed: int | None
    action_config: dict[str, Any] = field(default_factory=dict)
    steps: list[TrajectoryStep] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    source: str = "scripted"  # scripted | teleop | rl

    def append(self, step: TrajectoryStep) -> None:
        self.steps.append(step)

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def return_sum(self) -> float:
        return float(sum(s.reward for s in self.steps))

    def to_serializable(self) -> dict[str, Any]:
        def _conv(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: _conv(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_conv(v) for v in obj]
            return obj

        payload = asdict(self)
        return _conv(payload)


class TrajectoryWriter:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, episode: EpisodeRecord, name: str | None = None) -> Path:
        stamp = int(episode.created_at)
        fname = name or f"{episode.task_name}_{episode.robot_asset_id}_{stamp}.json"
        path = self.root / fname
        path.write_text(json.dumps(episode.to_serializable(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @staticmethod
    def default_demo_root() -> Path:
        return Path(__file__).resolve().parents[2] / "outputs" / "demos"
