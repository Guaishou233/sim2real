"""统一 Action Chunk 协议。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# 普通任务：N × [Δx, Δy, Δz, Δroll, Δpitch, Δyaw, gripper]
ACTION_DIM = 7
ACTION_LAYOUT = ("dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper")


@dataclass
class ActionChunk:
    """VA/VLA / RL Policy 统一输出形态。"""

    actions: np.ndarray  # shape: (N, 7) 或 (7,)
    skill: str | None = None  # 精密任务可选 skill 标签

    def __post_init__(self) -> None:
        arr = np.asarray(self.actions, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[-1] != ACTION_DIM:
            raise ValueError(f"Action dim must be {ACTION_DIM}, got {arr.shape[-1]}")
        self.actions = arr

    @property
    def chunk_size(self) -> int:
        return int(self.actions.shape[0])

    def as_flat(self) -> np.ndarray:
        return self.actions.reshape(-1)

    @classmethod
    def zeros(cls, chunk_size: int = 1) -> "ActionChunk":
        return cls(actions=np.zeros((chunk_size, ACTION_DIM), dtype=np.float32))


def validate_action_batch(actions: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(actions, dtype=np.float32)
    if arr.ndim == 1 and arr.shape[0] == ACTION_DIM:
        return arr
    if arr.ndim == 2 and arr.shape[-1] == ACTION_DIM:
        return arr
    raise ValueError(f"Invalid action shape {arr.shape}, expect (*, {ACTION_DIM})")
