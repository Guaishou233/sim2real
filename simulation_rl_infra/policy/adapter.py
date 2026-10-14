"""Policy Adapter：VA/VLA 统一调用形态（一期仅接口预留）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence

import numpy as np

from simulation_rl_infra.protocol.action import ActionChunk


class PolicyAdapter(ABC):
    """统一 Policy 主接口。机型差异不得穿透到本层。"""

    name: str = "base"
    supports_vla: bool = False

    @abstractmethod
    def predict(
        self,
        images: Mapping[str, Any],
        proprioception: Mapping[str, Any] | Sequence[float] | np.ndarray,
        instruction: str = "",
        **kwargs: Any,
    ) -> ActionChunk:
        """返回 Action Chunk：N × [Δx,Δy,Δz,Δroll,Δpitch,Δyaw,gripper]。"""

    def reset(self) -> None:
        """Episode 边界重置（可选）。"""

    def load_checkpoint(self, path: str) -> None:
        raise NotImplementedError(f"{self.name} does not implement load_checkpoint")

    def save_checkpoint(self, path: str) -> None:
        raise NotImplementedError(f"{self.name} does not implement save_checkpoint")


class ReservedVLAPolicyAdapter(PolicyAdapter):
    """VA/VLA 接入占位：π0 / OpenVLA / GR00T 等后续在此实现。"""

    name = "reserved_vla"
    supports_vla = True

    def __init__(self, model_name: str = "pi0.5", chunk_size: int = 8) -> None:
        self.model_name = model_name
        self.chunk_size = chunk_size
        self._loaded = False

    def predict(
        self,
        images: Mapping[str, Any],
        proprioception: Mapping[str, Any] | Sequence[float] | np.ndarray,
        instruction: str = "",
        **kwargs: Any,
    ) -> ActionChunk:
        raise RuntimeError(
            f"VA/VLA adapter reserved (model={self.model_name}). "
            "一期不接入真实 VLA 权重；请使用 DummyPolicy 或 RLinf RL actor。"
        )

    def load_checkpoint(self, path: str) -> None:
        self._loaded = True
        raise RuntimeError(
            f"Reserved: would load VLA checkpoint from {path!r} (model={self.model_name})."
        )


class DummyPolicy(PolicyAdapter):
    """零动作 / 随机噪声策略，用于链路冒烟与接口联调。"""

    name = "dummy"

    def __init__(self, chunk_size: int = 1, noise: float = 0.0, seed: int = 0) -> None:
        self.chunk_size = chunk_size
        self.noise = noise
        self._rng = np.random.default_rng(seed)

    def predict(
        self,
        images: Mapping[str, Any],
        proprioception: Mapping[str, Any] | Sequence[float] | np.ndarray,
        instruction: str = "",
        **kwargs: Any,
    ) -> ActionChunk:
        if self.noise <= 0.0:
            return ActionChunk.zeros(self.chunk_size)
        actions = self._rng.normal(0.0, self.noise, size=(self.chunk_size, 7)).astype(np.float32)
        actions[:, -1] = np.clip(actions[:, -1], -1.0, 1.0)
        return ActionChunk(actions=actions)
