"""Policy adapters returning arrays of configured joint targets, shape (horizon, action_dim)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence

import numpy as np


class PolicyAdapter(ABC):
    name = "base"
    supports_vla = False

    @abstractmethod
    def predict(self, images: Mapping[str, Any],
                proprioception: Mapping[str, Any] | Sequence[float] | np.ndarray,
                instruction: str = "", **kwargs: Any) -> np.ndarray:
        """Return per-arm [joint targets..., gripper opening] in the configured units/order."""

    def reset(self) -> None:
        pass

    def load_checkpoint(self, path: str) -> None:
        raise NotImplementedError(f"{self.name} does not implement load_checkpoint")

    def save_checkpoint(self, path: str) -> None:
        raise NotImplementedError(f"{self.name} does not implement save_checkpoint")


class ReservedVLAPolicyAdapter(PolicyAdapter):
    name = "reserved_vla"
    supports_vla = True

    def __init__(self, model_name="pi0.5", chunk_size=8, **kwargs):
        self.model_name, self.chunk_size = model_name, chunk_size

    def predict(self, images, proprioception, instruction="", **kwargs) -> np.ndarray:
        raise RuntimeError(f"Joint-target VLA adapter not implemented: {self.model_name}")

    def load_checkpoint(self, path):
        raise RuntimeError(f"Joint-target VLA checkpoint loader not implemented: {self.model_name}")


class VisionChunkPolicyAdapter(PolicyAdapter):
    def __init__(self, kind="val", chunk_size=4, action_dim=None):
        from simulation_rl_infra.rlinf.models.policy import normalize_kind

        self.kind = normalize_kind(kind)
        self.name, self.supports_vla = self.kind, self.kind == "val"
        self.chunk_size, self.action_dim = chunk_size, action_dim
        self._model = None

    def load_checkpoint(self, path):
        from simulation_rl_infra.rlinf.models.policy import load_policy

        model = load_policy(path, kind=self.kind)
        if self.action_dim is not None and model.action_dim != self.action_dim:
            raise ValueError(f"checkpoint action_dim={model.action_dim}, configured {self.action_dim}")
        self._model = model
        self.chunk_size, self.action_dim = model.num_action_chunks, model.action_dim

    def predict(self, images, proprioception, instruction="", **kwargs) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(f"{self.kind} checkpoint is not loaded")
        state = _proprio_vector(proprioception)
        if state.size != self._model.state_dim:
            raise ValueError(f"expected {self._model.state_dim} state values, got {state.size}")
        actions = self._model.act_numpy(images, state, instruction)
        if actions.shape != (self.chunk_size, self.action_dim) or not np.isfinite(actions).all():
            raise ValueError(f"invalid joint targets from policy: {actions.shape}")
        return actions


class VAPolicyAdapter(VisionChunkPolicyAdapter):
    def __init__(self, chunk_size=4, **kwargs):
        super().__init__("va", chunk_size=chunk_size, action_dim=kwargs.get("action_dim"))


class VALPolicyAdapter(VisionChunkPolicyAdapter):
    def __init__(self, chunk_size=4, **kwargs):
        super().__init__(kwargs.get("kind", "val"), chunk_size=chunk_size, action_dim=kwargs.get("action_dim"))


def _proprio_vector(proprioception) -> np.ndarray:
    if isinstance(proprioception, Mapping):
        if "joint_state" in proprioception:
            proprioception = proprioception["joint_state"]
        elif "states" in proprioception:
            proprioception = proprioception["states"]
        else:
            raise ValueError("proprioception must contain joint_state or states")
    if hasattr(proprioception, "detach"):
        proprioception = proprioception.detach().cpu().numpy()
    vector = np.asarray(proprioception, dtype=np.float32)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError(f"expected one finite state vector, got {vector.shape}")
    return vector


class DummyPolicy(PolicyAdapter):
    """Hold measured joint targets with optional noise in action-config units."""

    name = "dummy"

    def __init__(self, *, action_dim: int, chunk_size=1, noise=0.0, seed=0):
        if action_dim < 1 or chunk_size < 1 or noise < 0:
            raise ValueError("action_dim/chunk_size must be positive and noise nonnegative")
        self.action_dim, self.chunk_size, self.noise = action_dim, chunk_size, noise
        self._rng = np.random.default_rng(seed)

    def predict(self, images, proprioception, instruction="", **kwargs) -> np.ndarray:
        state = _proprio_vector(proprioception)
        if state.size != self.action_dim:
            raise ValueError(f"expected {self.action_dim} joint state values, got {state.size}")
        actions = np.repeat(state[None], self.chunk_size, axis=0)
        if self.noise:
            actions += self._rng.normal(0, self.noise, actions.shape).astype(np.float32)
        return actions
