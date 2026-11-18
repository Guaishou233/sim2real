"""Normalization of joint states / actions to [-1, 1] and the bimanual dim layout."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

# 14-D layout of bi_piperx: [left J1..J6, left gripper, right J1..J6, right gripper], degrees.


def gripper_dims(dim: int) -> list[int]:
    """Gripper indices of a (2 x 7) bimanual vector, or of a single 7-D arm when ``dim`` is odd."""
    if dim % 2:
        return [dim - 1]
    half = dim // 2
    return [half - 1, dim - 1]


def joint_dims(dim: int) -> list[int]:
    g = set(gripper_dims(dim))
    return [d for d in range(dim) if d not in g]


class Normalizer:
    """Map physical units to [-1, 1] with the q01 / q99 quantiles (pi0 convention), clipping outside; ``inverse`` back.

    Constant dims (range < eps, e.g. a gripper that never moves) map to 0 and back to their constant value.
    """

    def __init__(self, stats: dict, eps: float = 1e-3) -> None:
        lo = np.array(stats["q01"], dtype=np.float32)
        hi = np.array(stats["q99"], dtype=np.float32)
        rng = hi - lo
        dead = rng < eps
        self.lo, self.hi, self.rng, self.dead = lo, hi, np.where(dead, 1.0, rng).astype(np.float32), dead

    @classmethod
    def from_dict(cls, d: dict) -> Normalizer:
        """Inverse of ``to_dict`` (the ``norm`` entry of a checkpoint)."""
        n = cls.__new__(cls)
        n.lo, n.hi = np.array(d["lo"], np.float32), np.array(d["hi"], np.float32)
        n.rng, n.dead = np.array(d["rng"], np.float32), np.array(d["dead"], bool)
        return n

    @property
    def dim(self) -> int:
        return len(self.lo)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = 2.0 * (x - self.lo) / self.rng - 1.0
        y = np.where(self.dead, 0.0, y)
        return np.clip(y, -1.0, 1.0).astype(np.float32)

    def inverse(self, y: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if isinstance(y, torch.Tensor):
            lo = torch.as_tensor(self.lo, device=y.device)
            rng = torch.as_tensor(self.rng, device=y.device)
            dead = torch.as_tensor(self.dead, device=y.device)
            return torch.where(dead, lo, (y + 1.0) * 0.5 * rng + lo)
        return np.where(self.dead, self.lo, (y + 1.0) * 0.5 * self.rng + self.lo)

    def to_dict(self) -> dict:
        """The checkpoint format read by the robot (dit_mit ``DictNorm``)."""
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist(), "rng": self.rng.tolist(), "dead": self.dead.tolist()}


def quantile_stats(a: np.ndarray) -> dict:
    """Per-dim min / max / mean / std / q01 / q99."""
    return {
        "min": a.min(0).tolist(),
        "max": a.max(0).tolist(),
        "mean": a.mean(0).tolist(),
        "std": a.std(0).tolist(),
        "q01": np.quantile(a, 0.01, axis=0).tolist(),
        "q99": np.quantile(a, 0.99, axis=0).tolist(),
    }


def joint_norm_stats(cache_dirs: list[str]) -> dict:
    """q01 / q99 of state and action over the union of all caches' frames."""
    st, ac = [], []
    for c in cache_dirs:
        fr = np.load(Path(c) / "frames.npz")
        st.append(fr["state"])
        ac.append(fr["action"])
    st_all, ac_all = np.concatenate(st, 0), np.concatenate(ac, 0)
    return {"state": quantile_stats(st_all), "action": quantile_stats(ac_all), "n_frames": len(st_all)}


def chunk_delta_norm_stats(
    cache_dirs: list[str],
    chunk: int,
    abs_action_stats: dict,
    q: float = 0.001,
    frames_per_cache: int = 20000,
    seed: int = 0,
) -> dict:
    """Stats for ``action_mode = chunk_delta``.

    Joint dims: quantiles q / 1 - q of ``action[gi + k] - state[gi]`` over random observation frames gi and every
    k < chunk inside the episode. Gripper dims keep the absolute q01 / q99. q = 0.001 because the far end of a fast
    chunk reaches +-90 deg while q01 / q99 (+-60) would clip about 2 % of the targets.
    """
    rng = np.random.default_rng(seed)
    deltas = []
    for c in cache_dirs:
        fr = np.load(Path(c) / "frames.npz")
        st, ac = fr["state"], fr["action"]
        jd = joint_dims(ac.shape[1])
        end = np.zeros(len(st), np.int64)
        for e in json.loads((Path(c) / "episodes.json").read_text()):
            end[e["from"] : e["to"]] = e["to"]
        gi = rng.choice(len(st), size=min(len(st), frames_per_cache), replace=False)
        tgt = gi[:, None] + np.arange(chunk)[None]
        ok = tgt < end[gi][:, None]
        d = ac[np.minimum(tgt, len(ac) - 1)][..., jd] - st[gi][:, None, jd]
        deltas.append(d[ok])
    d = np.concatenate(deltas, 0)
    lo = np.array(abs_action_stats["q01"], np.float64)
    hi = np.array(abs_action_stats["q99"], np.float64)
    jd = joint_dims(len(lo))
    lo[jd] = np.quantile(d, q, axis=0)
    hi[jd] = np.quantile(d, 1 - q, axis=0)
    return {"q01": lo.tolist(), "q99": hi.tolist(), "delta_q": q, "n_delta_samples": len(d), "joint_dims": jd}
