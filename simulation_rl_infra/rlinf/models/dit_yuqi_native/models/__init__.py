"""Policies and checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import torch

from .common import PolicyBase
from .dit import DiTFlowPolicy
from .duo import DuoDiTPolicy

__all__ = ["DiTFlowPolicy", "DuoDiTPolicy", "PolicyBase", "build_policy", "load_policy"]

# model_kwargs written by the original va_bimanual_b trainer that this repo does not implement. A checkpoint may carry
# them only with the value that switches the feature off (the key is then dropped); anything else is refused.
_LEGACY_OFF = {
    "encoder_norm": None,  # ResNet-only option, ignored for DINOv2
    "encoder_pool_hi": (None,),
    "ground_dim": (0, None),
    "ground_drop": None,
    "ground_mode": None,
    "ground_tf": None,
    "aux_flip_weight": (0, 0.0, None),
    "aux_cam": None,
    "head_contact": (False, 0, None),
    "head_w": None,
}


def _clean_kwargs(kwargs: dict) -> dict:
    out = {}
    for k, v in kwargs.items():
        if k in _LEGACY_OFF:
            allowed = _LEGACY_OFF[k]
            if allowed is not None and v not in allowed:
                raise ValueError(f"checkpoint uses {k}={v!r}, a feature this repo does not implement")
            continue
        out[k] = v
    return out


def build_policy(model: str, **kwargs) -> PolicyBase:
    """``model`` is ``"duo"`` (production) or ``"dit"`` (a single stream over all cameras)."""
    kwargs = _clean_kwargs(kwargs)
    if model == "duo":
        return DuoDiTPolicy(**kwargs)
    if model == "dit":
        return DiTFlowPolicy(**kwargs)
    raise ValueError(f"unknown model {model!r}; choose duo or dit")


def load_policy(ckpt: str | Path, device: str | torch.device = "cpu") -> tuple[PolicyBase, dict]:
    """Rebuild a policy from a weights checkpoint (``step_*.pt`` / ``best.pt``, EMA weights) without downloading.

    Returns ``(policy, checkpoint)``; the checkpoint dict carries ``config``, ``norm`` and ``step``.
    """
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    kw = dict(ck["model_kwargs"])
    kw["encoder_config"] = ck.get("extra_model", {}).get("encoder_config")
    kw["pretrained_backbone"] = False
    policy = build_policy(str(ck["config"].get("model", "duo")), **kw)
    policy.load_state_dict(ck["model"])
    return policy.to(device).eval(), ck
