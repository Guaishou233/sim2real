"""Isaac Lab 资产字段的 Tensor 读取边界。TorchScript 的四元数运算需要原生 Tensor。"""
from __future__ import annotations

from typing import Protocol

import torch


class _TensorView(Protocol):
    @property
    def torch(self) -> torch.Tensor: ...


def as_torch(value: torch.Tensor | _TensorView) -> torch.Tensor:
    """Borrow the live tensor. Clone it when storing history or modifying a target."""
    return value if isinstance(value, torch.Tensor) else value.torch
