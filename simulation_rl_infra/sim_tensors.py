"""把 Isaac Lab 3 的 ProxyArray 变成 torch.Tensor。

``torch.jit`` 函数（例如 ``quat_inv``）不走 ``__torch_function__``，必须显式取 ``.torch``。
"""

from __future__ import annotations

import torch


def as_torch(value: torch.Tensor) -> torch.Tensor:
    view = getattr(value, "torch", None)
    if isinstance(view, torch.Tensor) and not isinstance(value, torch.Tensor):
        return view
    return value
