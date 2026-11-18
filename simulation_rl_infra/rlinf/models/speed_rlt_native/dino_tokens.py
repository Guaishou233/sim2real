"""Frozen DINOv2 observation tokens for the AZ1 RL token (offline features and the online server use this same code).

Per camera image (the model's view, e.g. the 224 x 224 frames of a v224 cache or serve_lemo's view transform):
ImageNet normalization as the policies (``models.common.ImageNorm``), DINOv2's last hidden state, then the CLS token
plus the patch grid average-pooled to ``grid x grid`` (224 px / 14 = 16 x 16 -> 4 x 4 = 16 tokens). Three cameras in
``CAMS`` order: (B, 3 * (1 + grid^2), hidden) = (B, 51, 768) for dinov2-base.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import IMAGENET_MEAN, IMAGENET_STD


class ImageNorm(nn.Module):
    """[0, 1] RGB -> ImageNet-normalized, what DINOv2 was trained with."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)


CAMS = ("head_cam", "left_cam", "right_cam")


def weights_sha256(path: str | Path) -> str:
    """sha256 over the weight files of a HF model dir (the token checks it before serving)."""
    p = Path(path)
    files = sorted(f for f in p.iterdir() if f.suffix in (".safetensors", ".bin")) if p.is_dir() else [p]
    h = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


class FrozenDinoTokens(nn.Module):
    def __init__(self, path: str, grid: int = 4) -> None:
        super().__init__()
        from transformers import Dinov2Model

        self.dino = Dinov2Model.from_pretrained(path).eval()
        for p in self.dino.parameters():
            p.requires_grad_(False)
        self.norm, self.grid = ImageNorm(), int(grid)
        self.hidden = int(self.dino.config.hidden_size)
        self.patch = int(self.dino.config.patch_size)

    def tokens_per_cam(self, size: int) -> int:
        return 1 + min(self.grid, size // self.patch) ** 2

    @torch.no_grad()
    def forward_cam(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, 3, S, S) RGB in [0, 1] -> (B, 1 + g*g, hidden)."""
        h = self.dino(pixel_values=self.norm(x)).last_hidden_state  # (B, 1 + n*n, C)
        n = x.shape[-1] // self.patch
        g = min(self.grid, n)
        grid = h[:, 1 : 1 + n * n].transpose(1, 2).reshape(h.shape[0], h.shape[2], n, n)
        pooled = F.adaptive_avg_pool2d(grid.float(), g).flatten(2).transpose(1, 2).to(h.dtype)
        return torch.cat([h[:, :1], pooled], 1)

    @torch.no_grad()
    def forward(self, cams: dict[str, torch.Tensor]) -> torch.Tensor:
        """{cam: (B, 3, S, S) in [0, 1]} for every name in CAMS -> (B, 3 * (1 + g*g), hidden)."""
        return torch.cat([self.forward_cam(cams[c]) for c in CAMS], 1)
