"""Pieces shared by the DiT stream and the Duo policy.

Batch schema handed to a policy (built by ``dit_yuqi.data`` and prepared by the trainer):

==============  ==========================  ==============================================================
key             shape                       meaning
==============  ==========================  ==============================================================
rgb_static      float [0,1] (B, T, 3, S, S)  head camera (shared by both Duo streams); T = 1 observation step
rgb_gripper     float [0,1] (B, T, 3, S, S)  left wrist camera (left stream)
rgb_third       float [0,1] (B, T, 3, S, S)  right wrist camera (right stream)
proprio         float (B, T, Ds)             joint state normalized to [-1, 1] (+ 2 presence flags)
actions         float (B, H, Da)             action chunk starting at the observation frame, normalized
action_mask     bool  (B, H)                 False where the chunk ran past the episode end
loss_w          float (B, H, Da)             per-element loss weight (``tricks.apply_tricks``)
contact_gate    float (B,)                   Duo cross-arm gate, 1 = the two streams see each other
fut_target      float (B, N, C)              frozen DINOv2 features of the frames ``future_offset`` ahead
==============  ==========================  ==============================================================
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageNorm(nn.Module):
    """[0, 1] RGB -> ImageNet-normalized, what DINOv2 was trained with."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)


class PolicyBase(nn.Module):
    """Bookkeeping shared by the policies: chunk length, parameter groups, sample repetition."""

    n_obs_steps = 1
    stochastic = True

    def __init__(self, action_dim: int, state_dim: int, chunk: int, img_size: int) -> None:
        super().__init__()
        self.action_dim, self.state_dim = int(action_dim), int(state_dim)
        self.chunk, self.img_size = int(chunk), int(img_size)
        self.img_norm = ImageNorm()

    def forward(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """Training entry point.

        DistributedDataParallel only all-reduces gradients when the *wrapped* module is called, so the trainer calls
        ``model(batch)`` and never ``model.module.compute_loss(batch)``.
        """
        return self.compute_loss(batch)

    def compute_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        raise NotImplementedError

    @torch.no_grad()
    def predict_chunk(self, batch: dict, n_samples: int = 1, generator: torch.Generator | None = None) -> torch.Tensor:
        raise NotImplementedError

    def backbone_modules(self) -> list[nn.Module]:
        """Modules whose parameters get the scaled backbone learning rate."""
        return []

    def param_groups(self, lr: float, wd: float, backbone_lr_scale: float = 1.0) -> list[dict]:
        """AdamW groups: decayed weights, undecayed norms / biases / embeddings, and the vision backbone."""
        bb_ids = {id(p) for m in self.backbone_modules() for p in m.parameters()}
        decay, no_decay, backbone = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in bb_ids:
                backbone.append(p)
            elif p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "embed" in name.lower():
                no_decay.append(p)
            else:
                decay.append(p)
        groups = [
            {"params": decay, "lr": lr, "weight_decay": wd, "name": "decay"},
            {"params": no_decay, "lr": lr, "weight_decay": 0.0, "name": "no_decay"},
        ]
        if backbone:
            groups.append({"params": backbone, "lr": lr * backbone_lr_scale, "weight_decay": wd, "name": "backbone"})
        return groups

    def count_params(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        backbone = sum(p.numel() for m in self.backbone_modules() for p in m.parameters())
        return {"total": total, "trainable": trainable, "backbone": backbone}

    @staticmethod
    def _repeat(x: torch.Tensor, k: int) -> torch.Tensor:
        """(B, ...) -> (B*k, ...), each sample repeated k times consecutively."""
        return x.repeat_interleave(k, dim=0) if k > 1 else x

    @staticmethod
    def _average_samples(x: torch.Tensor, batch_size: int, k: int) -> torch.Tensor:
        """(B*k, H, Da) -> (B, H, Da), mean over the k samples of each batch element."""
        return x.view(batch_size, k, *x.shape[1:]).mean(1) if k > 1 else x


def weighted_mse(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Mean squared error under a full (B, H, Da) weight tensor."""
    err = (pred.float() - target.float()) ** 2
    w = w.float()
    return (err * w).sum() / w.sum().clamp(min=1.0)


def sinusoidal_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """(B,) float -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


_LUMA = torch.tensor([0.299, 0.587, 0.114]).view(1, 1, 3, 1, 1)
_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
_YIQ_INV = torch.linalg.inv(_YIQ)


def gpu_augment(
    rgb: torch.Tensor,
    pad: int = 8,
    brightness: float = 0.2,
    contrast: float = 0.2,
    generator: torch.Generator | None = None,
    saturation: float = 0.0,
    hue: float = 0.0,
) -> torch.Tensor:
    """Batched train-time augmentation on the GPU.

    Random shift (replicate pad + crop), brightness / contrast jitter, optionally saturation (factor 1 +- s) and hue
    (rotation of the YIQ chroma plane by +- hue turns). Input uint8 or float [0, 1] (B, C, S, S); C may be T*3 so all
    frames of one sample get the same shift and colour factors. Returns float [0, 1].
    """
    if rgb.dtype == torch.uint8:
        rgb = rgb.float().div_(255.0)
    n, c, h, w = rgb.shape
    if pad > 0:
        x = F.pad(rgb, (pad, pad, pad, pad), mode="replicate")
        eps = 1.0 / (h + 2 * pad)
        ar = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=rgb.device, dtype=rgb.dtype)[:h]
        ar = ar.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        grid = torch.cat([ar, ar.transpose(1, 0)], dim=2).unsqueeze(0).repeat(n, 1, 1, 1)
        shift = torch.randint(0, 2 * pad + 1, size=(n, 1, 1, 2), device=rgb.device, generator=generator).to(rgb.dtype)
        shift *= 2.0 / (h + 2 * pad)
        rgb = F.grid_sample(x, grid + shift, padding_mode="zeros", align_corners=False)
    if brightness > 0:
        b = 1.0 + (torch.rand(n, 1, 1, 1, device=rgb.device, generator=generator) * 2 - 1) * brightness
        rgb = rgb * b
    if contrast > 0:
        m = rgb.mean(dim=(1, 2, 3), keepdim=True)
        cf = 1.0 + (torch.rand(n, 1, 1, 1, device=rgb.device, generator=generator) * 2 - 1) * contrast
        rgb = (rgb - m) * cf + m
    if saturation > 0 or hue > 0:
        x = rgb.reshape(n, c // 3, 3, h, w)
        if saturation > 0:
            gray = (x * _LUMA.to(x)).sum(2, keepdim=True)
            sf = 1.0 + (torch.rand(n, 1, 1, 1, 1, device=rgb.device, generator=generator) * 2 - 1) * saturation
            x = (x - gray) * sf + gray
        if hue > 0:
            th = (torch.rand(n, device=rgb.device, generator=generator) * 2 - 1) * hue * 2 * math.pi
            cos, sin = torch.cos(th).to(x.dtype), torch.sin(th).to(x.dtype)
            rot = torch.zeros(n, 3, 3, device=x.device, dtype=x.dtype)
            rot[:, 0, 0] = 1
            rot[:, 1, 1] = cos
            rot[:, 1, 2] = -sin
            rot[:, 2, 1] = sin
            rot[:, 2, 2] = cos
            m = _YIQ_INV.to(x) @ rot @ _YIQ.to(x)  # (n, 3, 3): rgb -> rgb
            x = torch.einsum("nij,ntjhw->ntihw", m, x)
        rgb = x.reshape(n, c, h, w)
    return rgb.clamp_(0.0, 1.0)
