"""Duo: two per-arm DiT flow streams coupled by gated cross-arm attention.

::

    head cam ──┬───────────────┐
    left wrist ┤ left stream   │ right stream ├ right wrist
    left 7 + 2 flags ┘          └ right 7 + 2 flags

    each stream = DiTFlowPolicy(n_cams=2): its own DINOv2-B over (head, own wrist), its own proprio token,
                  8 DiT blocks over 50 action tokens (+ 32 future tokens)
    after blocks cross_layers (2, 4, 6, 8): left tokens attend the right stream's tokens and vice versa,
                  scaled by tanh(gain) (zero-initialized -> identity at init) and by the per-sample gate
    output: left 7 + right 7 = 14-D action chunk

``gate = 0`` turns the policy into two independent per-arm samplers; ``gate = 1`` makes the two chunks a joint denoising
problem. The other arm's raw joints never enter a stream: coupling flows only through the action-token features. The
production recipe ("allopen") keeps the gate at 1 on every frame in training and on the robot.

Parameter names (``L.*``, ``R.*``, ``xL.<k>.*``, ``xR.<k>.*``) match ``va_bimanual_b/models/duo_dit.py``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import PolicyBase, sinusoidal_embedding, weighted_mse
from .dit import Attention, DiTFlowPolicy, modulate
from .tricks import loss_weights

ARM = 7


class CrossArm(nn.Module):
    """Own tokens attend the other stream's tokens; tanh(gain) with gain = 0 makes the block the identity at init."""

    def __init__(self, dim: int, heads: int, qk_norm: bool = False) -> None:
        super().__init__()
        self.nq = nn.LayerNorm(dim, eps=1e-6)
        self.nk = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, 0.0, qk_norm)
        self.gain = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.gain).to(x.dtype) * self.attn(self.nq(x), self.nk(y))


class DuoDiTPolicy(PolicyBase):
    """Inputs: rgb_static = head (shared), rgb_gripper = left wrist, rgb_third = right wrist, proprio 14 (+2 flags)."""

    def __init__(
        self,
        action_dim: int = 14,
        state_dim: int = 16,
        chunk: int = 50,
        img_size: int = 224,
        cross_layers: str = "2,4,6,8",
        cross_drop: float = 0.0,
        n_cams: int = 3,
        **stream_kwargs,
    ) -> None:
        super().__init__(action_dim, state_dim, chunk, img_size)
        if action_dim != 2 * ARM:
            raise ValueError(f"Duo predicts both arms (14 dims), got action_dim {action_dim}")
        self.extra = int(state_dim) - 2 * ARM  # 0 or 2 presence flags appended by apply_tricks
        if self.extra not in (0, 2):
            raise ValueError(f"state_dim must be 14 or 16, got {state_dim}")
        # each stream gets its own 7 joints + BOTH presence flags: the input layout of a per-arm model (7 + 2), so
        # per-arm checkpoints load into L / R one to one
        sub = dict(stream_kwargs)
        sub.update(action_dim=ARM, state_dim=ARM + self.extra, chunk=chunk, img_size=img_size, n_cams=2)
        self.L = DiTFlowPolicy(**sub)
        self.R = DiTFlowPolicy(**sub)
        self.n_cams = int(n_cams)
        self.future_grid = self.L.future_grid
        self.future_layer = self.L.future_layer
        self.future_weight = self.L.future_weight
        self.sample_steps = self.L.sample_steps
        self.extra_ckpt = dict(self.L.extra_ckpt)
        dim, heads = self.L.act_in.out_features, self.L.blocks[0].attn.h
        qk = not isinstance(self.L.blocks[0].attn.qn, nn.Identity)
        self.cross_layers = sorted({int(x) for x in str(cross_layers).split(",") if str(x).strip()})
        if not all(1 <= i <= len(self.L.blocks) for i in self.cross_layers):
            raise ValueError(f"cross_layers {self.cross_layers} outside 1..{len(self.L.blocks)}")
        self.xL = nn.ModuleDict({str(i): CrossArm(dim, heads, qk) for i in self.cross_layers})
        self.xR = nn.ModuleDict({str(i): CrossArm(dim, heads, qk) for i in self.cross_layers})
        self.cross_drop = float(cross_drop)

    def backbone_modules(self) -> list[nn.Module]:
        return self.L.backbone_modules() + self.R.backbone_modules()

    def _split_state(self, prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.extra:
            flags = prop[..., 2 * ARM : 2 * ARM + self.extra]
            return torch.cat([prop[..., :ARM], flags], -1), torch.cat([prop[..., ARM : 2 * ARM], flags], -1)
        return prop[..., :ARM], prop[..., ARM : 2 * ARM]

    def gate_of(self, batch: dict, B: int, device: torch.device) -> torch.Tensor:
        """Per-sample gate (B,): ``batch["contact_gate"]`` if given, else 1 (coupled)."""
        g = batch.get("contact_gate")
        g = torch.ones(B, device=device) if g is None else torch.as_tensor(g, device=device).float().view(B)
        if self.training and self.cross_drop > 0:
            g = g * (torch.rand(B, device=device) >= self.cross_drop).float()
        return g

    def encode_observations(self, batch: dict) -> dict:
        p_left, p_right = self._split_state(batch["proprio"])
        b_left = {"rgb_static": batch["rgb_static"], "rgb_gripper": batch["rgb_gripper"], "proprio": p_left}
        b_right = {"rgb_static": batch["rgb_static"], "rgb_gripper": batch["rgb_third"], "proprio": p_right}
        c_left, c_right = self.L.encode_observations(b_left), self.R.encode_observations(b_right)
        B = c_left["pooled"].shape[0]
        return {"L": c_left, "R": c_right, "gate": self.gate_of(batch, B, c_left["pooled"].device)}

    @staticmethod
    def _stream_in(P: DiTFlowPolicy, x: torch.Tensor, t: torch.Tensor, cond: dict) -> tuple[torch.Tensor, torch.Tensor]:
        c = P.t_mlp(sinusoidal_embedding(t * 1000.0, 256).to(x.dtype)) + cond["pooled"]
        h = P.act_in(x) + P.act_pos
        if P.future_grid > 0:
            h = torch.cat([h, P.fut_embed.expand(h.shape[0], -1, -1).to(h.dtype)], dim=1)
        return h, c

    def velocity(
        self, x_t: torch.Tensor, t: torch.Tensor, cond: dict, return_future: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor | None, torch.Tensor | None]]:
        H = x_t.shape[1]
        h_left, c_left = self._stream_in(self.L, x_t[..., :ARM], t, cond["L"])
        h_right, c_right = self._stream_in(self.R, x_t[..., ARM:], t, cond["R"])
        g = cond["gate"].view(-1, 1, 1).to(h_left.dtype)
        fut_left = fut_right = None
        for i, (blk_left, blk_right) in enumerate(zip(self.L.blocks, self.R.blocks, strict=True)):
            h_left = blk_left(h_left, cond["L"]["obs"], c_left)
            h_right = blk_right(h_right, cond["R"]["obs"], c_right)
            k = str(i + 1)
            if k in self.xL:
                d_left, d_right = self.xL[k](h_left, h_right), self.xR[k](h_right, h_left)
                h_left = h_left + g * d_left
                h_right = h_right + g * d_right
            if self.future_grid > 0 and i + 1 == self.future_layer:
                fut_left, fut_right = h_left[:, H:], h_right[:, H:]
        outs = []
        for P, h, c in ((self.L, h_left, c_left), (self.R, h_right, c_right)):
            s, sc = P.final_ada(c).chunk(2, dim=-1)
            outs.append(P.act_out(modulate(P.final_norm(h[:, :H]), s, sc)))
        v = torch.cat(outs, dim=-1)
        return (v, (fut_left, fut_right)) if return_future else v

    def compute_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        cond = self.encode_observations(batch)
        actions = batch["actions"]
        w = loss_weights(batch)
        B = actions.shape[0]
        x1 = actions.float()
        x0 = torch.randn_like(x1)
        t = self.L._sample_t(B, x1.device)
        x_t = (1 - t.view(B, 1, 1)) * x0 + t.view(B, 1, 1) * x1
        v, (fut_left, fut_right) = self.velocity(x_t, t, cond, return_future=True)
        flow = weighted_mse(v, x1 - x0, w)
        loss = flow
        logs = {"flow": float(flow.detach()), "gate": float(cond["gate"].mean())}
        if self.future_grid > 0 and "fut_target" in batch and fut_left is not None:
            tgt = batch["fut_target"].float()
            n = self.future_grid**2
            t_left = torch.cat([tgt[:, :n], tgt[:, n : 2 * n]], 1)  # head + left wrist targets
            t_right = torch.cat([tgt[:, :n], tgt[:, 2 * n : 3 * n]], 1)  # head + right wrist targets
            fl = 0.5 * (
                F.mse_loss(self.L.fut_head(fut_left).float(), t_left)
                + F.mse_loss(self.R.fut_head(fut_right).float(), t_right)
            )
            loss = loss + self.future_weight * fl
            logs["fut"] = float(fl.detach())
        return loss, logs

    @torch.no_grad()
    def sample(self, cond: dict, steps: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        steps = steps or self.sample_steps
        B, dev = cond["gate"].shape[0], cond["gate"].device
        x = torch.randn(B, self.chunk, self.action_dim, device=dev, generator=generator)
        dt = 1.0 / steps
        for k in range(steps):
            t = torch.full((B,), k * dt, device=dev)
            x = x + dt * self.velocity(x, t, cond).float()
        return x

    @classmethod
    def _rep_cond(cls, cond: dict, k: int) -> dict:
        if k <= 1:
            return cond

        def rep(d: dict) -> dict:
            return {kk: cls._repeat(v, k) for kk, v in d.items()}

        return {"L": rep(cond["L"]), "R": rep(cond["R"]), "gate": cls._repeat(cond["gate"], k)}

    @torch.no_grad()
    def predict_chunk(
        self, batch: dict, n_samples: int = 1, generator: torch.Generator | None = None, steps: int | None = None
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        cond = self.encode_observations(batch)
        B = cond["gate"].shape[0]
        out = self.sample(self._rep_cond(cond, n_samples), steps, generator)
        self.train(was_training)
        return self._average_samples(out.float(), B, n_samples)
