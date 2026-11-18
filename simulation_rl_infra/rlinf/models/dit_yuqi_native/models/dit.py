"""One DiT flow-matching stream: DINOv2 observation tokens -> DiT denoiser over an action chunk.

* vision tokens: DINOv2 patch tokens (16 x 16 at 224 px), average-pooled by ``encoder_pool``, projected to ``dim``,
  plus a learned position and camera embedding;
* proprio token: MLP over the joint state (+ presence flags);
* denoiser: action tokens (H x Da -> dim, learned positions) through ``layers`` blocks of
  [adaLN-Zero self-attention, cross-attention to the observation tokens, adaLN-Zero MLP], conditioned on the flow time
  (sinusoidal -> MLP) plus the mean observation token;
* objective: rectified flow, x_t = (1 - t) noise + t action, predict v = action - noise, weighted MSE;
* sampling: Euler with ``sample_steps`` steps;
* future tokens (``future_grid`` > 0): n_cams * grid^2 learned queries ride along with the action tokens; after block
  ``future_layer`` a linear head regresses them onto frozen-DINOv2 features of the frames ``future_offset`` steps ahead
  (``FutureTargetEncoder``, built by the trainer, not part of the checkpoint).

Parameter names are those of the original ``va_bimanual_b/models/dit_flow.py`` so checkpoints load in both directions
(the robot-side dit_mit vendors that file).
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ImageNorm, PolicyBase, sinusoidal_embedding, weighted_mse
from .tricks import loss_weights

CAM_KEYS = ("rgb_static", "rgb_gripper", "rgb_third")


class DinoTokens(nn.Module):
    """DINOv2 patch tokens -> optional average pooling -> linear projection to ``out_dim``."""

    def __init__(
        self,
        path: str | None = None,
        out_dim: int = 512,
        pool: int = 1,
        freeze: bool = False,
        config_dict: dict | None = None,
        grad_ckpt: bool = False,
    ) -> None:
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        if config_dict is not None:  # rebuilt from a checkpoint: architecture from the saved config, weights later
            cfg = {k: v for k, v in config_dict.items() if not k.startswith("_attn_implementation")}
            self.vit = Dinov2Model(Dinov2Config(**cfg, attn_implementation="sdpa"))
        else:
            path = path or os.environ.get("DINOV2_PATH") or "facebook/dinov2-base"
            self.vit = Dinov2Model.from_pretrained(path, attn_implementation="sdpa")
        self.config_dict = self.vit.config.to_dict()
        emb = getattr(self.vit, "embeddings", None)
        if emb is not None and getattr(emb, "mask_token", None) is not None:
            emb.mask_token.requires_grad_(False)  # only used for masked-image modelling; unused params break DDP
        self.pool = int(pool)
        self.proj = nn.Linear(self.vit.config.hidden_size, out_dim)
        self.freeze = bool(freeze)
        if self.freeze:
            for p in self.vit.parameters():
                p.requires_grad = False
        if grad_ckpt and not self.freeze:
            self.vit.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.vit(pixel_values=x).last_hidden_state[:, 1:]  # drop CLS -> (N, P*P, C)
        if self.pool > 1:
            n, L, c = out.shape
            g = int(math.sqrt(L))
            out = F.avg_pool2d(out.transpose(1, 2).reshape(n, c, g, g), self.pool).flatten(2).transpose(1, 2)
        return self.proj(out)


class FutureTargetEncoder(nn.Module):
    """Targets of the future tokens: frozen DINOv2 -> patch tokens pooled to grid x grid per camera -> layer-normed."""

    def __init__(self, path: str | None = None, grid: int = 4) -> None:
        super().__init__()
        from transformers import Dinov2Model

        path = path or os.environ.get("DINOV2_PATH") or "facebook/dinov2-base"
        self.vit = Dinov2Model.from_pretrained(path, attn_implementation="sdpa").eval()
        for p in self.vit.parameters():
            p.requires_grad = False
        self.grid = int(grid)
        self.dim = self.vit.config.hidden_size
        self.img_norm = ImageNorm()

    def train(self, mode: bool = True) -> FutureTargetEncoder:  # always in eval mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, *imgs: torch.Tensor) -> torch.Tensor:
        """float [0, 1] (B, 3, S, S) per camera -> (B, n_cams * grid^2, dim)."""
        outs = []
        for x in imgs:
            tok = self.vit(pixel_values=self.img_norm(x)).last_hidden_state[:, 1:].float()
            n, L, c = tok.shape
            g = int(math.sqrt(L))
            tok = F.adaptive_avg_pool2d(tok.transpose(1, 2).reshape(n, c, g, g), self.grid).flatten(2).transpose(1, 2)
            outs.append(F.layer_norm(tok, (c,)))
        return torch.cat(outs, 1)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class Attention(nn.Module):
    """Multi-head attention with optional QK RMSNorm (bounds the logits; a run without it diverged on 2026-09-14)."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0, qk_norm: bool = False) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} is not divisible by heads {heads}")
        self.h, self.dh = heads, dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = dropout
        self.qn = RMSNorm(self.dh) if qk_norm else nn.Identity()
        self.kn = RMSNorm(self.dh) if qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        ctx = x if ctx is None else ctx
        B, N, D = x.shape
        q = self.qn(self.q(x).view(B, N, self.h, self.dh)).transpose(1, 2)
        k, v = self.kv(ctx).view(B, ctx.shape[1], 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        k = self.kn(k)
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.out(o.transpose(1, 2).reshape(B, N, D))


class DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0, qk_norm: bool = False):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads, dropout, qk_norm)
        self.n2 = nn.LayerNorm(dim, eps=1e-6)
        self.cross = Attention(dim, heads, dropout, qk_norm)
        self.n3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid), nn.GELU(approximate="tanh"), nn.Dropout(dropout), nn.Linear(hid, dim)
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)  # adaLN-Zero: the block starts as the identity
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, obs: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        x = x + g1.unsqueeze(1) * self.attn(modulate(self.n1(x), s1, sc1))
        x = x + self.cross(self.n2(x), obs)
        return x + g2.unsqueeze(1) * self.mlp(modulate(self.n3(x), s2, sc2))


class DiTFlowPolicy(PolicyBase):
    """A single DiT flow policy over ``n_cams`` cameras; the Duo policy runs two of them."""

    def __init__(
        self,
        action_dim: int = 14,
        state_dim: int = 14,
        chunk: int = 50,
        img_size: int = 224,
        encoder: str = "dinov2",
        pretrained_backbone: bool = True,
        encoder_path: str | None = None,
        encoder_pool: int = 2,
        freeze_encoder: bool = False,
        encoder_config: dict | None = None,
        dim: int = 512,
        layers: int = 8,
        heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        proprio_dropout: float = 0.0,
        time_sampling: str = "uniform",
        sample_steps: int = 10,
        qk_norm: bool = True,
        encoder_grad_ckpt: bool = False,
        future_grid: int = 0,
        future_dim: int = 768,
        future_layer: int = -1,
        future_weight: float = 0.1,
        n_cams: int = 2,
    ) -> None:
        super().__init__(action_dim, state_dim, chunk, img_size)
        if not encoder.startswith("dinov2"):
            raise ValueError(f"only DINOv2 encoders are supported, got {encoder!r}")
        self.encoder_name = encoder
        # pretrained_backbone is kept for checkpoint compatibility: a checkpoint carries encoder_config, which rebuilds
        # the architecture without downloading; otherwise the pretrained weights come from encoder_path / DINOV2_PATH.
        self.enc = DinoTokens(
            encoder_path,
            dim,
            pool=encoder_pool,
            freeze=freeze_encoder,
            config_dict=encoder_config,
            grad_ckpt=encoder_grad_ckpt,
        )
        self.extra_ckpt = {"encoder_config": self.enc.config_dict}
        self.freeze_encoder = bool(freeze_encoder)
        self.n_cams = int(n_cams)
        self.cam_embed = nn.Parameter(torch.zeros(self.n_cams, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1024, dim))  # sliced to the token count of a camera
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cam_embed, std=0.02)
        self.proprio_mlp = nn.Sequential(nn.Linear(state_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.proprio_dropout = float(proprio_dropout)
        self.obs_norm = nn.LayerNorm(dim, eps=1e-6)
        self.act_in = nn.Linear(action_dim, dim)
        self.act_pos = nn.Parameter(torch.zeros(1, chunk, dim))
        nn.init.normal_(self.act_pos, std=0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.obs_pool = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, mlp_ratio, dropout, qk_norm) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.act_out = nn.Linear(dim, action_dim)
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        nn.init.zeros_(self.act_out.weight)
        nn.init.zeros_(self.act_out.bias)
        self.time_sampling = time_sampling
        self.sample_steps = int(sample_steps)
        self.future_grid = int(future_grid)
        self.future_layer = 0
        self.future_weight = 0.0
        if self.future_grid > 0:
            self.fut_embed = nn.Parameter(torch.zeros(1, self.n_cams * self.future_grid**2, dim))
            nn.init.normal_(self.fut_embed, std=0.02)
            self.fut_head = nn.Sequential(nn.LayerNorm(dim, eps=1e-6), nn.Linear(dim, int(future_dim)))
            self.future_layer = layers // 2 if future_layer is None or int(future_layer) < 0 else int(future_layer)
            if not 1 <= self.future_layer <= layers:
                raise ValueError(f"future_layer {self.future_layer} not in 1..{layers}")
            self.future_weight = float(future_weight)

    def backbone_modules(self) -> list[nn.Module]:
        return [self.enc.vit]

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                return self.enc(x)
        return self.enc(x)

    def encode_observations(self, batch: dict) -> dict:
        """-> {"obs": (B, n_cams * L + 1, dim) observation tokens, "pooled": (B, dim) global condition}."""
        imgs = [self.img_norm(batch[k][:, -1]) for k in CAM_KEYS[: self.n_cams]]
        B = imgs[0].shape[0]
        toks = list(self._encode(torch.cat(imgs, 0)).chunk(self.n_cams, 0))  # one batched pass over all cameras
        cams = []
        for i, tok in enumerate(toks):
            if tok.dtype != imgs[0].dtype and not torch.is_autocast_enabled():
                tok = tok.to(imgs[0].dtype)
            cams.append(tok + self.pos_embed[:, : tok.shape[1]] + self.cam_embed[i])
        prop = batch["proprio"][:, -1]
        if self.training and self.proprio_dropout > 0:
            keep = (torch.rand(B, 1, device=prop.device) >= self.proprio_dropout).to(prop.dtype)
            prop = prop * keep
        obs = self.obs_norm(torch.cat([*cams, self.proprio_mlp(prop).unsqueeze(1)], dim=1))
        return {"obs": obs, "pooled": self.obs_pool(obs.mean(1))}

    def velocity(
        self, x_t: torch.Tensor, t: torch.Tensor, cond: dict, return_future: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        c = self.t_mlp(sinusoidal_embedding(t * 1000.0, 256).to(x_t.dtype)) + cond["pooled"]
        h = self.act_in(x_t) + self.act_pos
        H = h.shape[1]
        fut = None
        if self.future_grid > 0:
            h = torch.cat([h, self.fut_embed.expand(h.shape[0], -1, -1).to(h.dtype)], dim=1)
        for i, blk in enumerate(self.blocks):
            h = blk(h, cond["obs"], c)
            if self.future_grid > 0 and i + 1 == self.future_layer:
                fut = h[:, H:]
        s, sc = self.final_ada(c).chunk(2, dim=-1)
        v = self.act_out(modulate(self.final_norm(h[:, :H]), s, sc))
        return (v, fut) if return_future else v

    def _sample_t(self, B: int, device: torch.device) -> torch.Tensor:
        if self.time_sampling == "beta":  # pi0-style: emphasize the high-noise region
            u = torch.distributions.Beta(1.5, 1.0).sample((B,)).to(device)
            return (1.0 - u).clamp(1e-3, 1 - 1e-3)
        return torch.rand(B, device=device).clamp(1e-3, 1 - 1e-3)

    def compute_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        cond = self.encode_observations(batch)
        actions = batch["actions"]
        B = actions.shape[0]
        x1 = actions.float()
        x0 = torch.randn_like(x1)
        t = self._sample_t(B, x1.device)
        x_t = (1 - t.view(B, 1, 1)) * x0 + t.view(B, 1, 1) * x1
        v, fut = self.velocity(x_t, t, cond, return_future=True)
        flow = weighted_mse(v, x1 - x0, loss_weights(batch))
        logs = {"flow": float(flow.detach())}
        loss = flow
        if self.future_grid > 0 and "fut_target" in batch:
            fl = F.mse_loss(self.fut_head(fut).float(), batch["fut_target"].float())
            loss = loss + self.future_weight * fl
            logs["fut"] = float(fl.detach())
        return loss, logs

    @torch.no_grad()
    def sample(self, cond: dict, steps: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        steps = steps or self.sample_steps
        B = cond["pooled"].shape[0]
        x = torch.randn(B, self.chunk, self.action_dim, device=cond["pooled"].device, generator=generator)
        dt = 1.0 / steps
        for k in range(steps):
            t = torch.full((B,), k * dt, device=x.device)
            x = x + dt * self.velocity(x, t, cond).float()
        return x

    @torch.no_grad()
    def predict_chunk(
        self, batch: dict, n_samples: int = 1, generator: torch.Generator | None = None, steps: int | None = None
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        cond = self.encode_observations(batch)
        B = cond["pooled"].shape[0]
        cond = {k: self._repeat(v, n_samples) for k, v in cond.items()}
        out = self.sample(cond, steps, generator)
        self.train(was_training)
        return self._average_samples(out.float(), B, n_samples)
