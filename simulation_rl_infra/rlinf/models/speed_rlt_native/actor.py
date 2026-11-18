"""Actor (bounded action correction on the SFT chunk) + twin critic on z_rl, for AZ1 (RLT-style TD3+BC, 2026-11-11).

The SFT policy (+ RTC) plans; the actor only bends the plan: per decision it outputs offsets for the 12 arm joints at
``knots`` points of the decision period (C board ticks), joined linearly to the offset already in force at the
decision tick and held after the last knot. Grippers are never touched (gripper decisions stay with SFT).

Bounds (the RL boundary spec of 11-10): every offset |o| <= ``max_off`` deg (3), every knot within ``max_change`` deg
(1) of the offset in force, so one decision moves the arm at most 1 deg away from where the previous one put it. The
network outputs absolute offsets (max_off * tanh), clipped to that window; the last layer is zero-initialised, so an
untrained actor pulls the offset back to 0 (at <= 1 deg per decision) = the SFT plan. Exploration (serve time) adds
Gaussian noise to the knots inside the same bounds; with the pull to 0 it stays around the actor's choice instead of
random-walking to the bound.

Inputs (``features``): z_rl (standardised by the token), the measured state (arm deg / 90, gripper percent / 100), the
reference plan for the next C ticks relative to the state (arm deg / 20) and the offset in force (/ max_off).
Critic Q(x, a): the same x without the reference, and the C executed arm targets relative to the state (/ 20); an
ensemble of ``n_critics`` independently initialised heads. Their disagreement is the actor's pessimism (SAC-N /
EDAC): on a direction the data never varied (the first SFT-only runs vary none) the heads disagree and the actor
stays put, instead of following one head's random slope to the bound.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from .common import GRIPPERS

ARM = [i for i in range(14) if i not in GRIPPERS]
ARM_SCALE, REL_SCALE, GRIP_SCALE = 90.0, 20.0, 100.0


@dataclass
class ActorCfg:
    z_dim: int = 256
    chunk: int = 30  # decision period in board ticks (transition length)
    knots: int = 3
    max_off: float = 3.0
    max_change: float = 1.0
    hidden: int = 256
    n_critics: int = 10

    @property
    def x_dim(self) -> int:  # critic state: z + proprio + offset in force
        return self.z_dim + 14 + len(ARM)

    @property
    def obs_dim(self) -> int:  # actor: + reference plan
        return self.x_dim + self.chunk * len(ARM)

    @property
    def act_dim(self) -> int:
        return self.chunk * len(ARM)

    @property
    def out_dim(self) -> int:
        return self.knots * len(ARM)


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(),
                         nn.Linear(h, o))


# ------------------------------------------------------------------------------------------ features (torch, batched)


def state_x(cfg: ActorCfg, z, proprio, off) -> torch.Tensor:
    p = proprio.clone()
    p[:, ARM] = p[:, ARM] / ARM_SCALE
    p[:, list(GRIPPERS)] = p[:, list(GRIPPERS)] / GRIP_SCALE
    return torch.cat([z, p, off / cfg.max_off], dim=1)


def rel(cfg: ActorCfg, chunk, proprio) -> torch.Tensor:
    """(B, C, 14) absolute targets -> (B, C * 12) arm targets relative to the state, scaled."""
    return ((chunk[:, :, ARM] - proprio[:, None, ARM]) / REL_SCALE).reshape(chunk.shape[0], -1)


def profile(cfg: ActorCfg, off_now, knots) -> torch.Tensor:
    """Offset in force (B, 12) + knot offsets (B, K, 12) -> per-tick offsets (B, C, 12): linear from the offset in
    force at tick 0 through knot k at tick round((k + 1) * C / K) - 1, the last knot held to the end."""
    C, K = cfg.chunk, cfg.knots
    xs = np.concatenate([[0.0], np.round((np.arange(K) + 1) * C / K) - 1.0])
    pts = torch.cat([off_now[:, None], knots], dim=1)  # (B, K + 1, 12)
    t = np.arange(C, dtype=np.float64)
    i1 = np.clip(np.searchsorted(xs, t, side="right"), 1, K)
    i0 = i1 - 1
    w = torch.as_tensor(np.clip((t - xs[i0]) / np.maximum(xs[i1] - xs[i0], 1e-9), 0, 1), dtype=pts.dtype,
                        device=pts.device)[None, :, None]
    return pts[:, i0] * (1 - w) + pts[:, i1] * w


class Actor(nn.Module):
    def __init__(self, cfg: ActorCfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.net = _mlp(cfg.obs_dim, cfg.hidden, cfg.out_dim)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def knots(self, z, proprio, ref, off_now, noise: float = 0.0, noise_clip: float = 0.5) -> torch.Tensor:
        """(B, K, 12) knot offsets in degrees, inside the bounds."""
        c = self.cfg
        u = self.net(torch.cat([state_x(c, z, proprio, off_now), rel(c, ref, proprio)], dim=1))
        k = c.max_off * torch.tanh(u).view(-1, c.knots, len(ARM))
        if noise > 0:  # target smoothing (TD3), in units of max_change
            k = k + (torch.randn_like(k) * noise).clamp(-noise_clip, noise_clip) * c.max_change
        lo, hi = off_now[:, None] - c.max_change, off_now[:, None] + c.max_change
        return torch.maximum(torch.minimum(k, hi), lo).clamp(-c.max_off, c.max_off)

    def forward(self, z, proprio, ref, off_now, noise: float = 0.0):
        """-> (corrected chunk (B, C, 14), knots (B, K, 12)): the reference plus the offset profile on the arm."""
        k = self.knots(z, proprio, ref, off_now, noise)
        out = ref.clone()
        out[:, :, ARM] = ref[:, :, ARM] + profile(self.cfg, off_now, k)
        return out, k


class Critic(nn.Module):
    """Ensemble Q(x, a): (n_critics, B)."""

    def __init__(self, cfg: ActorCfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.qs = nn.ModuleList(_mlp(cfg.x_dim + cfg.act_dim, cfg.hidden, 1) for _ in range(cfg.n_critics))

    def forward(self, z, proprio, off_now, act) -> torch.Tensor:
        h = torch.cat([state_x(self.cfg, z, proprio, off_now), rel(self.cfg, act, proprio)], dim=1)
        return torch.stack([q(h)[:, 0] for q in self.qs])


# ------------------------------------------------------------------------------------------ checkpoint / serving


def save(path, actor: Actor, critic: Critic | None = None, meta: dict | None = None) -> None:
    torch.save({"cfg": asdict(actor.cfg), "actor": actor.state_dict(),
                "critic": None if critic is None else critic.state_dict(), "meta": meta or {}}, path)


def load(path, device: str = "cpu") -> tuple[Actor, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = Actor(ActorCfg(**ck["cfg"]))
    a.load_state_dict(ck["actor"])
    return a.to(device).eval(), ck.get("meta", {})


class ActorRunner:
    """One decision at serve time: numpy in, numpy out (A1Z degrees)."""

    def __init__(self, path: str, device: str = "cpu") -> None:
        self.dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        self.actor, self.meta = load(path, str(self.dev))
        self.cfg = self.actor.cfg

    @torch.no_grad()
    def __call__(self, z: np.ndarray, state: np.ndarray, ref: np.ndarray, off_now: np.ndarray,
                 explore_deg: float = 0.0) -> np.ndarray:
        """-> per-tick arm offsets (C, 12) for the C steps from the decision tick on. ``explore_deg``: Gaussian noise
        (deg, clipped at 2 sigma) on every knot, kept inside the bounds."""
        c = self.cfg
        ref = pad_ref(ref, c.chunk)
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.dev)[None]  # noqa: E731
        o = t(off_now)
        k = self.actor.knots(t(z), t(state), t(ref), o)
        if explore_deg > 0:
            k = k + (torch.randn_like(k) * explore_deg).clamp(-2 * explore_deg, 2 * explore_deg)
            k = torch.maximum(torch.minimum(k, o[:, None] + c.max_change), o[:, None] - c.max_change)
            k = k.clamp(-c.max_off, c.max_off)
        return profile(c, o, k)[0].cpu().numpy()


def pad_ref(ref: np.ndarray, n: int) -> np.ndarray:
    ref = np.asarray(ref, np.float32)
    if len(ref) >= n:
        return ref[:n]
    return np.concatenate([ref, np.repeat(ref[-1:], n - len(ref), 0)])
