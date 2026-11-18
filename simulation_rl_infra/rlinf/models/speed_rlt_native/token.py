"""RL token: a small encoder-decoder that squeezes frozen observation tokens through one vector z_rl.

Copied from rlinf-rlt-duo rlt_duo/token_model.py (PiPER X, 2026-10-21) unchanged; on AZ1 the input tokens are frozen
DINOv2 features of the three cameras (``dino_tokens.py``) instead of the Duo's own, so one token serves every AZ1 policy
and survives nightly fine-tunes.

RL Token (Xu et al., arXiv 2604.23073, Eq. 2): a learned embedding ``e_rl`` is appended to the VLA embeddings, a light
encoder transformer reads the sequence and its output at ``e_rl`` is the RL token; a decoder reconstructs the
(stop-gradient) embeddings from it. Only the encoder is kept: online, the actor and the critic read z_rl.

Decoders:

* ``ar``: the paper's autoregressive decoder. Position i sees z_rl and the true tokens before i (teacher forcing,
  causal attention) and predicts token i.
* ``ar`` with ``dec_input_drop`` > 0: the same, with a share of the teacher-forced inputs replaced by a mask token, so
  neighbouring tokens cannot carry the reconstruction alone and more of it has to come from z_rl.
* ``parallel``: one query per position, attending only to z_rl and the other queries; every bit of the reconstruction
  comes through z_rl.

Inputs are the tokens standardized per position and channel (``stats`` in the checkpoint), so the loss is the mean
squared error in units of each element's variance and ``1 - loss`` reads as R^2.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _stack(d: int, heads: int, layers: int, mlp_ratio: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d, heads, int(d * mlp_ratio), dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class RLTokenModel(nn.Module):
    def __init__(
        self,
        n_tokens: int = 260,
        d_in: int = 512,
        d: int = 512,
        heads: int = 8,
        enc_layers: int = 3,
        dec_layers: int = 2,
        z_dim: int = 512,
        decoder: str = "ar",
        dec_input_drop: float = 0.0,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if decoder not in ("ar", "parallel"):
            raise ValueError(f"decoder must be 'ar' or 'parallel', got {decoder!r}")
        self.config = dict(
            n_tokens=n_tokens, d_in=d_in, d=d, heads=heads, enc_layers=enc_layers, dec_layers=dec_layers,
            z_dim=z_dim, decoder=decoder, dec_input_drop=dec_input_drop, mlp_ratio=mlp_ratio,
        )  # fmt: skip
        self.n_tokens, self.decoder_kind, self.dec_input_drop = n_tokens, decoder, float(dec_input_drop)
        # encoder
        self.inp = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.randn(1, n_tokens, d) * 0.02)
        self.e_rl = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.encoder = _stack(d, heads, enc_layers, mlp_ratio)
        self.enc_norm = nn.LayerNorm(d)
        self.to_z = nn.Linear(d, z_dim)
        # decoder
        self.from_z = nn.Linear(z_dim, d)
        self.dec_pos = nn.Parameter(torch.randn(1, n_tokens, d) * 0.02)
        self.dec_in = nn.Linear(d_in, d) if decoder == "ar" else None
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, d)) if decoder == "ar" else None
        self.decoder = _stack(d, heads, dec_layers, mlp_ratio)
        self.dec_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, d_in)
        if decoder == "ar":
            mask = torch.triu(torch.full((n_tokens, n_tokens), float("-inf")), diagonal=1)
            self.register_buffer("causal", mask, persistent=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, N, d_in) standardized tokens -> z_rl (B, z_dim)."""
        h = self.inp(x) + self.pos
        h = torch.cat([h, self.e_rl.expand(x.shape[0], -1, -1).to(h.dtype)], dim=1)
        h = self.encoder(h)
        return self.to_z(self.enc_norm(h[:, -1]))

    def decode(self, z: torch.Tensor, x: torch.Tensor | None = None) -> torch.Tensor:
        """z (B, z_dim) [+ x (B, N, d_in) for teacher forcing] -> reconstruction (B, N, d_in)."""
        B = z.shape[0]
        zt = self.from_z(z).unsqueeze(1)
        if self.decoder_kind == "parallel":
            h = torch.cat([zt, self.dec_pos.expand(B, -1, -1).to(zt.dtype)], dim=1)
            h = self.decoder(h)[:, 1:]
        else:
            if x is None:
                raise ValueError("the autoregressive decoder needs the target tokens for teacher forcing")
            prev = self.dec_in(x[:, :-1])
            if self.training and self.dec_input_drop > 0:
                drop = torch.rand(B, prev.shape[1], 1, device=prev.device) < self.dec_input_drop
                prev = torch.where(drop, self.mask_tok.to(prev.dtype), prev)
            h = torch.cat([zt, prev], dim=1) + self.dec_pos.to(zt.dtype)
            h = self.decoder(h, mask=self.causal, is_causal=True)
        return self.head(self.dec_norm(h))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return z, self.decode(z, x)


def reconstruction_loss(pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Mean squared error of standardized tokens; the targets carry no gradient (they are frozen features)."""
    return (pred.float() - x.detach().float()).pow(2).mean()
