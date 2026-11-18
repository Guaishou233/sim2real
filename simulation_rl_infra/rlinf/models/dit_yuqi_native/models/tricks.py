"""Anti-shortcut training tricks, applied to the batch before ``compute_loss``.

A single joint-state frame used to predict the flip / push decision of the old data at 89 % (2026-09-14), so the policy
read the decision from the state instead of the cameras. Three per-sample draws counter that:

* cross-arm masking (``xarm_mask``): one arm's state is zeroed, its presence flag set to 0, its targets zeroed and left
  unsupervised (loss weight 0);
* proprio dropout (``proprio_drop``): the whole state is zeroed, both flags 0, both arms still supervised, so the
  sample has to be solved from the images;
* gripper noise (``grip_noise``): a gripper state channel is replaced by U(-1, 1).

Presence flags are two extra state dims (1 = that arm's state is real); without them "state = 0" and "state masked"
would be the same input. The network's state dim is then 14 + 2. The Duo recipe uses ``proprio_drop = 0.3`` only; on
the conveyor-layout data (09-22 on) the session-kind shortcut is gone (probe 2026-10-08), so 0.1 is worth trying.

The robot-side inference (dit_mit) rebuilds the same ``TrickCfg`` from the checkpoint config and calls
``apply_tricks(batch, cfg, training=False)``, which only appends the flags [1, 1].
"""

from __future__ import annotations

import torch


class TrickCfg:
    def __init__(
        self,
        xarm_mask: float = 0.0,
        proprio_drop: float = 0.0,
        grip_noise: float = 0.0,
        state_flags: bool | None = None,
    ) -> None:
        self.xarm = float(xarm_mask or 0.0)
        self.pdrop = float(proprio_drop or 0.0)
        self.grip = float(grip_noise or 0.0)
        for p in (self.xarm, self.pdrop, self.grip):
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"trick probabilities must be in [0, 1], got {p}")
        if self.xarm + self.pdrop > 1.0:
            raise ValueError("xarm_mask + proprio_drop must be <= 1 (they are exclusive per sample)")
        self.flags = bool(state_flags) if state_flags is not None else (self.xarm > 0 or self.pdrop > 0)

    @classmethod
    def from_config(cls, cfg: dict) -> TrickCfg:
        return cls(
            cfg.get("xarm_mask", 0.0), cfg.get("proprio_drop", 0.0), cfg.get("grip_noise", 0.0), cfg.get("state_flags")
        )

    def active(self) -> bool:
        return self.xarm > 0 or self.pdrop > 0 or self.grip > 0

    def to_dict(self) -> dict:
        return {"xarm_mask": self.xarm, "proprio_drop": self.pdrop, "grip_noise": self.grip, "state_flags": self.flags}

    def net_state_dim(self, base_dim: int) -> int:
        return int(base_dim) + (2 if self.flags else 0)

    def __repr__(self) -> str:
        return f"TrickCfg(xarm={self.xarm}, pdrop={self.pdrop}, grip={self.grip}, flags={self.flags})"


def expand_arms(m: torch.Tensor, dim: int) -> torch.Tensor:
    """(..., 2) per-arm values -> (..., dim): first half of the dims = left arm, second half = right arm."""
    half = dim // 2
    lead = m.shape[:-1]
    return torch.cat([m[..., :1].expand(*lead, half), m[..., 1:].expand(*lead, dim - half)], dim=-1)


def loss_weights(batch: dict) -> torch.Tensor:
    """(B, H, Da) float weights = padding mask x per-arm supervision (once ``apply_tricks`` ran)."""
    if "loss_w" in batch:
        return batch["loss_w"]
    acts = batch["actions"]
    B, H, Da = acts.shape
    return batch["action_mask"].to(acts.dtype).unsqueeze(-1).expand(B, H, Da)


def apply_tricks(
    batch: dict,
    cfg: TrickCfg,
    training: bool,
    gen: torch.Generator | None = None,
    present: torch.Tensor | None = None,
) -> dict:
    """Mutate and return the batch.

    proprio (B, T, Ds) -> (B, T, Ds [+2]) masked / noised / flagged; actions zeroed where unsupervised; adds
    ``present`` (B, 2) and, when actions are in the batch, ``loss_w`` (B, H, Da). ``present`` overrides the random draw
    (deploy-time ablation: hide one arm's state).
    """
    prop = batch["proprio"]
    B, T, Ds = prop.shape
    dev, dt = prop.device, prop.dtype
    half = Ds // 2
    sup = torch.ones(B, 2, device=dev, dtype=dt)
    if present is not None:
        present = torch.as_tensor(present, device=dev, dtype=dt).reshape(-1, 2).expand(B, 2).clone()
    else:
        present = torch.ones(B, 2, device=dev, dtype=dt)
        if training and (cfg.xarm > 0 or cfg.pdrop > 0):
            u = torch.rand(B, device=dev, generator=gen)
            mask_l = u < cfg.xarm / 2
            mask_r = (u >= cfg.xarm / 2) & (u < cfg.xarm)
            drop = (u >= cfg.xarm) & (u < cfg.xarm + cfg.pdrop)
            present[mask_l | drop, 0] = 0
            present[mask_r | drop, 1] = 0
            sup[mask_l, 0] = 0
            sup[mask_r, 1] = 0
    prop = prop.clone()
    if training and cfg.grip > 0:
        for d in (Ds - 1,) if Ds % 2 else (half - 1, Ds - 1):
            hit = torch.rand(B, device=dev, generator=gen) < cfg.grip
            noise = (torch.rand(B, T, device=dev, generator=gen) * 2 - 1).to(dt)
            prop[:, :, d] = torch.where(hit.unsqueeze(1), noise, prop[:, :, d])
    prop = prop * expand_arms(present, Ds).unsqueeze(1)
    if cfg.flags:
        prop = torch.cat([prop, present.unsqueeze(1).expand(B, T, 2)], dim=-1)
    batch["proprio"] = prop
    batch["present"] = present
    if "actions" in batch:
        acts = batch["actions"]
        _, H, Da = acts.shape
        keep = expand_arms(sup.to(acts.dtype), Da).unsqueeze(1).expand(B, H, Da)
        pad_ok = batch["action_mask"].to(acts.dtype).unsqueeze(-1)
        if bool((keep == 0).any()):
            batch["actions"] = acts * keep  # unsupervised targets leave the model input (no leakage through x_t)
        batch["loss_w"] = keep * pad_ok
    return batch
