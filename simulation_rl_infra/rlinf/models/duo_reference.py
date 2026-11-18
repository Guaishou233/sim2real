"""Duo inference adaptation and explicit weight-free original-model integration tests.

The native model code is unchanged. Random test construction always supplies
DINOv2 encoder_config: pretrained_backbone=False alone does NOT prevent upstream
DinoTokens from loading weights. No checkpoint or pretrained loader is called.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from .dit_yuqi_native.models.duo import DuoDiTPolicy
from .dit_yuqi_native.models.tricks import TrickCfg, apply_tricks
from .dit_yuqi_native.data.normalize import Normalizer, joint_dims
from .speed_rlt_native.dino_tokens import FrozenDinoTokens, ImageNorm, CAMS
from .speed_rlt_native.token import RLTokenModel
from .speed_features import prepare_rgb

TEST_CONFIG = Path(__file__).resolve().parents[3] / "assets/data/model/speed_rlt/dit_yuqi_random_test.json"
CAMERA_KEYS = {"head_cam": "rgb_static", "left_cam": "rgb_gripper", "right_cam": "rgb_third"}


class DuoReference(nn.Module):
    """Original predict_chunk + original normalizers -> absolute joint targets."""
    def __init__(self, policy, state_norm, action_norm, *, action_mode, proprio_drop=.3, gate=1., seed=0):
        super().__init__()
        self.policy = policy
        self.state_norm, self.action_norm = state_norm, action_norm
        if action_mode not in ("abs", "chunk_delta"):
            raise ValueError("Duo action_mode must be abs or chunk_delta")
        self.action_mode, self.gate, self.seed = action_mode, gate, seed
        self.tricks = TrickCfg(proprio_drop=proprio_drop)
        if policy.action_dim != 14 or state_norm.dim != 14 or action_norm.dim != 14:
            raise ValueError("Duo reference requires 14 joint/gripper dimensions")
        if self.tricks.net_state_dim(14) != policy.state_dim:
            raise ValueError("Duo state_dim and presence flags do not match")
        self._generator = None
        self.eval().requires_grad_(False)

    def prepare_batch(self, images, states):
        if states.ndim != 2 or states.shape[1] != 14 or not torch.isfinite(states).all():
            raise ValueError("Duo states must be finite (B,14) joint targets in physical units")
        normalized = self.state_norm(states.detach().cpu().numpy())
        batch = {key: images[cam].unsqueeze(1) for cam, key in CAMERA_KEYS.items()}
        batch["proprio"] = torch.as_tensor(normalized, device=states.device)[:, None]
        batch["contact_gate"] = torch.full((states.shape[0],), self.gate, device=states.device)
        return apply_tricks(batch, self.tricks, training=False)

    def absolute_targets(self, normalized, states):
        targets = self.action_norm.inverse(normalized.float())
        if self.action_mode == "chunk_delta":
            # Original data convention: only joints are deltas; grippers stay absolute.
            ids = joint_dims(14)
            targets[..., ids] += states[:, None, ids]
        return targets

    @torch.no_grad()
    def forward(self, images, states):
        if self._generator is None:
            self._generator = torch.Generator(device=states.device).manual_seed(self.seed)
        batch = self.prepare_batch(images, states)
        normalized = self.policy.predict_chunk(batch, generator=self._generator)
        return self.absolute_targets(normalized, states)


class RandomDinoTokens(FrozenDinoTokens):
    """Use the original Speed feature extraction with a config-built random DINO."""
    def __init__(self, config, grid):
        nn.Module.__init__(self)
        from transformers import Dinov2Config, Dinov2Model

        self.dino = Dinov2Model(Dinov2Config(**config)).eval().requires_grad_(False)
        self.norm, self.grid = ImageNorm(), int(grid)
        self.hidden, self.patch = self.dino.config.hidden_size, self.dino.config.patch_size


class RandomNativeFeatures(nn.Module):
    """Test-only real Duo + DINOv2 + RLTokenModel, all frozen and initialized in memory."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.size = int(config["duo"]["img_size"])
        kw = dict(config["duo"])
        kw["encoder_config"] = dict(config["dino"])
        kw["pretrained_backbone"] = False
        # Preserve caller's RNG (PPO sampling) while giving each worker identical frozen models.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(config["seed"]))
            policy = DuoDiTPolicy(**kw)
            self.dino = RandomDinoTokens(config["dino"], config["token_grid"])
            self.token = RLTokenModel(**config["token"])
        normalization = config["normalization"]
        self.reference = DuoReference(policy, Normalizer(normalization["state"]),
                                      Normalizer(normalization["action"]),
                                      seed=int(config["seed"]), **config["reference"])
        count = 3 * self.dino.tokens_per_cam(self.size)
        if self.token.n_tokens != count or config["token"]["d_in"] != self.dino.hidden:
            raise ValueError("token config must match original DINO token dimensions")
        self.calls = 0
        self.eval().requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, obs):
        device = next(self.parameters()).device
        images = prepare_rgb(obs, device, self.size, self.config.get("crops", {}))
        cams = dict(zip(CAMS, (images[k] for k in ("head_rgb", "left_wrist_rgb", "right_wrist_rgb"))))
        states = obs["states"].to(device).float()
        # Test-only identity token/z statistics, since no trained statistics exist.
        z = self.token.encode(self.dino(cams).float()).float()
        reference = self.reference(cams, states)
        if not torch.isfinite(z).all() or not torch.isfinite(reference).all():
            raise ValueError("nonfinite original-model inference output")
        self.calls += 1
        return {"z_rl": z, "states": states, "ref_chunk": reference}


def build_random_features(config, device):
    if not config.get("allow_test_features", False):
        raise ValueError("random original models require explicit allow_test_features=true")
    path = Path(config.get("random_test_config") or TEST_CONFIG)
    settings = json.loads(path.read_text())
    if settings.get("test_only") is not True:
        raise ValueError("random model configuration must declare test_only=true")
    return RandomNativeFeatures(settings).to(device).eval()
