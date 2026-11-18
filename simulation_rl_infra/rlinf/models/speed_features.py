"""Local original Speed-RLtoken encoder and frozen Duo reference inference.

The supplied Duo implementation is vendored in dit_yuqi_native; duo_reference
provides its weight-free test path. This production provider still takes an
explicit TorchScript export with signature (images, states) -> (B,H,14).
Raw training checkpoints are never reinterpreted as TorchScript.
"""
from __future__ import annotations

import importlib
from pathlib import Path
import numpy as np

import torch
import torch.nn.functional as F


def import_factory(path: str):
    module, separator, name = path.partition(":")
    if not separator:
        raise ValueError("factory must be a module:callable import path")
    return getattr(importlib.import_module(module), name)


def speed_observations(obs: dict) -> dict:
    """Recover named cameras after RLinf's standard-key transport."""
    if all(k in obs for k in ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")):
        return obs
    wrists = obs.get("wrist_images")
    if obs.get("main_images") is None or wrists is None or wrists.ndim != 5 or wrists.shape[1] != 2:
        raise ValueError("Speed PPO requires main_images and two wrist_images (B,2,H,W,3)")
    return {**obs, "head_rgb": obs["main_images"],
            "left_wrist_rgb": wrists[:, 0], "right_wrist_rgb": wrists[:, 1]}


def prepare_rgb(obs, device, size, crops=None):
    """Real NHWC observations -> cropped/resized NCHW RGB, shared by both providers."""
    images = {}
    for name in ("head_rgb", "left_wrist_rgb", "right_wrist_rgb"):
        x = obs[name].to(device)
        if x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError(f"{name} must be batched NHWC RGB")
        was_byte = x.dtype == torch.uint8
        x = x.permute(0, 3, 1, 2).float()
        if was_byte:
            x = x / 255.0
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError(f"{name} float RGB must be finite and in [0,1]")
        crop = (crops or {}).get(name)
        if crop:
            top, left, height, width = map(int, crop)
            if min(top, left) < 0 or min(height, width) <= 0 or top + height > x.shape[-2] or left + width > x.shape[-1]:
                raise ValueError(f"invalid crop for {name}: {crop}")
            x = x[:, :, top:top + height, left:left + width]
        images[name] = F.interpolate(x, (size, size), mode="bilinear", align_corners=False)
    return images


def validate_feature_config(config: dict) -> None:
    """Fail before starting Ray/Kit when real frozen assets are absent."""
    if config.get("factory"):
        if not config.get("allow_test_features", False):
            raise ValueError("feature factory is test-only; explicitly set allow_test_features=true")
        import_factory(config["factory"])
        return
    missing = []
    for key in ("token_checkpoint", "dinov2_path", "reference_checkpoint"):
        value = config.get(key)
        expected = Path(value) if value else None
        exists = expected is not None and (expected.is_dir() if key == "dinov2_path" else expected.is_file())
        if not exists:
            missing.append(f"{key}: {value}")
    if missing:
        raise FileNotFoundError("缺少原始模型文件（应放入 assets/data/model/speed_rlt）：\n  "
                                + "\n  ".join(missing)
                                + "\n正式权重尚未提供；无权重的原模型测试请使用 scripts/test_speed_rlt.sh。")
    if config.get("reference_format") != "torchscript":
        raise ValueError("this production provider requires a TorchScript export; raw Duo checkpoint loading has not been validated")
    dino = Path(config["dinov2_path"])
    if not (dino / "config.json").is_file() or not any(dino.glob("*.safetensors")) and not any(dino.glob("*.bin")):
        raise FileNotFoundError(f"{dino}: expected local HuggingFace DINOv2 config.json and weights")


class FrozenSpeedFeatures:
    def __init__(self, config: dict, device):
        from .speed_rlt_native.token_encoder import TokenEncoder

        validate_feature_config(config)
        self.device = device
        self.encoder = TokenEncoder(config["token_checkpoint"], config.get("dinov2_path"), str(device))
        self.encoder.model.requires_grad_(False)
        self.encoder.dino.requires_grad_(False)
        if not torch.isfinite(self.encoder.std).all() or (self.encoder.std <= 0).any():
            raise ValueError("token normalization std must be finite and positive")
        if self.encoder.z_std is not None and (
            not torch.isfinite(self.encoder.z_std).all() or (self.encoder.z_std <= 0).any()
        ):
            raise ValueError("z normalization std must be finite and positive")
        self.config = config
        try:
            self.reference = torch.jit.load(config["reference_checkpoint"], map_location=device)
        except (RuntimeError, ValueError) as exc:
            raise ValueError("基础策略文件不是 TorchScript 导出；不能把原始 step_001000.pt 当成导出文件加载") from exc
        self.reference.to(device).eval()
        for parameter in self.reference.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, obs):
        images = prepare_rgb(obs, self.device, self.encoder.size, self.config.get("crops", {}))
        mapping = {"head_cam": "head_rgb", "left_cam": "left_wrist_rgb", "right_cam": "right_wrist_rgb"}
        z = [self.encoder({cam: images[key][i] for cam, key in mapping.items()})
             for i in range(obs["states"].shape[0])]
        states = obs["states"].to(self.device).float()
        # Export wrapper accepts the original camera names and board units.
        reference = self.reference({cam: images[key] for cam, key in mapping.items()}, states)
        return {"z_rl": torch.as_tensor(np.stack(z), device=self.device),
                "states": states, "ref_chunk": torch.as_tensor(reference, device=self.device)}
