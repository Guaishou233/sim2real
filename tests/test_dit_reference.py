"""Weight-free tests of the real DIT_Yuqi/Speed-RLtoken inference path."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from simulation_rl_infra.rlinf.models.duo_reference import (
    CAMERA_KEYS, TEST_CONFIG, RandomNativeFeatures, build_random_features,
)
from simulation_rl_infra.rlinf.models.speed_features import prepare_rgb
from simulation_rl_infra.rlinf.models.speed_ppo import SpeedRltPPOPolicy


@pytest.fixture(autouse=True)
def forbid_weight_loads(monkeypatch):
    from transformers import Dinov2Model
    def forbidden(*args, **kwargs):
        raise AssertionError("no model weights may be loaded/downloaded in this test")
    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(torch.jit, "load", forbidden)
    monkeypatch.setattr(torch.hub, "load", forbidden)
    monkeypatch.setattr(Dinov2Model, "from_pretrained", forbidden)


@pytest.fixture
def settings():
    cfg = json.loads(TEST_CONFIG.read_text())
    cfg["dino"].update(hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                       image_size=28, mlp_ratio=2)
    cfg["duo"].update(img_size=28, encoder_pool=1, dim=32, layers=4, heads=2,
                      cross_layers="2,4", sample_steps=3, future_grid=1,
                      future_dim=32, future_layer=2)
    cfg["token"].update(n_tokens=15, d_in=32, d=32, heads=4, enc_layers=1, dec_layers=1)
    cfg["token_grid"] = 2
    return cfg


def observations(size=28):
    obs = {key: torch.randint(256, (2, size, size, 3), dtype=torch.uint8)
           for key in ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")}
    obs["states"] = torch.arange(14, dtype=torch.float32).expand(2, -1).clone()
    obs["speed_context"] = torch.tensor([[123, 0, 0, 0], [123, 1, 0, 0]])
    return obs


def test_original_dit_files_are_unchanged():
    from simulation_rl_infra.rlinf.models import dit_yuqi_native
    root = Path(dit_yuqi_native.__file__).parent
    source = json.loads((root / "SOURCE.json").read_text())
    for path, digest in source["files"].items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest


def test_supplied_model_defaults_are_full_size():
    cfg = json.loads(TEST_CONFIG.read_text())
    assert cfg["duo"]["dim"] == 512 and cfg["duo"]["layers"] == 8
    assert cfg["duo"]["chunk"] == 50 and cfg["duo"]["sample_steps"] == 10
    assert cfg["dino"]["hidden_size"] == 768 and cfg["dino"]["num_hidden_layers"] == 12
    assert cfg["duo"]["state_dim"] == 16 and cfg["token"]["z_dim"] == 256


def test_real_duo_token_shapes_and_frozen_parameters(settings):
    provider = RandomNativeFeatures(settings)
    out = provider(observations())
    assert out["z_rl"].shape == (2, 256)
    assert out["ref_chunk"].shape == (2, 50, 14)
    assert torch.isfinite(out["z_rl"]).all() and torch.isfinite(out["ref_chunk"]).all()
    assert all(not p.requires_grad for p in provider.parameters())
    provider.train()
    assert not provider.training and not provider.reference.policy.training
    keys = provider.reference.policy.state_dict()
    for key in ("L.enc.vit.embeddings.patch_embeddings.projection.weight", "R.cam_embed",
                "xL.2.attn.q.weight", "xR.4.gain", "L.fut_head.1.weight"):
        assert key in keys


def test_camera_mapping_presence_flags_and_delta_conversion(settings):
    provider = RandomNativeFeatures(settings)
    obs = observations()
    images = prepare_rgb(obs, "cpu", 28)
    cams = dict(zip(CAMERA_KEYS, images.values()))
    reference = provider.reference
    batch = reference.prepare_batch(cams, obs["states"])
    assert batch["proprio"].shape == (2, 1, 16)
    assert torch.equal(batch["proprio"][..., -2:], torch.ones(2, 1, 2))
    for cam, key in CAMERA_KEYS.items():
        torch.testing.assert_close(batch[key][:, 0], cams[cam])
    assert batch["contact_gate"].tolist() == [1., 1.]
    normalized = torch.zeros(2, 50, 14)
    commands = reference.absolute_targets(normalized, obs["states"])
    ids = [i for i in range(14) if i not in (6, 13)]
    torch.testing.assert_close(commands[..., ids], obs["states"][:, None, ids].expand(-1, 50, -1))
    assert torch.equal(commands[..., [6, 13]], torch.full((2, 50, 2), 50.))
    reference.action_mode = "abs"
    assert not reference.absolute_targets(normalized, obs["states"])[..., ids].any()


def test_reference_uses_original_sampler_without_changing_output(settings):
    provider = RandomNativeFeatures(settings)
    obs = observations()
    cams = dict(zip(CAMERA_KEYS, prepare_rgb(obs, "cpu", 28).values()))
    ref = provider.reference
    batch = ref.prepare_batch(cams, obs["states"])
    raw = ref.policy.predict_chunk(batch, generator=torch.Generator().manual_seed(settings["seed"]))
    expected = ref.absolute_targets(raw, obs["states"])
    torch.testing.assert_close(ref(cams, obs["states"]), expected, atol=0, rtol=0)


def test_visual_features_use_actual_camera_pixels(settings):
    provider = RandomNativeFeatures(settings)
    obs = observations()
    out = provider(obs)
    changed = {**obs, "left_wrist_rgb": torch.zeros_like(obs["left_wrist_rgb"])}
    assert not torch.allclose(out["z_rl"], provider(changed)["z_rl"])
    def encode(o):
        cams = dict(zip(CAMERA_KEYS, prepare_rgb(o, "cpu", 28).values()))
        batch = provider.reference.prepare_batch(cams, obs["states"])
        return provider.reference.policy.encode_observations(batch)
    a, b = encode(obs), encode(changed)
    assert not torch.allclose(a["L"]["obs"], b["L"]["obs"])
    torch.testing.assert_close(a["R"]["obs"], b["R"]["obs"])


def test_actual_features_reach_ppo_and_remain_excluded_from_optimizer(settings, tmp_path):
    from simulation_rl_infra.rlinf.models.policy import exercise_ppo
    path = tmp_path / "random_models.json"
    path.write_text(json.dumps(settings))
    features = {"factory": "simulation_rl_infra.rlinf.models.duo_reference:build_random_features",
                "allow_test_features": True, "random_test_config": str(path)}
    model = SpeedRltPPOPolicy({"features": features})
    obs = observations()
    loss = exercise_ppo(model, logprob_type="chunk_level", reward_type="chunk_level",
                        action_dim=14, observations=obs)
    assert isinstance(loss, float)
    assert model._provider.calls == 1
    assert model.actor.net[-1].weight.grad.abs().sum() > 0
    assert model.value_head[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model._provider.parameters())
    frozen_ids = {id(p) for p in model._provider.parameters()}
    assert not frozen_ids.intersection(id(p) for p in model.parameters())
    assert not any(k.startswith("_provider.") for k in model.state_dict())


def test_test_mode_is_explicit(settings, tmp_path):
    with pytest.raises(ValueError, match="explicit"):
        build_random_features({}, "cpu")
    settings["test_only"] = False
    path = tmp_path / "wrong_mode.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="test_only"):
        build_random_features({"allow_test_features": True, "random_test_config": str(path)}, "cpu")
