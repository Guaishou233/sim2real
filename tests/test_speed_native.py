"""Original model/checkpoint equivalence and PPO adaptation, with synthetic test weights."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Dict

import pytest
import torch
from omegaconf import OmegaConf

from simulation_rl_infra.rlinf.models.speed_ppo import SpeedRltPPOPolicy, build_speed_ppo
from simulation_rl_infra.rlinf.models.speed_rlt_native.actor import ARM, Actor, ActorCfg, save
from simulation_rl_infra.rlinf.models.speed_rlt_native.token import RLTokenModel
from simulation_rl_infra.rlinf.models.speed_rlt_native.dino_tokens import weights_sha256
from simulation_rl_infra.rlinf.models.speed_rlt_native.token_encoder import TokenEncoder
from simulation_rl_infra.rlinf.models.speed_features import FrozenSpeedFeatures, validate_feature_config
from simulation_rl_infra.rlinf.models.speed_context import install_speed_context_transport


def small_model(**kwargs):
    return SpeedRltPPOPolicy({"native_actor": asdict(ActorCfg(z_dim=8, hidden=32)), **kwargs})


def test_native_core_is_byte_identical_to_recorded_source():
    from simulation_rl_infra.rlinf.models import speed_rlt_native
    root = Path(speed_rlt_native.__file__).parent
    source = json.loads((root / "SOURCE.json").read_text())
    for name, digest in source["files"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest


def test_original_actor_checkpoint_and_deterministic_outputs_are_preserved(tmp_path):
    original = Actor(ActorCfg(z_dim=8, hidden=32))
    torch.nn.init.normal_(original.net[-1].weight, std=.2)
    original.net[-1].bias.data.fill_(.3)
    path = tmp_path / "original_actor.pt"
    save(path, original, meta={"test_fixture": True})
    model = small_model(actor_checkpoint=str(path))
    assert original.state_dict().keys() == model.actor.state_dict().keys()
    obs = model.exercise_obs("cpu")
    obs["states"].normal_()
    obs["ref_chunk"].normal_()
    obs["off_now"].fill_(2.8)
    expected, _ = original(obs["z_rl"], obs["states"], obs["ref_chunk"], obs["off_now"])
    actual, _ = model.predict_action_batch(obs, mode="eval")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.equal(actual[..., [6, 13]], obs["ref_chunk"][..., [6, 13]])
    offsets = actual[..., ARM] - obs["ref_chunk"][..., ARM]
    assert offsets.abs().max() <= 3.000001
    assert (offsets - obs["off_now"][:, None]).abs().max() <= 1.000001
    with pytest.raises(ValueError, match="checkpoint cfg"):
        SpeedRltPPOPolicy({"actor_checkpoint": str(path)})


def test_knot_logprobs_counted_once_and_gradients_reach_original_actor():
    from simulation_rl_infra.rlinf.models.policy import exercise_ppo
    model = small_model()
    _, result = model.predict_action_batch(model.exercise_obs("cpu"), mode="train")
    cached = result["forward_inputs"]
    dist, _, _ = model._distribution(cached)
    expected = dist.log_prob(cached["action"]).sum((1, 2))
    actual = model(forward_inputs=cached)["logprobs"]
    torch.testing.assert_close(actual.sum((1, 2)), expected)
    assert (actual.abs().sum(-1) != 0).sum(1).tolist() == [3, 3]
    assert torch.equal(actual, result["prev_logprobs"])
    exercise_ppo(model, logprob_type="chunk_level", reward_type="chunk_level", action_dim=14)
    assert model.actor.net[-1].weight.grad.abs().sum() > 0
    assert model.actor_logstd.grad.abs().sum() > 0
    assert model.value_head[-1].weight.grad.abs().sum() > 0


def test_unsupported_layout_and_old_custom_weights_fail(tmp_path):
    for dim in (7, 16):
        with pytest.raises(ValueError, match="14D"):
            small_model(action_dim=dim)
    with pytest.raises(ValueError, match="ActorCfg.chunk"):
        small_model(num_action_chunks=4)
    path = tmp_path / "old_custom.pt"
    torch.save({"actor_mean.weight": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="retired custom"):
        build_speed_ppo({"model_path": str(path)})
    model = small_model()
    torch.save(model.state_dict_payload(), path)
    loaded = build_speed_ppo({"native_actor": asdict(model.actor.cfg), "model_path": str(path)})
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)


def test_offsets_follow_executed_ticks_repeated_bootstrap_and_partial_reset():
    model = small_model()
    obs = model.exercise_obs("cpu")
    del obs["off_now"]
    obs["speed_context"] = torch.tensor([[100, 0, 0, 0], [100, 1, 0, 0]])
    first, _ = model.predict_action_batch(obs, mode="train")
    end = first[:, -1, ARM] - obs["ref_chunk"][:, -1, ARM]
    obs["speed_context"][:, 3] = 30
    _, result = model.predict_action_batch(obs, mode="train")
    torch.testing.assert_close(result["forward_inputs"]["off_now"], end)
    # A value-only inference may be followed by real inference on the same obs.
    second, repeat = model.predict_action_batch(obs, mode="train")
    torch.testing.assert_close(repeat["forward_inputs"]["off_now"], end)
    end2 = second[:, -1, ARM] - obs["ref_chunk"][:, -1, ARM]
    obs["speed_context"] = torch.tensor([[100, 0, 1, 0], [100, 1, 0, 60]])
    _, result = model.predict_action_batch(obs, mode="train")
    assert not result["forward_inputs"]["off_now"][0].any()
    torch.testing.assert_close(result["forward_inputs"]["off_now"][1], end2[1])
    # Delayed terminal bootstrap from env 0's previous episode retains its offset.
    obs["speed_context"] = torch.tensor([[100, 0, 0, 60], [100, 1, 0, 60]])
    _, result = model.predict_action_batch(obs, mode="train")
    torch.testing.assert_close(result["forward_inputs"]["off_now"], end2)
    with pytest.raises(RuntimeError, match="reset environment"):
        model.predict_action_batch(obs, mode="eval")


def test_context_transport_and_partial_reset(monkeypatch):
    from rlinf.data.schema.embodied_types import EnvOutput
    from simulation_rl_infra.rlinf.tasks.base import SimRLInfraIsaaclabTaskEnv
    from simulation_rl_infra.rlinf.tasks.box_flip import SimRLInfraBoxFlipEnv
    env = SimRLInfraBoxFlipEnv.__new__(SimRLInfraBoxFlipEnv)
    env.cfg = OmegaConf.create({"init_params": {"speed_context": True}})
    env.num_envs, env.task_description, env.enable_cameras = 2, "flip", False
    obs = {"policy": {"joint_state": torch.zeros(2, 14), "box_state": torch.zeros(2, 7)}}
    monkeypatch.setattr(SimRLInfraIsaaclabTaskEnv, "reset", lambda self, **kw: (self._wrap_obs(obs), {}))
    monkeypatch.setattr(SimRLInfraIsaaclabTaskEnv, "step", lambda self, *a, **kw: self._wrap_obs(obs))
    initial, _ = env.reset()
    assert initial["speed_context"][:, 2:].tolist() == [[0, 0], [0, 0]]
    stepped = env.step(torch.zeros(2, 14))
    assert stepped["speed_context"][:, 3].tolist() == [1, 1]
    reset, _ = env.reset(env_ids=torch.tensor([1]))
    assert reset["speed_context"][:, 2:].tolist() == [[0, 1], [1, 0]]
    install_speed_context_transport()
    transport = EnvOutput(obs=reset).to_dict()["obs"]
    assert torch.equal(transport["speed_context"], reset["speed_context"])


class FixtureReference(torch.nn.Module):
    """Synthetic fixture ONLY; never packaged as a trained Duo model."""
    def forward(self, images: Dict[str, torch.Tensor], states: torch.Tensor):
        return states[:, None].repeat(1, 30, 1) + images["head_cam"].mean() * 0


def test_local_token_weights_normalization_hash_and_frozen_reference(tmp_path):
    from transformers import Dinov2Config, Dinov2Model
    dino_path = tmp_path / "dinov2"
    Dinov2Model(Dinov2Config(hidden_size=24, num_hidden_layers=1, num_attention_heads=3,
                            image_size=28, patch_size=14)).save_pretrained(dino_path)
    token = RLTokenModel(n_tokens=15, d_in=24, d=16, heads=4, enc_layers=1,
                         dec_layers=1, z_dim=8, decoder="parallel")
    ck = {"config": token.config, "model": token.state_dict(), "grid": 2, "image_size": 28,
          "token_mean": torch.zeros(15, 24), "token_std": torch.ones(15, 24),
          "z_mean": torch.full((8,), .2), "z_std": torch.full((8,), 2.),
          "dinov2_sha256": weights_sha256(dino_path)}
    token_path, ref_path = tmp_path / "token.pt", tmp_path / "reference.pt"
    torch.save(ck, token_path)
    torch.jit.script(FixtureReference()).save(str(ref_path))
    config = {"token_checkpoint": str(token_path), "dinov2_path": str(dino_path),
              "reference_checkpoint": str(ref_path), "reference_format": "torchscript"}
    provider = FrozenSpeedFeatures(config, "cpu")
    encoder = TokenEncoder(str(token_path), str(dino_path), "cpu")
    obs = {key: torch.randint(256, (2, 28, 28, 3), dtype=torch.uint8)
           for key in ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")}
    obs["states"] = torch.randn(2, 14)
    actual = provider(obs)
    cams = {cam: obs[key][0].permute(2, 0, 1).float() / 255
            for cam, key in zip(("head_cam", "left_cam", "right_cam"),
                                ("head_rgb", "left_wrist_rgb", "right_wrist_rgb"))}
    torch.testing.assert_close(actual["z_rl"][0], torch.from_numpy(encoder(cams)))
    assert not actual["z_rl"].requires_grad
    assert all(not p.requires_grad for p in provider.encoder.model.parameters())
    assert all(not p.requires_grad for p in provider.encoder.dino.parameters())
    assert all(not p.requires_grad for p in provider.reference.parameters())
    torch.testing.assert_close(actual["ref_chunk"], obs["states"][:, None].repeat(1, 30, 1))
    ck["dinov2_sha256"] = "wrong"
    torch.save(ck, token_path)
    with pytest.raises(SystemExit, match="sha256"):
        TokenEncoder(str(token_path), str(dino_path), "cpu")


def test_missing_weights_and_silent_test_substitution_are_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="token_checkpoint"):
        validate_feature_config({"token_checkpoint": str(tmp_path / "missing.pt")})
    with pytest.raises(ValueError, match="test-only"):
        validate_feature_config({"factory": "something:fake"})
