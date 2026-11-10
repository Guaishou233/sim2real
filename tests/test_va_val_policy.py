"""VA / VAL 策略与 7 维动作展开。"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation_rl_infra.rlinf.action_interface import control_spec, expand_policy_action
from simulation_rl_infra.rlinf.models.policy import ChunkVisionPolicy, build_policy, load_policy
from simulation_rl_infra.rlinf.tasks.base import SimRLInfraIsaaclabTaskEnv


def test_xyzw_identity_is_zero_axis_angle() -> None:
    from simulation_rl_infra.rlinf.utils import quat_xyzw_to_axis_angle

    axis_angle = quat_xyzw_to_axis_angle(torch.tensor([[0.0, 0.0, 0.0, 1.0]]))
    assert torch.allclose(axis_angle, torch.zeros(1, 3), atol=1e-5)


def test_control_spec_and_expand() -> None:
    pick = control_spec("SimRL-Infra-PickPlace-OpenArm-v0")
    assert pick.active_side == "right"
    assert pick.bimanual is False
    assert pick.env_action_dim == 7
    action = torch.tensor([[0.1, 0.2, 0.0, 0.0, 0.3, 0.0, -1.0]])
    assert expand_policy_action(action, pick).shape == (1, 7)

    box = control_spec("SimRL-Infra-BimanualBox-OpenArm-v0")
    expanded = expand_policy_action(action, box)
    assert expanded.shape == (1, 14)
    assert torch.allclose(expanded[0, 1], torch.tensor(-0.2))
    assert torch.allclose(expanded[0, 6:12], action[0, :6])

    piper = control_spec("SimRL-Infra-PickPlace-Piper-v0")
    assert piper.active_side == "left"
    assert piper.wrist_body == "left_link6"


def test_wrap_obs_matches_rlinf_keys() -> None:
    env = SimRLInfraIsaaclabTaskEnv.__new__(SimRLInfraIsaaclabTaskEnv)
    env.num_envs = 2
    env.task_description = "pick the box"
    env.camera_height = 4
    env.camera_width = 5
    env.front_cam_key = "front_camera"
    env.wrist_cam_key = "wrist_camera"
    obs = {
        "policy": {
            "front_camera": torch.zeros(2, 4, 5, 3),
            "wrist_camera": torch.ones(2, 4, 5, 3),
            "eef_pos": torch.tensor([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]]),
            "eef_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]),
            "gripper_pos": torch.zeros(2, 2),
        }
    }
    wrapped = env._wrap_obs(obs)
    assert wrapped["main_images"].shape == (2, 4, 5, 3)
    assert torch.equal(wrapped["images"], wrapped["main_images"])
    assert wrapped["wrist_images"].shape == (2, 4, 5, 3)
    assert wrapped["states"].shape == (2, 7)
    assert wrapped["task_descriptions"] == ["pick the box", "pick the box"]
    assert torch.allclose(wrapped["states"][0, :3], torch.tensor([0.1, 0.2, 0.3]))


def _obs(batch: int = 2, image: int = 16, text: str = "pick") -> dict:
    return {
        "main_images": torch.rand(batch, image, image, 3),
        "wrist_images": torch.rand(batch, image, image, 3),
        "states": torch.randn(batch, 7),
        "task_descriptions": [text, text + "-b"][:batch],
    }


def test_scratch_va_builds_and_missing_file_fails() -> None:
    model = build_policy(
        {
            "model_type": "va",
            "model_path": "",
            "image_size": 16,
            "hidden_dim": 32,
            "num_action_chunks": 1,
        }
    )
    assert model.kind == "va"
    try:
        build_policy({"model_type": "val", "model_path": "/tmp/simrl-missing-val.pt"})
    except FileNotFoundError as exc:
        assert "checkpoint" in str(exc)
        return
    raise AssertionError("missing checkpoint file should fail")


def test_va_ignores_language_and_val_uses_it() -> None:
    cfg = {
        "action_dim": 7,
        "state_dim": 7,
        "num_action_chunks": 4,
        "image_size": 16,
        "hidden_dim": 32,
    }
    va = ChunkVisionPolicy(cfg, use_language=False)
    val = ChunkVisionPolicy(cfg, use_language=True)
    obs_a = _obs(text="pick the box")
    obs_b = {**obs_a, "task_descriptions": ["place the box", "place the box"]}
    va_a, _ = va.predict_action_batch(obs_a, mode="eval")
    va_b, _ = va.predict_action_batch(obs_b, mode="eval")
    assert va_a.shape == (2, 4, 7)
    assert torch.allclose(va_a, va_b)
    val_a, extra = val.predict_action_batch(obs_a, mode="eval")
    val_b, _ = val.predict_action_batch(obs_b, mode="eval")
    assert val_a.shape == (2, 4, 7)
    assert not torch.allclose(val_a, val_b)
    assert extra["prev_logprobs"].shape == (2, 4, 7)
    assert extra["prev_values"].shape == (2, 1)


def test_policy_backward_and_checkpoint(tmp_path: Path) -> None:
    cfg = {
        "action_dim": 7,
        "state_dim": 7,
        "num_action_chunks": 4,
        "image_size": 16,
        "hidden_dim": 32,
    }
    model = ChunkVisionPolicy(cfg, use_language=True)
    obs = _obs()
    actions, result = model.predict_action_batch(obs, mode="train")
    out = model(forward_inputs=result["forward_inputs"])
    loss = -out["logprobs"].mean() + out["values"].square().mean()
    loss.backward()
    assert model.actor_mean.weight.grad is not None
    path = tmp_path / "val.pt"
    torch.save(model.state_dict_payload(), path)
    loaded = load_policy(str(path), kind="vla")
    again, _ = loaded.predict_action_batch(obs, mode="eval")
    with torch.inference_mode():
        expected, _ = model.predict_action_batch(obs, mode="eval")
    assert torch.allclose(again, expected, atol=1e-5)


def test_cameras_off_keeps_states_only() -> None:
    env = SimRLInfraIsaaclabTaskEnv.__new__(SimRLInfraIsaaclabTaskEnv)
    env.num_envs = 1
    env.task_description = "pick"
    env.enable_cameras = False
    env.camera_height = 4
    env.camera_width = 5
    env.front_cam_key = "front_camera"
    env.wrist_cam_key = "wrist_camera"
    obs = {
        "policy": {
            "eef_pos": torch.zeros(1, 3),
            "eef_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
            "gripper_pos": torch.zeros(1, 1),
        }
    }
    wrapped = env._wrap_obs(obs)
    assert wrapped["states"].shape == (1, 7)
    assert "main_images" not in wrapped
    assert "wrist_images" not in wrapped


def test_rollout_mode_bridge_selects_eval() -> None:
    from simulation_rl_infra.rlinf.models.policy import _ROLLOUT_MODE

    cfg = {
        "action_dim": 7,
        "state_dim": 7,
        "num_action_chunks": 1,
        "image_size": 16,
        "hidden_dim": 32,
    }
    model = ChunkVisionPolicy(cfg, use_language=False)
    obs = _obs(image=16)
    expected, _ = model.predict_action_batch(obs, mode="eval")
    previous = _ROLLOUT_MODE["mode"]
    _ROLLOUT_MODE["mode"] = "eval"
    try:
        got, _ = model.predict_action_batch(obs)
    finally:
        _ROLLOUT_MODE["mode"] = previous
    assert torch.allclose(got, expected)


def test_register_exposes_va_val_and_ppo_step() -> None:
    try:
        from omegaconf import OmegaConf
        from rlinf.config import EMBODIED_MODEL, SupportedModel
        from rlinf.models import get_model
    except ImportError:
        return
    from simulation_rl_infra.rlinf.extension import register
    from simulation_rl_infra.rlinf.models.policy import exercise_ppo

    register()
    assert SupportedModel("gr00t") in EMBODIED_MODEL
    assert SupportedModel("va") in EMBODIED_MODEL
    assert SupportedModel("val") in EMBODIED_MODEL
    assert SupportedModel("vla") in EMBODIED_MODEL
    assert SupportedModel("mlp_policy") in EMBODIED_MODEL

    cfg = OmegaConf.create(
        {
            "model_type": "val",
            "model_path": "",
            "precision": "32",
            "is_lora": False,
            "add_value_head": True,
            "action_dim": 7,
            "state_dim": 7,
            "num_action_chunks": 4,
            "image_size": 16,
            "hidden_dim": 32,
            "load_to_device": False,
        }
    )
    model = get_model(cfg)
    loss = exercise_ppo(model, logprob_type="chunk_level", reward_type="chunk_level", action_dim=7)
    assert loss == loss

    mlp_cfg = OmegaConf.create(
        {
            "model_type": "mlp_policy",
            "precision": "32",
            "is_lora": False,
            "obs_dim": 7,
            "action_dim": 7,
            "num_action_chunks": 1,
            "add_value_head": True,
            "add_q_head": False,
            "load_to_device": False,
        }
    )
    mlp = get_model(mlp_cfg)
    states = torch.randn(2, 7)
    actions, _extra = mlp.predict_action_batch({"states": states}, mode="eval")
    assert actions.shape == (2, 1, 7)
    mlp_loss = exercise_ppo(mlp, logprob_type="action_level", reward_type="action_level", action_dim=7)
    assert mlp_loss == mlp_loss
