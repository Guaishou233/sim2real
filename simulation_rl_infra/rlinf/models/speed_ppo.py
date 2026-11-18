"""RLinf PPO adapter around the original Speed-RLtoken correction Actor.

Actor.net, feature scaling, bounded knots and interpolation are the upstream model.
Only latent Gaussian exploration and V(s) are PPO additions. Each knot log density
is counted once per decision; gripper actions remain the frozen base policy's.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Normal

from .policy import BasePolicy, _ROLLOUT_MODE, _cfg_value
from .speed_features import FrozenSpeedFeatures, import_factory, speed_observations
from .speed_context import OffsetHistory
from .speed_rlt_native.actor import ARM, Actor, ActorCfg, _mlp, profile, rel, state_x

MODEL_ROOT = Path(__file__).resolve().parents[3] / "assets/data/model/speed_rlt"


def read_actor_cfg(cfg):
    native = _cfg_value(cfg, "native_actor", None)
    if native is None:
        path = Path(_cfg_value(cfg, "actor_config_path", MODEL_ROOT / "actor_config.json"))
        native = json.loads(path.read_text())
    return ActorCfg(**dict(native))


class SpeedRltPPOPolicy(nn.Module, BasePolicy):
    def __init__(self, cfg):
        super().__init__()
        self.torch_compile_enabled = False
        self.kind = "speed_rlt_ppo"
        native = read_actor_cfg(cfg)
        self.action_dim = int(_cfg_value(cfg, "action_dim", 14))
        self.state_dim = int(_cfg_value(cfg, "state_dim", 14))
        self.num_action_chunks = int(_cfg_value(cfg, "num_action_chunks", native.chunk))
        self.z_dim = native.z_dim
        if self.action_dim != 14 or self.state_dim != 14:
            raise ValueError("Original Speed-RLtoken Actor requires 14D states/actions (two 6-joint arms + grippers); no padding or weight reshaping")
        if self.num_action_chunks != native.chunk:
            raise ValueError("num_action_chunks must match original ActorCfg.chunk / checkpoint")
        if not 1 <= native.knots <= native.chunk or min(native.max_off, native.max_change) <= 0:
            raise ValueError("invalid native ActorCfg knots/chunk/bounds")
        self.actor = Actor(native)
        # Q(s,a) from TD3 is not V(s). Reuse upstream MLP construction for a new PPO value estimator.
        self.value_head = _mlp(native.x_dim, native.hidden, 1)
        self.actor_logstd = nn.Parameter(torch.full((native.knots, len(ARM)), float(_cfg_value(cfg, "initial_logstd", -2.0))))
        self.feature_config = dict(_cfg_value(cfg, "features", {}))
        self._provider = None
        self._offset_history = OffsetHistory(native.chunk)
        path = _cfg_value(cfg, "actor_checkpoint", None)
        if path:
            self.load_native_actor(torch.load(path, map_location="cpu", weights_only=False))

    def load_native_actor(self, payload):
        if payload.get("cfg") != asdict(self.actor.cfg) or "actor" not in payload:
            raise ValueError("native actor checkpoint cfg must exactly match actor_config.json")
        self.actor.load_state_dict(payload["actor"], strict=True)

    def state_dict_payload(self):
        return {"format": "speed_rlt_native_ppo_v1", "native_actor": asdict(self.actor.cfg),
                "state_dict": self.state_dict()}

    def _condition(self, batch):
        p = next(self.parameters())
        x = {key: torch.as_tensor(batch[key], device=p.device, dtype=p.dtype)
             for key in ("z_rl", "states", "ref_chunk", "off_now")}
        b = x["states"].shape[0]
        if x["z_rl"].shape != (b, self.z_dim) or x["states"].shape != (b, 14) or x["off_now"].shape != (b, 12):
            raise ValueError("native Speed-RLtoken requires z_rl(B,Z), states(B,14), off_now(B,12)")
        ref = x["ref_chunk"]
        if ref.ndim != 3 or ref.shape[0] != b or ref.shape[1] < self.num_action_chunks or ref.shape[2] != 14:
            raise ValueError("reference must be (B, horizon >= ActorCfg.chunk, 14)")
        x["ref_chunk"] = ref[:, :self.num_action_chunks]
        if not all(torch.isfinite(t).all() for t in x.values()):
            raise ValueError("nonfinite Speed-RLtoken features")
        if (x["off_now"].abs() > self.actor.cfg.max_off + 1e-5).any():
            raise ValueError("offset in force exceeds original ActorCfg.max_off")
        return x

    def _distribution(self, batch):
        x = self._condition(batch)
        c = self.actor.cfg
        h = state_x(c, x["z_rl"], x["states"], x["off_now"])
        mean = self.actor.net(torch.cat([h, rel(c, x["ref_chunk"], x["states"])], 1))
        mean = mean.view(-1, c.knots, len(ARM))
        return Normal(mean, self.actor_logstd.clamp(-5, 1).exp()), self.value_head(h), x

    def _log_slots(self, knot_values):
        # RLinf reduces (B,C,D) to a single chunk likelihood. Put each knot in one
        # slot; interpolation introduces no additional independent random actions.
        c = self.actor.cfg
        out = knot_values.new_zeros((knot_values.shape[0], c.chunk, 14))
        for k in range(c.knots):
            tick = round((k + 1) * c.chunk / c.knots) - 1
            out[:, tick, ARM] = knot_values[:, k]
        return out

    def _commands(self, x, latent):
        c = self.actor.cfg
        knots = c.max_off * latent.tanh()
        off = x["off_now"][:, None]
        knots = torch.maximum(torch.minimum(knots, off + c.max_change), off - c.max_change)
        knots = knots.clamp(-c.max_off, c.max_off)
        offsets = profile(c, x["off_now"], knots)
        commands = x["ref_chunk"].clone()
        commands[:, :, ARM] += offsets
        return commands, offsets

    def forward(self, forward_inputs=None, compute_logprobs=True, compute_entropy=True, compute_values=True, **kwargs):
        return self.default_forward(forward_inputs, compute_logprobs, compute_entropy, compute_values, **kwargs)

    def default_forward(self, forward_inputs=None, compute_logprobs=True, compute_entropy=True, compute_values=True, **kwargs):
        dist, values, _ = self._distribution(forward_inputs)
        out = {}
        if compute_logprobs:
            latent = forward_inputs["action"].to(dist.mean).reshape_as(dist.mean)
            out["logprobs"] = self._log_slots(dist.log_prob(latent))
        if compute_entropy:
            out["entropy"] = self._log_slots(dist.entropy())
        if compute_values:
            out["values"] = values
        return out

    @torch.no_grad()
    def predict_action_batch(self, env_obs, mode=None, calculate_logprobs=True, calculate_values=True, **kwargs):
        mode = mode or _ROLLOUT_MODE["mode"]
        context = env_obs.get("speed_context")
        if "z_rl" in env_obs and "ref_chunk" in env_obs:
            features = dict(env_obs)
        else:
            if self._provider is None:
                device = next(self.parameters()).device
                factory = self.feature_config.get("factory")
                if factory and not self.feature_config.get("allow_test_features", False):
                    raise ValueError("custom feature factories are test-only; set allow_test_features explicitly")
                provider = (import_factory(factory)(self.feature_config, device) if factory
                            else FrozenSpeedFeatures(self.feature_config, device))
                if isinstance(provider, nn.Module):
                    provider.to(device).eval()
                    for parameter in provider.parameters():
                        parameter.requires_grad_(False)
                object.__setattr__(self, "_provider", provider)
            features = dict(self._provider(speed_observations(env_obs)))
        if "off_now" not in features:
            if context is None:
                raise ValueError("Speed rollout requires speed_context for offset continuity and episode reset")
            features["off_now"] = self._offset_history.before(context, mode)
        dist, values, cached = self._distribution(features)
        latent = dist.sample() if mode == "train" else dist.mean
        commands, offsets = self._commands(cached, latent)
        if context is not None:
            self._offset_history.record(context, mode, cached["off_now"], offsets)
        return commands, {
            "prev_logprobs": self._log_slots(dist.log_prob(latent)),
            "prev_values": values,
            "forward_inputs": {**{k: v.detach().clone() for k, v in cached.items()}, "action": latent.clone()},
        }

    def exercise_obs(self, device):
        """Synthetic features ONLY for dry-run/unit tests; no claim of trained weights."""
        return {"z_rl": torch.randn(2, self.z_dim, device=device),
                "states": torch.zeros(2, 14, device=device),
                "ref_chunk": torch.zeros(2, self.num_action_chunks, 14, device=device),
                "off_now": torch.zeros(2, 12, device=device)}


def build_speed_ppo(cfg, torch_dtype=None):
    model = SpeedRltPPOPolicy(cfg)
    path = _cfg_value(cfg, "model_path", "")
    if path:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "actor" in payload:
            model.load_native_actor(payload)
        else:
            if isinstance(payload, dict) and "native_actor" in payload and payload["native_actor"] != asdict(model.actor.cfg):
                raise ValueError("PPO checkpoint native_actor config mismatch")
            state = payload.get("state_dict", payload)
            if any(k.startswith(("backbone.", "actor_mean.")) for k in state):
                raise ValueError("retired custom residual network is not the original Speed-RLtoken Actor")
            model.load_state_dict(state, strict=True)
    return model.to(dtype=torch_dtype) if torch_dtype is not None else model
