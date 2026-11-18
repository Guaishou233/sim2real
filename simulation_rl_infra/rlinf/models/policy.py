"""VA / VAL 策略。

VA 只看主相机、腕相机和配置维度的本体状态。
VAL 在此之外读任务指令。两者输出 N×action_dim 的关节目标块，供 RLinf PPO 训练。
`vla` 与 `val` 是同一个模型。没有 checkpoint 时从随机初始化开始训练。
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

try:
    from rlinf.models.embodiment.base_policy import BasePolicy
except ImportError:

    class BasePolicy:  # type: ignore[no-redef]
        """没有 RLinf 时的空基类，接口仍由本文件实现。"""


# RLinf 只给内置 model_type 转发 rollout 的 train/eval。
# 用普通 dict，避免 ContextVar 让 Ray 无法序列化 rollout worker。
_ROLLOUT_MODE = {"mode": "train"}
_ORIGINAL_PREDICT = None


def _cfg_value(cfg: Any, key: str, default: Any) -> Any:
    if isinstance(cfg, Mapping):
        value = cfg.get(key, default)
    elif hasattr(cfg, "get"):
        value = cfg.get(key, default)
    else:
        value = getattr(cfg, key, default)
    return default if value is None else value


def normalize_kind(kind: str) -> str:
    name = str(kind).strip().lower()
    if name == "vla":
        return "val"
    if name not in {"va", "val"}:
        raise ValueError(f"Unknown policy kind {kind!r}, expect va or val")
    return name


class ChunkVisionPolicy(nn.Module, BasePolicy):
    """卷积编码双路图像，高斯头输出动作块，并带 PPO 用的 value head。"""

    def __init__(self, cfg: Any, *, use_language: bool) -> None:
        super().__init__()
        self.torch_compile_enabled = False
        self.use_language = use_language
        self.kind = "val" if use_language else "va"
        self.action_dim = int(_cfg_value(cfg, "action_dim", 0))
        self.state_dim = int(_cfg_value(cfg, "state_dim", self.action_dim))
        if self.action_dim < 1 or self.state_dim < 1:
            raise ValueError("configure positive action_dim and state_dim for joint targets")
        self.num_action_chunks = int(_cfg_value(cfg, "num_action_chunks", 4))
        self.image_size = int(_cfg_value(cfg, "image_size", 64))
        hidden = int(_cfg_value(cfg, "hidden_dim", 256))
        self.lang_dim = 32 if use_language else 0
        self._lang_tokens = 8

        self.encoder = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        if use_language:
            self.lang_embed = nn.Embedding(257, self.lang_dim)
        fused = 64 + self.state_dim + self.lang_dim
        self.backbone = nn.Sequential(
            nn.Linear(fused, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        out_dim = self.num_action_chunks * self.action_dim
        self.actor_mean = nn.Linear(hidden, out_dim)
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.zeros_(self.actor_mean.bias)
        self.actor_logstd = nn.Parameter(torch.full((1, out_dim), -0.5))
        self.value_head = nn.Linear(hidden, 1)

    def export_config(self) -> dict[str, Any]:
        return {
            "action_interface": "joint_targets",
            "kind": self.kind,
            "action_dim": self.action_dim,
            "state_dim": self.state_dim,
            "num_action_chunks": self.num_action_chunks,
            "image_size": self.image_size,
            "hidden_dim": int(self.backbone[0].out_features),
        }

    def state_dict_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "config": self.export_config(), "state_dict": self.state_dict()}

    def preprocess_env_obs(self, env_obs: Mapping[str, Any]) -> dict[str, torch.Tensor | list[str]]:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        states = torch.as_tensor(env_obs["states"], device=device, dtype=dtype)
        if states.shape[-1] != self.state_dim:
            raise ValueError(f"states dim must be {self.state_dim}, got {tuple(states.shape)}")
        images = _stack_views(
            env_obs.get("main_images", env_obs.get("images")),
            env_obs.get("wrist_images"),
            batch=int(states.shape[0]),
            image_size=self.image_size,
            device=device,
            dtype=dtype,
        )
        texts = list(env_obs.get("task_descriptions") or [""] * int(states.shape[0]))
        return {"images": images, "states": states, "task_descriptions": texts}

    def forward(
        self,
        forward_inputs=None,
        compute_logprobs=True,
        compute_entropy=True,
        compute_values=True,
        **kwargs,
    ):
        forward_type = kwargs.pop("forward_type", None)
        if forward_type not in (None, "default"):
            name = getattr(forward_type, "value", forward_type)
            if name not in (None, "default"):
                raise NotImplementedError(f"VA/VAL 只实现 PPO default forward，收到 {name}")
        if forward_inputs is None:
            forward_inputs = kwargs.get("forward_inputs")
        return self.default_forward(
            forward_inputs,
            compute_logprobs=compute_logprobs,
            compute_entropy=compute_entropy,
            compute_values=compute_values,
        )

    def default_forward(self, forward_inputs, compute_logprobs=True, compute_entropy=True, compute_values=True, **kwargs):
        features = self._features(forward_inputs)
        action = forward_inputs["action"]
        if action.shape[-1] != self.num_action_chunks * self.action_dim:
            action = action.reshape(action.shape[0], -1)
        mean, logstd = self._mean_logstd(features)
        dist = Normal(mean, logstd.exp())
        output: dict[str, torch.Tensor] = {}
        if compute_logprobs:
            output["logprobs"] = dist.log_prob(action).reshape(-1, self.num_action_chunks, self.action_dim)
        if compute_entropy:
            output["entropy"] = dist.entropy().reshape(-1, self.num_action_chunks, self.action_dim)
        if compute_values:
            output["values"] = self.value_head(features)
        return output

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs,
        calculate_logprobs: bool = True,
        calculate_values: bool = True,
        return_obs: bool = True,
        mode: str | None = None,
        **kwargs,
    ):
        # 显式 mode 优先。RLinf rollout 不把 mode 传给自定义模型时，用桥接写入的值。
        if mode is None:
            mode = kwargs.get("mode")
        if mode is None:
            mode = _ROLLOUT_MODE["mode"]
        processed = self.preprocess_env_obs(env_obs)
        features = self._features(processed)
        mean, logstd = self._mean_logstd(features)
        dist = Normal(mean, logstd.exp())
        flat = dist.sample() if mode == "train" else mean
        chunk_actions = flat.reshape(-1, self.num_action_chunks, self.action_dim)
        logprobs = dist.log_prob(flat).reshape(-1, self.num_action_chunks, self.action_dim)
        values = self.value_head(features) if calculate_values else torch.zeros(flat.shape[0], 1, device=flat.device)
        forward_inputs = {
            "action": flat,
            "images": processed["images"],
            "states": processed["states"],
        }
        if self.use_language:
            forward_inputs["lang_ids"] = _language_ids(
                processed["task_descriptions"], self._lang_tokens, flat.device
            )
        result = {"prev_logprobs": logprobs, "prev_values": values, "forward_inputs": forward_inputs}
        if not calculate_logprobs:
            result["prev_logprobs"] = torch.zeros_like(logprobs)
        if not return_obs:
            forward_inputs.pop("images", None)
            forward_inputs.pop("states", None)
        return chunk_actions, result

    @torch.inference_mode()
    def act_numpy(self, images: Mapping[str, Any], state: Sequence[float] | np.ndarray, instruction: str = "") -> np.ndarray:
        state_t = torch.as_tensor(state, dtype=torch.float32).reshape(1, -1)
        obs = {
            "main_images": _as_batched_image(images.get("front_camera", images.get("main_images", images.get("images")))),
            "wrist_images": _as_batched_image(images.get("wrist_camera", images.get("wrist_images"))),
            "states": state_t,
            "task_descriptions": [instruction],
        }
        if obs["main_images"] is None:
            obs["main_images"] = torch.zeros(1, self.image_size, self.image_size, 3)
        actions, _ = self.predict_action_batch(obs, mode="eval")
        return actions[0].detach().cpu().numpy().astype(np.float32)

    def _features(self, batch: Mapping[str, Any]) -> torch.Tensor:
        visual = self.encoder(batch["images"]).flatten(1)
        parts = [visual, batch["states"]]
        if self.use_language:
            parts.append(self._language_feature(batch, visual))
        return self.backbone(torch.cat(parts, dim=-1))

    def _language_feature(self, batch: Mapping[str, Any], like: torch.Tensor) -> torch.Tensor:
        ids = batch.get("lang_ids")
        if not torch.is_tensor(ids):
            texts = list(batch.get("task_descriptions") or [""] * int(like.shape[0]))
            ids = _language_ids(texts, self._lang_tokens, like.device)
        return self.lang_embed(ids.to(device=like.device, dtype=torch.long)).mean(dim=1)

    def _mean_logstd(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(features)
        logstd = self.actor_logstd.expand_as(mean).clamp(-5.0, 2.0)
        return mean, logstd


def exercise_ppo(model: nn.Module, *, logprob_type: str, reward_type: str, action_dim: int,
                 observations: dict | None = None) -> float:
    """用一条假批次走 RLinf 的 PPO loss，确认 logprob / value 形状能反传。"""
    import rlinf.algorithms  # noqa: F401
    from rlinf.algorithms.registry import policy_loss

    device = next(model.parameters()).device
    obs = _exercise_obs(model, device) if observations is None else observations
    _actions, result = model.predict_action_batch(obs, mode="train")
    forward_inputs = {
        key: _plain_tensor(value, device) if torch.is_tensor(value) else value
        for key, value in result["forward_inputs"].items()
    }
    model.train()
    output = model(forward_inputs=forward_inputs)
    batch = int(output["logprobs"].shape[0])
    zeros = torch.zeros(batch, device=device)
    loss, _metrics = policy_loss(
        loss_type="actor_critic",
        logprob_type=logprob_type,
        reward_type=reward_type,
        single_action_dim=action_dim,
        logprobs=output["logprobs"],
        values=output.get("values"),
        old_logprobs=_plain_tensor(result["prev_logprobs"], device),
        advantages=torch.ones(batch, device=device),
        returns=zeros,
        prev_values=_plain_tensor(result["prev_values"], device),
        clip_ratio_high=0.2,
        clip_ratio_low=0.2,
        value_clip=0.2,
        huber_delta=10.0,
        loss_mask=None,
        loss_mask_sum=None,
        max_episode_steps=8,
        task_type="embodied",
        critic_warmup=False,
    )
    if not torch.isfinite(loss):
        raise RuntimeError(f"PPO loss 不是有限值: {loss}")
    loss.backward()
    if not any(param.grad is not None for param in model.parameters() if param.requires_grad):
        raise RuntimeError("PPO loss 没有产生梯度")
    return float(loss.detach())


def _exercise_obs(model: nn.Module, device: torch.device) -> dict[str, Any]:
    if hasattr(model, "exercise_obs"):
        return model.exercise_obs(device)
    if hasattr(model, "encoder"):
        image = int(getattr(model, "image_size", 16))
        state_dim = int(getattr(model, "state_dim", 7))
        return {
            "main_images": torch.rand(2, image, image, 3, device=device),
            "wrist_images": torch.rand(2, image, image, 3, device=device),
            "states": torch.randn(2, state_dim, device=device),
            "task_descriptions": ["pick the box", "place the box"],
        }
    return {"states": torch.randn(2, int(model.obs_dim), device=device)}


def _plain_tensor(value: torch.Tensor, device: torch.device) -> torch.Tensor:
    """复制成普通张量。rollout 的 no_grad / inference tensor 不能直接反传。"""
    if not value.is_floating_point():
        return torch.tensor(value.detach().cpu().numpy(), device=device, dtype=torch.long)
    array = value.detach().to(dtype=torch.float32, device="cpu").numpy()
    return torch.tensor(array, device=device)


def build_rlinf_policy(cfg: Any, torch_dtype: torch.dtype | None = None) -> ChunkVisionPolicy:
    """RLinf ``get_model`` 的 builder。空路径表示从随机初始化训练。"""
    kind = normalize_kind(_cfg_value(cfg, "model_type", "va"))
    model = ChunkVisionPolicy(cfg, use_language=kind == "val")
    if torch_dtype is not None:
        model = model.to(dtype=torch_dtype)
    path = _checkpoint_path(cfg)
    if path:
        if not _is_file(path):
            raise FileNotFoundError(f"VA/VAL checkpoint 不存在: {path}")
        load_weights(model, path)
    return model


def build_policy(cfg: Any, torch_dtype: torch.dtype | None = None) -> ChunkVisionPolicy:
    return build_rlinf_policy(cfg, torch_dtype)


def _bridged_predict(self, env_obs, mode: str = "train"):
    """模块级函数，Ray 按模块引用它，不把 ContextVar 打进 actor。"""
    previous = _ROLLOUT_MODE["mode"]
    _ROLLOUT_MODE["mode"] = mode
    try:
        return _ORIGINAL_PREDICT(self, env_obs, mode)
    finally:
        _ROLLOUT_MODE["mode"] = previous


def install_rollout_mode_bridge() -> None:
    """让 RLinf rollout 的 train/eval 传到自定义 VA/VAL。"""
    global _ORIGINAL_PREDICT
    try:
        from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker
    except Exception:
        return
    current = MultiStepRolloutWorker.predict
    if current is _bridged_predict:
        return
    _ORIGINAL_PREDICT = current
    MultiStepRolloutWorker.predict = _bridged_predict


def _checkpoint_path(cfg: Any) -> str:
    path = str(_cfg_value(cfg, "model_path", "") or "").strip()
    if path in {"", ".", "null", "None"}:
        return ""
    return path


def load_policy(path: str, kind: str | None = None) -> ChunkVisionPolicy:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Checkpoint {path} must contain state_dict and config")
    config = dict(payload.get("config") or {})
    if config.get("action_interface") != "joint_targets":
        raise ValueError("checkpoint must declare action_interface=joint_targets; verify units/order before migration")
    saved_kind = normalize_kind(payload.get("kind") or config.get("kind") or kind or "va")
    if kind is not None and normalize_kind(kind) != saved_kind:
        raise ValueError(f"Checkpoint kind is {saved_kind}, requested {normalize_kind(kind)}")
    config["model_type"] = saved_kind
    model = ChunkVisionPolicy(config, use_language=saved_kind == "val")
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def load_weights(model: ChunkVisionPolicy, path: str) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    model.load_state_dict(state)


def _is_file(path: str) -> bool:
    from pathlib import Path

    return Path(path).is_file()


def _language_ids(texts: Sequence[str], n_tokens: int, device: torch.device) -> torch.Tensor:
    rows = []
    for text in texts:
        digest = hashlib.sha256(str(text).encode("utf-8")).digest()
        ids = [digest[i % len(digest)] for i in range(n_tokens)]
        if not str(text):
            ids = [256] * n_tokens
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long, device=device)


def _as_batched_image(image: Any) -> torch.Tensor | None:
    if image is None:
        return None
    tensor = image if isinstance(image, torch.Tensor) else torch.as_tensor(np.asarray(image))
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    return tensor


def _stack_views(main, wrist, *, batch: int, image_size: int, device, dtype) -> torch.Tensor:
    if torch.is_tensor(wrist) and wrist.ndim == 5:
        wrist = wrist[:, 0]  # This two-view backbone uses the first configured wrist camera.
    main_t = _view_nchw(_as_batched_image(main), batch, image_size, device, dtype)
    wrist_t = _view_nchw(_as_batched_image(wrist), batch, image_size, device, dtype)
    if main_t is None and wrist_t is None:
        return torch.zeros(batch, 6, image_size, image_size, device=device, dtype=dtype)
    if main_t is None:
        main_t = torch.zeros_like(wrist_t)
    if wrist_t is None:
        wrist_t = torch.zeros_like(main_t)
    return torch.cat([main_t, wrist_t], dim=1)


def _view_nchw(image: torch.Tensor | None, batch: int, image_size: int, device, dtype) -> torch.Tensor | None:
    if image is None:
        return None
    tensor = image.to(device=device)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[-1] in (3, 4):
        tensor = tensor[..., :3].permute(0, 3, 1, 2)
    elif tensor.shape[1] in (3, 4):
        tensor = tensor[:, :3]
    else:
        raise ValueError(f"Image shape {tuple(tensor.shape)} is neither HWC nor CHW")
    tensor = tensor.to(dtype=dtype)
    if tensor.dtype == torch.uint8 or float(tensor.detach().max()) > 1.5:
        tensor = tensor.float() / 255.0
    tensor = torch.nn.functional.interpolate(tensor.float(), size=(image_size, image_size), mode="bilinear", align_corners=False)
    if tensor.shape[0] != batch:
        raise ValueError(f"Image batch {tensor.shape[0]} does not match states batch {batch}")
    return tensor.to(dtype=dtype)
