"""Stateful simulation-only reward and episode termination (no operator marks)."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .score import upright_z_xyzw


@dataclass(frozen=True)
class FlipRewardCfg:
    target_up_z: float = 0.5
    fallen_z: float = 0.45
    stable_steps: int = 3
    max_linear_speed: float = 0.05
    max_angular_speed: float = 0.25
    progress_weight: float = 1.0
    box_bonus: float = 1.0
    success_bonus: float = 3.0
    fall_penalty: float = 3.0
    max_episode_steps: int | None = 240
    time_cost_per_second: float = 0.0
    landing_surface_paths: tuple[str, ...] = ()

    def __post_init__(self):
        if not -1 <= self.target_up_z <= 1 or self.stable_steps < 1:
            raise ValueError("invalid flip threshold or stable_steps")
        if self.max_episode_steps is not None and self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive or None")
        if min(self.max_linear_speed, self.max_angular_speed, self.progress_weight,
               self.box_bonus, self.success_bonus, self.fall_penalty, self.time_cost_per_second) < 0:
            raise ValueError("reward weights and stability limits must be nonnegative")


class TensorFlipRewardTracker:
    """Episode state for cloned scenes. Poses are (environments, boxes, xyz + xyzw)."""

    def __init__(self, cfg: FlipRewardCfg):
        self.cfg = cfg
        self.previous = None

    def reset(self, poses, env_ids=None):
        if poses.ndim != 3 or poses.shape[1] == 0 or poses.shape[-1] != 7:
            raise ValueError("expected at least one xyz + xyzw box pose per environment")
        if self.previous is None:
            self.previous = torch.empty_like(poses)
            self.stable = torch.zeros(poses.shape[:2], device=poses.device, dtype=torch.long)
            self.awarded = torch.zeros_like(self.stable, dtype=torch.bool)
            self.steps = torch.zeros_like(self.stable[:, 0])
            self.ended = torch.zeros_like(self.steps, dtype=torch.bool)
            # The first simulation reset initializes every clone.
            env_ids = None
        ids = slice(None) if env_ids is None else env_ids
        self.previous[ids] = poses[ids]
        self.stable[ids] = 0
        self.awarded[ids] = False
        self.steps[ids] = 0
        self.ended[ids] = False

    def step(self, poses, dt: float, *, landed=None):
        if dt <= 0:
            raise ValueError("reward dt must be positive simulation time")
        if self.previous is None:
            raise RuntimeError("reset tracker before stepping")
        if self.previous.shape != poses.shape:
            raise ValueError("box count changed within an episode")
        c = self.cfg
        active = ~self.ended
        # Float64 preserves small angular changes at the stability threshold.
        q0 = self.previous[..., 3:].double()
        q1 = poses[..., 3:].double()
        up = upright_z_xyzw(q1)
        distance = torch.linalg.vector_norm(poses[..., :3] - self.previous[..., :3], dim=-1)
        norm = torch.linalg.vector_norm(q0, dim=-1) * torch.linalg.vector_norm(q1, dim=-1)
        dot = (q0 * q1).sum(-1).abs() / norm.clamp_min(1e-12)
        angle = 2 * torch.acos(dot.clamp_max(1))
        stable = (up < c.target_up_z) & (distance <= c.max_linear_speed * dt) & (angle <= c.max_angular_speed * dt)
        if c.landing_surface_paths:
            if landed is None or landed.shape != stable.shape or landed.dtype != torch.bool:
                raise ValueError("valid landing requires a boolean contact mask per environment and box")
            stable &= landed
        self.stable = torch.where(active[:, None], torch.where(stable, self.stable + 1, 0), self.stable)
        flipped = self.stable >= c.stable_steps
        failure = active & (poses[..., 2] < c.fallen_z).any(dim=1)
        success = active & flipped.all(dim=1) & ~failure
        first = active[:, None] & ~failure[:, None] & flipped & ~self.awarded
        self.awarded |= first
        reward = c.progress_weight * (upright_z_xyzw(q0) - up).sum(dim=1)
        reward = (reward + c.box_bonus * first.sum(dim=1) + c.success_bonus * success).to(poses.dtype)
        reward = torch.where(active, reward, 0).masked_fill(failure, -c.fall_penalty)
        reward -= active * (dt * c.time_cost_per_second)
        self.steps += active
        done = failure | success
        timeout = torch.zeros_like(done)
        if c.max_episode_steps is not None:
            timeout = active & ~done & (self.steps >= c.max_episode_steps)
        self.ended |= done | timeout
        self.previous.copy_(poses)
        return reward, done, timeout, {"success": success, "fallen": failure, "flipped": (up < c.target_up_z).all(1)}


class FlipRewardTracker:
    """BoxPose/list interface for callers outside the batched simulation."""

    def __init__(self, num_envs: int, cfg: dict | None = None):
        self.cfg = FlipRewardCfg(**(cfg or {}))
        self._trackers = [TensorFlipRewardTracker(self.cfg) for _ in range(num_envs)]

    @staticmethod
    def _poses(boxes):
        if not boxes:
            raise ValueError("flip reward requires at least one box per environment")
        rows = [(*p.position, *p.quat_wxyz[1:], p.quat_wxyz[0]) for p in boxes]
        return torch.tensor([rows], dtype=torch.float64)

    def reset(self, poses, env_ids=None):
        for i in range(len(poses)) if env_ids is None else env_ids:
            self._trackers[i] = TensorFlipRewardTracker(self.cfg)
            self._trackers[i].reset(self._poses(poses[i]))

    def step(self, poses, dt: float, *, landed=None):
        rewards, dones, timeouts, successes, failures = [], [], [], [], []
        masks = [None] * len(poses) if landed is None else landed
        for tracker, boxes, mask in zip(self._trackers, poses, masks, strict=True):
            support = None if mask is None else torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
            reward, done, timeout, info = tracker.step(self._poses(boxes), dt, landed=support)
            rewards.append(reward.item())
            dones.append(done.item())
            timeouts.append(timeout.item())
            successes.append(info["success"].item())
            failures.append(info["fallen"].item())
        return rewards, dones, timeouts, {"success": successes, "fallen": failures}
