"""Stateful simulation-only reward and episode termination (no operator marks)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .score import body_up_z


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
    max_episode_steps: int = 240

    def __post_init__(self):
        if not -1 <= self.target_up_z <= 1 or self.stable_steps < 1 or self.max_episode_steps < 1:
            raise ValueError("invalid flip threshold/stable_steps/max_episode_steps")
        if min(self.max_linear_speed, self.max_angular_speed, self.progress_weight,
               self.box_bonus, self.success_bonus, self.fall_penalty) < 0:
            raise ValueError("reward weights and stability limits must be nonnegative")


class FlipRewardTracker:
    def __init__(self, num_envs: int, cfg: dict | None = None):
        self.cfg = FlipRewardCfg(**(cfg or {}))
        self.previous = [None] * num_envs
        self.stable = [None] * num_envs
        self.awarded = [None] * num_envs
        self.steps = np.zeros(num_envs, dtype=np.int64)
        self.ended = np.zeros(num_envs, dtype=bool)

    def reset(self, poses, env_ids=None):
        indices = range(len(poses)) if env_ids is None else env_ids
        for i in indices:
            if not poses[i]:
                raise ValueError("flip reward requires at least one box per environment")
            self.previous[i] = poses[i]
            self.stable[i] = np.zeros(len(poses[i]), dtype=np.int64)
            self.awarded[i] = np.zeros(len(poses[i]), dtype=bool)
            self.steps[i], self.ended[i] = 0, False

    def step(self, poses, dt: float):
        if dt <= 0:
            raise ValueError("reward dt must be positive simulation time")
        rewards, terminated, truncated, successes, failures = [], [], [], [], []
        c = self.cfg
        for i, current in enumerate(poses):
            if self.previous[i] is None:
                raise RuntimeError("reset reward tracker before stepping")
            if len(current) != len(self.previous[i]):
                raise ValueError("box count changed within an episode")
            reward, success, failure, timeout = 0.0, False, False, False
            if not self.ended[i]:
                self.steps[i] += 1
                failure = any(p.position[2] < c.fallen_z for p in current)
                for k, (old, new) in enumerate(zip(self.previous[i], current)):
                    up = body_up_z(new.quat_wxyz)
                    reward += c.progress_weight * (body_up_z(old.quat_wxyz) - up)
                    speed = np.linalg.norm(np.asarray(new.position) - old.position) / dt
                    q0, q1 = np.asarray(old.quat_wxyz), np.asarray(new.quat_wxyz)
                    dot = abs(float(q0 @ q1)) / max(float(np.linalg.norm(q0) * np.linalg.norm(q1)), 1e-12)
                    omega = 2 * math.acos(min(1.0, dot)) / dt
                    stable = up < c.target_up_z and speed <= c.max_linear_speed and omega <= c.max_angular_speed
                    self.stable[i][k] = self.stable[i][k] + 1 if stable else 0
                    if self.stable[i][k] >= c.stable_steps and not self.awarded[i][k] and not failure:
                        self.awarded[i][k] = True
                        reward += c.box_bonus
                success = bool(np.all(self.stable[i] >= c.stable_steps)) and not failure
                if failure:
                    reward = -c.fall_penalty
                elif success:
                    reward += c.success_bonus
                timeout = self.steps[i] >= c.max_episode_steps and not (success or failure)
                self.ended[i] = success or failure or timeout
                self.previous[i] = current
            rewards.append(reward)
            terminated.append(success or failure)
            truncated.append(timeout)
            successes.append(success)
            failures.append(failure)
        return rewards, terminated, truncated, {"success": successes, "fallen": failures}
