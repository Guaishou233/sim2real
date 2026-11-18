import torch

from simulation_rl_infra.rlinf.tasks.base import SimRLInfraIsaaclabTaskEnv


class SimRLInfraBoxFlipEnv(SimRLInfraIsaaclabTaskEnv):
    """Box features for MLP, measured joint state and RGB for visual policies."""

    def _has_speed_context(self):
        cfg = getattr(self, "cfg", None)
        return bool(cfg is not None and cfg.init_params.get("speed_context", False))

    def _ensure_speed_clock(self):
        if not hasattr(self, "_speed_ticks"):
            import secrets
            self._speed_stream = secrets.randbits(62)
            self._speed_ticks = torch.zeros(self.num_envs, dtype=torch.int64)
            self._speed_episodes = torch.full((self.num_envs,), -1, dtype=torch.int64)

    def reset(self, seed=None, env_ids=None):
        if self._has_speed_context():
            self._ensure_speed_clock()
            ids = slice(None) if env_ids is None else torch.as_tensor(env_ids).cpu().long()
            self._speed_ticks[ids] = 0
            self._speed_episodes[ids] += 1
        return super().reset(seed=seed, env_ids=env_ids)

    def step(self, actions=None, auto_reset=True):
        if self._has_speed_context():
            self._ensure_speed_clock()
            self._speed_ticks += 1
        return super().step(actions, auto_reset=auto_reset)

    def _wrap_obs(self, obs):
        policy = obs["policy"]
        if "joint_state" not in policy:
            raise ValueError("box_flip requires measured joint_state from JointActionAdapter")
        wrapped = {"states": policy["joint_state"],
                   "task_descriptions": [self.task_description] * self.num_envs}
        if self._has_speed_context():
            self._ensure_speed_clock()
            wrapped["speed_context"] = torch.stack([
                torch.full_like(self._speed_ticks, self._speed_stream),
                torch.arange(self.num_envs), self._speed_episodes, self._speed_ticks,
            ], dim=1)
        if not getattr(self, "enable_cameras", True):
            wrapped["states"] = policy["box_state"]
            return wrapped
        for key in ("head_rgb", "left_wrist_rgb", "right_wrist_rgb"):
            if key not in policy:
                raise ValueError(f"visual policy observation missing {key}")
            wrapped[key] = policy[key]
        wrapped["main_images"] = wrapped["head_rgb"]
        wrapped["wrist_images"] = torch.stack([wrapped["left_wrist_rgb"], wrapped["right_wrist_rgb"]], dim=1)
        return wrapped
