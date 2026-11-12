"""不带奖励和终止的桌面环境。

步进只推物理、动作和观测。不会因为成功或超时把场景复位。
``step`` 仍返回 Gym 的五元组，奖励和 done 恒为 0 / False，方便采集循环沿用原来的解包。
"""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import torch

from isaaclab.envs import ManagerBasedEnv

from simulation_rl_infra.envs.interaction_cfg import InteractionTabletopEnvCfg


class ManagerBasedInteractionEnv(ManagerBasedEnv, gym.Env):
    """场景交互环境。遥操和脚本演示各自继承，不共用 RL 的步进。"""

    is_vector_env: ClassVar[bool] = True
    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": [None, "human", "rgb_array"],
        "autoreset_mode": gym.vector.AutoresetMode.DISABLED,
    }

    cfg: InteractionTabletopEnvCfg

    def __init__(self, cfg: InteractionTabletopEnvCfg, render_mode: str | None = None):
        super().__init__(cfg=cfg)
        self.render_mode = render_mode
        self.metadata["render_fps"] = 1 / self.step_dt

    def load_managers(self):
        super().load_managers()
        self._configure_gym_env_spaces()
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

    def step(self, action: torch.Tensor):
        obs, extras = super().step(action)
        reward = torch.zeros(self.num_envs, device=self.device)
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return obs, reward, terminated, truncated, extras

    def close(self):
        if not self._is_closed:
            self.single_observation_space = None
            self.single_action_space = None
            self.observation_space = None
            self.action_space = None
            super().close()

    def _configure_gym_env_spaces(self):
        self.single_observation_space = gym.spaces.Dict()
        for group_name, group_term_names in self.observation_manager.active_terms.items():
            has_concatenated_obs = self.observation_manager.group_obs_concatenate[group_name]
            group_dim = self.observation_manager.group_obs_dim[group_name]
            if has_concatenated_obs:
                self.single_observation_space[group_name] = gym.spaces.Box(low=-np.inf, high=np.inf, shape=group_dim)
            else:
                group_term_cfgs = self.observation_manager._group_obs_term_cfgs[group_name]
                term_dict = {}
                for term_name, term_dim, term_cfg in zip(group_term_names, group_dim, group_term_cfgs):
                    low = -np.inf if term_cfg.clip is None else term_cfg.clip[0]
                    high = np.inf if term_cfg.clip is None else term_cfg.clip[1]
                    term_dict[term_name] = gym.spaces.Box(low=low, high=high, shape=term_dim)
                self.single_observation_space[group_name] = gym.spaces.Dict(term_dict)
        action_dim = sum(self.action_manager.action_term_dim)
        self.single_action_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(action_dim,))
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)
