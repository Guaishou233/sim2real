"""注册一期四类业务 Gym 环境。"""

from __future__ import annotations

import gymnasium as gym

from simulation_rl_infra.tasks.registry import (
    BUSINESS_NUT_THREAD_ENV_ID,
    FORGE_NUT_THREAD_ENV_ID,
    TASK_ENV_IDS,
    TASK_ROBOT_ENV_IDS,
    resolve_env_id,
)

_ROBOMIMIC_BC = "simulation_rl_infra.tasks.agents:robomimic/bc_low_dim.json"

##
# Pick & Place — OpenArm
##

gym.register(
    id="SimRL-Infra-PickPlace-OpenArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.pick_place.openarm_env_cfg:OpenArmPickPlaceEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:PickPlacePPORunnerCfg"
        ),
        "robomimic_bc_cfg_entry_point": _ROBOMIMIC_BC,
    },
    disable_env_checker=True,
)

gym.register(
    id="SimRL-Infra-PickPlace-OpenArm-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.pick_place.openarm_env_cfg:OpenArmPickPlaceEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:PickPlacePPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="SimRL-Infra-PickPlace-OpenArm-IK-Rel-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.pick_place.openarm_env_cfg:OpenArmPickPlaceIKRelEnvCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="SimRL-Infra-PickPlace-OpenArm-IK-Rel-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.pick_place.openarm_env_cfg:OpenArmPickPlaceIKRelEnvCfg_PLAY"
        ),
    },
    disable_env_checker=True,
)

##
# 双臂搬箱 — OpenArm Bi
##

gym.register(
    id="SimRL-Infra-BimanualBox-OpenArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.bimanual_box.openarm_env_cfg:OpenArmBimanualBoxEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:BimanualBoxPPORunnerCfg"
        ),
        "robomimic_bc_cfg_entry_point": _ROBOMIMIC_BC,
    },
    disable_env_checker=True,
)

gym.register(
    id="SimRL-Infra-BimanualBox-OpenArm-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.bimanual_box.openarm_env_cfg:OpenArmBimanualBoxEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:BimanualBoxPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

##
# 软体抬升 — OpenArm
##

gym.register(
    id="SimRL-Infra-SoftLift-OpenArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.soft_lift.openarm_env_cfg:OpenArmSoftLiftEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:SoftLiftPPORunnerCfg"
        ),
        "robomimic_bc_cfg_entry_point": _ROBOMIMIC_BC,
    },
    disable_env_checker=True,
)

gym.register(
    id="SimRL-Infra-SoftLift-OpenArm-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.soft_lift.openarm_env_cfg:OpenArmSoftLiftEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:SoftLiftPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

##
# 精密拧螺丝 — OpenArm 双臂对准（主）+ FORGE 参考（兼容）
##

gym.register(
    id="SimRL-Infra-NutThread-OpenArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.nut_thread.openarm_env_cfg:OpenArmNutThreadEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:NutThreadPPORunnerCfg"
        ),
        "robomimic_bc_cfg_entry_point": _ROBOMIMIC_BC,
    },
    disable_env_checker=True,
)

gym.register(
    id="SimRL-Infra-NutThread-OpenArm-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.nut_thread.openarm_env_cfg:OpenArmNutThreadEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:NutThreadPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="SimRL-Infra-NutThread-Forge-v0",
    entry_point="isaaclab_tasks.direct.forge.forge_env:ForgeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.direct.forge.forge_env_cfg:ForgeTaskNutThreadCfg",
        "rl_games_cfg_entry_point": "isaaclab_tasks.direct.forge.agents:rl_games_ppo_cfg_nut_thread.yaml",
    },
)

_forge_registered = True
try:
    gym.spec(FORGE_NUT_THREAD_ENV_ID)
except Exception:
    _forge_registered = False

if not _forge_registered:
    gym.register(
        id=FORGE_NUT_THREAD_ENV_ID,
        entry_point="isaaclab_tasks.direct.forge.forge_env:ForgeEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "isaaclab_tasks.direct.forge.forge_env_cfg:ForgeTaskNutThreadCfg",
            "rl_games_cfg_entry_point": (
                "isaaclab_tasks.direct.forge.agents:rl_games_ppo_cfg_nut_thread.yaml"
            ),
        },
    )

##
# Piper — 四类任务
##

gym.register(
    id="SimRL-Infra-PickPlace-Piper-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "simulation_rl_infra.tasks.pick_place.piper_env_cfg:PiperPickPlaceEnvCfg",
        "rsl_rl_cfg_entry_point": "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:PickPlacePPORunnerCfg",
        "robomimic_bc_cfg_entry_point": _ROBOMIMIC_BC,
    },
    disable_env_checker=True,
)
gym.register(
    id="SimRL-Infra-PickPlace-Piper-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.pick_place.piper_env_cfg:PiperPickPlaceEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:PickPlacePPORunnerCfg",
    },
    disable_env_checker=True,
)
gym.register(
    id="SimRL-Infra-BimanualBox-Piper-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.bimanual_box.piper_env_cfg:PiperBimanualBoxEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:BimanualBoxPPORunnerCfg",
        "robomimic_bc_cfg_entry_point": _ROBOMIMIC_BC,
    },
    disable_env_checker=True,
)
gym.register(
    id="SimRL-Infra-BimanualBox-Piper-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "simulation_rl_infra.tasks.bimanual_box.piper_env_cfg:PiperBimanualBoxEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:BimanualBoxPPORunnerCfg",
    },
    disable_env_checker=True,
)
gym.register(
    id="SimRL-Infra-SoftLift-Piper-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "simulation_rl_infra.tasks.soft_lift.piper_env_cfg:PiperSoftLiftEnvCfg",
        "rsl_rl_cfg_entry_point": "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:SoftLiftPPORunnerCfg",
        "robomimic_bc_cfg_entry_point": _ROBOMIMIC_BC,
    },
    disable_env_checker=True,
)
gym.register(
    id="SimRL-Infra-SoftLift-Piper-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "simulation_rl_infra.tasks.soft_lift.piper_env_cfg:PiperSoftLiftEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:SoftLiftPPORunnerCfg",
    },
    disable_env_checker=True,
)
gym.register(
    id="SimRL-Infra-NutThread-Piper-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "simulation_rl_infra.tasks.nut_thread.piper_env_cfg:PiperNutAlignEnvCfg",
        "rsl_rl_cfg_entry_point": "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:NutThreadPPORunnerCfg",
        "robomimic_bc_cfg_entry_point": _ROBOMIMIC_BC,
    },
    disable_env_checker=True,
)
gym.register(
    id="SimRL-Infra-NutThread-Piper-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "simulation_rl_infra.tasks.nut_thread.piper_env_cfg:PiperNutAlignEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": "simulation_rl_infra.tasks.agents.rsl_rl_ppo_cfg:NutThreadPPORunnerCfg",
    },
    disable_env_checker=True,
)

__all__ = [
    "TASK_ENV_IDS",
    "TASK_ROBOT_ENV_IDS",
    "resolve_env_id",
    "BUSINESS_NUT_THREAD_ENV_ID",
    "FORGE_NUT_THREAD_ENV_ID",
]
