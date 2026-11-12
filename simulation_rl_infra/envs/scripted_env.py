"""策略脚本演示环境。

脚本策略在这个环境里跑完整轨迹。没有奖励管理器，也不会因为成功条件把相位截断。
步数上限由录制脚本自己控制。
"""

from __future__ import annotations

from simulation_rl_infra.envs.interaction_env import ManagerBasedInteractionEnv


class ManagerBasedScriptedEnv(ManagerBasedInteractionEnv):
    """脚本策略演示使用的环境。"""
