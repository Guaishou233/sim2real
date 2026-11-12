"""人工遥操环境。

场景初始化一次之后，只接受操作者的关节动作。没有奖励管理器，也没有成功或超时复位。
操作者按 P 时由采集脚本结束并落盘。
"""

from __future__ import annotations

from simulation_rl_infra.envs.interaction_env import ManagerBasedInteractionEnv


class ManagerBasedTeleEnv(ManagerBasedInteractionEnv):
    """键盘或真机遥操使用的环境。"""
