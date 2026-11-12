"""人工遥操环境。

场景初始化一次之后，只接受操作者的关节动作。没有奖励管理器，也没有成功或超时复位。
操作者按 P 时由采集脚本结束并落盘。
"""

from __future__ import annotations

from simulation_rl_infra.envs.interaction_env import ManagerBasedInteractionEnv


class ManagerBasedTeleEnv(ManagerBasedInteractionEnv):
    """旧的配置重搭入口。键盘遥操已改为直接打开场景 USD。"""

    def __init__(self, cfg, render_mode: str | None = None):
        del cfg, render_mode
        raise RuntimeError(
            "键盘遥操不再按配置重搭场景。请使用 make_teleop_env，它会打开场景 USD 后直接播放。"
        )
