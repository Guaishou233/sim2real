"""把 VA / VAL 注册进 RLinf 的 embodied 模型表。

MLP 不在这里实现，训练直接用 RLinf 自带的 ``mlp_policy``。
"""

from __future__ import annotations


def register_va_val_models() -> bool:
    """注册 ``va`` / ``val`` / ``vla``。没有 RLinf 时返回 False。"""
    try:
        from rlinf.models import register_model
    except ImportError:
        return False

    from simulation_rl_infra.rlinf.models.policy import (
        build_rlinf_policy,
        install_rollout_mode_bridge,
    )

    register_model("va", build_rlinf_policy, category="embodied", force=True)
    register_model("val", build_rlinf_policy, category="embodied", force=True)
    register_model("vla", build_rlinf_policy, category="embodied", force=True)
    from simulation_rl_infra.rlinf.models.speed_ppo import build_speed_ppo
    from simulation_rl_infra.rlinf.models.speed_context import install_speed_context_transport

    install_speed_context_transport()

    register_model("speed_rlt_ppo", build_speed_ppo, category="embodied", force=True)
    install_rollout_mode_bridge()
    return True
