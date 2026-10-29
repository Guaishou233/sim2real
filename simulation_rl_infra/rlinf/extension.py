"""RLinf 扩展入口：通过 RLINF_EXT_MODULE=simulation_rl_infra.rlinf.extension 加载。"""

from __future__ import annotations

from typing import Any

from simulation_rl_infra.rlinf.tasks.bimanual_box import SimRLInfraBimanualBoxEnv
from simulation_rl_infra.rlinf.tasks.nut_thread import SimRLInfraNutThreadEnv
from simulation_rl_infra.rlinf.tasks.pick_place import SimRLInfraPickPlaceEnv
from simulation_rl_infra.rlinf.tasks.soft_lift import SimRLInfraSoftLiftEnv

REGISTER_SIM_RL_INFRA_ENVS: dict[str, Any] = {
    "SimRL-Infra-PickPlace-OpenArm-IK-Rel-v0": SimRLInfraPickPlaceEnv,
    "SimRL-Infra-PickPlace-OpenArm-v0": SimRLInfraPickPlaceEnv,
    "SimRL-Infra-PickPlace-Piper-v0": SimRLInfraPickPlaceEnv,
    "SimRL-Infra-BimanualBox-OpenArm-v0": SimRLInfraBimanualBoxEnv,
    "SimRL-Infra-BimanualBox-Piper-v0": SimRLInfraBimanualBoxEnv,
    "SimRL-Infra-SoftLift-OpenArm-v0": SimRLInfraSoftLiftEnv,
    "SimRL-Infra-SoftLift-Piper-v0": SimRLInfraSoftLiftEnv,
    "SimRL-Infra-NutThread-OpenArm-v0": SimRLInfraNutThreadEnv,
    "SimRL-Infra-NutThread-Forge-v0": SimRLInfraNutThreadEnv,
    "SimRL-Infra-NutThread-Piper-v0": SimRLInfraNutThreadEnv,
    "Isaac-Forge-NutThread-Direct-v0": SimRLInfraNutThreadEnv,
}

# 兼容旧名
REGISTER_L_INFRA_ENVS = REGISTER_SIM_RL_INFRA_ENVS


def register() -> dict[str, Any]:
    """被 RLinf worker 调用：注册业务环境，以及 VA / VAL 模型。"""
    from simulation_rl_infra.rlinf.models import register_va_val_models

    register_va_val_models()
    namespace = _isaaclab_namespace()
    if namespace is None:
        return dict(REGISTER_SIM_RL_INFRA_ENVS)
    registry = getattr(namespace, "REGISTER_ISAACLAB_ENVS", None)
    if registry is None:
        namespace.REGISTER_ISAACLAB_ENVS = {}
        registry = namespace.REGISTER_ISAACLAB_ENVS
    registry.update(REGISTER_SIM_RL_INFRA_ENVS)
    return dict(registry)


def _isaaclab_namespace():
    try:
        from rlinf.envs.sim import isaaclab as isaaclab_ns  # type: ignore

        return isaaclab_ns
    except ImportError:
        pass
    try:
        from rlinf.envs import isaaclab as isaaclab_ns  # type: ignore

        return isaaclab_ns
    except ImportError:
        return None


if __name__ == "__main__":
    print(register())
