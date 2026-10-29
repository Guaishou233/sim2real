from .action_bridge import ActionChunkBridge, BIMANUAL_JOINT_ACTION_DIM, HoldJointTeleop
from .adapter import (
    DummyPolicy,
    PolicyAdapter,
    ReservedVLAPolicyAdapter,
    VALPolicyAdapter,
    VAPolicyAdapter,
)

__all__ = [
    "ActionChunkBridge",
    "BIMANUAL_JOINT_ACTION_DIM",
    "HoldJointTeleop",
    "DummyPolicy",
    "PolicyAdapter",
    "ReservedVLAPolicyAdapter",
    "ScriptedBimanualDemo",
    "VALPolicyAdapter",
    "VAPolicyAdapter",
    "build_scripted_demo",
]


def __getattr__(name: str):
    # scripted_demo 依赖 Isaac/pxr；无 Sim 时延迟导入
    if name in ("ScriptedBimanualDemo", "build_scripted_demo"):
        from .scripted_demo import ScriptedBimanualDemo, build_scripted_demo

        return ScriptedBimanualDemo if name == "ScriptedBimanualDemo" else build_scripted_demo
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
