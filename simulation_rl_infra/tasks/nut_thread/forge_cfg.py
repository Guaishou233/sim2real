"""精密拧螺丝：复用 FORGE NutThread，并提供目标臂迁移接口。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.tasks.registry import BUSINESS_NUT_THREAD_ENV_ID, FORGE_NUT_THREAD_ENV_ID

__all__ = [
    "BUSINESS_NUT_THREAD_ENV_ID",
    "FORGE_NUT_THREAD_ENV_ID",
    "NutThreadMigrationSpec",
    "get_migration_plan",
    "make_forge_nut_thread_cfg",
]


@dataclass
class NutThreadMigrationSpec:
    """从 FORGE 参考臂迁移到业务臂的检查清单 / 配置。"""

    source_env_id: str = FORGE_NUT_THREAD_ENV_ID
    target_robot_asset_id: str = "openarm_uni"
    contact_rich: bool = True
    use_fine_policy: bool = True
    action_interface: str = "delta_pose_gripper"
    notes: str = (
        "VA/VLA 仅输出目标位姿 / skill / action chunk；"
        "精密接触由 Fine Policy 或 FORGE Controller 负责。"
    )
    checklist: list[str] = field(
        default_factory=lambda: [
            "在 FORGE 参考臂上验证 NutThread Reward / Success",
            "替换 Robot Asset Adapter 中的目标臂 USD/URDF",
            "校准 IK/OSC、夹爪与工具坐标系",
            "验证接触力/扭矩观测映射",
            "接入统一评测指标 success_rate / contact_penalty",
        ]
    )

    def resolve_target_asset(self) -> dict[str, Any]:
        return get_robot_asset(self.target_robot_asset_id).to_dict()


def make_forge_nut_thread_cfg():
    """返回可被 Direct 环境使用的 FORGE NutThread 配置（需 Isaac 环境）。"""
    from isaaclab_tasks.contrib.forge.forge_env_cfg import ForgeTaskNutThreadCfg

    return ForgeTaskNutThreadCfg()


def get_migration_plan(target_robot_asset_id: str = "openarm_uni") -> NutThreadMigrationSpec:
    return NutThreadMigrationSpec(target_robot_asset_id=target_robot_asset_id)
