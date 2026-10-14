"""Robot asset 配置数据结构。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RobotAssetConfig:
    """机型相关、需版本化的资产与控制配置。"""

    robot_asset_id: str
    brand: str
    modality: str  # unimanual | bimanual
    urdf_or_usd_path: str
    joint_name_map: dict[str, str] = field(default_factory=dict)
    arm_joint_expr: list[str] = field(default_factory=list)
    gripper_joint_expr: list[str] = field(default_factory=list)
    ee_body_name: str = ""
    ee_tcp_name: str = ""
    gripper_open: dict[str, float] = field(default_factory=dict)
    gripper_close: dict[str, float] = field(default_factory=dict)
    default_joint_pose: dict[str, float] = field(default_factory=dict)
    action_scale_limits: dict[str, float] = field(default_factory=dict)
    ik_or_osc_params: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
