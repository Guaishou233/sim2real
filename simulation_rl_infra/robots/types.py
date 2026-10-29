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
    # 双臂按左右展开；单臂把唯一的臂放在 left_*，active_side 为 "left"。
    active_side: str = "left"
    left_arm_joints: list[str] = field(default_factory=list)
    right_arm_joints: list[str] = field(default_factory=list)
    left_gripper_expr: list[str] = field(default_factory=list)
    right_gripper_expr: list[str] = field(default_factory=list)
    left_ee_body_name: str = ""
    right_ee_body_name: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def arm_joints(self, side: str) -> list[str]:
        joints = self.left_arm_joints if side == "left" else self.right_arm_joints
        return list(joints)

    def ee_body(self, side: str) -> str:
        return self.left_ee_body_name if side == "left" else self.right_ee_body_name

    def gripper_expr(self, side: str) -> list[str]:
        expr = self.left_gripper_expr if side == "left" else self.right_gripper_expr
        return list(expr)

    def gripper_command(self, side: str, state: str) -> dict[str, float]:
        """该侧夹爪开/合指令。单臂没有 left_/right_ 前缀时，整表算左臂。"""
        table = self.gripper_open if state == "open" else self.gripper_close
        token = f"{side}_"
        picked = {key: value for key, value in table.items() if token in key}
        if picked:
            return picked
        if self.modality == "unimanual" and side == "left":
            return dict(table)
        return {}

    def joint_action_scale(self) -> float:
        return float(self.action_scale_limits.get("pos", 0.5))

    def ik_action_scale(self) -> float:
        return float(self.ik_or_osc_params.get("scale", 0.25))

    def ik_controller_kwargs(self) -> dict[str, Any]:
        keys = ("command_type", "use_relative_mode", "ik_method")
        return {key: self.ik_or_osc_params[key] for key in keys if key in self.ik_or_osc_params}

    def workspace_name(self) -> str:
        """桌面布局用的机型短名：openarm / piper。"""
        return "piper" if "piper" in self.brand else "openarm"
