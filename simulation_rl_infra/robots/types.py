"""Robot asset 配置数据结构。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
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
    family: str = ""
    body_prim_paths: dict[str, str] = field(default_factory=dict)
    # 语义名对应资产内的 Camera 相对路径，可附带默认渲染尺寸。位姿和内参由 USD 提供。
    camera_calibrations: dict[str, dict[str, Any]] = field(default_factory=dict)
    # 完整 CAD 碰撞体中相互穿插的内部配合件；只过滤列出的两片碰撞几何。
    self_collision_filtered_pairs: list[tuple[str, str]] = field(default_factory=list)
    # 当前资产是否通过 PhysX 快速物理复制的多环境跟随检查。
    physx_replication_compatible: bool = True
    # 左右臂座固定关节，相对资产默认 prim；用于调整双臂中心距。
    arm_mount_joint_paths: dict[str, str] = field(default_factory=dict)
    # Optional single-asset USD entrypoints with mounted cameras or just their optics.
    camera_rig_usd: str | None = None
    camera_optics_usd: str | None = None
    # Optional intermediate tendon pose and the fraction below which the pinch stays linear.
    gripper_via: dict[str, float] = field(default_factory=dict)
    gripper_via_start: float = 0.

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def arm_joints(self, side: str) -> list[str]:
        joints = self.left_arm_joints if side == "left" else self.right_arm_joints
        return list(joints)

    def ee_body(self, side: str) -> str:
        return self.left_ee_body_name if side == "left" else self.right_ee_body_name

    def ee_prim_path(self, side: str) -> str:
        """末端连杆相对机器人 USD 默认 prim 的路径，支持嵌套连杆。"""
        body = self.ee_body(side)
        return self.body_prim_paths.get(body, body)

    def gripper_expr(self, side: str) -> list[str]:
        expr = self.left_gripper_expr if side == "left" else self.right_gripper_expr
        return list(expr)

    def gripper_command(self, side: str, state: str) -> dict[str, float]:
        """按资产的该侧夹爪表达式筛选开/合指令，不要求关节名称带左右前缀。"""
        table = self.gripper_open if state == "open" else self.gripper_close
        expressions = self.gripper_expr(side)
        picked = {key: value for key, value in table.items()
                  if any(key == expr or re.fullmatch(expr, key) for expr in expressions)}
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
        """配置中使用的机型短名；新资产可以显式指定 family。"""
        return self.family or self.robot_asset_id.removesuffix("_uni").removesuffix("_bi")
