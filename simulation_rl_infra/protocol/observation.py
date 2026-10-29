"""统一 Observation 协议（与机型无关）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ObservationKeys:
    """一期冻结的 Observation 主接口键名。"""

    front_camera: str = "front_camera"
    wrist_camera: str = "wrist_camera"
    joint_position: str = "joint_position"
    end_effector_pose: str = "end_effector_pose"
    gripper_state: str = "gripper_state"
    language_instruction: str = "language_instruction"
    # 精密任务可选
    contact_force: str = "contact_force"
    force_torque: str = "force_torque"
    tool_pose: str = "tool_pose"
    # 软体任务可选
    deformable_keypoints: str = "deformable_keypoints"


@dataclass
class UnifiedObservation:
    """逻辑层 Observation 容器（训练/评测共用）。"""

    images: dict[str, Any] = field(default_factory=dict)
    proprioception: dict[str, Any] = field(default_factory=dict)
    instruction: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    def to_policy_dict(self) -> dict[str, Any]:
        return {
            "images": self.images,
            "proprioception": self.proprioception,
            "instruction": self.instruction,
            "extras": self.extras,
        }


# RLinf embodied 观测键。images 与 main_images 是同一张主相机图。
RLINF_OBS_KEYS = ("main_images", "images", "wrist_images", "states", "task_descriptions")
