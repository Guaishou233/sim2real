"""7D Action Chunk ↔ 双臂 JointPositionAction 桥。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulation_rl_infra.protocol.action import ACTION_DIM, ActionChunk

# 与 ScriptedBimanualDemo._build_action 一致：左臂6 + 右臂6 + 左爪1 + 右爪1
BIMANUAL_JOINT_ACTION_DIM = 14
_ARM_DOF = 6


@dataclass
class ActionChunkBridge:
    """把 VA/VLA 的 7D EE 增量映射到双臂关节位置动作（相对 default、scale=0.5 语义）。

    主臂（默认 left）吃满 6D 位姿增量；对侧臂保持 hold（0）；夹爪按 gripper 符号开闭。
    反向：从主臂关节增量粗估 7D（供 offline 标签对齐）。
    """

    primary_side: str = "left"
    pos_scale: float = 1.0
    rot_scale: float = 0.5
    arm_dof: int = _ARM_DOF

    def __post_init__(self) -> None:
        if self.primary_side not in ("left", "right"):
            raise ValueError(f"primary_side must be left|right, got {self.primary_side}")

    @property
    def joint_action_dim(self) -> int:
        return BIMANUAL_JOINT_ACTION_DIM

    def to_joint_position_action(self, chunk: ActionChunk | np.ndarray) -> np.ndarray:
        """(N,7) 或 (7,) → (14,) 取 chunk 第一步。"""
        if isinstance(chunk, ActionChunk):
            a = chunk.actions[0]
        else:
            a = np.asarray(chunk, dtype=np.float32).reshape(-1)
            if a.shape[0] != ACTION_DIM:
                raise ValueError(f"expect {ACTION_DIM}-D action, got {a.shape}")
        dx, dy, dz, droll, dpitch, dyaw, grip = map(float, a.tolist())
        arm = np.array(
            [
                dx * self.pos_scale,
                dy * self.pos_scale,
                dz * self.pos_scale,
                droll * self.rot_scale,
                dpitch * self.rot_scale,
                dyaw * self.rot_scale,
            ],
            dtype=np.float32,
        )
        g = np.float32(-1.0 if grip < 0.0 else 1.0)
        left = arm if self.primary_side == "left" else np.zeros(self.arm_dof, dtype=np.float32)
        right = arm if self.primary_side == "right" else np.zeros(self.arm_dof, dtype=np.float32)
        g_l = g if self.primary_side == "left" else np.float32(1.0)
        g_r = g if self.primary_side == "right" else np.float32(1.0)
        return np.concatenate([left, right, np.array([g_l, g_r], dtype=np.float32)])

    def from_joint_position_action(self, joint_action: np.ndarray) -> ActionChunk:
        """(14,) → 单步 7D ActionChunk（主臂）。"""
        ja = np.asarray(joint_action, dtype=np.float32).reshape(-1)
        if ja.shape[0] < BIMANUAL_JOINT_ACTION_DIM:
            raise ValueError(f"expect >= {BIMANUAL_JOINT_ACTION_DIM}-D joint action, got {ja.shape}")
        if self.primary_side == "left":
            arm = ja[: self.arm_dof]
            grip = ja[2 * self.arm_dof]
        else:
            arm = ja[self.arm_dof : 2 * self.arm_dof]
            grip = ja[2 * self.arm_dof + 1]
        ee7 = np.array(
            [
                arm[0] / self.pos_scale,
                arm[1] / self.pos_scale,
                arm[2] / self.pos_scale,
                arm[3] / self.rot_scale,
                arm[4] / self.rot_scale,
                arm[5] / self.rot_scale,
                float(grip),
            ],
            dtype=np.float32,
        )
        return ActionChunk(actions=ee7)
