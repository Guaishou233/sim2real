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


@dataclass
class HoldJointTeleop:
    """按住键盘时把 7D 增量积分成关节目标，再换成 JointPositionAction。

    环境里的关节动作是 ``target = default + scale * action``。按键值若直接当 action，
    目标是一个固定偏置，臂到位就停。这里每步把增量加进关节目标，松开后目标不变，臂停在原地。
    ``step`` 吃 7D 位姿增量，只驱动每条臂的前 6 个关节。
    ``step_bimanual`` 吃每条臂 ``arm_dof`` 个关节速度：Piper 为 6，OpenArm 为 7。
    夹爪仍是开合指令，不参与积分。
    """

    arm_dof: int
    primary_side: str = "left"
    action_scale: float = 0.5
    pos_scale: float = 1.0
    rot_scale: float = 0.5

    def __post_init__(self) -> None:
        if self.primary_side not in ("left", "right"):
            raise ValueError(f"primary_side must be left|right, got {self.primary_side}")
        if self.arm_dof < 1:
            raise ValueError(f"arm_dof must be positive, got {self.arm_dof}")
        if self.action_scale == 0.0:
            raise ValueError("action_scale must be non-zero")
        self._q_left = np.zeros(self.arm_dof, dtype=np.float32)
        self._q_right = np.zeros(self.arm_dof, dtype=np.float32)
        self._default_left = np.zeros(self.arm_dof, dtype=np.float32)
        self._default_right = np.zeros(self.arm_dof, dtype=np.float32)

    @property
    def joint_action_dim(self) -> int:
        return 2 * self.arm_dof + 2

    def reset(
        self,
        q_left: np.ndarray,
        q_right: np.ndarray,
        default_left: np.ndarray,
        default_right: np.ndarray,
    ) -> None:
        self._q_left = self._as_arm(q_left, "q_left")
        self._q_right = self._as_arm(q_right, "q_right")
        self._default_left = self._as_arm(default_left, "default_left")
        self._default_right = self._as_arm(default_right, "default_right")

    def step(
        self,
        cmd: np.ndarray,
        *,
        limits_left: tuple[np.ndarray, np.ndarray] | None = None,
        limits_right: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """``cmd`` 为 (7,)：dx, dy, dz, droll, dpitch, dyaw, gripper。返回双臂关节动作。"""
        raw = np.asarray(cmd, dtype=np.float32).reshape(-1)
        if raw.shape[0] < ACTION_DIM:
            raise ValueError(f"expect >= {ACTION_DIM}-D command, got {raw.shape}")
        rates = np.array(
            [
                float(raw[0]) * self.pos_scale,
                float(raw[1]) * self.pos_scale,
                float(raw[2]) * self.pos_scale,
                float(raw[3]) * self.rot_scale,
                float(raw[4]) * self.rot_scale,
                float(raw[5]) * self.rot_scale,
            ],
            dtype=np.float32,
        )
        if self.primary_side == "left":
            self._q_left = self._integrate(self._q_left, rates, limits_left)
        else:
            self._q_right = self._integrate(self._q_right, rates, limits_right)
        g = np.float32(-1.0 if float(raw[6]) < 0.0 else 1.0)
        g_l = g if self.primary_side == "left" else np.float32(1.0)
        g_r = g if self.primary_side == "right" else np.float32(1.0)
        return self._pack(g_l, g_r)

    def step_bimanual(
        self,
        left_rates: np.ndarray,
        right_rates: np.ndarray,
        grip_left: float,
        grip_right: float,
        *,
        limits_left: tuple[np.ndarray, np.ndarray] | None = None,
        limits_right: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """左右臂各一条关节速度，长度须不少于 arm_dof。按住时速度非 0，松开后为 0。"""
        left = np.asarray(left_rates, dtype=np.float32).reshape(-1)
        right = np.asarray(right_rates, dtype=np.float32).reshape(-1)
        if left.shape[0] < self.arm_dof or right.shape[0] < self.arm_dof:
            raise ValueError(
                f"expect {self.arm_dof} joint rates per arm, got {left.shape[0]} and {right.shape[0]}"
            )
        self._q_left = self._integrate(self._q_left, left[: self.arm_dof], limits_left)
        self._q_right = self._integrate(self._q_right, right[: self.arm_dof], limits_right)
        g_l = np.float32(-1.0 if float(grip_left) < 0.0 else 1.0)
        g_r = np.float32(-1.0 if float(grip_right) < 0.0 else 1.0)
        return self._pack(g_l, g_r)

    def _pack(self, grip_left: np.float32, grip_right: np.float32) -> np.ndarray:
        a_l = (self._q_left - self._default_left) / np.float32(self.action_scale)
        a_r = (self._q_right - self._default_right) / np.float32(self.action_scale)
        return np.concatenate([a_l, a_r, np.array([grip_left, grip_right], dtype=np.float32)])

    def _integrate(
        self,
        q: np.ndarray,
        rates: np.ndarray,
        limits: tuple[np.ndarray, np.ndarray] | None,
    ) -> np.ndarray:
        out = q.copy()
        n = min(int(rates.shape[0]), self.arm_dof)
        out[:n] = out[:n] + rates[:n] * np.float32(self.action_scale)
        if limits is not None:
            lo = np.asarray(limits[0], dtype=np.float32).reshape(-1)
            hi = np.asarray(limits[1], dtype=np.float32).reshape(-1)
            out = np.clip(out, lo, hi)
        return out

    def _as_arm(self, value: np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32).reshape(-1).copy()
        if arr.shape[0] != self.arm_dof:
            raise ValueError(f"{name} must have length {self.arm_dof}, got {arr.shape[0]}")
        return arr
