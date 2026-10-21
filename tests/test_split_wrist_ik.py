"""OpenArm 顶抓拆腕：位置走 joint1/2/4，姿态走 joint5–7。无 Isaac 依赖。"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "ee_ik", ROOT / "simulation_rl_infra" / "planning" / "ee_ik.py"
)
_ee_ik = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_ee_ik)
split_arm_wrist_dq = _ee_ik.split_arm_wrist_dq
weighted_pose_dq = _ee_ik.weighted_pose_dq

# 与 ScriptedBimanualDemo._split_columns("openarm") 一致：joint3（列 2）锁住
_ARM = (0, 1, 3)
_WRIST = (4, 5, 6)


def _openarm_jac() -> torch.Tensor:
    """7 列：前 4 列只平移，后 3 列是正交转轴；joint7 转开口时带一点指缝位移。"""
    jac = torch.zeros(6, 7)
    jac[0, 0] = 1.0
    jac[1, 1] = 1.0
    jac[2, 2] = 1.0
    jac[:3, 3] = torch.tensor([0.2, 0.2, 0.2])
    jac[3, 4] = 1.0
    jac[4, 5] = 1.0
    jac[5, 6] = 1.0
    jac[0, 6] = 0.02
    return jac


def test_yaw_stays_on_last_joint() -> None:
    jac = _openarm_jac()
    pos_err = torch.zeros(3)
    rot_err = torch.tensor([0.0, 0.0, 0.05])
    dq = split_arm_wrist_dq(jac, pos_err, rot_err, arm_cols=_ARM, wrist_cols=_WRIST)
    assert float(dq[6]) > 0.0
    assert torch.allclose(dq[4:6], torch.zeros(2), atol=1e-6)
    # joint7 带出的指缝位移由 joint1–4 补回，合成线速度接近 0
    dp = jac[:3, :] @ dq
    assert float(torch.norm(dp)) < 1e-4
    assert abs(float(dq[2])) < 1e-6
    assert float(dq[:4].abs().sum()) > 0.0


def test_position_stays_off_wrist() -> None:
    jac = _openarm_jac()
    pos_err = torch.tensor([0.04, -0.02, 0.01])
    rot_err = torch.zeros(3)
    dq = split_arm_wrist_dq(jac, pos_err, rot_err, arm_cols=_ARM, wrist_cols=_WRIST)
    assert torch.allclose(dq[4:7], torch.zeros(3), atol=1e-6)
    assert abs(float(dq[2])) < 1e-6
    assert float(dq[:4].abs().sum()) > 0.0


def test_null_rot_uses_arm_when_wrist_is_singular() -> None:
    jac = torch.zeros(6, 7)
    jac[0, 0] = 1.0
    jac[5, 0] = 1.0  # joint1 也能绕世界 Z
    jac[3, 4] = 1.0
    jac[4, 5] = 1.0
    # joint7 没有转轴，纯偏航必须落到大臂零空间
    rot_err = torch.tensor([0.0, 0.0, 0.05])
    dq = split_arm_wrist_dq(
        jac, torch.zeros(3), rot_err, arm_cols=_ARM, wrist_cols=_WRIST, null_rot=True
    )
    assert abs(float(dq[0])) > 0.0
    plain = split_arm_wrist_dq(
        jac, torch.zeros(3), rot_err, arm_cols=_ARM, wrist_cols=_WRIST, null_rot=False
    )
    assert abs(float(plain[0])) < 1e-6


def test_tip_axes_use_joint5_joint6() -> None:
    jac = _openarm_jac()
    rot_err = torch.tensor([0.04, -0.03, 0.0])
    dq = split_arm_wrist_dq(jac, torch.zeros(3), rot_err, arm_cols=_ARM, wrist_cols=_WRIST)
    assert abs(float(dq[4])) > 0.0
    assert abs(float(dq[5])) > 0.0
    assert abs(float(dq[6])) < 1e-6


def test_weighted_pose_reduces_pos_and_rot_together() -> None:
    """一次 6 维求解：位置误差和姿态误差在同一步里都下降。"""
    jac = torch.zeros(6, 7)
    jac[0, 0] = 1.0
    jac[1, 1] = 1.0
    jac[2, 3] = 1.0
    jac[3, 4] = 1.0
    jac[4, 5] = 1.0
    jac[5, 6] = 1.0
    jac[0, 6] = 0.05
    err = torch.tensor([0.03, -0.02, 0.01, 0.04, -0.03, 0.05])
    scale = torch.tensor([0.35, 0.35, 0.15, 0.35, 1.0, 1.0, 1.0])
    dq = weighted_pose_dq(jac, err, scale, damping=0.02, max_dq=1.0)
    got = jac @ dq
    assert float(torch.dot(got[:3], err[:3])) > 0.5 * float(torch.dot(err[:3], err[:3]))
    assert float(torch.dot(got[3:], err[3:])) > 0.5 * float(torch.dot(err[3:], err[3:]))


def test_weighted_pose_prefers_wrist_for_yaw() -> None:
    """同样能产生偏航时，腕关节比肩关节动得多。"""
    jac = torch.zeros(6, 7)
    jac[0, 0] = 0.4
    jac[5, 0] = 1.0
    jac[5, 6] = 1.0
    jac[0, 6] = 0.02
    err = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.2])
    scale = torch.tensor([0.25, 0.25, 0.15, 0.25, 1.0, 1.0, 1.0])
    dq = weighted_pose_dq(jac, err, scale, damping=0.02, max_dq=1.0)
    assert abs(float(dq[6])) > abs(float(dq[0]))


def test_nullspace_spares_task_joints() -> None:
    """位姿已经用掉的关节不再被零空间拉动；空闲关节可以收姿态。"""
    jac = torch.zeros(6, 7)
    jac[:6, :6] = torch.eye(6)
    q_err = torch.zeros(7)
    q_err[2] = 0.5
    dq = weighted_pose_dq(
        jac,
        torch.zeros(6),
        torch.ones(7),
        damping=1e-4,
        max_dq=1.0,
        null_q_err=q_err,
        null_gain=1.0,
    )
    assert abs(float(dq[2])) < 0.05
    q_free = torch.zeros(7)
    q_free[6] = 0.4
    dq_free = weighted_pose_dq(
        jac,
        torch.zeros(6),
        torch.ones(7),
        damping=1e-4,
        max_dq=1.0,
        null_q_err=q_free,
        null_gain=1.0,
    )
    assert abs(float(dq_free[6])) > 0.1


def test_openarm_sugar_yaw_opens_along_short_edge() -> None:
    """手局部 +Y 是开合轴；π/2 让它贴上世界 +X，尖轴仍朝下。"""
    q = _ee_ik.top_down_grasp_quat("cpu", yaw=math.pi / 2)
    opening = _ee_ik.quat_apply(q, torch.tensor([0.0, 1.0, 0.0]))
    tip = _ee_ik.quat_apply(q, torch.tensor([0.0, 0.0, 1.0]))
    assert torch.allclose(opening, torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)
    assert torch.allclose(tip, torch.tensor([0.0, 0.0, -1.0]), atol=1e-5)


if __name__ == "__main__":
    test_yaw_stays_on_last_joint()
    test_position_stays_off_wrist()
    test_null_rot_uses_arm_when_wrist_is_singular()
    test_tip_axes_use_joint5_joint6()
    test_weighted_pose_reduces_pos_and_rot_together()
    test_weighted_pose_prefers_wrist_for_yaw()
    test_nullspace_spares_task_joints()
    test_openarm_sugar_yaw_opens_along_short_edge()
    print("[ok] openarm split-wrist ik")
