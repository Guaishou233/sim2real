"""糖盒顶抓：6 维位姿一次求解。Piper 为 6 轴，不再拆大臂和腕。无 Isaac 依赖。"""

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
weighted_pose_dq = _ee_ik.weighted_pose_dq

# 与 ScriptedBimanualDemo._coupled_scales 一致
_PIPER = (0.45, 0.45, 0.45, 0.85, 1.0, 1.0)
_OPENARM = (0.40, 0.40, 0.15, 0.40, 1.0, 1.0, 1.0)


def _piper_jac() -> torch.Tensor:
    """6 列：joint1–3 平移，joint4–6 为腕；joint6 转开口时带一点指缝位移。"""
    jac = torch.zeros(6, 6)
    jac[0, 0] = 1.0
    jac[1, 1] = 1.0
    jac[2, 2] = 1.0
    jac[2, 3] = 0.12
    jac[3, 3] = 1.0
    jac[4, 4] = 1.0
    jac[5, 5] = 1.0
    jac[0, 5] = 0.03
    return jac


def test_piper_one_shot_reduces_pos_and_rot_together() -> None:
    """同一步里位置误差和姿态误差都下降，joint4 参与，不再被锁成 0。"""
    jac = _piper_jac()
    err = torch.tensor([0.03, -0.02, 0.01, 0.04, -0.03, 0.05])
    scale = torch.tensor(_PIPER)
    dq = weighted_pose_dq(jac, err, scale, damping=0.02, max_dq=1.0, norm_clamp=True)
    got = jac @ dq
    assert float(torch.dot(got[:3], err[:3])) > 0.5 * float(torch.dot(err[:3], err[:3]))
    assert float(torch.dot(got[3:], err[3:])) > 0.5 * float(torch.dot(err[3:], err[3:]))
    assert abs(float(dq[3])) > 1e-4
    assert int(dq.numel()) == 6


def test_piper_prefers_wrist_for_yaw() -> None:
    """肩和腕都能产生偏航时，一次求解仍让腕动得更多。"""
    jac = torch.zeros(6, 6)
    jac[0, 0] = 0.4
    jac[5, 0] = 1.0
    jac[5, 5] = 1.0
    jac[0, 5] = 0.02
    err = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.2])
    scale = torch.tensor(_PIPER)
    dq = weighted_pose_dq(jac, err, scale, damping=0.02, max_dq=1.0)
    assert abs(float(dq[5])) > abs(float(dq[0]))


def test_piper_full_pose_has_no_nullspace() -> None:
    """6 轴做满 6 维后没有多余自由度，零空间不再把某一关节拉回开局角。"""
    jac = torch.eye(6)
    q_err = torch.full((6,), 0.5)
    dq = weighted_pose_dq(
        jac,
        torch.zeros(6),
        torch.ones(6),
        damping=1e-4,
        max_dq=1.0,
        null_q_err=q_err,
        null_gain=1.0,
    )
    assert float(dq.norm()) < 0.05


def test_piper_lift_nullspace_holds_spare_joints() -> None:
    """抬起只追位置时，多出来的关节可以停在抬起瞬间的角度，指缝不动。"""
    jac = torch.zeros(3, 6)
    jac[0, 0] = 1.0
    jac[1, 1] = 1.0
    jac[2, 2] = 1.0
    q_err = torch.zeros(6)
    q_err[5] = 0.4
    dq = weighted_pose_dq(
        jac,
        torch.zeros(3),
        torch.ones(6),
        damping=1e-3,
        max_dq=1.0,
        null_q_err=q_err,
        null_gain=1.0,
    )
    assert abs(float(dq[5])) > 0.1
    assert float(torch.norm(jac @ dq)) < 0.05


def test_norm_clamp_keeps_direction() -> None:
    jac = _piper_jac()
    err = torch.tensor([0.2, -0.15, 0.1, 0.3, -0.2, 0.25])
    scale = torch.tensor(_PIPER)
    raw = weighted_pose_dq(jac, err, scale, damping=0.02, max_dq=10.0, norm_clamp=True)
    dq = weighted_pose_dq(jac, err, scale, damping=0.02, max_dq=0.1, norm_clamp=True)
    assert float(raw.norm()) > 0.1
    assert float(dq.norm()) <= 0.1 + 1e-5
    assert torch.allclose(dq / dq.norm(), raw / raw.norm(), atol=1e-4)


def test_blocked_joint_stays_put() -> None:
    jac = _piper_jac()
    err = torch.tensor([0.02, 0.0, 0.03, 0.05, 0.0, 0.0])
    scale = torch.tensor(_PIPER)
    scale[3] = 0.0
    dq = weighted_pose_dq(jac, err, scale, damping=0.02, max_dq=1.0, norm_clamp=True)
    assert abs(float(dq[3])) < 1e-8


def test_openarm_one_shot_reduces_pos_and_rot_together() -> None:
    jac = torch.zeros(6, 7)
    jac[0, 0] = 1.0
    jac[1, 1] = 1.0
    jac[2, 3] = 1.0
    jac[3, 4] = 1.0
    jac[4, 5] = 1.0
    jac[5, 6] = 1.0
    jac[0, 6] = 0.05
    err = torch.tensor([0.03, -0.02, 0.01, 0.04, -0.03, 0.05])
    scale = torch.tensor(_OPENARM)
    dq = weighted_pose_dq(jac, err, scale, damping=0.02, max_dq=1.0)
    got = jac @ dq
    assert float(torch.dot(got[:3], err[:3])) > 0.5 * float(torch.dot(err[:3], err[:3]))
    assert float(torch.dot(got[3:], err[3:])) > 0.5 * float(torch.dot(err[3:], err[3:]))


def test_openarm_nullspace_keeps_upper_arm_roll() -> None:
    """7 轴满 6 维后，空闲的上臂滚转可以收回，已占用的关节几乎不动。"""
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


def test_piper_sugar_yaw_opens_along_short_edge() -> None:
    """指缝沿局部 +X。yaw=π 时它贴上世界 −X，与糖盒短边共线，尖轴仍朝下。"""
    q = _ee_ik.top_down_grasp_quat("cpu", yaw=math.pi)
    opening = _ee_ik.quat_apply(q, torch.tensor([1.0, 0.0, 0.0]))
    tip = _ee_ik.quat_apply(q, torch.tensor([0.0, 0.0, 1.0]))
    assert torch.allclose(opening, torch.tensor([-1.0, 0.0, 0.0]), atol=1e-5)
    assert torch.allclose(tip, torch.tensor([0.0, 0.0, -1.0]), atol=1e-5)


def test_openarm_sugar_yaw_opens_along_short_edge() -> None:
    """手局部 +Y 是开合轴；π/2 让它贴上世界 +X，尖轴仍朝下。"""
    q = _ee_ik.top_down_grasp_quat("cpu", yaw=math.pi / 2)
    opening = _ee_ik.quat_apply(q, torch.tensor([0.0, 1.0, 0.0]))
    tip = _ee_ik.quat_apply(q, torch.tensor([0.0, 0.0, 1.0]))
    assert torch.allclose(opening, torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)
    assert torch.allclose(tip, torch.tensor([0.0, 0.0, -1.0]), atol=1e-5)


if __name__ == "__main__":
    test_piper_one_shot_reduces_pos_and_rot_together()
    test_piper_prefers_wrist_for_yaw()
    test_piper_full_pose_has_no_nullspace()
    test_piper_lift_nullspace_holds_spare_joints()
    test_norm_clamp_keeps_direction()
    test_blocked_joint_stays_put()
    test_openarm_one_shot_reduces_pos_and_rot_together()
    test_openarm_nullspace_keeps_upper_arm_roll()
    test_piper_sugar_yaw_opens_along_short_edge()
    test_openarm_sugar_yaw_opens_along_short_edge()
    print("[ok] coupled 6d pose ik")
