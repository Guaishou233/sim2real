"""把标定好的关节路点平移到物体当前的位置。

接触点的目标是「名义正运动学位置 + 物体平移」。从原来的关节角出发做阻尼最小二乘，
姿态尽量保持不变，所以抓取朝向还是标定那一套。平移为 0 时原样返回，名义轨迹不变。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

_EE = Path(__file__).with_name("ee_ik.py")
_spec = importlib.util.spec_from_file_location("_ee_ik_for_arm_shift", _EE)
assert _spec is not None and _spec.loader is not None
_ee = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ee)
_dls_dq = _ee.dls_dq
_damped_nullspace = _ee.damped_nullspace


def _rotvec(current: torch.Tensor, desired: torch.Tensor) -> torch.Tensor:
    """把 current 转到 desired 的旋转向量（世界系）。"""
    matrix = desired @ current.transpose(0, 1)
    cosine = torch.clamp((matrix[0, 0] + matrix[1, 1] + matrix[2, 2] - 1.0) * 0.5, -1.0, 1.0)
    angle = torch.acos(cosine)
    if float(angle) < 1e-8:
        return torch.zeros(3, device=current.device, dtype=current.dtype)
    axis = torch.stack(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ]
    )
    sine = torch.sin(angle)
    if float(torch.abs(sine)) < 1e-6:
        return torch.zeros(3, device=current.device, dtype=current.dtype)
    return axis * (angle / (2.0 * sine))


def shift_joints(
    q0: torch.Tensor,
    delta: torch.Tensor,
    fk,
    *,
    free: tuple[int, ...] | list[int],
    limits: torch.Tensor | None = None,
    iters: int = 48,
) -> torch.Tensor:
    """让 fk(q) 的位置相对 fk(q0) 平移 delta。fk 返回 (位置, 3×3 旋转)。"""
    delta = delta.reshape(-1)[:3].to(device=q0.device, dtype=q0.dtype)
    if float(torch.linalg.norm(delta)) < 1e-6:
        return q0.clone()
    free_idx = [int(i) for i in free]
    q = q0.clone()
    pos0, rot0 = fk(q0)
    target = pos0 + delta
    for _ in range(iters):
        pos, rot = fk(q)
        pos_err = target - pos
        rot_err = _rotvec(rot, rot0)
        if float(torch.linalg.norm(pos_err)) < 1e-3 and float(torch.linalg.norm(rot_err)) < 0.08:
            break
        jac = torch.zeros(6, len(free_idx), device=q.device, dtype=q.dtype)
        eps = 1e-4
        for col, index in enumerate(free_idx):
            step = torch.zeros_like(q)
            step[index] = eps
            pos_p, rot_p = fk(q + step)
            jac[:3, col] = (pos_p - pos) / eps
            jac[3:, col] = _rotvec(rot, rot_p) / eps
        task = torch.cat([pos_err.clamp(-0.02, 0.02), (0.30 * rot_err).clamp(-0.05, 0.05)])
        dq = _dls_dq(jac, task, 0.05)
        null = _damped_nullspace(jac, 0.05)
        pull = 0.25 * (q0[free_idx] - q[free_idx])
        q[free_idx] = q[free_idx] + (dq + null @ pull).clamp(-0.06, 0.06)
        if limits is not None:
            bound = limits.to(device=q.device, dtype=q.dtype)
            q = torch.maximum(torch.minimum(q, bound[:, 1]), bound[:, 0])
    return q
