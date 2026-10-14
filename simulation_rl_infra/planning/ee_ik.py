"""基于 PhysX Jacobian 的阻尼最小二乘位置 IK。"""

from __future__ import annotations

import torch


def _body_index(robot, substr: str) -> int:
    if substr in robot.body_names:
        return robot.body_names.index(substr)
    for i, n in enumerate(robot.body_names):
        if substr in n:
            return i
    raise ValueError(f"body {substr!r} not in {robot.body_names}")


def _joint_ids(robot, names: list[str]) -> list[int]:
    ids = []
    for name in names:
        if name in robot.joint_names:
            ids.append(robot.joint_names.index(name))
        else:
            matched = [i for i, jn in enumerate(robot.joint_names) if jn.startswith(name)]
            if not matched:
                raise ValueError(f"joint {name!r} missing")
            ids.append(matched[0])
    return ids


def _jacobi_body_idx(robot, body_idx: int) -> int:
    """固定基座时 PhysX Jacobian 不含 root，索引为 body_idx-1。"""
    if getattr(robot, "is_fixed_base", True):
        return max(0, body_idx - 1)
    return body_idx


def drive_ee_position(
    robot,
    ee_body_substr: str,
    arm_joint_names: list[str],
    target_pos_w: torch.Tensor,
    *,
    gain: float = 0.6,
    damping: float = 0.05,
    max_dq: float = 0.20,
) -> float:
    """驱动单臂末端靠近目标世界坐标，返回位置误差范数。

    注意：会直接 set_joint_position_target；若环境有 ActionManager，
    应改为把目标编码进 action（见 ScriptedBimanualDemo）。
    """
    ee_idx = _body_index(robot, ee_body_substr)
    j_ids = _joint_ids(robot, arm_joint_names)
    device = robot.device

    ee_pos = robot.data.body_pos_w[0, ee_idx]
    err = target_pos_w.to(device) - ee_pos
    err_norm = float(torch.norm(err))
    if err_norm < 1e-4:
        return err_norm

    try:
        jac_all = robot.root_physx_view.get_jacobians()
        jac_bi = _jacobi_body_idx(robot, ee_idx)
        if getattr(robot, "is_fixed_base", True):
            jac = jac_all[0, jac_bi, 0:3, :][:, j_ids]
        else:
            cols = [i + 6 for i in j_ids]
            jac = jac_all[0, jac_bi, 0:3, :][:, cols]
        if float(jac.norm()) < 1e-4:
            for bi in range(jac_all.shape[1]):
                cand = jac_all[0, bi, 0:3, :][:, j_ids]
                if float(cand.norm()) > 0.2:
                    jac = cand
                    break
    except Exception:
        q = robot.data.joint_pos[0, j_ids]
        robot.set_joint_position_target(q.unsqueeze(0), joint_ids=j_ids)
        return err_norm

    jt = jac.transpose(0, 1)
    eye = torch.eye(3, device=device, dtype=jac.dtype)
    dq = jt @ torch.linalg.solve(jac @ jt + (damping**2) * eye, err)
    dq = torch.clamp(gain * dq, -max_dq, max_dq)

    q = robot.data.joint_pos[0, j_ids] + dq
    if hasattr(robot.data, "soft_joint_pos_limits"):
        lo = robot.data.soft_joint_pos_limits[0, j_ids, 0]
        hi = robot.data.soft_joint_pos_limits[0, j_ids, 1]
        q = torch.clamp(q, lo, hi)
    robot.set_joint_position_target(q.unsqueeze(0), joint_ids=j_ids)
    return err_norm
