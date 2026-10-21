"""基于 PhysX 6×n 几何雅可比的阻尼最小二乘位姿 IK。

任务误差为世界系 6 维：位置差 + 旋转向量（轴角）。不再使用仅 3 行的位置雅可比。
"""

from __future__ import annotations

import math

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


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / torch.clamp(torch.norm(q, dim=-1, keepdim=True), min=1e-8)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], dim=-1)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product, wxyz。"""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def axis_angle_to_quat(aa: torch.Tensor) -> torch.Tensor:
    """旋转向量 → wxyz 四元数。"""
    angle = torch.norm(aa, dim=-1, keepdim=True)
    half = 0.5 * angle
    axis = aa / torch.clamp(angle, min=1e-8)
    return quat_normalize(
        torch.cat([torch.cos(half), axis * torch.sin(half)], dim=-1)
    )


def quat_to_axis_angle(q: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q)
    # 最短路径
    q = torch.where(q[..., 0:1] < 0, -q, q)
    w = torch.clamp(q[..., 0], -1.0, 1.0)
    xyz = q[..., 1:]
    angle = 2.0 * torch.acos(w)
    sin_half = torch.sqrt(torch.clamp(1.0 - w * w, min=0.0))
    axis = xyz / torch.clamp(sin_half[..., None], min=1e-8)
    return axis * angle[..., None]


def quat_error_axis_angle(q_curr: torch.Tensor, q_des: torch.Tensor) -> torch.Tensor:
    """世界系旋转向量：把当前姿态转到目标姿态（q_des ⊗ q_curr⁻¹）。"""
    q_err = quat_mul(quat_normalize(q_des), quat_conjugate(quat_normalize(q_curr)))
    return quat_to_axis_angle(q_err)


def quat_slerp(q0: torch.Tensor, q1: torch.Tensor, t: float) -> torch.Tensor:
    """球面线性插值，t∈[0,1]。"""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = torch.sum(q0 * q1, dim=-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = torch.abs(dot).clamp(max=1.0)
    # 近共线时退化为 lerp
    if float(dot.reshape(-1)[0]) > 0.9995:
        return quat_normalize((1.0 - t) * q0 + t * q1)
    theta = torch.acos(dot)
    s0 = torch.sin((1.0 - t) * theta) / torch.sin(theta)
    s1 = torch.sin(t * theta) / torch.sin(theta)
    return quat_normalize(s0 * q0 + s1 * q1)


def quat_integrate_world(q: torch.Tensor, omega_w: torch.Tensor) -> torch.Tensor:
    """用世界系角速度（一步 Δθ≈ω）左乘更新四元数。"""
    return quat_normalize(quat_mul(axis_angle_to_quat(omega_w), quat_normalize(q)))


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """用 wxyz 四元数旋转向量。"""
    q = quat_normalize(q)
    zeros = torch.zeros(*v.shape[:-1], 1, device=v.device, dtype=v.dtype)
    vq = torch.cat([zeros, v], dim=-1)
    return quat_mul(quat_mul(q, vq), quat_conjugate(q))[..., 1:]


def clamp_norm(v: torch.Tensor, max_norm: float) -> torch.Tensor:
    n = torch.norm(v)
    if float(n) > max_norm > 0.0:
        return v * (max_norm / n)
    return v


def dls_dq(jac: torch.Tensor, err: torch.Tensor, damping: float) -> torch.Tensor:
    """阻尼最小二乘：jac (m, n)、err (m,) → Δq (n,)。"""
    jjt = jac @ jac.transpose(0, 1)
    eye = torch.eye(jjt.shape[0], device=jac.device, dtype=jac.dtype)
    return jac.transpose(0, 1) @ torch.linalg.solve(jjt + (damping**2) * eye, err)


def damped_nullspace(jac: torch.Tensor, damping: float) -> torch.Tensor:
    """N = I - J⁺J。位置任务的零空间里改姿态时，指缝速度保持接近 0。"""
    m, n = jac.shape
    jjt = jac @ jac.transpose(0, 1)
    eye_m = torch.eye(m, device=jac.device, dtype=jac.dtype)
    # (JJᵀ + λ²I)⁻¹ J ，形状 m×n
    x = torch.linalg.solve(jjt + (damping**2) * eye_m, jac)
    eye_n = torch.eye(n, device=jac.device, dtype=jac.dtype)
    return eye_n - jac.transpose(0, 1) @ x


def prioritized_pose_dq(
    jac6: torch.Tensor,
    pos_err: torch.Tensor,
    rot_err: torch.Tensor,
    *,
    primary: str = "pos",
    damping: float = 0.05,
    null_damping: float = 0.02,
    max_dq: float = 0.16,
) -> torch.Tensor:
    """主任务先满足，次任务只走主任务雅可比的零空间。

    primary=\"pos\"：指缝先到位，再转姿态。
    primary=\"rot\"：尖轴先转到抓取方向，再在不破坏该姿态的方向上移动指缝。
    """
    j_pos = jac6[:3, :]
    j_rot = jac6[3:, :]
    if primary == "rot":
        j_main, e_main = j_rot, rot_err
        j_rest, e_rest = j_pos, pos_err
    else:
        j_main, e_main = j_pos, pos_err
        j_rest, e_rest = j_rot, rot_err
    dq_main = dls_dq(j_main, e_main, damping)
    dq_rest = damped_nullspace(j_main, null_damping) @ dls_dq(j_rest, e_rest, damping)
    return torch.clamp(dq_main + dq_rest, -max_dq, max_dq)


def weighted_pose_dq(
    jac6: torch.Tensor,
    err6: torch.Tensor,
    joint_scale: torch.Tensor,
    *,
    damping: float = 0.05,
    max_dq: float = 0.12,
    null_q_err: torch.Tensor | None = None,
    null_gain: float = 0.0,
) -> torch.Tensor:
    """一次求解 6 维位姿。joint_scale 小的关节更贵，转动优先留给腕。

    Δq = W y，y = DLS(J W, e)。7 轴时，姿态任务之后剩下的 1 维可把
    null_q_err 收进整张雅可比的零空间，指缝位姿保持不动。
    """
    w = joint_scale.reshape(-1).to(device=jac6.device, dtype=jac6.dtype)
    if int(w.numel()) != int(jac6.shape[1]):
        raise ValueError(f"joint_scale {int(w.numel())} != jac columns {int(jac6.shape[1])}")
    jac_w = jac6 * w.unsqueeze(0)
    y = dls_dq(jac_w, err6, damping)
    if null_q_err is not None and null_gain > 0.0:
        q_err = null_q_err.reshape(-1).to(device=jac6.device, dtype=jac6.dtype)
        z = null_gain * q_err / w.clamp(min=1e-3)
        y = y + damped_nullspace(jac_w, damping) @ z
    return torch.clamp(w * y, -max_dq, max_dq)


def split_arm_wrist_dq(
    jac6: torch.Tensor,
    pos_err: torch.Tensor,
    rot_err: torch.Tensor,
    *,
    arm_cols: tuple[int, ...] = (0, 1, 2),
    wrist_cols: tuple[int, ...] = (4, 5),
    damping: float = 0.05,
    wrist_damping: float = 0.08,
    max_arm_dq: float = 0.08,
    max_wrist_dq: float = 0.06,
    null_rot: bool = False,
) -> torch.Tensor:
    """大臂只追指缝位置，腕只追姿态。

    腕转动带来的指缝位移先从位置误差里扣掉，大臂再补到抓取点。
    未列入 arm_cols / wrist_cols 的关节增量保持 0（Piper 的 joint4 由调用方锁住）。
    OpenArm 顶抓传入 arm_cols=(0,1,3)、wrist_cols=(4,5,6)，joint3 由调用方锁住。
    null_rot 时，腕没吃掉的姿态残差再走大臂位置雅可比的零空间，指缝不离开路点。
    """
    n = jac6.shape[1]
    dq = torch.zeros(n, device=jac6.device, dtype=jac6.dtype)
    j_pos = jac6[:3, :]
    j_rot = jac6[3:, :]
    w_idx = list(wrist_cols)
    a_idx = list(arm_cols)
    dp = pos_err
    rot_left = rot_err
    if w_idx:
        dq_w = torch.clamp(
            dls_dq(j_rot[:, w_idx], rot_err, wrist_damping),
            -max_wrist_dq,
            max_wrist_dq,
        )
        for i, col in enumerate(w_idx):
            dq[col] = dq_w[i]
        dp = pos_err - j_pos[:, w_idx] @ dq_w
        rot_left = rot_err - j_rot[:, w_idx] @ dq_w
    if a_idx:
        dq_a = dls_dq(j_pos[:, a_idx], dp, damping)
        if null_rot:
            # 只在不移动指缝的方向上补腕的姿态残差
            dq_a = dq_a + damped_nullspace(j_pos[:, a_idx], damping) @ dls_dq(
                j_rot[:, a_idx], rot_left, wrist_damping
            )
        dq_a = torch.clamp(dq_a, -max_arm_dq, max_arm_dq)
        for i, col in enumerate(a_idx):
            dq[col] = dq_a[i]
    return dq


def pose_task_error(
    pos_w: torch.Tensor,
    quat_w: torch.Tensor,
    target_pos_w: torch.Tensor,
    target_quat_w: torch.Tensor,
    *,
    pos_weight: float = 1.0,
    rot_weight: float = 1.0,
    max_pos_step: float = 0.03,
    max_rot_step: float = 0.20,
) -> torch.Tensor:
    """世界系 6 维任务误差 [Δp; Δθ]，各段限幅后再进 DLS。"""
    dp = clamp_norm((target_pos_w - pos_w) * pos_weight, max_pos_step)
    dr = clamp_norm(quat_error_axis_angle(quat_w, target_quat_w) * rot_weight, max_rot_step)
    return torch.cat([dp, dr], dim=-1)


def rotation_matrix_to_quat(r: torch.Tensor) -> torch.Tensor:
    """3×3 旋转矩阵 → wxyz（Shepperd）。"""
    m00, m01, m02 = r[0, 0], r[0, 1], r[0, 2]
    m10, m11, m12 = r[1, 0], r[1, 1], r[1, 2]
    m20, m21, m22 = r[2, 0], r[2, 1], r[2, 2]
    trace = m00 + m11 + m22
    if float(trace) > 0.0:
        s = torch.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif float(m00) > float(m11) and float(m00) > float(m22):
        s = torch.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif float(m11) > float(m22):
        s = torch.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = torch.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return quat_normalize(torch.stack([w, x, y, z]))


def top_down_grasp_quat(
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    *,
    yaw: float = 0.0,
) -> torch.Tensor:
    """顶抓姿态：EE 局部 +Z 对齐世界 −Z，再绕世界 Z 转 yaw。

    约定：夹爪接近轴为 EE 的 +Z（指尖伸出方向）。若某机型轴向不同，
    请在调用处传入自定义四元数覆盖。
    """
    # 列向量为局部轴在世界系：R = [x | y | z]
    z = torch.tensor([0.0, 0.0, -1.0], device=device, dtype=dtype)
    c, s = math.cos(yaw), math.sin(yaw)
    x = torch.tensor([c, s, 0.0], device=device, dtype=dtype)
    y = torch.linalg.cross(z, x)
    # 若 yaw 使 x∥z（不应发生），兜底
    if float(torch.norm(y)) < 1e-8:
        x = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)
        y = torch.linalg.cross(z, x)
    y = y / torch.clamp(torch.norm(y), min=1e-8)
    x = torch.linalg.cross(y, z)
    x = x / torch.clamp(torch.norm(x), min=1e-8)
    r = torch.stack([x, y, z], dim=1)
    return rotation_matrix_to_quat(r)


def side_grasp_quat(
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    *,
    side: str = "left",
    yaw: float = 0.0,
) -> torch.Tensor:
    """侧夹姿态：指尖（EE +Z）从外侧指向物体。

    左抓点在物体 +Y，指尖朝世界 −Y；右抓点在 −Y，指尖朝世界 +Y。
    开口轴默认世界 +X（水平开合），yaw 绕接近轴转动开口。
    """
    z = torch.tensor(
        [0.0, -1.0 if side == "left" else 1.0, 0.0],
        device=device,
        dtype=dtype,
    )
    # 默认开口方向沿世界 +X，再绕接近轴转 yaw
    x0 = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)
    y0 = torch.linalg.cross(z, x0)
    if float(torch.norm(y0)) < 1e-8:
        x0 = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype)
        y0 = torch.linalg.cross(z, x0)
    y0 = y0 / torch.clamp(torch.norm(y0), min=1e-8)
    x0 = torch.linalg.cross(y0, z)
    x0 = x0 / torch.clamp(torch.norm(x0), min=1e-8)
    # 绕 z 转 yaw
    c, s = math.cos(yaw), math.sin(yaw)
    x = c * x0 + s * y0
    y = -s * x0 + c * y0
    r = torch.stack([x, y, z], dim=1)
    return rotation_matrix_to_quat(r)


def point_jacobian_6d(jac_ee: torch.Tensor, r_w: torch.Tensor) -> torch.Tensor:
    """把 EE 几何雅可比换成相对 EE 偏移 r_w 的点的 6×n 雅可比。

    线速度 v = v_ee + ω × r，角速度仍取 EE。指缝目标用这个雅可比，
    腕部姿态没到位时位置任务仍然把指缝拉到目标点上。
    """
    jv = jac_ee[:3, :]
    jw = jac_ee[3:, :]
    rx, ry, rz = r_w.reshape(3)
    z = r_w.new_zeros(())
    skew = torch.stack(
        [
            torch.stack([z, -rz, ry]),
            torch.stack([rz, z, -rx]),
            torch.stack([-ry, rx, z]),
        ]
    )
    out = jac_ee.clone()
    out[:3, :] = jv - skew @ jw
    return out


def extract_ee_jacobian_6d(robot, ee_idx: int, j_ids: list[int], jac_idx: int | None = None) -> torch.Tensor:
    """取出 6×n 几何雅可比（线速度 + 角速度，世界系）。"""
    jac_all = robot.root_physx_view.get_jacobians()
    if jac_idx is None:
        jac_idx = _jacobi_body_idx(robot, ee_idx)
    if getattr(robot, "is_fixed_base", True):
        jac = jac_all[0, jac_idx, 0:6, :][:, j_ids]
    else:
        cols = [i + 6 for i in j_ids]
        jac = jac_all[0, jac_idx, 0:6, :][:, cols]
    if float(jac.norm()) < 1e-4:
        for bi in range(jac_all.shape[1]):
            cand = jac_all[0, bi, 0:6, :][:, j_ids]
            if float(cand.norm()) > 0.2:
                return cand
    return jac


def drive_ee_pose(
    robot,
    ee_body_substr: str,
    arm_joint_names: list[str],
    target_pos_w: torch.Tensor,
    target_quat_w: torch.Tensor,
    *,
    damping: float = 0.06,
    max_dq: float = 0.20,
    pos_weight: float = 1.0,
    rot_weight: float = 1.0,
    max_pos_step: float = 0.03,
    max_rot_step: float = 0.25,
) -> tuple[float, float]:
    """用 6 维雅可比驱动末端到目标位姿，返回 (位置误差 m, 姿态误差 rad)。

    会直接 set_joint_position_target。环境若有 ActionManager，
    应把同一 DLS 步编码进 action（见 ScriptedBimanualDemo）。
    """
    ee_idx = _body_index(robot, ee_body_substr)
    j_ids = _joint_ids(robot, arm_joint_names)
    device = robot.device
    ee_pos = robot.data.body_pos_w[0, ee_idx]
    ee_quat = robot.data.body_quat_w[0, ee_idx]
    pos_err = float(torch.norm(target_pos_w.to(device) - ee_pos))
    rot_err = float(torch.norm(quat_error_axis_angle(ee_quat, target_quat_w.to(device))))
    if pos_err < 1e-4 and rot_err < 1e-3:
        return pos_err, rot_err
    try:
        jac = extract_ee_jacobian_6d(robot, ee_idx, j_ids)
        err6 = pose_task_error(
            ee_pos,
            ee_quat,
            target_pos_w.to(device),
            target_quat_w.to(device),
            pos_weight=pos_weight,
            rot_weight=rot_weight,
            max_pos_step=max_pos_step,
            max_rot_step=max_rot_step,
        )
        dq = torch.clamp(dls_dq(jac, err6, damping), -max_dq, max_dq)
    except Exception:
        q = robot.data.joint_pos[0, j_ids]
        robot.set_joint_position_target(q.unsqueeze(0), joint_ids=j_ids)
        return pos_err, rot_err
    q = robot.data.joint_pos[0, j_ids] + dq
    if hasattr(robot.data, "soft_joint_pos_limits"):
        lo = robot.data.soft_joint_pos_limits[0, j_ids, 0]
        hi = robot.data.soft_joint_pos_limits[0, j_ids, 1]
        q = torch.clamp(q, lo, hi)
    robot.set_joint_position_target(q.unsqueeze(0), joint_ids=j_ids)
    return pos_err, rot_err
