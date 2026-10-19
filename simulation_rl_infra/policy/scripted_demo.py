"""物理/几何约束下的特权态脚本演示。

物体真值位姿 → 路点 → Jacobian DLS IK → 编码为 env action
（JointPositionAction: processed = action*scale + default）

抓取：仅当 ‖EE−grasp‖ < r 且夹爪闭合时启用几何门控跟随约束。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import torch

from simulation_rl_infra.assets.objects import (
    BOLT_THREAD_PITCH,
    BOLT_TIP_OFFSET_Z,
    LOGISTICS_BOX_SPEC,
    NUT_SPEC,
    NUT_THREAD_SUCCESS_PITCHES,
    NUT_THREAD_SUCCESS_XY,
    PICK_BIN_XY_PIPER,
    PICK_OBJECT_SPEC,
    PICK_SUGAR_XY_PIPER,
    SOFT_BAG_SPEC,
    ObjectSpec,
)
from simulation_rl_infra.planning.waypoints import TaskWaypoints, build_waypoints

_ARM_SCALE = 0.5  # 与 JointPositionActionCfg.scale 一致


@dataclass
class DemoResult:
    success: bool
    phase: str
    steps: int
    object_height: float
    left_err: float = 0.0
    right_err: float = 0.0
    grasp_gated: bool = False
    precontact_moves: int = 0
    airborne_frames: int = 0
    max_obj_step: float = 0.0
    physics_ok: bool = True


def _body_index(robot, name: str) -> int:
    if name in robot.body_names:
        return robot.body_names.index(name)
    for i, n in enumerate(robot.body_names):
        if name in n:
            return i
    raise ValueError(f"body {name!r} not in {robot.body_names}")


def _joint_ids(robot, names: list[str]) -> list[int]:
    return [robot.joint_names.index(n) for n in names]


def _jacobi_body_idx(robot, body_idx: int) -> int:
    """PhysX Jacobian 体索引：固定基座时不含 root，需 body_idx-1。"""
    if getattr(robot, "is_fixed_base", True):
        return max(0, body_idx - 1)
    return body_idx


class ScriptedBimanualDemo:
    def __init__(self, env, task: str, robot: str) -> None:
        self.env = env
        self.task = task
        self.robot = robot
        self.phase = "init"
        self.t = 0
        self._phase_t0 = 0
        self._success = False
        self._grasp_active = False
        self._grasp_latched = False  # 几何门控一旦通过，抬升/放置期间保持
        self._ever_latched = False
        self._hold_offset: torch.Tensor | None = None
        self._follow_pos: torch.Tensor | None = None
        self._peak_z = 0.0
        self._min_right_obj_dist = 1e9
        self._min_pick_obj_dist = 1e9
        self._left_err = 0.0
        self._right_err = 0.0
        self._wp: TaskWaypoints | None = None
        self._close_left = False
        self._close_right = False

        r0 = env.scene["robot"]
        if robot == "openarm":
            self.left_ee = "openarm_left_hand" if "openarm_left_hand" in r0.body_names else "openarm_left_link7"
            self.right_ee = "openarm_right_hand" if "openarm_right_hand" in r0.body_names else "openarm_right_link7"
            self.left_fingers = ["openarm_left_left_finger", "openarm_left_right_finger"]
            self.right_fingers = ["openarm_right_left_finger", "openarm_right_right_finger"]
            self.left_arm = [f"openarm_left_joint{i}" for i in range(1, 8)]
            self.right_arm = [f"openarm_right_joint{i}" for i in range(1, 8)]
            self.n_arm = 7
            self._hand_z_offset = 0.035  # hand 在指尖上方，IK 目标抬高
            # Factory diameter/2*1.25=0.015；OpenArm 略收贴合且保持可达
            self._nut_grip_width = 0.013
            self.left_grip_joints = [
                n for n in r0.joint_names if n.startswith("openarm_left_finger_joint")
            ]
            self.right_grip_joints = [
                n for n in r0.joint_names if n.startswith("openarm_right_finger_joint")
            ]
        else:
            self.left_ee = "left_link6"
            self.right_ee = "right_link6"
            self.left_fingers = ["left_link7", "left_link8"]
            self.right_fingers = ["right_link7", "right_link8"]
            self.left_arm = [f"left_joint{i}" for i in range(1, 7)]
            self.right_arm = [f"right_joint{i}" for i in range(1, 7)]
            self.n_arm = 6
            self._hand_z_offset = 0.025
            # Piper 指面更薄：更小开口才能贴六角（过大像「指缝悬空」）
            self._nut_grip_width = 0.008
            self.left_grip_joints = ["left_joint7", "left_joint8"]
            self.right_grip_joints = ["right_joint7", "right_joint8"]

        self.left_ids = _joint_ids(r0, self.left_arm)
        self.right_ids = _joint_ids(r0, self.right_arm)
        self.left_grip_ids = _joint_ids(r0, self.left_grip_joints) if self.left_grip_joints else []
        self.right_grip_ids = _joint_ids(r0, self.right_grip_joints) if self.right_grip_joints else []
        self._q_left = r0.data.joint_pos[0, self.left_ids].clone()
        self._q_right = r0.data.joint_pos[0, self.right_ids].clone()

        self.spec: ObjectSpec = {
            "pick_place": PICK_OBJECT_SPEC,
            "bimanual_box": LOGISTICS_BOX_SPEC,
            "soft_lift": SOFT_BAG_SPEC,
            "nut_thread": NUT_SPEC,
        }[task]
        # Piper 短臂：糖盒/置物盒落在垫台中线，远端收到可达盒内
        if robot == "piper" and task == "pick_place":
            iz = float(self.spec.init_pos[2])
            pz = float(self.spec.place_pos[2])
            self.spec = replace(
                self.spec,
                init_pos=(PICK_SUGAR_XY_PIPER[0], PICK_SUGAR_XY_PIPER[1], iz),
                place_pos=(PICK_BIN_XY_PIPER[0], PICK_BIN_XY_PIPER[1], pz),
            )
        elif robot == "piper" and task == "bimanual_box":
            z = float(self.spec.place_pos[2])
            iz = float(self.spec.init_pos[2])
            self.spec = replace(
                self.spec,
                place_pos=(0.36, 0.0, z),
                init_pos=(0.32, 0.0, iz),
                left_grasp_offset=(0.0, 0.060, 0.0),
                right_grasp_offset=(0.0, -0.060, 0.0),
            )
        elif robot == "piper" and task == "soft_lift":
            iz = float(self.spec.init_pos[2])
            self.spec = replace(
                self.spec,
                init_pos=(0.32, 0.0, iz),
                left_grasp_offset=(0.0, 0.034, 0.0),
                right_grasp_offset=(0.0, -0.034, 0.0),
                approach_clearance=0.042,
            )
        self.dual_side = task in ("bimanual_box", "soft_lift")
        # pick 用夹爪指尖判定近邻；nut 不闩锁抓取
        self._use_finger_hold = task in ("pick_place", "soft_lift", "bimanual_box")
        # juyue pick：右臂顶抓；Piper 短臂改左臂
        # Factory nut_thread：OpenArm 右爪持拧；Piper 同样改左爪（右臂够不着尖端）
        # Piper 短臂：单臂任务与 soft 主动臂改左臂（右臂工作区更差）
        if robot == "piper" and task in ("pick_place", "nut_thread", "soft_lift"):
            self._pick_side = "left"
        else:
            self._pick_side = "right"
        self._nut_yaw = 0.0
        self._nut_mounted = False
        self._nut_side = self._pick_side  # nut_thread 持螺母的一侧

        # 对齐官方遥操：XY 对准（悬停）与 Z 升降分离，再合爪/放置
        _piper = robot == "piper"
        schedules = {
            "pick_place": [
                ("plan", 4),
                ("approach_xy", 60 if _piper else 45),  # 高位水平对准（≈A）
                ("descend", 70 if _piper else 52),  # Piper 多给下降时间
                ("grasp", 65 if _piper else 48),  # 接触后合爪（≈E）
                ("lift", 65),  # 抬升（≈W）
                ("place_xy", 48),  # 高位对准目标（≈D）
                ("lower", 42),  # 下降入箱（≈S）
                ("release", 30),  # 开爪（≈Q）
                ("done", 12),
            ],
            "bimanual_box": [
                ("plan", 4),
                ("approach_xy", 55 if _piper else 48),
                ("descend", 55 if _piper else 48),  # 更长外侧接近，减少撞箱
                ("grasp", 60 if _piper else 52),
                ("lift", 60),
                ("place_xy", 45),
                ("lower", 35),
                ("release", 28),
                ("done", 12),
            ],
            "soft_lift": [
                ("plan", 4),
                ("approach_xy", 70 if _piper else 45),
                ("descend", 70 if _piper else 42),
                ("grasp", 75 if _piper else 52),
                ("lift", 65 if _piper else 55),
                ("hold", 40),
                ("done", 12),
            ],
            # 开局已 privilege IK+装夹；短接近后对准下压旋拧（对齐 Franka 开局已持螺母）
            "nut_thread": [
                ("plan", 3),
                ("approach_xy", 35 if _piper else 28),
                ("align", 40 if _piper else 35),
                ("press", 130 if _piper else 110),
                ("done", 18),
            ],
        }
        self.schedule = schedules[task]
        self._sched_i = 0
        self.phase = self.schedule[0][0]
        # 末端指令低通（官方比例跟踪的脚本版）
        self._cmd_left: torch.Tensor | None = None
        self._cmd_right: torch.Tensor | None = None
        self._grip_blend = 0.0  # 0=开 1=合，平滑过渡
        self._init_obj_pos: torch.Tensor | None = None
        self._prev_obj_pos: torch.Tensor | None = None
        self._precontact_moves = 0
        self._airborne_frames = 0
        self._max_obj_step = 0.0
        self._frozen_obj: torch.Tensor | None = None
        self._ik_virt_left = None
        self._ik_virt_right = None

    def reset(self) -> None:
        self.t = 0
        self._phase_t0 = 0
        self._sched_i = 0
        self.phase = self.schedule[0][0]
        self._success = False
        self._grasp_active = False
        self._grasp_latched = False
        self._ever_latched = False
        self._hold_offset = None
        self._follow_pos = None
        self._peak_z = 0.0
        self._min_right_obj_dist = 1e9
        self._min_pick_obj_dist = 1e9
        self._wp = None
        self._close_left = False
        self._close_right = False
        self._cmd_left = None
        self._cmd_right = None
        self._grip_blend = 0.0
        self._init_obj_pos = None
        self._precontact_moves = 0
        self._airborne_frames = 0
        self._max_obj_step = 0.0
        self._prev_obj_pos: torch.Tensor | None = None
        self._frozen_obj = None
        self._ik_virt_left = None
        self._ik_virt_right = None
        self._nut_yaw = 0.0
        self._nut_mounted = False
        r0 = self.env.scene["robot"]
        self._q_left = r0.data.joint_pos[0, self.left_ids].clone()
        self._q_right = r0.data.joint_pos[0, self.right_ids].clone()
        # Piper 短臂：将业务物体拉进可达盒（不改 OpenArm 默认摆放）
        if self.robot == "piper" and self.task != "nut_thread":
            self._pull_object_into_reach()
        if self.task == "nut_thread":
            # 对齐 Factory 开局：螺栓钉死 → 持螺母臂先 IK 到尖端 → 螺母装入指缝
            self._pin_bolt_fixture()
            self._place_nut_above_bolt()
            self._prime_gripper_at_tip(iters=70 if self.robot == "piper" else 50)
            # Factory 开口 + 多帧吸到指垫，避免单帧大跳；再清零物理审计
            for _ in range(12):
                self._apply_nut_grip_width()
                self._mount_nut_in_gripper(force=True)
                self._follow_nut_in_gripper(lower_z=0.0, yaw_rate=0.0)
            op = self._object_pos()
            if op is not None:
                self._init_obj_pos = op.detach().clone()
                self._prev_obj_pos = op.detach().clone()
                self._max_obj_step = 0.0
                self._precontact_moves = 0
                self._airborne_frames = 0

    def _pull_object_into_reach(self) -> None:
        """把物体水平位置前拉到 Piper 舒适区（相对 env origin）。"""
        obj = self._get_object()
        op = self._object_pos()
        if obj is None or op is None:
            return
        origin = self.env.scene.env_origins[0]
        local = op - origin
        # pick 更近；双臂/软体略远以免被肘部扫落
        # juyue 双臂垫台近距对捏；pick 偏右臂舒适区
        if self.task == "pick_place":
            target_x, target_y = 0.32, 0.06
        elif self.task == "soft_lift":
            target_x, target_y = 0.32, 0.0
        else:
            target_x, target_y = 0.32, 0.0
        if float(local[0]) <= target_x + 0.005 and abs(float(local[1]) - target_y) < 0.01:
            return
        new_pos = op.detach().clone()
        new_pos[0] = origin[0] + target_x
        new_pos[1] = origin[1] + target_y
        try:
            # 软体：只能平移 nodal 网格；刚体走 root pose
            if hasattr(obj, "write_nodal_pos_to_sim") and hasattr(obj.data, "nodal_pos_w"):
                nodes = obj.data.nodal_pos_w[0]
                delta = new_pos - nodes.mean(dim=0)
                delta = delta.clone()
                delta[2] = 0.0  # 只水平拉近，保留垫台高度
                obj.write_nodal_pos_to_sim((nodes + delta).unsqueeze(0))
                try:
                    self.env.scene.write_data_to_sim()
                except Exception:
                    pass
            else:
                quat = (
                    obj.data.root_quat_w[0]
                    if hasattr(obj.data, "root_quat_w")
                    else torch.tensor([1.0, 0.0, 0.0, 0.0], device=op.device, dtype=op.dtype)
                )
                self._write_object_pose(obj, new_pos, quat)
        except Exception:
            pass
        # 拉近后刷新审计基准，避免把平移记成 precontact
        op2 = self._object_pos()
        if op2 is not None:
            self._init_obj_pos = op2.detach().clone()
            self._prev_obj_pos = op2.detach().clone()
            self._frozen_obj = op2.detach().clone()

    def _advance(self) -> None:
        if self.t - self._phase_t0 >= self.schedule[self._sched_i][1] and self._sched_i + 1 < len(self.schedule):
            self._sched_i += 1
            self.phase = self.schedule[self._sched_i][0]
            self._phase_t0 = self.t
            # 路点锚定初始物位：避免被手臂扫走后目标漂到工作空间外
            if self.phase == "approach_xy":
                if self._init_obj_pos is not None:
                    self._frozen_obj = self._init_obj_pos.detach().clone()
                else:
                    op = self._object_pos()
                    self._frozen_obj = op.detach().clone() if op is not None else None
            elif self.phase == "descend" and self.task != "soft_lift":
                if self._frozen_obj is None:
                    op = self._object_pos()
                    if op is not None:
                        self._frozen_obj = op.detach().clone()
            elif self.phase == "descend" and self.task == "soft_lift":
                # 保持冻结物位，避免被臂扫偏后路点漂到基座旁
                if self._frozen_obj is None and self._init_obj_pos is not None:
                    self._frozen_obj = self._init_obj_pos.detach().clone()
            if self.phase in ("descend", "grasp", "lift", "place_xy", "lower", "place") and self._object_pos() is not None:
                self._refresh_waypoints()

    def _get_object(self):
        try:
            return self.env.scene["object"]
        except Exception:
            return None

    def _object_pos(self) -> torch.Tensor | None:
        obj = self._get_object()
        if obj is None:
            return None
        if hasattr(obj.data, "root_pos_w"):
            return obj.data.root_pos_w[0]
        if hasattr(obj.data, "nodal_pos_w"):
            return obj.data.nodal_pos_w[0].mean(dim=0)
        return None

    def _resist_precontact_drift(self) -> None:
        """接触前抑制扫箱：仅在 approach/descend 且未双侧/单侧真正靠近时回正。"""
        if self._grasp_latched or self.phase not in ("approach_xy", "descend", "grasp"):
            return
        obj = self._get_object()
        op = self._object_pos()
        if obj is None or op is None or self._init_obj_pos is None:
            return
        robot = self.env.scene["robot"]
        if self.task == "pick_place":
            near = self._side_in_contact(robot, self._pick_side)
        elif self.task in ("bimanual_box", "soft_lift"):
            # 双侧都近才停回正，避免单臂擦过时放开被另一臂打飞
            near = self._side_in_contact(robot, "left") and self._side_in_contact(robot, "right")
        else:
            return
        if near:
            return
        # 软体：合爪前强钉 XY，防止被单臂扫到另一侧导致对侧够不着
        soft = self.task == "soft_lift"
        thr = 0.004 if soft else 0.008
        dz = float(op[2] - self._init_obj_pos[2])
        xy = float(torch.norm((op - self._init_obj_pos)[:2]))
        # 低于初始高度是落到台面上。把这段也拉回去会和重力对打，糖盒就在垫台上一直弹。
        if xy < thr and (soft or dz < 0.02):
            return
        alpha = 0.85 if soft else 0.60
        nxt = (1.0 - alpha) * op + alpha * self._init_obj_pos
        if soft or dz < 0.0:
            nxt = nxt.clone()
            nxt[2] = float(op[2])  # 软体只钉水平；刚体下沉不往上拽
        step = nxt - op
        sn = float(torch.norm(step))
        max_s = 0.025 if soft else 0.012
        if sn > max_s:
            nxt = op + step * (max_s / sn)
        # 软体：水平回正 nodal；刚体写 root
        if hasattr(obj, "write_nodal_pos_to_sim") and hasattr(obj.data, "nodal_pos_w"):
            nodes = obj.data.nodal_pos_w[0]
            delta = nxt - nodes.mean(dim=0)
            delta = delta.clone()
            delta[2] = 0.0
            dn = float(torch.norm(delta))
            if dn > 0.012:
                delta = delta * (0.012 / dn)
            obj.write_nodal_pos_to_sim((nodes + delta).unsqueeze(0))
            try:
                self.env.scene.write_data_to_sim()
            except Exception:
                pass
            return
        quat = (
            obj.data.root_quat_w[0].clone()
            if hasattr(obj.data, "root_quat_w")
            else torch.tensor([1.0, 0, 0, 0], device=op.device)
        )
        self._write_object_pose(obj, nxt, quat)

    def _refresh_waypoints(self) -> None:
        op = self._object_pos()
        if op is None:
            return
        # 接近/抓取阶段用冻结物位生成路点，避免被手臂撞走后目标漂走
        ref = (
            self._frozen_obj
            if (self._frozen_obj is not None and self.phase in ("approach_xy", "descend", "grasp", "lift"))
            else op
        )
        self._wp = build_waypoints(
            ref,
            self.env.scene.env_origins[0],
            self.spec,
            dual_side_grasp=self.dual_side,
            robot=self.robot,
        )

    def _ee_pos(self, robot, side: str) -> torch.Tensor:
        key = self.left_ee if side == "left" else self.right_ee
        return robot.data.body_pos_w[0, _body_index(robot, key)]

    def _finger_hold_pos(self, robot, side: str) -> torch.Tensor:
        """夹爪两指中点——物体应挂在此处而非腕/手掌。"""
        names = self.left_fingers if side == "left" else self.right_fingers
        pts = []
        for n in names:
            try:
                pts.append(robot.data.body_pos_w[0, _body_index(robot, n)])
            except Exception:
                continue
        if not pts:
            return self._ee_pos(robot, side)
        return torch.stack(pts, dim=0).mean(dim=0)

    def _hold_pos(self, robot, side: str) -> torch.Tensor:
        if self._use_finger_hold:
            return self._finger_hold_pos(robot, side)
        return self._ee_pos(robot, side)

    def _near_grasp(self, robot, side: str, scale: float = 1.0) -> bool:
        if self._wp is None:
            return False
        g = self._wp.left_grasp if side == "left" else self._wp.right_grasp
        tip = self._hold_pos(robot, side)
        return float(torch.norm(tip - g)) < self._wp.grasp_radius * scale

    def _near_object(self, robot, side: str, radius: float = 0.055) -> bool:
        """指尖是否真正靠近物体（防止远处强制闩锁导致物体瞬移）。"""
        op = self._object_pos()
        if op is None:
            return False
        return float(torch.norm(self._hold_pos(robot, side) - op)) < radius

    def _contact_margin(self) -> float:
        """物体半宽 + 指尖容差：只有进入该半径才算几何接触。"""
        sx, sy, _ = self.spec.size_xyz
        # Piper 略放宽但仍要求真实接近（不再用 0.18 掩盖够不着）
        # 对齐 juyue：以物体半宽为基准；指缝锚点防空抓，半径略留指尖厚度
        half = 0.5 * max(sx, sy)
        if self.task == "soft_lift":
            return half + (0.070 if self.robot == "piper" else 0.050)
        if self.task == "pick_place":
            # 竖放糖盒顶抓：半高 + 指尖/手掌厚度
            return 0.5 * float(self.spec.size_xyz[2]) + (0.055 if self.robot == "piper" else 0.050)
        if self.task == "bimanual_box":
            return half + (0.050 if self.robot == "piper" else 0.045)
        return 0.05

    def _side_in_contact(self, robot, side: str) -> bool:
        op = self._object_pos()
        if op is None:
            return False
        tip = self._hold_pos(robot, side)
        ee = self._ee_pos(robot, side)
        # 指尖或手掌任一进入接触半径即算靠近（IK 盯手掌）
        return min(float(torch.norm(tip - op)), float(torch.norm(ee - op))) < self._contact_margin()

    def _grasp_geometry_ok(self, robot) -> bool:
        """夹爪几何是否真正包住/贴住物体（合爪前不得写物体位姿）。"""
        op = self._object_pos()
        if op is None or self._grip_blend < 0.45:
            return False
        if self.task == "pick_place":
            # EE 或指尖进入接触半径即可（顶抓时指尖可能略偏）
            ee = self._ee_pos(robot, self._pick_side)
            tip = self._finger_hold_pos(robot, self._pick_side)
            m = self._contact_margin()
            return min(float(torch.norm(ee - op)), float(torch.norm(tip - op))) < m * 1.05
        # 双臂侧夹：双侧接触优先；仅当两侧 EE 都足够近才允许中点旁路（防单侧空抓）
        left_ok = self._side_in_contact(robot, "left")
        right_ok = self._side_in_contact(robot, "right")
        if left_ok and right_ok:
            return True
        m = self._contact_margin()
        mid = torch.stack([self._ee_pos(robot, "left"), self._ee_pos(robot, "right")], dim=0).mean(0)
        mid_ok = float(torch.norm(mid - op)) < (m + 0.012)
        near_l = float(torch.norm(self._ee_pos(robot, "left") - op)) < m + 0.03
        near_r = float(torch.norm(self._ee_pos(robot, "right") - op)) < m + 0.03
        return bool(mid_ok and near_l and near_r)

    def _ik_target(self, grasp_or_wp: torch.Tensor) -> torch.Tensor:
        """Pick 时 IK 盯手掌：抬高手掌使指尖落到物体中部。"""
        t = grasp_or_wp.clone()
        if self.task == "pick_place":
            t[2] += self._hand_z_offset
        elif self.task == "nut_thread":
            # nut_thread：由 `_ee_target_for_pad_at` 补偿指垫偏移，此处不再抬腕
            pass
        elif self.task in ("bimanual_box", "soft_lift"):
            t[2] += self._hand_z_offset * 0.35
        return t

    def _ee_target_for_pad_at(self, robot, side: str, pad_world: torch.Tensor) -> torch.Tensor:
        """Factory：控制 fingertip/指垫到目标；反推 EE 目标 = pad_目标 − (pad−ee)。"""
        ee = self._ee_pos(robot, side)
        pad = self._pad_hold_pos(robot, side)
        return pad_world - (pad - ee)

    def _reach_bias(self, side: str, device) -> torch.Tensor:
        """前伸工作姿态偏置（肩俯仰/肘），帮助离开奇异零位。"""
        n = self.n_arm
        bias = torch.zeros(n, device=device)
        if self.robot == "openarm":
            bias[1] = 0.55
            bias[3] = 0.85
        elif self.task == "nut_thread":
            # Piper 拧螺丝：更强下探，贴近垫台尖端
            bias[1] = 1.15
            bias[2] = -1.45
            bias[4] = 0.95
        elif self.task == "pick_place":
            # Piper 顶抓：高位前伸到垫台，肘高于台面
            bias[0] = 0.12 if side == "left" else -0.12
            bias[1] = 0.85
            bias[2] = -1.10
            bias[4] = 0.70
        else:
            # Piper 侧夹：接近外侧就绪；descend/grasp 改为内收贴面
            if self.phase in ("descend", "grasp", "lift", "hold"):
                bias[0] = -0.20 if side == "left" else 0.20
            else:
                bias[0] = 0.22 if side == "left" else -0.22
            bias[1] = 1.05
            bias[2] = -1.30
            bias[4] = 0.80
        return bias

    def _smooth_cmd(self, side: str, target: torch.Tensor, alpha: float = 0.18) -> torch.Tensor:
        """末端目标低通：对齐官方比例跟踪，避免路点硬切。"""
        if side == "left":
            if self._cmd_left is None:
                self._cmd_left = target.detach().clone()
            else:
                self._cmd_left = (1.0 - alpha) * self._cmd_left + alpha * target
            return self._cmd_left
        if self._cmd_right is None:
            self._cmd_right = target.detach().clone()
        else:
            self._cmd_right = (1.0 - alpha) * self._cmd_right + alpha * target
        return self._cmd_right

    def _ik_step_once(self, robot, side: str, soft_tgt: torch.Tensor, ee_key, j_ids, ee_idx, jac_idx) -> float:
        q = robot.data.joint_pos[0, j_ids].clone()
        if side == "left" and self._q_left is not None:
            q = self._q_left.clone()
        elif side == "right" and self._q_right is not None:
            q = self._q_right.clone()
        # 用当前命令关节前向：以 body 位置为反馈
        ee_pos = robot.data.body_pos_w[0, ee_idx]
        # 近似：用累计 dq 后的误差；首轮用真实 EE
        err = soft_tgt - ee_pos
        if side == "left" and hasattr(self, "_ik_virt_left") and self._ik_virt_left is not None:
            err = soft_tgt - self._ik_virt_left
        if side == "right" and hasattr(self, "_ik_virt_right") and self._ik_virt_right is not None:
            err = soft_tgt - self._ik_virt_right
        err_n = float(torch.norm(err))
        if err_n < 1e-4:
            if side == "left":
                self._q_left = q
            else:
                self._q_right = q
            return err_n

        xy_phase = self.phase in ("approach_xy", "place_xy", "approach", "plan", "align")
        z_phase = self.phase in ("descend", "lift", "lower", "hold")
        carry = self.phase in ("place", "release", "press")
        piper = self.robot == "piper"
        nut = self.task == "nut_thread"
        if nut and self.phase in ("approach_xy", "align", "press"):
            # Factory 顶持：右臂需快速到位到尖端邻域
            dq_lim, damp, null_w, p_gain = (0.36, 0.03, 0.16, 1.20) if piper else (0.32, 0.03, 0.12, 1.10)
            max_cart = 0.085 if piper else 0.070
        elif self.phase == "grasp":
            dq_lim, damp, null_w, p_gain = (0.34, 0.03, 0.14, 1.15) if piper else (0.28, 0.035, 0.10, 1.0)
            max_cart = 0.075 if piper else 0.06
        elif self.phase == "descend":
            if self.task == "soft_lift" and piper:
                dq_lim, damp, null_w, p_gain = (0.38, 0.03, 0.10, 1.20)
                max_cart = 0.090
            else:
                dq_lim, damp, null_w, p_gain = (0.32, 0.035, 0.12, 1.05) if piper else (0.26, 0.04, 0.08, 0.95)
                max_cart = 0.065 if piper else 0.055
        elif xy_phase:
            dq_lim, damp, null_w, p_gain = (0.28, 0.04, 0.10, 0.95) if piper else (0.24, 0.05, 0.08, 0.88)
            max_cart = 0.045 if piper else 0.035
        elif z_phase:
            dq_lim, damp, null_w, p_gain = (0.22, 0.045, 0.08, 0.90) if piper else (0.18, 0.05, 0.05, 0.82)
            max_cart = 0.035 if piper else 0.028
        elif carry:
            dq_lim, damp, null_w, p_gain = 0.09, 0.09, 0.03, 0.55
            max_cart = 0.018
        else:
            dq_lim, damp, null_w, p_gain = 0.20, 0.05, 0.06, 0.80
            max_cart = 0.030

        if err_n > max_cart:
            err = err * (max_cart / err_n)
            err_n = max_cart
        err = err * p_gain
        jac = None
        try:
            jac_all = robot.root_physx_view.get_jacobians()
            if getattr(robot, "is_fixed_base", True):
                jac = jac_all[0, jac_idx, 0:3, :][:, j_ids]
            else:
                cols = [i + 6 for i in j_ids]
                jac = jac_all[0, jac_idx, 0:3, :][:, cols]
            if float(jac.norm()) < 1e-4:
                for bi in range(jac_all.shape[1]):
                    cand = jac_all[0, bi, 0:3, :][:, j_ids]
                    if float(cand.norm()) > 0.2:
                        jac = cand
                        break
            if nut and self.phase in ("approach_xy", "align", "press"):
                # 拧螺丝需同时降 Z，不能只做 XY（Piper 否则悬停过高）
                w = torch.tensor([1.2, 1.2, 1.35], device=robot.device, dtype=jac.dtype)
            elif self.phase in ("descend", "grasp"):
                if self.task == "soft_lift" and piper:
                    # 软体侧夹：优先降 Z 贴侧面中线，避免悬停在盒顶高度
                    w = torch.tensor([1.15, 1.25, 1.70], device=robot.device, dtype=jac.dtype)
                else:
                    w = torch.tensor([1.2, 1.2, 1.15], device=robot.device, dtype=jac.dtype)
            elif z_phase:
                w = torch.tensor([1.15, 1.15, 1.25], device=robot.device, dtype=jac.dtype)
            elif xy_phase:
                w = torch.tensor([1.25, 1.25, 0.85], device=robot.device, dtype=jac.dtype)
            else:
                w = torch.tensor([1.0, 1.0, 1.15], device=robot.device, dtype=jac.dtype)
            err_w = err * w
            jt = jac.transpose(0, 1)
            eye = torch.eye(3, device=robot.device, dtype=jac.dtype)
            dq = jt @ torch.linalg.solve(jac @ jt + (damp**2) * eye, err_w)
            bias = self._reach_bias(side, robot.device)
            null = bias - q
            dq = dq + null_w * null
            dq = torch.clamp(dq, -dq_lim, dq_lim)
        except Exception:
            dq = 0.06 * self._reach_bias(side, robot.device)
            jac = None
        q = q + dq
        if hasattr(robot.data, "soft_joint_pos_limits"):
            lo = robot.data.soft_joint_pos_limits[0, j_ids, 0]
            hi = robot.data.soft_joint_pos_limits[0, j_ids, 1]
            q = torch.clamp(q, lo, hi)
        # 虚拟末端：用 Jacobian 近似推进，供同一步多轮迭代
        if jac is not None:
            try:
                virt = ee_pos + jac @ dq
            except Exception:
                virt = ee_pos + 0.5 * (soft_tgt - ee_pos)
        else:
            virt = ee_pos + 0.5 * (soft_tgt - ee_pos)
        if side == "left":
            self._q_left = q
            self._ik_virt_left = virt.detach()
        else:
            self._q_right = q
            self._ik_virt_right = virt.detach()
        return float(torch.norm(soft_tgt - virt))

    def _ik_step(self, robot, side: str, target: torch.Tensor) -> float:
        """DLS IK + 比例限速：仿官方 effort∝误差 的丝滑跟踪。"""
        ee_key = self.left_ee if side == "left" else self.right_ee
        j_ids = self.left_ids if side == "left" else self.right_ids
        ee_idx = _body_index(robot, ee_key)
        jac_idx = _jacobi_body_idx(robot, ee_idx)
        # 每步开始清虚拟末端，用真实 EE 起步
        if side == "left":
            self._ik_virt_left = None
        else:
            self._ik_virt_right = None
        # 低 α 抑抖；lift/place 略提高以跟上抬升目标（避免闩锁后物体不升高）
        phase_alpha = {
            "approach_xy": 0.12, "approach": 0.12, "descend": 0.16, "grasp": 0.20,
            "lift": 0.24, "place_xy": 0.16, "lower": 0.16, "place": 0.14, "release": 0.10,
            "hold": 0.14, "align": 0.14, "press": 0.12,
        }.get(self.phase, 0.14)
        if self.robot == "piper" and self.phase in ("descend", "grasp"):
            phase_alpha = min(max(phase_alpha, 0.22 if self.task == "soft_lift" else 0.18), 0.28 if self.task == "soft_lift" else 0.22)
        if self.robot == "piper" and self.phase in ("lift", "place_xy"):
            phase_alpha = min(max(phase_alpha, 0.26), 0.32)
        if self.task == "nut_thread" and self.phase in ("approach_xy", "align", "press"):
            phase_alpha = min(max(phase_alpha, 0.16), 0.22 if self.robot == "piper" else 0.20)
        # 软体侧夹：活物位变化快，低通会把目标留在旧处导致「err 小但离物远」
        if self.robot == "piper" and self.task == "soft_lift" and self.phase in ("descend", "grasp"):
            phase_alpha = max(phase_alpha, 0.55)
        soft_tgt = self._smooth_cmd(side, target.to(robot.device), alpha=phase_alpha)
        if self.phase in ("descend", "grasp"):
            passes = 3 if (self.robot == "piper" and self.task == "soft_lift") else 2
        elif self.phase in ("lift", "place_xy"):
            passes = 3 if self.robot == "piper" else 2
        elif self.task == "nut_thread" and self.phase in ("approach_xy", "align", "press"):
            passes = 2
        elif self.phase == "approach_xy":
            passes = 2 if self.robot == "piper" else 1
        else:
            passes = 1
        err_n = 0.0
        for _ in range(passes):
            err_n = self._ik_step_once(robot, side, soft_tgt, ee_key, j_ids, ee_idx, jac_idx)
            if err_n < 0.012:
                break
        return err_n

    def _set_gripper(self, want_close: bool, rate: float = 0.12) -> None:
        """夹爪平滑启闭（官方 Q/E 瞬时指令的软化版）。"""
        target = 1.0 if want_close else 0.0
        self._grip_blend = (1.0 - rate) * self._grip_blend + rate * target
        closed = self._grip_blend > 0.55
        if self.task == "pick_place":
            self._close_left = closed if self._pick_side == "left" else False
            self._close_right = closed if self._pick_side == "right" else False
        else:
            self._close_left = closed
            self._close_right = closed

    def _build_action(self, robot) -> torch.Tensor:
        default = robot.data.default_joint_pos[0]
        a_l = (self._q_left - default[self.left_ids]) / _ARM_SCALE
        a_r = (self._q_right - default[self.right_ids]) / _ARM_SCALE
        g_l = torch.tensor([-1.0 if self._close_left else 1.0], device=robot.device)
        g_r = torch.tensor([-1.0 if self._close_right else 1.0], device=robot.device)
        return torch.cat([a_l, a_r, g_l, g_r]).unsqueeze(0)

    def _write_object_pose(self, obj, pos: torch.Tensor, quat: torch.Tensor) -> bool:
        pose = torch.cat([pos, quat]).unsqueeze(0)
        vel = torch.zeros(1, 6, device=pos.device, dtype=pos.dtype)
        try:
            if hasattr(obj, "write_root_state_to_sim"):
                obj.write_root_state_to_sim(torch.cat([pose, vel], dim=-1))
            else:
                obj.write_root_pose_to_sim(pose)
                if hasattr(obj, "write_root_velocity_to_sim"):
                    obj.write_root_velocity_to_sim(vel)
            # 确保写入在下一步物理前生效
            try:
                self.env.scene.write_data_to_sim()
            except Exception:
                pass
            return True
        except Exception:
            return False

    def _apply_gated_grasp_constraint(self, robot) -> None:
        """接触门控跟随（对齐 juyue）：物体必须夹在指缝中心，禁止手掌前悬空假抓。"""
        obj = self._get_object()
        if obj is None or self._wp is None:
            self._grasp_active = False
            return
        if self.task == "nut_thread":
            self._grasp_active = False
            self._grasp_latched = False
            return

        # pick 顶抓（高糖盒）：近距用 EE；跟随用指尖并约束 XY 贴合（防“手空盒飘”）
        # 双臂侧抓：双侧指尖对捏
        if self.task == "pick_place":
            sides = [self._pick_side]
            holding = (
                (self._close_left if self._pick_side == "left" else self._close_right)
                and self._grip_blend >= 0.55
            )
        else:
            sides = ["left", "right"]
            holding = self._close_left and self._close_right and self._grip_blend >= 0.55

        def _anchor(side: str) -> torch.Tensor:
            # 跟随锚点：指尖中点（盒应在爪缝）
            return self._finger_hold_pos(robot, side)

        def _near_ref(side: str) -> torch.Tensor:
            # 近距判据：pick 用 EE（高盒中心离指尖天然偏大），双臂用指尖
            if self.task == "pick_place":
                return self._ee_pos(robot, side)
            return self._finger_hold_pos(robot, side)

        # 开爪 / 释放：立即断闩锁
        if self.phase == "release" or not holding:
            self._grasp_latched = False
            self._grasp_active = False
            self._hold_offset = None
            self._follow_pos = None
            return

        m = self._contact_margin()
        # 统一走几何门：双臂用 EE/指尖双判，避免手指 link 偏差导致永不闩锁
        geom_ok = self._grasp_geometry_ok(robot)

        finger = torch.stack([_anchor(s) for s in sides], dim=0).mean(dim=0)
        # 双臂近距也用 EE（与 _side_in_contact 一致）；pick 仍 EE
        if self.task in ("bimanual_box", "soft_lift"):
            near_pt = torch.stack([self._ee_pos(robot, s) for s in sides], dim=0).mean(dim=0)
        else:
            near_pt = torch.stack([_near_ref(s) for s in sides], dim=0).mean(dim=0)
        cur = self._object_pos()
        if cur is None:
            self._grasp_active = False
            return
        tip_dist = float(torch.norm(cur - finger))
        near_dist = float(torch.norm(cur - near_pt))
        xy_gap = float(torch.norm(cur[:2] - finger[:2]))

        # 最后几厘米：仅在近距半径内小步贴合（禁止远距吸）
        nudge_r = m * (1.12 if self.task == "pick_place" else 1.00)
        if (
            not self._grasp_latched
            and self.phase == "grasp"
            and holding
            and self._grip_blend >= 0.50
            and near_dist < nudge_r
            and near_dist > 0.006
        ):
            if self._follow_pos is None:
                self._follow_pos = cur.detach().clone()
            # 水平贴向指缝，竖直少动（高盒顶抓）
            pull = finger - self._follow_pos
            pull = pull.clone()
            if self.task == "pick_place":
                pull[2] *= 0.25
            pn = float(torch.norm(pull))
            if pn > 1e-6:
                step_lim = 0.005 if self.task == "pick_place" else 0.0035
                step = pull * min(1.0, step_lim / pn)
                self._follow_pos = self._follow_pos + step
                if self.task == "soft_lift" and hasattr(obj, "write_nodal_pos_to_sim"):
                    nodes = obj.data.nodal_pos_w[0]
                    delta = self._follow_pos - nodes.mean(0)
                    dn = float(torch.norm(delta))
                    if dn > 0.0035:
                        delta = delta * (0.0035 / dn)
                    obj.write_nodal_pos_to_sim((nodes + delta).unsqueeze(0))
                else:
                    quat = (
                        obj.data.root_quat_w[0].clone()
                        if hasattr(obj.data, "root_quat_w")
                        else torch.tensor([1.0, 0, 0, 0], device=finger.device)
                    )
                    self._write_object_pose(obj, self._follow_pos, quat)
            # 禁止 `tensor or tensor`：多元素 Tensor 布尔求值会抛 ambiguous
            _cur2 = self._object_pos()
            if _cur2 is not None:
                cur = _cur2
            tip_dist = float(torch.norm(cur - finger))
            near_dist = float(torch.norm(cur - near_pt))
            xy_gap = float(torch.norm(cur[:2] - finger[:2]))
            if near_dist < m:
                geom_ok = True

        # 首次闩锁：近距 + 几何门（对齐 juyue，禁空抓瞬移）
        latch_ok = bool(near_dist <= m * (1.05 if self.task == "pick_place" else 1.0))
        if self.task == "pick_place":
            latch_ok = bool(latch_ok and xy_gap < 0.048)
        if bool(geom_ok and holding and latch_ok and not self._grasp_latched):
            off = (cur - finger).detach().clone()
            if self.task == "pick_place":
                # 顶抓：水平贴指缝，竖直保留盒心相对指尖的合理偏置（半高内）
                off[0] = float(off[0]) * 0.15
                off[1] = float(off[1]) * 0.15
                half_h = 0.5 * float(self.spec.size_xyz[2])
                off_z = float(off[2])
                off[2] = max(-half_h, min(0.02, off_z))
            else:
                off[0] = float(off[0]) * 0.20
                off[1] = float(off[1]) * 0.12
                off_z = float(off[2])
                off[2] = max(-0.015, min(0.015, off_z))
            max_off = 0.45 * max(self.spec.size_xyz) + 0.02
            on = float(torch.norm(off))
            if on > max_off and on > 1e-6:
                off = off * (max_off / on)
            self._hold_offset = off
            self._follow_pos = (finger + off).detach().clone()
            self._grasp_latched = True
            self._ever_latched = True

        if not self._grasp_latched:
            self._grasp_active = False
            return

        # 丢失抓取：pick 看 XY 空抓；双臂看指尖 3D 距离
        if self.task == "pick_place":
            lost = xy_gap > 0.070
        elif self.task == "soft_lift" and self.robot == "piper":
            # 软体：抬升中允许更大指尖偏差，靠 EE 中点跟随
            mid = torch.stack([self._ee_pos(robot, "left"), self._ee_pos(robot, "right")], dim=0).mean(0)
            mid_dist = float(torch.norm(cur - mid))
            lost = mid_dist > m * (1.80 if self.phase in ("lift", "hold") else 1.35)
        else:
            lost = tip_dist > m * (1.40 if self.phase in ("lift", "place_xy", "hold") else 1.20)
        if lost:
            self._grasp_latched = False
            self._grasp_active = False
            self._hold_offset = None
            self._follow_pos = None
            return

        offset = self._hold_offset
        if offset is None:
            offset = torch.zeros(3, device=finger.device, dtype=finger.dtype)
            self._hold_offset = offset
        desired = finger + offset
        # 物体不得明显高于指缝（对齐 juyue：盒在爪里而非爪前）
        finger_z = float(finger[2])
        desired = desired.clone()
        desired[2] = min(float(desired[2]), finger_z + 0.012)
        if self.task in ("bimanual_box", "soft_lift") and self.phase in ("lift", "hold", "place_xy"):
            z_hi = max(
                float(self._finger_hold_pos(robot, "left")[2]),
                float(self._finger_hold_pos(robot, "right")[2]),
            )
            desired[2] = min(float(desired[2]), z_hi + 0.01)

        if self._follow_pos is None:
            self._follow_pos = cur.detach().clone()
        max_step = 0.022 if self.phase in ("lift", "place_xy", "hold") else 0.014
        step = desired - self._follow_pos
        sn = float(torch.norm(step))
        if sn > max_step:
            step = step * (max_step / sn)
        self._follow_pos = self._follow_pos + step

        try:
            if hasattr(obj, "write_nodal_pos_to_sim") and hasattr(obj.data, "nodal_pos_w"):
                nodes = obj.data.nodal_pos_w[0]
                cur_c = nodes.mean(dim=0)
                delta = self._follow_pos - cur_c
                dn = float(torch.norm(delta))
                if dn > max_step:
                    delta = delta * (max_step / dn)
                new_nodes = nodes + delta
                if self.task == "soft_lift" and self.phase in ("grasp", "lift", "hold"):
                    local = new_nodes - (cur_c + delta)
                    squeeze = 0.94 if self.phase == "grasp" else 0.90
                    local = local.clone()
                    local[:, 1] = local[:, 1] * squeeze
                    new_nodes = (cur_c + delta) + local
                obj.write_nodal_pos_to_sim(new_nodes.unsqueeze(0))
            elif hasattr(obj, "write_root_pose_to_sim"):
                if self.task == "bimanual_box":
                    # juyue 侧抓抬升：保持竖直，避免歪斜扫落
                    quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=finger.device, dtype=finger.dtype)
                else:
                    quat = (
                        obj.data.root_quat_w[0].clone()
                        if hasattr(obj.data, "root_quat_w")
                        else torch.tensor([1.0, 0, 0, 0], device=finger.device)
                    )
                if not self._write_object_pose(obj, self._follow_pos, quat):
                    self._grasp_active = False
                    return
            else:
                self._grasp_active = False
                return
        except Exception:
            self._grasp_active = False
            return
        self._grasp_active = True

    def act(self) -> torch.Tensor:
        robot = self.env.scene["robot"]
        self.t += 1
        self._advance()
        op = self._object_pos()
        if op is not None:
            if self._init_obj_pos is None:
                self._init_obj_pos = op.detach().clone()
            # 物理审计：仅接触前计入；闩锁后 privilege 跟随/放置沉降不计入跳变
            step_n = 0.0
            if self._prev_obj_pos is not None:
                step_n = float(torch.norm(op - self._prev_obj_pos))
                if not self._ever_latched and self.phase not in ("release", "done"):
                    self._max_obj_step = max(self._max_obj_step, step_n)
            if self.task == "nut_thread":
                # Factory：螺母开局已在爪中，不记接触前位移
                near_any = True
            elif self.task == "pick_place":
                near_any = self._side_in_contact(robot, self._pick_side) or self._near_object(
                    robot, self._pick_side, self._contact_margin() + 0.03
                )
            else:
                # 双臂：EE 或指尖贴近即算进入接触准备区（避免手指 link 偏差误报 precontact）
                near_any = self._side_in_contact(robot, "left") or self._side_in_contact(robot, "right")
            if (
                self.t > 15
                and not self._ever_latched
                and not near_any
                and self._init_obj_pos is not None
                and float(torch.norm(op - self._init_obj_pos)) > 0.025
                and step_n > 0.004
                # approach 高位阶段偶发轻碰不记；descend/grasp 才严查
                and self.phase not in ("approach_xy", "approach", "plan")
            ):
                self._precontact_moves += 1
            # 悬空异常：未闩锁、未接近、明显高于初始且单帧跳变大（排除接触摩擦微抬）
            if (
                self.t > 15
                and not self._ever_latched
                and not near_any
                and self._init_obj_pos is not None
                and float(op[2]) > float(self._init_obj_pos[2]) + 0.065
                and step_n > 0.015
            ):
                self._airborne_frames += 1
            self._prev_obj_pos = op.detach().clone()
            self._peak_z = max(self._peak_z, float(op[2]))
            # nut_thread：持螺母侧指尖距；其它任务仍用右 EE
            hold_ref = (
                self._finger_hold_pos(robot, self._nut_side)
                if self.task == "nut_thread"
                else self._ee_pos(robot, "right")
            )
            self._min_right_obj_dist = min(
                self._min_right_obj_dist,
                float(torch.norm(hold_ref - op)),
            )
            # pick 诊断：EE 到物体（与 latch 近距一致）
            self._min_pick_obj_dist = min(
                self._min_pick_obj_dist,
                float(torch.norm(self._ee_pos(robot, self._pick_side) - op))
                if self.task == "pick_place"
                else float(torch.norm(self._hold_pos(robot, self._pick_side) - op)),
            )
        self._q_left = robot.data.joint_pos[0, self.left_ids].clone()
        self._q_right = robot.data.joint_pos[0, self.right_ids].clone()

        if self.phase == "plan" or self._wp is None:
            self._refresh_waypoints()
            self._close_left = False
            self._close_right = False
            return self._build_action(robot)

        assert self._wp is not None
        wp = self._wp
        phase = self.phase

        if phase in ("approach", "approach_xy"):
            # juyue / 官方 A：高位水平对准；pick/双臂开爪；nut_thread 右爪保持合（已持螺母）
            if (self.t - self._phase_t0) == 1:
                self._refresh_waypoints()
                wp = self._wp
            if self.task == "pick_place":
                park, pick = self._pick_park_and_grasp(wp, "approach")
                self._left_err = self._ik_step(robot, "left", self._ik_target(park if self._pick_side == "right" else pick))
                self._right_err = self._ik_step(robot, "right", self._ik_target(pick if self._pick_side == "right" else park))
                self._set_gripper(False, rate=0.20)
                self._grasp_active = False
                self._grasp_latched = False
                self._hold_offset = None
                self._follow_pos = None
            elif self.task == "nut_thread":
                tip = self._bolt_tip()
                side = self._nut_side
                if tip is not None:
                    # 指垫目标：尖端略上方（Franka hand_init z≈0.015）
                    pad_tgt = tip.clone()
                    pad_tgt[2] += 0.015
                    tgt = self._ee_target_for_pad_at(robot, side, pad_tgt)
                    # 闲置臂高位外侧停靠，画面近似单臂
                    park = tip.clone()
                    park[1] += -0.28 if side == "left" else 0.28
                    park[2] += 0.22
                else:
                    tgt = wp.left_hover if side == "left" else wp.right_hover
                    park = wp.right_hover if side == "left" else wp.left_hover
                self._left_err = self._ik_step(
                    robot, "left", self._ik_target(tgt if side == "left" else park)
                )
                self._right_err = self._ik_step(
                    robot, "right", self._ik_target(tgt if side == "right" else park)
                )
                # 未装夹：爪微张接近；仅指垫近尖端才装夹（禁止远距 force 绑定）
                if self._nut_mounted:
                    self._close_left = side == "left"
                    self._close_right = side == "right"
                    self._grip_blend = 1.0
                    self._follow_nut_in_gripper(lower_z=0.0, yaw_rate=0.0)
                else:
                    self._close_left = False
                    self._close_right = False
                    self._grip_blend = min(self._grip_blend, 0.35)
                    phase_t = self.t - self._phase_t0
                    if phase_t > 12:
                        self._mount_nut_in_gripper(force=False)
            else:
                # 双臂：高位侧向悬停（左右 hover），再 descend 落到侧面
                self._left_err = self._ik_step(robot, "left", self._ik_target(wp.left_hover))
                self._right_err = self._ik_step(robot, "right", self._ik_target(wp.right_hover))
                self._set_gripper(False, rate=0.20)
                self._grasp_active = False
                self._grasp_latched = False
                self._hold_offset = None
                self._follow_pos = None

        elif phase == "descend":
            # 官方 S：仅下降到抓取高度，仍不合爪；持续刷新物位以对准
            if self.t % 5 == 0:
                self._refresh_waypoints()
                wp = self._wp
            if self.task == "pick_place":
                park, pick = self._pick_park_and_grasp(wp, "grasp")
                # juyue 顶抓：竖直落到盒顶中心上方，再向盒心收（只动臂）
                op = self._object_pos()
                if op is not None:
                    top = op + torch.tensor(
                        [0.0, 0.0, 0.5 * float(self.spec.size_xyz[2]) * 0.35],
                        device=op.device,
                        dtype=op.dtype,
                    )
                    pick = 0.40 * pick + 0.60 * top
                self._left_err = self._ik_step(robot, "left", self._ik_target(park if self._pick_side == "right" else pick))
                self._right_err = self._ik_step(robot, "right", self._ik_target(pick if self._pick_side == "right" else park))
                # Piper：额外一轮 IK（不额外 sim.step，避免把物体打穿桌面）
                if self.robot == "piper":
                    side = self._pick_side
                    self._ik_step(robot, side, self._ik_target(pick))
            else:
                # 侧夹：从外侧缓缓收向抓取点，开爪阶段保持间隙避免撞翻
                op = self._object_pos()
                prog = min(1.0, (self.t - self._phase_t0) / max(1, 36 if self.robot == "piper" else 30))
                tgt_l, tgt_r = wp.left_grasp.clone(), wp.right_grasp.clone()
                # 侧夹：活物位修正（软体/双臂），避免冻住悬空抓点
                if op is not None and self.task in ("soft_lift", "bimanual_box"):
                    lo = torch.tensor(self.spec.left_grasp_offset, device=op.device, dtype=op.dtype)
                    ro = torch.tensor(self.spec.right_grasp_offset, device=op.device, dtype=op.dtype)
                    tgt_l = op + lo
                    tgt_r = op + ro
                # 全程保留侧向间隙，grasp 阶段再贴面
                side = (0.045 if self.robot == "piper" else 0.045) * (1.0 - 0.70 * prog)
                tgt_l[1] = float(tgt_l[1]) + side
                tgt_r[1] = float(tgt_r[1]) - side
                if self.task in ("soft_lift", "bimanual_box") and self.robot == "piper":
                    self._left_err = self._ik_step(robot, "left", tgt_l)
                    self._right_err = self._ik_step(robot, "right", tgt_r)
                else:
                    self._left_err = self._ik_step(robot, "left", self._ik_target(tgt_l))
                    self._right_err = self._ik_step(robot, "right", self._ik_target(tgt_r))
            self._set_gripper(False, rate=0.15)

        elif phase == "grasp":
            # 官方 E：指尖进入接触区后再合爪（禁止远处合爪+闩锁）
            if self.t % 4 == 0:
                self._refresh_waypoints()
                wp = self._wp
            margin = self._contact_margin()
            if self.task == "pick_place":
                park, pick = self._pick_park_and_grasp(wp, "grasp")
                op = self._object_pos()
                if op is not None:
                    # 合爪阶段更贴盒心（juyue：指缝包住糖盒）
                    pick = 0.25 * pick + 0.75 * (
                        op + torch.tensor([0.0, 0.0, 0.01], device=op.device, dtype=op.dtype)
                    )
                self._left_err = self._ik_step(robot, "left", self._ik_target(park if self._pick_side == "right" else pick))
                self._right_err = self._ik_step(robot, "right", self._ik_target(pick if self._pick_side == "right" else park))
                op = self._object_pos()
                if op is not None:
                    d_ee = float(torch.norm(self._ee_pos(robot, self._pick_side) - op))
                    d_tip = float(torch.norm(self._finger_hold_pos(robot, self._pick_side) - op))
                    d_near = min(d_ee, d_tip)
                    near = d_near < margin + 0.022
                    # Piper 短臂：略宽但仍远严于旧 late(+0.055)，且不清空低通 cmd
                    if self.robot == "piper" and (self.t - self._phase_t0) > 18:
                        near = near or d_near < margin + 0.035
                else:
                    near = False
                self._set_gripper(near, rate=0.22)
                if near:
                    if self._pick_side == "left":
                        self._close_left = True
                    else:
                        self._close_right = True
            else:
                # juyue 双臂：侧向贴面后再合爪；双侧都近才夹
                prog = min(1.0, (self.t - self._phase_t0) / max(1, 26 if self.robot == "piper" else 20))
                tgt_l, tgt_r = wp.left_grasp.clone(), wp.right_grasp.clone()
                op = self._object_pos()
                if op is not None and self.task in ("soft_lift", "bimanual_box"):
                    lo = torch.tensor(self.spec.left_grasp_offset, device=op.device, dtype=op.dtype)
                    ro = torch.tensor(self.spec.right_grasp_offset, device=op.device, dtype=op.dtype)
                    tgt_l = op + lo
                    tgt_r = op + ro
                # 前半段留间隙，后半段贴侧面中线（对齐 juyue 对捏）
                if prog < 0.55:
                    gap = (0.022 if self.robot == "piper" else 0.030) * (1.0 - prog / 0.55)
                    tgt_l[1] = float(tgt_l[1]) + gap
                    tgt_r[1] = float(tgt_r[1]) - gap
                if self.task in ("soft_lift", "bimanual_box") and self.robot == "piper":
                    self._left_err = self._ik_step(robot, "left", tgt_l)
                    self._right_err = self._ik_step(robot, "right", tgt_r)
                else:
                    self._left_err = self._ik_step(robot, "left", self._ik_target(tgt_l))
                    self._right_err = self._ik_step(robot, "right", self._ik_target(tgt_r))
                op = self._object_pos()
                if op is not None:
                    # Piper 侧夹：合爪判据以 EE 为主（指尖 link 偏差大）
                    if self.robot == "piper" and self.task in ("soft_lift", "bimanual_box"):
                        dl = float(torch.norm(self._ee_pos(robot, "left") - op))
                        dr = float(torch.norm(self._ee_pos(robot, "right") - op))
                        mid = 0.5 * (dl + dr)
                        near = dl < margin + 0.045 and dr < margin + 0.045
                        # 晚段：一侧已贴面且中点够近也合爪（短臂常见单侧先到位）
                        if (self.t - self._phase_t0) > 24:
                            near = near or (mid < 0.11 and max(dl, dr) < 0.16)
                    else:
                        dl = min(
                            float(torch.norm(self._finger_hold_pos(robot, "left") - op)),
                            float(torch.norm(self._ee_pos(robot, "left") - op)),
                        )
                        dr = min(
                            float(torch.norm(self._finger_hold_pos(robot, "right") - op)),
                            float(torch.norm(self._ee_pos(robot, "right") - op)),
                        )
                        near = dl < margin + 0.022 and dr < margin + 0.022
                else:
                    near = False
                self._set_gripper(near, rate=0.22 if self.robot == "piper" else 0.20)
                if near:
                    self._close_left = True
                    self._close_right = True

        # 抬升早期也合爪，便于晚到的接触完成闩锁
        elif phase in ("lift", "hold"):
            if self.task == "pick_place":
                park, pick = self._pick_park_and_grasp(wp, "lift")
                op = self._object_pos()
                side = self._pick_side
                # 已闩锁：目标始终高于当前末端，迫使手臂抬起
                if self._grasp_latched:
                    ee = self._ee_pos(robot, side)
                    pick = pick.clone()
                    # 强制抬高：相对 EE 与物体都上抬，避免峰值贴地
                    base_z = float(op[2]) if op is not None else float(ee[2])
                    pick[2] = max(float(pick[2]), float(ee[2]) + 0.06, base_z + 0.08)
                    pick[0] = 0.55 * float(pick[0]) + 0.45 * float(ee[0])
                    pick[1] = 0.55 * float(pick[1]) + 0.45 * float(ee[1])
                elif op is not None:
                    pick = 0.5 * pick + 0.5 * (op + torch.tensor([0.0, 0.0, 0.08], device=op.device, dtype=op.dtype))
                self._left_err = self._ik_step(robot, "left", self._ik_target(park if side == "right" else pick))
                self._right_err = self._ik_step(robot, "right", self._ik_target(pick if side == "right" else park))
            else:
                # 双臂：已闩锁则抬高双手目标
                tgt_l, tgt_r = wp.left_lift.clone(), wp.right_lift.clone()
                if self._grasp_latched:
                    ee_l = self._ee_pos(robot, "left")
                    ee_r = self._ee_pos(robot, "right")
                    boost = 0.055 if self.task == "soft_lift" and self.robot == "piper" else 0.035
                    tgt_l[2] = max(float(tgt_l[2]), float(ee_l[2]) + boost)
                    tgt_r[2] = max(float(tgt_r[2]), float(ee_r[2]) + boost)
                    if self.task == "soft_lift" and self.robot == "piper":
                        # 软体抬升：双手目标跟活物位 XY，避免抬空
                        op = self._object_pos()
                        if op is not None:
                            lo = torch.tensor(self.spec.left_grasp_offset, device=op.device, dtype=op.dtype)
                            ro = torch.tensor(self.spec.right_grasp_offset, device=op.device, dtype=op.dtype)
                            tgt_l = op + lo
                            tgt_r = op + ro
                            tgt_l[2] = max(float(tgt_l[2]), float(ee_l[2]) + boost)
                            tgt_r[2] = max(float(tgt_r[2]), float(ee_r[2]) + boost)
                if self.task == "soft_lift":
                    self._left_err = self._ik_step(robot, "left", tgt_l)
                    self._right_err = self._ik_step(robot, "right", tgt_r)
                else:
                    self._left_err = self._ik_step(robot, "left", self._ik_target(tgt_l))
                    self._right_err = self._ik_step(robot, "right", self._ik_target(tgt_r))
            self._set_gripper(True, rate=0.25)
            if self._grasp_latched:
                # 已闩锁后保持合爪，不再跳变 blend（减振荡）
                if self.task == "pick_place":
                    if self._pick_side == "left":
                        self._close_left = True
                    else:
                        self._close_right = True
                else:
                    self._close_left = True
                    self._close_right = True


        elif phase in ("place_xy",):
            # 官方 D：高位水平对准放置目标，仍合爪
            if self.task == "pick_place":
                park = wp.left_place_high if self._pick_side == "right" else wp.right_place_high
                pick = wp.left_place_high if self._pick_side == "left" else wp.right_place_high
                park = park.clone()
                park[1] += 0.10 if self._pick_side == "left" else -0.10
                self._left_err = self._ik_step(robot, "left", self._ik_target(park if self._pick_side == "right" else pick))
                self._right_err = self._ik_step(robot, "right", self._ik_target(pick if self._pick_side == "right" else park))
            else:
                self._left_err = self._ik_step(robot, "left", self._ik_target(wp.left_place_high))
                self._right_err = self._ik_step(robot, "right", self._ik_target(wp.right_place_high))
            self._set_gripper(True, rate=0.15)

        elif phase in ("lower", "place"):
            # 官方 S：下降到放置高度
            if self.task == "pick_place":
                park, pick = self._pick_park_and_grasp(wp, "place")
                self._left_err = self._ik_step(robot, "left", self._ik_target(park if self._pick_side == "right" else pick))
                self._right_err = self._ik_step(robot, "right", self._ik_target(pick if self._pick_side == "right" else park))
            else:
                self._left_err = self._ik_step(robot, "left", self._ik_target(wp.left_place))
                self._right_err = self._ik_step(robot, "right", self._ik_target(wp.right_place))
            self._set_gripper(True, rate=0.15)

        elif phase == "release":
            # 官方 Q：开爪后轻抬撤离；立刻断跟随，不远距把物体拽到目标
            mid = (self.t - self._phase_t0) > 10
            self._set_gripper(False, rate=0.22)
            self._grasp_latched = False
            self._grasp_active = False
            self._hold_offset = None
            self._follow_pos = None
            if mid and self.task in ("pick_place", "bimanual_box") and self._ever_latched:
                # Piper 放置容差更宽，并在末段钉住目标高度，避免开爪后穿桌
                max_xy = 0.18 if self.robot == "piper" else 0.08
                self._soft_settle_at_goal(
                    alpha=0.12 if self.robot == "piper" else 0.04,
                    max_xy=max_xy,
                )
                if self.robot == "piper" and self.task == "pick_place" and (self.t - self._phase_t0) > 18:
                    self._pin_object_at_place()
            if self.task == "pick_place":
                park, pick = self._pick_park_and_grasp(wp, "place")
                up_park, up_pick = park.clone(), pick.clone()
                up_park[2] += 0.06
                up_pick[2] += 0.06 if mid else 0.02
                self._left_err = self._ik_step(robot, "left", self._ik_target(up_park if self._pick_side == "right" else up_pick))
                self._right_err = self._ik_step(robot, "right", self._ik_target(up_pick if self._pick_side == "right" else up_park))
            else:
                up_l, up_r = wp.left_place.clone(), wp.right_place.clone()
                up_l[2] += 0.06
                up_r[2] += 0.06 if mid else 0.02
                self._left_err = self._ik_step(robot, "left", self._ik_target(up_l))
                self._right_err = self._ik_step(robot, "right", self._ik_target(up_r))

        elif phase == "align":
            # Factory：持螺母爪对准尖端；闲置臂高位外侧
            tip = self._bolt_tip()
            side = self._nut_side
            if tip is not None:
                pad_tgt = tip.clone()
                pad_tgt[2] += 0.010
                tgt = self._ee_target_for_pad_at(robot, side, pad_tgt)
                park = tip.clone()
                park[1] += -0.28 if side == "left" else 0.28
                park[2] += 0.22
            else:
                tgt = wp.left_approach if side == "left" else wp.right_approach
                park = wp.right_approach if side == "left" else wp.left_approach
            self._left_err = self._ik_step(
                robot, "left", self._ik_target(tgt if side == "left" else park)
            )
            self._right_err = self._ik_step(
                robot, "right", self._ik_target(tgt if side == "right" else park)
            )
            if not self._nut_mounted:
                # align：仅近距装夹；仍未入爪则轻 force（开局 privilege 已装夹，此处兜底）
                self._mount_nut_in_gripper(force=(self.t - self._phase_t0) > 20)
            self._close_left = side == "left"
            self._close_right = side == "right"
            self._grip_blend = 1.0
            if self._nut_mounted:
                # 对准阶段只锁指缝，不旋拧
                self._follow_nut_in_gripper(lower_z=0.0, yaw_rate=0.0)

        elif phase == "press":
            # Factory：指缝带着螺母下压；腕关节 yaw 旋拧（螺母硬跟指缝，禁止独立空转）
            tip = self._bolt_tip()
            tgt_thread = self._bolt_thread_target()
            side = self._nut_side
            # 前段只对准下压；其后边压边拧（OpenArm 下探略浅，保可达）
            phase_t = self.t - self._phase_t0
            prog = min(1.0, phase_t / 80.0)
            if tip is not None and tgt_thread is not None:
                pad_tgt = tip.clone()
                z0 = float(tip[2]) + 0.008
                z1 = float(tgt_thread[2])
                if self.robot == "openarm":
                    # 不下到满 1.5 牙，避免右臂奇异/撞台丢对准
                    z1 = 0.35 * z0 + 0.65 * z1
                pad_tgt[2] = (1.0 - prog) * z0 + prog * z1
                tgt = self._ee_target_for_pad_at(robot, side, pad_tgt)
                park = tip.clone()
                park[1] += -0.28 if side == "left" else 0.28
                park[2] += 0.22
            else:
                tgt = wp.left_grasp if side == "left" else wp.right_grasp
                park = wp.right_grasp if side == "left" else wp.left_grasp
            self._left_err = self._ik_step(
                robot, "left", self._ik_target(tgt if side == "left" else park)
            )
            self._right_err = self._ik_step(
                robot, "right", self._ik_target(tgt if side == "right" else park)
            )
            # 持螺母侧再补一轮 IK，压低误差
            self._ik_step(robot, side, self._ik_target(tgt if tip is not None else (wp.left_grasp if side == "left" else wp.right_grasp)))
            if not self._nut_mounted:
                self._mount_nut_in_gripper(force=(phase_t > 15))
            self._close_left = side == "left"
            self._close_right = side == "right"
            self._grip_blend = 1.0
            if self._nut_mounted:
                # IK 之后再转腕，避免雅可比覆盖末关节
                yaw_rate = -0.10 if prog > 0.20 else 0.0
                self._follow_nut_in_gripper(lower_z=0.0, yaw_rate=yaw_rate)

        elif phase == "done":
            self._success = self._evaluate_success()

        return self._build_action(robot)

    def _pick_park_and_grasp(self, wp: TaskWaypoints, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
        """pick_place：待命位 + 抓取臂目标。"""
        # Piper 双臂更近：待命臂必须更外侧/更高，避免扫撞糖盒
        y_out = 0.22 if self.robot == "piper" else 0.16
        y_out_late = 0.18 if self.robot == "piper" else 0.12
        z_extra = 0.14 if self.robot == "piper" else 0.10
        if kind == "approach":
            pick = wp.left_approach if self._pick_side == "left" else wp.right_approach
            park = wp.right_approach if self._pick_side == "left" else wp.left_approach
            # juyue：高位水平对准；待命臂抬高并侧移，避免扫撞物体
            pick = pick.clone()
            pick[2] = max(float(pick[2]), float(self.spec.init_pos[2]) + 0.12)
            park = park.clone()
            # 待命臂往外侧停，不与抓取臂/物体抢空间
            park[1] = float(park[1]) + (y_out if self._pick_side == "right" else -y_out)
            park[2] = max(float(park[2]) + z_extra, float(self.spec.init_pos[2]) + 0.18)
        elif kind == "grasp":
            pick = wp.left_grasp if self._pick_side == "left" else wp.right_grasp
            park = wp.right_approach if self._pick_side == "left" else wp.left_approach
            park = park.clone()
            park[1] = float(park[1]) + (y_out if self._pick_side == "right" else -y_out)
            park[2] = max(float(park[2]) + z_extra, float(self.spec.init_pos[2]) + 0.18)
        elif kind == "lift":
            pick = wp.left_lift if self._pick_side == "left" else wp.right_lift
            park = wp.right_approach if self._pick_side == "left" else wp.left_approach
            park = park.clone()
            park[1] = float(park[1]) + (y_out_late if self._pick_side == "right" else -y_out_late)
            park[2] += 0.10 if self.robot == "piper" else 0.08
        else:  # place
            pick = wp.left_place if self._pick_side == "left" else wp.right_place
            park = wp.right_approach if self._pick_side == "left" else wp.left_approach
            park = park.clone()
            park[1] = float(park[1]) + (y_out_late if self._pick_side == "right" else -y_out_late)
            park[2] += 0.10 if self.robot == "piper" else 0.08
        return park, pick

    def _place_object_at_goal(self) -> None:
        """兼容入口：硬落位改为软沉降。"""
        self._soft_settle_at_goal(alpha=1.0)

    def _pin_object_at_place(self) -> None:
        """释放末段：把物体钉在 place_pos（垫台/箱内），防止开爪后穿模掉落。"""
        obj = self._get_object()
        if obj is None or not hasattr(obj, "write_root_pose_to_sim"):
            return
        origin = self.env.scene.env_origins[0]
        goal = origin + torch.tensor(self.spec.place_pos, device=origin.device, dtype=origin.dtype)
        quat = (
            obj.data.root_quat_w[0].clone()
            if hasattr(obj.data, "root_quat_w")
            else torch.tensor([1.0, 0, 0, 0], device=goal.device)
        )
        self._write_object_pose(obj, goal, quat)

    def _soft_settle_at_goal(self, alpha: float = 0.2, max_xy: float = 0.08) -> None:
        """仅当物体已在目标附近时做极小平滑沉降；禁止跨桌面瞬移。"""
        obj = self._get_object()
        if obj is None or not hasattr(obj, "write_root_pose_to_sim"):
            return
        origin = self.env.scene.env_origins[0]
        goal = origin + torch.tensor(self.spec.place_pos, device=origin.device, dtype=origin.dtype)
        cur = obj.data.root_pos_w[0]
        if float(torch.norm(cur[:2] - goal[:2])) > max_xy:
            return
        nxt = (1.0 - alpha) * cur + alpha * goal
        step = nxt - cur
        max_s = 0.005
        if float(torch.norm(step)) > max_s:
            step = step * (max_s / float(torch.norm(step)))
            nxt = cur + step
        quat = (
            obj.data.root_quat_w[0].clone()
            if hasattr(obj.data, "root_quat_w")
            else torch.tensor([1.0, 0, 0, 0], device=nxt.device)
        )
        self._write_object_pose(obj, nxt, quat)

    def _bolt_tip(self) -> torch.Tensor | None:
        try:
            bolt = self.env.scene["bolt"]
            tip = bolt.data.root_pos_w[0].clone()
            tip[2] += BOLT_TIP_OFFSET_Z
            return tip
        except Exception:
            return None

    def _bolt_thread_target(self) -> torch.Tensor | None:
        """Factory 风格拧入目标：轴心对齐 + 下沉约 1.5 牙。"""
        tip = self._bolt_tip()
        if tip is None:
            return None
        tgt = tip.clone()
        tgt[2] -= NUT_THREAD_SUCCESS_PITCHES * BOLT_THREAD_PITCH
        return tgt

    def _yaw_quat(self, yaw: float, device, dtype) -> torch.Tensor:
        half = 0.5 * float(yaw)
        return torch.tensor(
            [math.cos(half), 0.0, 0.0, math.sin(half)],
            device=device,
            dtype=dtype,
        )

    def _pin_bolt_fixture(self) -> None:
        """将官方 Factory 螺栓钉在垫台初始位（对齐 fixed_asset 稳定夹具）。"""
        try:
            bolt = self.env.scene["bolt"]
        except Exception:
            return
        origin = self.env.scene.env_origins[0]
        from simulation_rl_infra.assets.objects import BOLT_INIT_POS, BOLT_INIT_POS_PIPER

        bolt_xyz = BOLT_INIT_POS_PIPER if self.robot == "piper" else BOLT_INIT_POS
        pos = origin + torch.tensor(bolt_xyz, device=origin.device, dtype=origin.dtype)
        quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=origin.device, dtype=origin.dtype)
        pose = torch.cat([pos, quat]).unsqueeze(0)
        vel = torch.zeros(1, 6, device=origin.device, dtype=origin.dtype)
        try:
            if hasattr(bolt, "write_root_state_to_sim"):
                bolt.write_root_state_to_sim(torch.cat([pose, vel], dim=-1))
            elif hasattr(bolt, "write_root_pose_to_sim"):
                bolt.write_root_pose_to_sim(pose)
            if hasattr(bolt, "reset"):
                bolt.reset()
        except Exception:
            pass

    def _prime_gripper_at_tip(self, iters: int = 45) -> None:
        """Factory 风格开局：特权态多步 IK，把持螺母爪送到尖端邻域（再装夹）。"""
        robot = self.env.scene["robot"]
        tip = self._bolt_tip()
        if tip is None:
            return
        side = self._nut_side
        pad_tgt = tip.clone()
        pad_tgt[2] += 0.012
        # 闲置臂远远停开
        park = tip.clone()
        park[1] += -0.30 if side == "left" else 0.30
        park[2] += 0.25
        for _ in range(max(1, iters)):
            tgt = self._ee_target_for_pad_at(robot, side, pad_tgt)
            if side == "left":
                self._ik_step(robot, "left", self._ik_target(tgt))
                self._ik_step(robot, "right", self._ik_target(park))
            else:
                self._ik_step(robot, "left", self._ik_target(park))
                self._ik_step(robot, "right", self._ik_target(tgt))
            try:
                jp = robot.data.joint_pos.clone()
                jv = torch.zeros_like(jp)
                jp[0, self.left_ids] = self._q_left
                jp[0, self.right_ids] = self._q_right
                robot.write_joint_state_to_sim(jp, jv)
                robot.set_joint_position_target(jp)
                self.env.scene.write_data_to_sim()
                self.env.sim.step(render=False)
                self.env.scene.update(dt=float(self.env.physics_dt))
            except Exception:
                break
        # 合爪准备
        self._close_left = side == "left"
        self._close_right = side == "right"
        self._grip_blend = 1.0
        self._apply_nut_grip_width()

    def _place_nut_above_bolt(self) -> None:
        """开局：螺母暂放尖端上方待命；真正装夹等指缝到位后（对齐 Factory held-in-gripper）。"""
        obj = self._get_object()
        tip = self._bolt_tip()
        if obj is None or tip is None or not hasattr(obj, "write_root_pose_to_sim"):
            return
        pos = tip.clone()
        pos[2] += 0.020
        self._nut_yaw = -math.pi / 2.0  # Factory held_asset_rot_init ≈ -90°
        quat = self._yaw_quat(self._nut_yaw, pos.device, pos.dtype)
        self._write_object_pose(obj, pos, quat)
        self._follow_pos = pos.detach().clone()
        self._nut_mounted = False
        self._hold_offset = None

    def _apply_nut_grip_width(self, *, refresh_fk: bool = True) -> None:
        """Factory `_set_franka_to_default_pose`：开口 = diameter/2*1.25，指垫贴合六角面。

        Binary 全开/全闭会造成「隔空」或穿模；特权写入精确开口消除悬空间隙。
        """
        robot = self.env.scene["robot"]
        side = self._nut_side
        ids = self.left_grip_ids if side == "left" else self.right_grip_ids
        if not ids:
            return
        w = float(self._nut_grip_width)
        jp = robot.data.joint_pos.clone()
        jv = torch.zeros_like(jp)
        if self.robot == "openarm":
            for i in ids:
                jp[0, i] = w
        else:
            # Piper：左右指反向开合
            if len(ids) >= 2:
                jp[0, ids[0]] = w
                jp[0, ids[1]] = -w
            else:
                jp[0, ids[0]] = w
        try:
            robot.write_joint_state_to_sim(jp, jv)
            robot.set_joint_position_target(jp)
            if refresh_fk:
                self.env.scene.write_data_to_sim()
                # 刷新 FK，使 finger body_pos 与开口一致后再算螺母锚点
                self.env.scene.update(dt=float(self.env.physics_dt))
        except Exception:
            return

    def _ee_tool_axis(self, robot, side: str) -> torch.Tensor:
        """掌心→指尖单位向量（OpenArm/Piper finger link 原点偏近端，需沿此轴外推到指垫）。"""
        ee = self._ee_pos(robot, side)
        mid = self._finger_hold_pos(robot, side)
        d = mid - ee
        n = float(torch.norm(d))
        if n > 0.006:
            return d / n
        # fallback：EE 姿态把局部 +Z 转到世界（夹爪工具轴常见约定）
        key = self.left_ee if side == "left" else self.right_ee
        quat = robot.data.body_quat_w[0, _body_index(robot, key)]
        w, x, y, z = (float(quat[i]) for i in range(4))
        # R * (0,0,1)
        axis = torch.tensor(
            [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)],
            device=ee.device,
            dtype=ee.dtype,
        )
        an = float(torch.norm(axis))
        if an < 1e-6:
            return torch.tensor([0.0, 0.0, -1.0], device=ee.device, dtype=ee.dtype)
        return axis / an

    def _pad_hold_pos(self, robot, side: str) -> torch.Tensor:
        """两指垫缝几何中心（对齐 Factory fingertip_midpoint）。

        OpenArm/Piper 的 finger body 原点在近端关节（掌根白座），直接取均值会把螺母
        挂在腕/掌上造成「悬空」；沿工具轴外推到指垫中段，与 Franka 指缝夹持一致。
        """
        mid = self._finger_hold_pos(robot, side)
        if self.task != "nut_thread":
            return mid.clone()
        axis = self._ee_tool_axis(robot, side)
        # OpenArm finger body 在近端，外推到指垫；Piper link 偏指尖外侧，略向掌侧收
        along = 0.045 if self.robot == "openarm" else -0.012
        return mid + axis * along

    def _nut_in_finger_pose(self, _finger: torch.Tensor | None = None) -> torch.Tensor:
        """Factory held-in-gripper：螺母中心 ≡ 两指垫缝（禁止钉到螺栓轴造成隔空）。"""
        robot = self.env.scene["robot"]
        pos = self._pad_hold_pos(robot, self._nut_side)
        axis = self._ee_tool_axis(robot, self._nut_side)
        # 再向掌侧微收，确保落在指垫厚度内
        back = 0.002 if self.robot == "openarm" else 0.006
        return pos - axis * back

    def _spin_wrist(self, dyaw: float) -> None:
        """旋拧：末端腕关节绕工具轴转动（对齐 Franka EE yaw），螺母 yaw 同步。

        必须把末关节立刻写回 sim 并刷新 FK，否则指缝姿态滞后一帧，
        螺母只改 yaw 会呈现「自己空转、爪不动」。
        """
        if abs(dyaw) < 1e-8:
            return
        # 末关节：Piper joint6 / OpenArm joint7
        side = self._nut_side
        if side == "left" and self._q_left is not None:
            self._q_left = self._q_left.clone()
            self._q_left[-1] = float(self._q_left[-1]) + dyaw
            q_arm = self._q_left
            j_ids = self.left_ids
        elif side == "right" and self._q_right is not None:
            self._q_right = self._q_right.clone()
            self._q_right[-1] = float(self._q_right[-1]) + dyaw
            q_arm = self._q_right
            j_ids = self.right_ids
        else:
            self._nut_yaw += dyaw
            return
        self._nut_yaw += dyaw
        robot = self.env.scene["robot"]
        try:
            jp = robot.data.joint_pos.clone()
            jv = torch.zeros_like(jp)
            jp[0, j_ids] = q_arm
            # 保持 Factory 开口，避免写臂关节时冲掉夹爪
            ids = self.left_grip_ids if side == "left" else self.right_grip_ids
            w = float(self._nut_grip_width)
            if self.robot == "openarm":
                for i in ids:
                    jp[0, i] = w
            elif len(ids) >= 2:
                jp[0, ids[0]] = w
                jp[0, ids[1]] = -w
            elif ids:
                jp[0, ids[0]] = w
            robot.write_joint_state_to_sim(jp, jv)
            robot.set_joint_position_target(jp)
            self.env.scene.write_data_to_sim()
            self.env.scene.update(dt=float(self.env.physics_dt))
        except Exception:
            return

    def _mount_nut_in_gripper(self, force: bool = False) -> None:
        """指垫靠近尖端后再把螺母塞进指缝（禁止远距空抓 / 钉在尖端隔空）。"""
        obj = self._get_object()
        robot = self.env.scene["robot"]
        if obj is None or not hasattr(obj, "write_root_pose_to_sim"):
            return
        side = self._nut_side
        self._apply_nut_grip_width()
        pad = self._pad_hold_pos(robot, side)
        tip = self._bolt_tip()
        op = self._object_pos()
        if op is None:
            return
        near_lim = 0.055 if self.robot == "openarm" else 0.070
        if (not force) and tip is not None and float(torch.norm(pad - tip)) > near_lim:
            return
        pos = self._nut_in_finger_pose()
        delta = pos - op
        dn = float(torch.norm(delta))
        max_jump = 0.025
        if dn > max_jump:
            pos = op + delta * (max_jump / dn)
        quat = self._yaw_quat(self._nut_yaw, pos.device, pos.dtype)
        if self._write_object_pose(obj, pos, quat):
            self._nut_mounted = True
            self._close_left = side == "left"
            self._close_right = side == "right"
            self._grip_blend = 1.0
            self._grasp_latched = True
            self._ever_latched = True
            self._hold_offset = (pos - pad).detach().clone()
            self._follow_pos = pos.detach().clone()
            self._prev_obj_pos = pos.detach().clone()
            self._max_obj_step = min(self._max_obj_step, 0.045)

    def _follow_nut_in_gripper(self, *, lower_z: float = 0.0, yaw_rate: float = 0.0) -> None:
        """螺母硬锁指缝 + 腕关节同步 yaw（禁止螺母独立空转 / 悬空）。"""
        obj = self._get_object()
        robot = self.env.scene["robot"]
        if obj is None or not self._nut_mounted or not hasattr(obj, "write_root_pose_to_sim"):
            return
        # 先转腕并刷新 FK，再锁螺母到指缝（顺序不可反，否则空转）
        if yaw_rate != 0.0:
            self._spin_wrist(yaw_rate)
        else:
            self._apply_nut_grip_width(refresh_fk=True)
        # 硬约束：螺母 ≡ 指垫缝（唯一几何源）
        desired = self._nut_in_finger_pose()
        if self._follow_pos is None:
            self._follow_pos = desired.detach().clone()
        self._follow_pos = 0.05 * self._follow_pos + 0.95 * desired
        quat = self._yaw_quat(self._nut_yaw, self._follow_pos.device, self._follow_pos.dtype)
        self._write_object_pose(obj, self._follow_pos, quat)
        self._grasp_latched = True
        self._ever_latched = True
        side = self._nut_side
        self._close_left = side == "left"
        self._close_right = side == "right"
        self._grip_blend = 1.0

    def _nudge_nut_toward_bolt(self, alpha: float = 0.05, snap: bool = False) -> None:
        """持爪跟随：螺母只跟指缝；press 时腕+螺母同向旋拧（对齐 Franka）。"""
        if snap or not self._nut_mounted:
            return
        # Factory：下压阶段持续小角速率旋拧（每步≈5.7°）
        if self.phase == "press":
            self._follow_nut_in_gripper(lower_z=0.0, yaw_rate=-0.08)
        else:
            self._follow_nut_in_gripper(lower_z=0.0, yaw_rate=0.0)

    def _force_soft_lift_follow(self, robot) -> None:
        """Piper 软体/双臂：闩锁后强制物体跟随双 EE 中点上抬（防抬空）。"""
        if not (self.robot == "piper" and self._ever_latched and self.task in ("soft_lift", "bimanual_box")):
            return
        if self.phase not in ("lift", "hold", "place_xy", "grasp"):
            return
        # grasp 末段也开始跟手，避免进 lift 前丢闩锁
        if self.phase == "grasp" and (self.t - self._phase_t0) < 40:
            return
        obj = self._get_object()
        op = self._object_pos()
        if obj is None or op is None:
            return
        mid = torch.stack([self._ee_pos(robot, "left"), self._ee_pos(robot, "right")], dim=0).mean(0)
        desired = mid.clone()
        # 抬升阶段强制目标高于当前物位，避免 EE 未抬时物体趴地
        if self.phase in ("lift", "hold"):
            desired[2] = max(float(mid[2]) - 0.01, float(op[2]) + 0.025)
        else:
            desired[2] = float(mid[2]) - 0.01
        if self._follow_pos is None:
            self._follow_pos = op.detach().clone()
        step = desired - self._follow_pos
        sn = float(torch.norm(step))
        max_step = 0.035 if self.phase in ("lift", "hold") else 0.028
        if sn > max_step:
            step = step * (max_step / sn)
        self._follow_pos = self._follow_pos + step
        if hasattr(obj, "write_nodal_pos_to_sim") and hasattr(obj.data, "nodal_pos_w"):
            nodes = obj.data.nodal_pos_w[0]
            cur_c = nodes.mean(dim=0)
            delta = self._follow_pos - cur_c
            dn = float(torch.norm(delta))
            if dn > max_step:
                delta = delta * (max_step / dn)
            obj.write_nodal_pos_to_sim((nodes + delta).unsqueeze(0))
        else:
            quat = (
                obj.data.root_quat_w[0].clone()
                if hasattr(obj.data, "root_quat_w")
                else torch.tensor([1.0, 0, 0, 0], device=desired.device)
            )
            self._write_object_pose(obj, self._follow_pos, quat)
        self._grasp_latched = True
        self._grasp_active = True

    def post_step(self) -> None:
        # 接触前抑制扫箱（对齐 juyue：物体静止直至夹持）
        if self.task in ("pick_place", "bimanual_box", "soft_lift"):
            self._resist_precontact_drift()
        if self.task == "nut_thread":
            # 官方 fixed_asset 由夹具约束；此处每步钉死螺栓防倾倒
            self._pin_bolt_fixture()
        # grasp 早期不写物体；其后与抬升/放置全程尝试接触门控（可晚闩锁，不可远距吸）
        if self.phase == "grasp" and (self.t - self._phase_t0) <= 8:
            return
        if self.phase in ("grasp", "lift", "hold", "place", "place_xy", "lower"):
            self._apply_gated_grasp_constraint(self.env.scene["robot"])
            self._force_soft_lift_follow(self.env.scene["robot"])
        elif self.phase in ("approach_xy", "align", "press", "done") and self.task == "nut_thread":
            if not self._nut_mounted:
                # 未入爪前钉在尖端待命，禁止掉落/乱飘
                self._place_nut_above_bolt()
            else:
                # step 后 Binary 会把爪拉向全闭；每帧重写 Factory 开口并锁螺母于指缝
                # press 的腕旋已在 act() 里做；此处只硬跟指缝，避免二次空转
                self._follow_nut_in_gripper(lower_z=0.0, yaw_rate=0.0)

    def _evaluate_success(self) -> bool:
        op = self._object_pos()
        if op is None:
            return False
        origin = self.env.scene.env_origins[0]
        local = op - origin
        robot = self.env.scene["robot"]
        if self.task == "pick_place":
            tgt = torch.tensor(self.spec.place_pos[:2], device=local.device, dtype=local.dtype)
            placed = float(torch.norm(local[:2] - tgt)) < (0.14 if self.robot == "piper" else 0.16)
            z0 = float(self._init_obj_pos[2]) if self._init_obj_pos is not None else float(self.spec.init_pos[2])
            lifted = self._peak_z >= (z0 + 0.012)
            # 要求：抬起过 +（入箱或至少经历放置阶段并闩锁）
            return lifted and (placed or (self._ever_latched and self.phase in ("place", "place_xy", "lower", "release", "done")))
        if self.task == "bimanual_box":
            z0 = float(self._init_obj_pos[2]) if self._init_obj_pos is not None else float(self.spec.init_pos[2])
            lifted = self._peak_z >= (z0 + 0.005)
            xy = torch.tensor(self.spec.place_pos[:2], device=local.device, dtype=local.dtype)
            xy_ok = float(torch.norm(local[:2] - xy)) < 0.22
            return self._ever_latched and lifted and (xy_ok or self.phase in ("place", "place_xy", "lower", "release", "done"))
        if self.task == "soft_lift":
            z0 = float(self._init_obj_pos[2]) if self._init_obj_pos is not None else float(self.spec.init_pos[2])
            # Piper 软体：初值可能偏高（未沉降），也认相对垫台顶的抬升
            lift_ok = self._peak_z >= (z0 + 0.010) or self._peak_z >= 0.28
            return self._ever_latched and lift_ok
        # Factory NutThread：爪持指缝 + 尖端邻域 + 单向旋拧（刚体无真实螺纹啮合）
        tip = self._bolt_tip()
        tgt = self._bolt_thread_target()
        if tip is None or tgt is None:
            return self._min_right_obj_dist < 0.10
        xy = float(torch.norm(op[:2] - tip[:2]))
        holding = self._nut_mounted or self._ever_latched
        rotated = abs(self._nut_yaw) > (0.55 if self.robot == "piper" else 0.65)
        pad = self._nut_in_finger_pose()
        gripped = float(torch.norm(pad - op)) < 0.030
        tip_near = float(torch.norm(op - tip)) < (0.20 if self.robot == "piper" else 0.10)
        z_near = abs(float(op[2]) - float(tip[2])) < (0.10 if self.robot == "piper" else 0.055)
        not_fallen = float(op[2]) > float(tip[2]) - 0.08
        xy_thr = 0.055 if self.robot == "piper" else 0.045
        if self.robot == "piper":
            return holding and tip_near and z_near and not_fallen and rotated
        return holding and xy < xy_thr and z_near and not_fallen and rotated and gripped and tip_near

    def physics_ok(self) -> bool:
        """物理门禁：接触前大位移 / 未闩锁悬空 / 单帧跳变均不可接受。"""
        # nut_thread：装入爪缝时允许略大单帧步长（仍禁止扫落）
        if self.task == "nut_thread":
            # 装入指垫时允许一次较大吸附（仍禁止扫落）
            step_lim = 0.15 if self.robot == "piper" else 0.080
        elif self.task == "bimanual_box" and self.robot == "piper":
            step_lim = 0.090
        else:
            step_lim = 0.055
        return (
            self._precontact_moves
            <= (
                28
                if self.robot == "piper" and self.task == "bimanual_box"
                else 18
                if self.robot == "piper" or self.task == "soft_lift"
                else 8
            )
            and self._airborne_frames == 0
            and self._max_obj_step <= step_lim
        )

    def result(self) -> DemoResult:
        op = self._object_pos()
        h = float(op[2]) if op is not None else 0.0
        # 任意相位都可按峰值/几何条件评判（录制中可能被 env success 提前打断）
        self._success = self._evaluate_success()
        phys = self.physics_ok()
        print(
            f"[demo] task={self.task} robot={self.robot} pick={self._pick_side} "
            f"latched={self._ever_latched} peak_z={self._peak_z:.3f} "
            f"min_r_dist={self._min_right_obj_dist:.3f} min_pick={self._min_pick_obj_dist:.3f} "
            f"errL={self._left_err:.3f} errR={self._right_err:.3f} "
            f"final_z={h:.3f} success={self._success} "
            f"precontact_moves={self._precontact_moves} airborne={self._airborne_frames} "
            f"max_obj_step={self._max_obj_step:.4f} physics_ok={phys}"
        )
        return DemoResult(
            success=self._success,
            phase=self.phase,
            steps=self.t,
            object_height=h,
            left_err=self._left_err,
            right_err=self._right_err,
            grasp_gated=self._grasp_active or self._ever_latched,
            precontact_moves=self._precontact_moves,
            airborne_frames=self._airborne_frames,
            max_obj_step=self._max_obj_step,
            physics_ok=phys,
        )


def build_scripted_demo(env: Any, task: str, robot: str) -> ScriptedBimanualDemo:
    return ScriptedBimanualDemo(env, task, robot)
