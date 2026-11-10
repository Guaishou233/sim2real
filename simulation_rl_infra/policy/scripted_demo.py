"""四任务脚本演示：路点 + 6 维雅可比位姿伺服。

关节增量编码为 JointPositionAction（processed = action * scale + default）。

糖盒顶抓（OpenArm 与 Piper）不拆大臂和腕：一次求解指缝位置和末端姿态。
OpenArm 是 7 轴，满 6 维后剩下的 1 维把上臂滚转收回开局角。Piper 是 6 轴，
满姿态时没有零空间，不再锁 joint4。
OpenArm 接近同时要求尖轴竖直和指缝贴上路点。Piper 接近只追指缝：6 轴再保持
尖轴朝下会把高度让掉，悬停点够不着。下降先在悬停高度把尖轴和开口转到糖盒
短边，转好后再降到抓取点。抓取阶段才合爪。
抬起只追路点，并用抬起瞬间的关节角拽住剩余自由度。平移到放置高位点也只追指缝，
不再要求尖轴朝下。降入料箱时才重新要求尖轴竖直向下。
物体只有在夹爪进入抓取半径且已合爪后才允许跟随，禁止未接触远距吸附。
Piper / OpenArm 搬箱不走这套折肘伺服：两臂共用一条插值，掌根或腕贴在方箱两侧并保持同高。
Piper 的关节 6 按计划中的箱心转向。OpenArm 的朝向写在 7 个关节路点里，指尖朝前，掌侧贴箱。
这两组关节角按箱子的名义位置标定。reset 读到箱子平移后，靠近、下降、抓取和抬起按这个平移重解；
放到中线前方的那几段仍用标定角。
拧螺丝按 Factory NutBolt 的三段走：指尖竖直朝下夹住螺母对边、平移到螺栓正上方、落到螺栓顶端，再单向向下并绕螺栓轴旋转。
Piper 是 6 轴，从侧向姿态收不到竖直朝下，改走预先对齐指尖的关节路点。抓取和抬起随螺母平移重算，
对准和旋入仍对着螺栓。OpenArm 右爪同样用关节路点，
指腹（不是两指连杆原点）对准螺母网格中心。两台都在夹住之后关掉螺母碰撞，再由指尖带着螺母走。
seat 先把螺母套到螺栓顶端，press 再绕螺栓轴转。Piper 转的时候沿螺距下降；OpenArm 转腕时停在套入高度，避免肘关节顶到限位。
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
    NUT_INIT_POS_OPENARM,
    NUT_INIT_POS_PIPER,
    NUT_MESH_CENTER_Z,
    NUT_SPEC,
    OPENARM_LOGISTICS_BOX_SPEC,
    PIPER_LOGISTICS_BOX_SPEC,
    NUT_THREAD_SUCCESS_PITCHES,
    SOFT_BAG_SPEC,
    ObjectSpec,
    sugar_box_spec_for_arm,
)
from simulation_rl_infra.planning.quat_order import wxyz_to_xyzw, xyzw_to_wxyz
from simulation_rl_infra.sim_tensors import as_torch
from simulation_rl_infra.planning.ee_ik import (
    _body_index,
    _joint_ids,
    extract_ee_jacobian_6d,
    point_jacobian_6d,
    pose_task_error,
    prioritized_pose_dq,
    weighted_pose_dq,
    quat_apply,
    quat_conjugate,
    quat_error_axis_angle,
    quat_mul,
    quat_slerp,
    side_grasp_quat,
    top_down_grasp_quat,
)
from simulation_rl_infra.planning.openarm_box_arm import (
    phase_goals as openarm_phase_goals,
    shifted_arm as openarm_box_shifted,
    wrist_target as openarm_wrist_target,
)
from simulation_rl_infra.planning.openarm_nut_arm import (
    ARM as OPENARM_NUT_ARM,
    PRESS_CHAIN as _OPENARM_PRESS_CHAIN,
    PRESS_DOWN_SEGMENTS as _OPENARM_PRESS_DOWN,
    TCP_FROM_JAW as _OPENARM_TCP_FROM_JAW,
    screw_yaw as openarm_screw_yaw,
    shifted_arm as openarm_nut_shifted,
    topdown_yaw as openarm_topdown_yaw,
)
from simulation_rl_infra.planning.piper_box_arm import (
    fk_wrist,
    phase_goals,
    shifted_arm as piper_box_shifted,
    solve_joint6,
    wrist_target,
)
from simulation_rl_infra.planning.piper_nut_arm import ARM as _PIPER_NUT_ARM
from simulation_rl_infra.planning.piper_nut_arm import shifted_arm as piper_nut_shifted
from simulation_rl_infra.planning.waypoints import TaskWaypoints, build_waypoints
from simulation_rl_infra.policy.grasp_latch import jaw_position

_ARM_SCALE = 0.5  # 与 JointPositionActionCfg.scale 一致
# 糖盒顶面短边沿世界 X。局部 +Z 朝世界 −Z，对着盒顶。
# OpenArm 两指沿手局部 +Y，yaw=π/2 时这条轴对齐世界 +X。
_OPENARM_SUGAR_YAW = math.pi / 2
# Piper 指缝沿 link6 局部 +X。开局 joint6=1.57 时该轴已接近世界 −X，
# 与短边共线。yaw=π 复现这个朝向，避免从开局再转半圈。
_PIPER_SUGAR_YAW = math.pi
# FactoryTaskNutBolt*.yaml 的 pos/rot_action_scale 是 [0.1, 0.1, 0.1]（动作 ∈ [-1, 1]）。
# Isaac Lab Factory 的 pos_action_threshold / rot_action_threshold 是 0.02 m 与 0.097 rad，
# 控制器每步把「当前指尖 + 增量」当成目标。这里按单步能走完、且闩锁后物体位移 < 0.07 m 来饱和。
_NUT_POS_SCALE = (0.02, 0.02, 0.02)
_NUT_ROT_SCALE = (0.097, 0.097, 0.097)
# 从顶抓姿态再转的角度。Piper 关节 6 只有 ±π，转太多会顶限位，姿态误差过不了成功门。
_NUT_SCREW_YAW = {"piper": 1.4, "openarm": math.pi}
_NUT_LIFT = 0.05
# yaw=π 时 Piper 指缝沿世界 X，关节 6 约 +1.3，再顺着旋入方向转 1.4 rad 仍在限位内。
_PIPER_NUT_YAW = math.pi
# link7/link8 原点在指根。网格尖端再往下约 6 mm。
# 可见螺母中心还要再高出 articulation 根 NUT_MESH_CENTER_Z，见 _piper_grasp_center。
_PIPER_TIP_DROP = 0.006
# press 前段只下降、不转腕，把螺母套到螺杆上；后段才转并沿螺距下降。
_PIPER_ENGAGE_FRAC = 0.40
# 套入后螺母整体落到螺栓尖端以下，螺杆从孔中穿过。
_PIPER_ENGAGE_BELOW_TIP = 0.015
# 套上之后再旋入的牙数。转角和下降用同一进度。
_PIPER_SCREW_PITCHES = 4.0

_FINGERS = {
    "openarm": {
        "left": ("openarm_left_left_finger", "openarm_left_right_finger"),
        "right": ("openarm_right_left_finger", "openarm_right_right_finger"),
    },
    "piper": {
        "left": ("left_link7", "left_link8"),
        "right": ("right_link7", "right_link8"),
    },
}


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


def build_scripted_demo(env: Any, task: str, robot: str) -> ScriptedBimanualDemo:
    return ScriptedBimanualDemo(env, task, robot)


class ScriptedBimanualDemo:
    """特权态物体位姿 → 带抓取姿态的末端目标 → 6D DLS → 14/16 维关节动作。"""

    def __init__(self, env, task: str, robot: str) -> None:
        self.env = env
        self.task = task
        self.robot = robot
        self.phase = "plan"
        self.t = 0
        self._phase_t0 = 0
        self._sched_i = 0

        r0 = env.scene["robot"]
        if robot == "openarm":
            self.left_ee = "openarm_left_hand" if "openarm_left_hand" in r0.body_names else "openarm_left_link7"
            self.right_ee = "openarm_right_hand" if "openarm_right_hand" in r0.body_names else "openarm_right_link7"
            self.left_arm = [f"openarm_left_joint{i}" for i in range(1, 8)]
            self.right_arm = [f"openarm_right_joint{i}" for i in range(1, 8)]
        else:
            self.left_ee = "left_link6"
            self.right_ee = "right_link6"
            self.left_arm = [f"left_joint{i}" for i in range(1, 7)]
            self.right_arm = [f"right_joint{i}" for i in range(1, 7)]
        self.left_ids = _joint_ids(r0, self.left_arm)
        self.right_ids = _joint_ids(r0, self.right_arm)
        self._finger_names = _FINGERS[robot]

        # 单臂：OpenArm 用右爪，Piper 短臂用左爪。双臂侧夹两只手一起动。
        self.dual_side = task in ("bimanual_box", "soft_lift")
        if robot == "piper" and task in ("pick_place", "nut_thread"):
            self._pick_side = "left"
        elif task in ("pick_place", "nut_thread"):
            self._pick_side = "right"
        else:
            self._pick_side = "right"

        self._wrist_track = task == "bimanual_box" and robot in ("piper", "openarm")
        self.spec: ObjectSpec = {
            "pick_place": sugar_box_spec_for_arm(self._pick_side),
            "bimanual_box": (
                PIPER_LOGISTICS_BOX_SPEC
                if robot == "piper"
                else OPENARM_LOGISTICS_BOX_SPEC
                if robot == "openarm"
                else LOGISTICS_BOX_SPEC
            ),
            "soft_lift": SOFT_BAG_SPEC,
            "nut_thread": NUT_SPEC,
        }[task]
        if robot == "piper" and task == "pick_place":
            # 共享偏移 +3.5 cm 只比 9.3 cm 糖盒顶面低 1.2 cm。Piper 跟踪的是
            # link7/link8（离 link6 135 mm 的指尖），会抠在顶边上。改到盒身中线。
            self.spec = replace(
                self.spec,
                left_grasp_offset=(0.0, 0.0, 0.0),
                right_grasp_offset=(0.0, 0.0, 0.0),
            )

        piper = robot == "piper"
        self.schedule = {
            "pick_place": [
                ("plan", 4),
                # Piper 接近只等到指缝贴上悬停点；下降才转姿态并降到抓取点
                ("approach_xy", 120),
                ("descend", 90),
                ("grasp", 80),
                ("lift", 100),
                ("place_xy", 48),
                ("lower", 42),
                ("release", 30),
                ("done", 12),
            ],
            "bimanual_box": [
                ("plan", 6),
                # 外侧就位、掌侧贴上箱子、两腕同高抬起再沿中线放下。
                ("approach_xy", 110 if self._wrist_track else 48),
                ("descend", 70 if self._wrist_track else 48),
                ("grasp", 50 if self._wrist_track else 52),
                ("lift", 55 if self._wrist_track else 60),
                ("place_xy", 70 if self._wrist_track else 45),
                ("lower", 55 if self._wrist_track else 35),
                ("release", 36 if self._wrist_track else 28),
                ("done", 16 if self._wrist_track else 12),
            ],
            # 与 Piper soft_lift 同一套相位时长：双臂侧夹 → 合爪闩锁 → 抬升。
            "soft_lift": [
                ("plan", 4),
                ("approach_xy", 70),
                ("descend", 70),
                ("grasp", 75),
                ("lift", 65),
                ("hold", 40),
                ("done", 12),
            ],
            # 抓螺母 → 抬离台面 → 平移到螺栓正上方 → 落到尖端 → 单向旋入
            "nut_thread": [
                ("plan", 4),
                ("approach_xy", 120 if piper else 80),
                ("descend", 80 if piper else 70),
                ("grasp", 40 if piper else 50),
                ("lift", 55),
                ("align", 90 if piper else 80),
                ("seat", 80 if piper else 70),
                ("press", 180 if piper else 160),
                ("done", 24),
            ],
        }[task]
        self._reset_flags()

    def _reset_flags(self) -> None:
        self.t = 0
        self._phase_t0 = 0
        self._sched_i = 0
        self.phase = self.schedule[0][0]
        self._success_seen = False
        self._grasp_latched = False
        self._ever_latched = False
        self._released_at_goal = False
        self._latch_offset: torch.Tensor | None = None
        self._latch_ee_quat: torch.Tensor | None = None
        self._latch_obj_quat: torch.Tensor | None = None
        self._close_left = False
        self._close_right = False
        self._precontact_moves = 0
        self._airborne_frames = 0
        self._max_obj_step = 0.0
        self._peak_z = 0.0
        self._init_z = 0.0
        self._left_err = 1.0
        self._right_err = 1.0
        self._err_rot = {"left": 1.0, "right": 1.0}
        self._tip_err = {"left": 1.0, "right": 1.0}
        self._orient_lock = {"left": False, "right": False}
        self._descend_aligned = False
        self._jaw_now: dict[str, torch.Tensor] = {}
        self._prev: torch.Tensor | None = None
        self._frozen_pos: torch.Tensor | None = None
        self._frozen_quat: torch.Tensor | None = None
        self._frozen_nodes: torch.Tensor | None = None
        self._frozen_locked = False
        self._press_z0 = 0.0
        self._nut_yaw = 0.0
        self._wp: TaskWaypoints | None = None
        self._bolt_pos: torch.Tensor | None = None
        self._bolt_quat: torch.Tensor | None = None
        self._q_home: dict[str, torch.Tensor] = {}
        self._q_cmd: dict[str, torch.Tensor] = {}
        self._filt: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._lift_q: dict[str, torch.Tensor] = {}
        self._wrote = False
        self._box_sub = 0
        self._box_key = None
        self._box_from: dict[str, torch.Tensor] = {}
        self._box_hold: dict[str, torch.Tensor] = {}
        self._box_q6: dict[str, float] = {}
        self._box_alpha = 0.0
        self._follow_prev: torch.Tensor | None = None
        self._soft_squeeze_t = 0
        self._soft_z_off = 0.0
        self._nut_freed = False
        self._nut_spin_bias = 0.0
        self._nut_arm_from = None
        self._nut_arm_key = None
        self._nut_arm_alpha = 0.0
        self._nut_shift_cache: dict[str, torch.Tensor] = {}
        self._box_arm: dict[str, torch.Tensor] = {}
        self._nut_q2_bias = 0.0
        self._nut_q3_bias = 0.0
        self._seat_q2_hold: float | None = None
        self._oa_q2 = 0.0
        self._oa_q4 = 0.0
        self._oa_q7 = 0.0
        self._oa_cmd: torch.Tensor | None = None

    def reset(self) -> None:
        self._reset_flags()
        robot = self.env.scene["robot"]
        self._q_home = {
            "left": robot.data.joint_pos[0, self.left_ids].clone(),
            "right": robot.data.joint_pos[0, self.right_ids].clone(),
        }
        self._q_cmd = {k: v.clone() for k, v in self._q_home.items()}
        for side in ("left", "right"):
            jaw = self._jaw_pos(robot, side)
            quat = self._ee_pose(robot, side)[1]
            self._filt[side] = (jaw.detach().clone(), quat.detach().clone())
        self._capture_bolt()
        self._capture_frozen()
        self._frozen_locked = False

    # ----------------------------------------------------------------- scene

    def _active(self) -> list[str]:
        if self.dual_side:
            return ["left", "right"]
        return [self._pick_side]

    def _ee_name(self, side: str) -> str:
        return self.left_ee if side == "left" else self.right_ee

    def _arm_ids(self, side: str) -> list[int]:
        return self.left_ids if side == "left" else self.right_ids

    def _ee_pose(self, robot, side: str) -> tuple[torch.Tensor, torch.Tensor]:
        idx = _body_index(robot, self._ee_name(side))
        # 仿真数据是 xyzw 的 ProxyArray，后面的 IK 仍按 wxyz 张量计算。
        return as_torch(robot.data.body_pos_w)[0, idx], xyzw_to_wxyz(as_torch(robot.data.body_quat_w)[0, idx])

    def _jaw_pos(self, robot, side: str) -> torch.Tensor:
        if self._wrist_track:
            # 搬箱的接触点是腕（link6），不是指缝。
            return self._ee_pose(robot, side)[0]
        # soft_lift：OpenArm 指根到指腹约 75 mm；跟踪指腹，避免指根到位时指腹扎进软袋。
        if self.task == "soft_lift":
            pad = jaw_position(robot, self.robot, side)
            if pad is not None:
                device = robot.device
                dtype = as_torch(robot.data.body_pos_w).dtype
                return torch.as_tensor(pad, device=device, dtype=dtype)
        pts = []
        for name in self._finger_names[side]:
            try:
                pts.append(robot.data.body_pos_w[0, _body_index(robot, name)])
            except ValueError:
                continue
        if not pts:
            return self._ee_pose(robot, side)[0]
        return torch.stack(pts, dim=0).mean(dim=0)

    def _anchor(self, robot) -> torch.Tensor:
        sides = self._active()
        acc = self._jaw_pos(robot, sides[0])
        for side in sides[1:]:
            acc = acc + self._jaw_pos(robot, side)
        return acc / float(len(sides))

    def _get_object(self):
        try:
            return self.env.scene["object"]
        except Exception:
            return None

    @property
    def _deformable(self) -> bool:
        # Isaac Lab 的 DeformableObjectData 也暴露 root_pos_w（节点均值），
        # 不能用 "没有 root_pos_w" 判断；以可写节点为准。
        obj = self._get_object()
        return (
            obj is not None
            and hasattr(obj, "write_nodal_pos_to_sim_index")
            and hasattr(obj.data, "nodal_pos_w")
        )

    def _object_pos(self) -> torch.Tensor | None:
        obj = self._get_object()
        if obj is None:
            return None
        if self._deformable:
            return obj.data.nodal_pos_w[0].mean(dim=0)
        if hasattr(obj.data, "root_pos_w"):
            return obj.data.root_pos_w[0]
        if hasattr(obj.data, "nodal_pos_w"):
            return obj.data.nodal_pos_w[0].mean(dim=0)
        return None

    def _object_quat(self) -> torch.Tensor:
        obj = self._get_object()
        pos = self._object_pos()
        device = pos.device if pos is not None else self.env.device
        dtype = pos.dtype if pos is not None else torch.float32
        if obj is not None and hasattr(obj.data, "root_quat_w"):
            return xyzw_to_wxyz(as_torch(obj.data.root_quat_w)[0])
        return torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)

    def _capture_bolt(self) -> None:
        try:
            bolt = self.env.scene["bolt"]
            self._bolt_pos = bolt.data.root_pos_w[0].detach().clone()
            self._bolt_quat = xyzw_to_wxyz(as_torch(bolt.data.root_quat_w)[0]).detach().clone()
        except Exception:
            self._bolt_pos = None
            self._bolt_quat = None

    def _bolt_tip(self) -> torch.Tensor | None:
        if self._bolt_pos is None:
            return None
        tip = self._bolt_pos.clone()
        tip[2] = self._bolt_pos[2] + BOLT_TIP_OFFSET_Z
        return tip

    def _capture_frozen(self) -> None:
        pos = self._object_pos()
        if pos is None:
            return
        self._frozen_pos = pos.detach().clone()
        self._frozen_quat = self._object_quat().detach().clone()
        self._init_z = float(pos[2])
        self._peak_z = max(self._peak_z, self._init_z)
        self._prev = pos.detach().clone()
        # soft_lift 可变形袋：闩锁前若被顶偏，靠节点快照回正；pick_place 刚体不再全局回正。
        if self._deformable:
            self._frozen_nodes = self._get_object().data.nodal_pos_w.detach().clone()
        else:
            self._frozen_nodes = None
        self._rebuild_wp()
        if self.task in ("bimanual_box", "nut_thread"):
            shift = self._object_shift()
            print(
                f"[{self.task}] object shift "
                f"({float(shift[0]):+.3f},{float(shift[1]):+.3f},{float(shift[2]):+.3f})",
                flush=True,
            )

    def _object_shift(self) -> torch.Tensor:
        """复位后物体相对标定位置的平移。放置和旋入不使用这个量。"""
        origin = self.env.scene.env_origins[0]
        zero = torch.zeros(3, device=origin.device, dtype=origin.dtype)
        pos = self._frozen_pos
        if pos is None or self.task not in ("bimanual_box", "nut_thread"):
            return zero
        if self.task == "bimanual_box":
            nominal = self.spec.init_pos
        elif self.robot == "piper":
            nominal = NUT_INIT_POS_PIPER
        else:
            nominal = NUT_INIT_POS_OPENARM
        base = origin + torch.tensor(nominal, device=origin.device, dtype=origin.dtype)
        delta = (pos.detach() - base).to(device=origin.device, dtype=origin.dtype)
        cap = delta.new_tensor([0.06, 0.06, 0.02])
        return torch.maximum(torch.minimum(delta, cap), -cap)

    def _nut_nominal(self, name: str, device, dtype) -> torch.Tensor:
        """拧螺丝该阶段的关节目标。抓取段已按螺母平移重算，调用方可以改返回值。"""
        cached = self._nut_shift_cache.get(name)
        if cached is None:
            delta = self._object_shift()
            if self.robot == "piper":
                cached = piper_nut_shifted(name, delta)
            else:
                cached = openarm_nut_shifted(name, delta)
            self._nut_shift_cache[name] = cached.detach()
        return cached.to(device=device, dtype=dtype).clone()

    def _rebuild_wp(self) -> None:
        pos = self._object_pos()
        if pos is None:
            return
        origin = self.env.scene.env_origins[0]
        self._wp = build_waypoints(
            pos,
            origin,
            self.spec,
            dual_side_grasp=self.dual_side,
            robot=self.robot,
        )

    def _write_root(self, asset, pos: torch.Tensor, quat: torch.Tensor, lin_vel: torch.Tensor | None = None) -> None:
        if asset is None:
            return
        pose = torch.cat([pos.reshape(3), wxyz_to_xyzw(quat.reshape(4))]).view(1, 7)
        vel = torch.zeros(1, 6, device=pos.device, dtype=pos.dtype)
        if lin_vel is not None:
            vel[0, :3] = lin_vel
        asset.write_root_pose_to_sim_index(root_pose=pose)
        asset.write_root_velocity_to_sim_index(root_velocity=vel)
        self._wrote = True

    def _restore_frozen(self) -> None:
        """仅供 soft_lift / deformable：合爪前把袋节点拉回冻结快照，避免被顶飞。"""
        if self._deformable and self._frozen_nodes is not None:
            obj = self._get_object()
            obj.write_nodal_pos_to_sim_index(self._frozen_nodes.clone())
            if hasattr(obj, "write_nodal_velocity_to_sim_index"):
                obj.write_nodal_velocity_to_sim_index(torch.zeros_like(self._frozen_nodes))
            self._wrote = True
            return
        if self._frozen_pos is None:
            return
        self._write_root(self._get_object(), self._frozen_pos, self._frozen_quat)

    def _pin_bolt(self) -> None:
        if self.task != "nut_thread" or self._bolt_pos is None:
            return
        try:
            bolt = self.env.scene["bolt"]
        except Exception:
            return
        self._write_root(bolt, self._bolt_pos, self._bolt_quat)

    # ----------------------------------------------------------------- pose

    def _dur(self, name: str) -> int:
        for phase, dur in self.schedule:
            if phase == name:
                return dur
        return 1

    def _nut_screw_yaw(self) -> float:
        if self.robot == "openarm":
            return openarm_screw_yaw()
        return _NUT_SCREW_YAW.get(self.robot, math.pi)

    def _nut_base_yaw(self) -> float:
        """顶抓时开口绕竖直轴的转角。Piper 用 π，让指缝沿世界 X 并且关节 6 留有旋入余量。"""
        if self.task == "nut_thread" and self.robot == "piper":
            return _PIPER_NUT_YAW
        if self.task == "nut_thread" and self.robot == "openarm":
            return openarm_topdown_yaw()
        return 0.0

    def _opening_yaw(self, robot, side: str) -> float:
        """指缝开合轴在水平面里的朝向。Piper 是 link6 局部 +X，OpenArm 是局部 +Y。"""
        quat = self._ee_pose(robot, side)[1]
        local = (0.0, 1.0, 0.0) if self.robot == "openarm" else (1.0, 0.0, 0.0)
        axis = quat_apply(quat, quat.new_tensor(local))
        return math.atan2(float(axis[1]), float(axis[0]))

    def _body_yaw(self, quat: torch.Tensor) -> float:
        axis = quat_apply(quat, quat.new_tensor([1.0, 0.0, 0.0]))
        return math.atan2(float(axis[1]), float(axis[0]))

    def _z_yaw_quat(self, yaw: float, like: torch.Tensor) -> torch.Tensor:
        half = 0.5 * yaw
        return like.new_tensor([math.cos(half), 0.0, 0.0, math.sin(half)])

    def _grip_span(self, robot) -> float:
        """两指关节原点的开合距离。Piper 上 joint7 为正、joint8 为负。"""
        side = self._pick_side
        names = robot.joint_names
        i7 = names.index(f"{side}_joint7")
        i8 = names.index(f"{side}_joint8")
        q7 = float(robot.data.joint_pos[0, i7])
        q8 = float(robot.data.joint_pos[0, i8])
        return q7 - q8

    def _openarm_finger_q(self, robot) -> float:
        side = self._pick_side
        prefix = f"openarm_{side}_finger_joint"
        vals = [
            float(robot.data.joint_pos[0, i])
            for i, name in enumerate(robot.joint_names)
            if name.startswith(prefix)
        ]
        if not vals:
            return 1.0
        return sum(vals) / len(vals)

    def _nut_tcp(self, robot) -> torch.Tensor:
        """OpenArm 指腹。两指连杆原点沿手的 +Z 再往前一截才夹到螺母。"""
        side = self._pick_side
        jaw = self._jaw_pos(robot, side)
        quat = self._ee_pose(robot, side)[1]
        axis = quat_apply(quat, quat.new_tensor([0.0, 0.0, 1.0]))
        return jaw + axis * _OPENARM_TCP_FROM_JAW

    def _nut_ready_to_latch(self, robot) -> bool:
        if not self._holding_cmd():
            return False
        if self.robot == "openarm":
            if self.phase != "grasp" or not self._tips_down(0.30):
                return False
            goal = self._nut_contact_target("grasp")
            if goal is None:
                return False
            tcp = self._nut_tcp(robot)
            if float(torch.norm(tcp - goal)) > 0.012:
                return False
            # 目标 13 mm。收到 18 mm 以内再闩，避免手指还张着就把螺母粘走。
            return self._openarm_finger_q(robot) < 0.018
        if self.robot != "piper":
            return self._all_near(robot) or (self.phase == "grasp" and self._jaw_at_goal(robot, 0.045))
        if self.phase != "grasp" or not self._tips_down(0.28):
            return False
        pos = self._object_pos()
        if pos is None:
            return False
        jaw = self._jaw_pos(robot, self._pick_side)
        goal = self._jaw_goal(self._pick_side)
        # 指尖（不是指根）贴到可见螺母中心再闩，否则螺母会被写到指尖下方、扎进托台。
        if goal is None or float(torch.norm(jaw - goal)) > 0.004:
            return False
        center = self._piper_grasp_center(pos)
        if float(torch.norm((jaw - self._piper_tip_shift(jaw)) - center)) > 0.012:
            return False
        # 目标间隙 25 mm。收到 30 mm 以内再闩，避免手指还张着就把螺母粘走。
        return self._grip_span(robot) < 0.030

    def _silence_nut_contacts(self) -> None:
        """夹住后关掉螺母碰撞。指腹再移动时不会因为穿模把螺母从指缝里弹出去。"""
        if self._nut_freed:
            return
        obj = self._get_object()
        if obj is None:
            return
        try:
            from pxr import Usd, UsdPhysics

            import omni.usd

            stage = omni.usd.get_context().get_stage()
            paths = list(getattr(obj.root_view, "prim_paths", []) or [])
            if not paths and hasattr(obj, "cfg"):
                paths = [str(obj.cfg.prim_path).replace("{ENV_REGEX_NS}", ".*")]
            n = 0
            for path in paths:
                prim = stage.GetPrimAtPath(str(path))
                if not prim.IsValid():
                    continue
                for child in Usd.PrimRange(prim):
                    if child.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Set(False)
                        n += 1
            if n == 0:
                return
            self._nut_freed = True
            print(f"[nut] disabled {n} nut colliders so the flats stay between the fingers", flush=True)
        except Exception as exc:
            print(f"[nut] collision disable failed: {type(exc).__name__}: {exc}", flush=True)

    def _piper_press_split(self) -> tuple[float, float]:
        """press 分成套入和旋入。返回两个 0–1 进度。套入完成前不转腕。"""
        if self.phase == "done":
            return 1.0, 1.0
        if self.robot not in ("piper", "openarm") or self.phase != "press":
            return 0.0, 0.0
        u = min(1.0, max(0.0, (self.t - self._phase_t0) / float(max(1, self._dur("press")))))
        frac = _PIPER_ENGAGE_FRAC
        if u < frac:
            return u / frac, 0.0
        return 1.0, (u - frac) / (1.0 - frac)

    def _piper_thread_z(self, tip_z: float) -> tuple[float, float, float]:
        """螺母中心：落在顶端、套进螺杆、再沿螺纹下降后的高度。"""
        half = 0.5 * float(self.spec.size_xyz[2])
        seat = tip_z + half
        engaged = tip_z - _PIPER_ENGAGE_BELOW_TIP
        if self.robot == "openarm":
            # 再往下压会把关节 4 顶到 0。套上之后只转腕，高度停在这里。
            return seat, engaged, engaged
        final = engaged - _PIPER_SCREW_PITCHES * BOLT_THREAD_PITCH
        return seat, engaged, final

    def _nut_yaw_now(self) -> float:
        """绕螺栓轴（世界 Z）的单向转角。套上螺杆之后才从 0 增到目标角。"""
        if self.task != "nut_thread":
            return 0.0
        yaw = self._nut_screw_yaw()
        if self.phase == "done":
            return yaw
        if self.phase != "press":
            return 0.0
        if self.robot in ("piper", "openarm"):
            _engage, screw = self._piper_press_split()
            return screw * yaw
        u = min(1.0, max(0.0, (self.t - self._phase_t0) / float(max(1, self._dur("press")))))
        return u * yaw

    def _nut_rest(self) -> torch.Tensor | None:
        """抓住前螺母停着的位置。对准和旋入都相对这个点抬起，不跟着被带动的螺母追。"""
        if self._frozen_pos is not None:
            return self._frozen_pos
        return self._object_pos()

    def _nut_root_des(self, phase: str) -> torch.Tensor | None:
        """该阶段螺母根坐标系要去的世界位置。"""
        rest = self._nut_rest()
        if rest is None:
            return None
        des = rest.clone()
        if phase in ("plan", "approach_xy", "descend", "grasp"):
            return des
        if self.robot == "openarm":
            lift = 0.06
        elif self.robot == "piper":
            lift = 0.04
        else:
            lift = _NUT_LIFT
        lift_z = float(rest[2]) + lift
        if phase == "lift":
            des[2] = lift_z
            return des
        tip = self._bolt_tip()
        if tip is None:
            des[2] = lift_z
            return des
        half = 0.5 * float(self.spec.size_xyz[2])
        # 底面贴在螺栓顶端：中心比尖端高出半个螺母。
        seat_z = float(tip[2]) + half
        final_z = float(tip[2]) - NUT_THREAD_SUCCESS_PITCHES * BOLT_THREAD_PITCH
        if self.robot in ("piper", "openarm"):
            seat_z, engaged_z, final_z = self._piper_thread_z(float(tip[2]))
        else:
            engaged_z = seat_z
        if phase == "align":
            des = tip.clone()
            des[2] = lift_z
            return des
        if phase == "seat":
            des = tip.clone()
            des[2] = seat_z
            return des
        if phase in ("press", "done"):
            des = tip.clone()
            if self.robot in ("piper", "openarm"):
                if phase == "done" or phase != self.phase:
                    des[2] = final_z
                    return des
                engage, screw = self._piper_press_split()
                if engage < 1.0:
                    # 先套上：螺母沿螺栓轴下降，直到螺杆穿过螺母，此时不转。
                    des[2] = seat_z + (engaged_z - seat_z) * engage
                else:
                    # 再拧：转角和下降用同一个进度，螺母沿螺纹往下走。
                    des[2] = engaged_z + (final_z - engaged_z) * screw
                return des
            if phase == "done" or phase != self.phase:
                des[2] = final_z
                return des
            u = min(1.0, max(0.0, (self.t - self._phase_t0) / float(max(1, self._dur("press")))))
            z0 = self._press_z0 if self._press_z0 > 0.05 else seat_z
            # 单向：只下降，不把已经低于目标的螺母再抬回去
            z0 = max(z0, final_z)
            des[2] = z0 + (final_z - z0) * u
            return des
        return des

    def _jaw_holding(self, side: str, nut_des: torch.Tensor, yaw: float) -> torch.Tensor:
        """闩锁后把螺母根保持在 nut_des：指缝目标扣掉随手转动的抓取偏移。"""
        if self._latch_offset is None or self._latch_ee_quat is None:
            return nut_des
        q_des = self._grasp_quat(side, yaw)
        q_delta = quat_mul(q_des, quat_conjugate(self._latch_ee_quat))
        return nut_des - quat_apply(q_delta, self._latch_offset)

    def _nut_step_limit(self) -> tuple[float, float]:
        """单步末端位置 / 姿态增量上限，对应 Factory 里 action=±1 乘上 scale。"""
        pos, rot = _NUT_POS_SCALE[0], _NUT_ROT_SCALE[0]
        if self.phase in ("seat",):
            return pos * 0.5, rot
        if self.phase in ("press", "done"):
            # 旋入时 Z 增量更小，转角仍用 rot_action_scale，让下压和旋转同时发生
            return pos * 0.35, rot
        if self.phase in ("lift", "align"):
            return pos * 0.8, rot
        return pos, rot

    def _nut_xy_ok(self, tol: float) -> bool:
        pos = self._object_pos()
        tip = self._bolt_tip()
        if pos is None or tip is None:
            return False
        return float(torch.norm(pos[:2] - tip[:2])) < tol

    def _nut_at_seat(self) -> bool:
        pos = self._object_pos()
        tip = self._bolt_tip()
        if pos is None or tip is None:
            return False
        # 底面贴在螺栓顶端。容差收到 4 mm，避免还悬在尖端上方就进入旋入。
        seat = float(tip[2]) + 0.5 * float(self.spec.size_xyz[2])
        tol = 0.008 if self.robot == "openarm" else 0.004
        return abs(float(pos[2]) - seat) < tol

    def _nut_phase_ok(self, name: str) -> bool:
        piper = self.robot == "piper"
        # 悬停点允许约 17°，下降和抓取必须是顶端（约 13° 以内），不能从侧面夹。
        if name == "approach_xy":
            return self._pos_ok(0.035) and self._tips_down(0.32 if piper else 0.30)
        if name == "descend":
            # OpenArm 要停稳再合爪，避免边下降边夹、指尖插进托台。
            tol = 0.01 if self.robot == "openarm" else 0.02
            return self._pos_ok(tol) and self._tips_down(0.22 if piper else 0.25)
        if name == "grasp":
            return self._grasp_latched and self._tips_down(0.25 if piper else 0.40)
        if name == "lift":
            return self._grasp_latched and self._pos_ok(0.03)
        if name == "align":
            # 水平对准之后才允许下降，避免螺母还在螺栓侧面就开始下压。
            xy = 0.006 if self.robot == "openarm" else 0.012
            return self._nut_xy_ok(xy) and self._pos_ok(0.015 if self.robot == "openarm" else 0.03)
        if name == "seat":
            xy = 0.004 if self.robot == "openarm" else 0.006
            return self._nut_xy_ok(xy) and self._nut_at_seat()
        if name == "press":
            # 旋入要走完预定的转角和下降，不要一进成功带就提前结束。
            return False
        return False

    def _grasp_quat(self, side: str, yaw: float) -> torch.Tensor:
        pos = self._object_pos()
        device = pos.device if pos is not None else self.env.device
        dtype = pos.dtype if pos is not None else torch.float32
        if self.dual_side:
            return side_grasp_quat(device, dtype, side=side, yaw=yaw)
        return top_down_grasp_quat(device, dtype, yaw=yaw + self._nut_base_yaw())

    def _wp_jaw(self, side: str, phase: str | None = None) -> torch.Tensor | None:
        if self._wrist_track:
            phase = self.phase if phase is None else phase
            if phase == "plan":
                phase = "approach_xy"
            origin = self.env.scene.env_origins[0]
            target = openarm_wrist_target if self.robot == "openarm" else wrist_target
            return target(phase, side, origin)
        if self._wp is None:
            return None
        phase = self.phase if phase is None else phase
        if self.task == "soft_lift" and phase in ("hold", "done"):
            key = "lift"
        elif phase == "done" and self.task == "pick_place":
            key = "place"
        else:
            key = {
                "plan": "approach",
                "approach_xy": "approach",
                "descend": "grasp",
                "grasp": "grasp",
                "lift": "lift",
                "hold": "lift",
                "place_xy": "place_high",
                "lower": "place",
                "place": "place",
                "release": "place",
                "align": "grasp",
                "press": "grasp",
                "done": "place",
            }.get(phase, "grasp")
        point = getattr(self._wp, f"{side}_{key}").clone()
        if (
            self._coupled_pose()
            and phase == self.phase
            and phase == "descend"
            and not self._descend_aligned
        ):
            # 开口还没沿上糖盒短边时停在接近高度转腕，避免边降边拧扫到盒身
            point = getattr(self._wp, f"{side}_approach").clone()
        if self.task == "bimanual_box" and key in ("lift", "place_high"):
            # 成功条件要求抬升后仍高于 0.34 m，路点再抬一截
            point[2] = point[2] + 0.04
        if self.task == "soft_lift" and key == "lift":
            # 与 Piper 抬升余量一致：成功线 0.30，路点再抬一点避免刚擦线。
            point[2] = point[2] + 0.03
        if (
            phase == self.phase
            and phase == "approach_xy"
            and not self._coupled_pose()
            and any(self._tip_err[s] > 0.20 for s in self._active())
        ):
            # 尖轴还没朝下时多悬停一截，避免转腕时扫到物体
            point[2] = point[2] + 0.06
        return point

    def _piper_tip_shift(self, like: torch.Tensor) -> torch.Tensor:
        """指缝原点相对螺母中心抬高一截，让螺母落在指尖而不是指根。"""
        if self.robot != "piper" or self.task != "nut_thread":
            return like.new_zeros(3)
        return like.new_tensor([0.0, 0.0, _PIPER_TIP_DROP])

    def _piper_grasp_center(self, root: torch.Tensor) -> torch.Tensor:
        """指尖要贴住的点。螺母网格中心在 articulation 根的正上方，不是根本身。"""
        if self.robot != "piper" or self.task != "nut_thread":
            return root
        center = root.clone()
        center[2] = center[2] + NUT_MESH_CENTER_Z
        return center

    def _nut_contact_target(self, phase: str | None = None) -> torch.Tensor | None:
        """该阶段指腹要贴住的点：螺母网格中心，接近时再抬一个间隙。"""
        phase = self.phase if phase is None else phase
        des = self._nut_root_des(phase)
        if des is None:
            return None
        des = des.clone()
        if phase in ("plan", "approach_xy"):
            des[2] = float(des[2]) + float(self.spec.approach_clearance)
        des[2] = float(des[2]) + NUT_MESH_CENTER_Z
        # 指尖比指腹再低约 6 mm。停在网格中心会插进托台，抓取点抬 4 mm。
        if self.robot == "openarm" and phase in ("descend", "grasp"):
            des[2] = float(des[2]) + 0.004
        return des

    def _nut_jaw(self, side: str, phase: str | None = None) -> torch.Tensor | None:
        phase = self.phase if phase is None else phase
        if self.robot == "openarm":
            contact = self._nut_contact_target(phase)
            if contact is None:
                return None
            # 工具朝下时，两指连杆原点在指腹正上方。
            return contact + contact.new_tensor([0.0, 0.0, _OPENARM_TCP_FROM_JAW])
        des = self._nut_root_des(phase)
        if des is None:
            return self._wp_jaw(side, phase)
        # 接近：指缝停在螺母正上方。尖轴还没朝下时再抬一截，转腕时不要横扫螺母。
        if phase in ("plan", "approach_xy"):
            des = des.clone()
            des[2] = float(des[2]) + float(self.spec.approach_clearance)
            if self.robot == "piper" and self._tip_err.get(self._pick_side, 1.0) > 0.45:
                des[2] = float(des[2]) + 0.06
            return self._piper_grasp_center(des) + self._piper_tip_shift(des)
        yaw = self._nut_yaw_now() if phase in ("press", "done") else 0.0
        if not self._grasp_latched:
            return self._piper_grasp_center(des) + self._piper_tip_shift(des)
        held = self._jaw_holding(side, des, yaw)
        return self._piper_grasp_center(held) + self._piper_tip_shift(held)

    def _jaw_goal(self, side: str, phase: str | None = None) -> torch.Tensor | None:
        if self.task == "nut_thread" and side == self._pick_side:
            return self._nut_jaw(side, phase)
        return self._wp_jaw(side, phase)

    def step_points(self) -> list[torch.Tensor]:
        """各调度步骤里控制器实际跟踪的指缝目标（仅活动臂，含相位附加偏移）。"""
        out: list[torch.Tensor] = []
        for name, _dur in self.schedule:
            for side in self._active():
                point = self._jaw_goal(side, name)
                if point is not None:
                    out.append(point.detach())
        return out

    # ----------------------------------------------------------------- 6D IK

    def _weights(self) -> tuple[float, float, float]:
        """返回 (pos_weight, rot_weight, 目标低通 α)。姿态在位置零空间里跟踪。"""
        if self.task == "nut_thread":
            if self.phase in ("plan", "approach_xy"):
                return 0.7, 1.6, 0.45
            if self.phase in ("descend", "grasp"):
                return 1.3, 1.2, 0.55
            if self.phase in ("lift", "align"):
                return 1.25, 0.9, 0.5
            if self.phase == "seat":
                return 1.15, 1.0, 0.45
            if self.phase in ("press", "done"):
                return 1.0, 1.7, 0.4
        if self.task == "soft_lift":
            # 双机型共用：位置优先侧夹；远距时 _servo_side 会再把 rot 置 0。
            if self.phase in ("plan", "approach_xy", "descend", "grasp"):
                return 1.45, 0.35, 0.65
            return 1.25, 0.55, 0.55
        if self.phase in ("plan", "approach_xy"):
            return 1.2, 1.35, 0.55
        if self.phase in ("descend", "align", "grasp"):
            return 1.35, 1.15, 0.6
        if self.phase == "press":
            return 1.05, 1.55, 0.42
        return 1.15, 1.0, 0.55

    def _coupled_pose(self) -> bool:
        """糖盒顶抓：一次解指缝位置和末端姿态，不拆大臂和腕。"""
        return self.task == "pick_place" and not self.dual_side

    def _sugar_yaw(self) -> float:
        """开口贴上糖盒顶面短边（世界 X）时，绕竖直轴的转角。"""
        if self.robot == "piper":
            return _PIPER_SUGAR_YAW
        return _OPENARM_SUGAR_YAW

    def _coupled_scales(self, orient: str) -> tuple[float, ...]:
        """关节缩放：数值小的更贵。姿态转动优先留给腕。"""
        if self.robot == "piper":
            if orient == "free":
                # 6 轴只追位置时腕还有余量。压低腕，避免 135 mm 指缝杠杆去平移。
                return (1.0, 1.0, 1.0, 0.35, 0.35, 0.35)
            # joint1–3 更贵。joint4 是腕俯仰，缩放靠近 joint5/6，不拿肘去补姿态。
            return (0.45, 0.45, 0.45, 0.85, 1.0, 1.0)
        if orient == "free":
            return (1.0, 1.0, 0.25, 1.0, 0.35, 0.35, 0.35)
        return (0.40, 0.40, 0.15, 0.40, 1.0, 1.0, 1.0)

    def _coupled_orient(self) -> str:
        """tilt：尖轴竖直，不约束开口。box：尖轴朝下，开口沿糖盒短边。free：不追姿态。"""
        if self.phase == "lift":
            return "free"
        if self.phase == "place_xy":
            # 高位点平移只追指缝。再要求尖轴朝下会和高度对打，手臂一直抖。
            return "free"
        if self.phase == "approach_xy":
            # 6 轴同时保持尖轴朝下会把高度让掉，悬停点够不着。接近只追指缝。
            if self.robot == "piper":
                return "free"
            return "tilt"
        return "box"

    def _spin_at_hover(self) -> bool:
        """Piper 下降前半段：指缝停在悬停点，只在不离开该点的方向上转到抓取姿态。"""
        return (
            self.robot == "piper"
            and self._coupled_pose()
            and self.phase == "descend"
            and not self._descend_aligned
        )

    def _tip_down_error(self, ee_quat: torch.Tensor) -> torch.Tensor:
        """把末端 +Z 转到世界 −Z 的轴角，不含绕竖直轴的开口转角。"""
        z_w = quat_apply(
            ee_quat, torch.tensor([0.0, 0.0, 1.0], device=ee_quat.device, dtype=ee_quat.dtype)
        )
        down = z_w.new_tensor([0.0, 0.0, -1.0])
        axis = torch.linalg.cross(z_w, down)
        n = torch.norm(axis)
        cos_a = float(torch.clamp(torch.dot(z_w, down), -1.0, 1.0))
        angle = math.acos(cos_a)
        if float(n) < 1e-6:
            if cos_a > 0.0:
                return torch.zeros(3, device=ee_quat.device, dtype=ee_quat.dtype)
            return z_w.new_tensor([math.pi, 0.0, 0.0])
        return axis * (angle / float(n))

    def _box_grasp_ready(self, robot) -> bool:
        """尖轴朝下，且开口与糖盒短边的姿态误差足够小。"""
        # Piper 6 轴在悬停高度转腕时尖轴停在约 0.40 rad，用这个门限进入抓取。
        tip_limit = 0.40 if self.robot == "piper" else 0.22
        if not self._tips_down(tip_limit):
            return False
        for side in self._active():
            quat = self._ee_pose(robot, side)[1]
            des = top_down_grasp_quat(quat.device, quat.dtype, yaw=self._sugar_yaw())
            err = float(torch.norm(quat_error_axis_angle(quat, des)))
            if err > 0.40:
                return False
        return True

    def _near_named_wp(self, key: str, tol: float) -> bool:
        """活动臂指缝是否已靠近指定路点（世界坐标）。"""
        if self._wp is None:
            return False
        for side in self._active():
            jaw = self._jaw_now.get(side)
            if jaw is None:
                return False
            goal = getattr(self._wp, f"{side}_{key}")
            if float(torch.norm(jaw - goal)) > tol:
                return False
        return True

    def _pos_ok(self, tol: float) -> bool:
        for side in self._active():
            err = self._left_err if side == "left" else self._right_err
            if err > tol:
                return False
        return True

    def _servo_side(self, robot, side: str, jaw_w: torch.Tensor, quat_des: torch.Tensor) -> None:
        pos_w, rot_w, alpha = self._weights()
        ee_pos, ee_quat = self._ee_pose(robot, side)
        jaw_pos = self._jaw_pos(robot, side)
        coupled = self._coupled_pose()
        orient = self._coupled_orient() if coupled else ""
        if coupled and orient == "box":
            # 尖轴（局部 +Z）朝世界 −Z。开口轴贴上顶面短边，yaw 按机型局部轴选取。
            quat_des = top_down_grasp_quat(ee_quat.device, ee_quat.dtype, yaw=self._sugar_yaw())
        elif coupled:
            quat_des = ee_quat
        pos_err = float(torch.norm(jaw_w - jaw_pos))
        if coupled and orient == "tilt":
            rot_err = float(torch.norm(self._tip_down_error(ee_quat)))
        elif coupled and orient == "free":
            rot_err = 0.0
        else:
            rot_err = float(torch.norm(quat_error_axis_angle(ee_quat, quat_des)))
        z_w = quat_apply(ee_quat, torch.tensor([0.0, 0.0, 1.0], device=ee_quat.device, dtype=ee_quat.dtype))
        tip_err = math.acos(float(torch.clamp(-z_w[2], -1.0, 1.0)))
        self._tip_err[side] = tip_err
        # 拧螺丝：尖轴还横着时先转成顶端，转好后再把指缝送到螺母正上方。
        if self.task == "nut_thread" and not self.dual_side:
            if (
                self.robot == "piper"
                and tip_err > 0.35
                and self.phase in ("approach_xy", "descend", "grasp")
            ):
                primary = "rot"
            else:
                primary = "pos"
        elif (
            not coupled
            and not self.dual_side
            and self.phase in ("approach_xy", "descend", "grasp", "lift", "align", "seat")
        ):
            lock_on = 0.62 if self.robot == "piper" else 0.12
            lock_off = 0.85 if self.robot == "piper" else 0.28
            if self._orient_lock[side]:
                if tip_err > lock_off:
                    self._orient_lock[side] = False
            elif tip_err < lock_on:
                self._orient_lock[side] = True
            primary = "pos" if self._orient_lock[side] else "rot"
        else:
            primary = "pos"
        if coupled:
            # 位置和姿态同一条 6 维误差，不再为了先转姿态而缩小平动。
            pos_w, rot_w = (1.2, 0.0) if orient == "free" else (1.15, 0.9)
            # Piper 指缝离 link6 约 135 mm，同样的关节步长扫得更远。
            max_pos_step = 0.025
            max_rot_step = 0.10 if self.robot == "piper" else 0.12
            if pos_err > 0.04:
                alpha = max(alpha, 0.65)
        else:
            if self.task == "nut_thread":
                # 增量 = 饱和后的位姿误差，尺度见 _nut_step_limit（Factory action scale）。
                max_pos_step, max_rot_step = self._nut_step_limit()
                if primary == "rot":
                    rot_w = max(rot_w, 1.4)
                    alpha = max(alpha, 0.55)
                elif pos_err > 0.08:
                    # 已经朝下之后，远距离只轻轻保持顶端，避免腕把指缝带离螺母。
                    rot_w = 0.45 if self.robot == "piper" else 0.0
                    alpha = max(alpha, 0.7)
                elif pos_err > 0.03:
                    alpha = max(alpha, 0.62)
            elif self.task == "soft_lift" and pos_err > 0.05:
                # 远距先别拧腕，否则 OpenArm 侧夹解不出指缝目标。
                rot_w = 0.0
                alpha = max(alpha, 0.7)
                max_pos_step, max_rot_step = 0.035, 0.12
            elif pos_err > 0.04:
                alpha = max(alpha, 0.65)
                max_pos_step, max_rot_step = 0.03, 0.22 if primary == "rot" else 0.16
            else:
                max_pos_step, max_rot_step = 0.015, 0.20 if primary == "rot" else 0.16

        prev_p, prev_q = self._filt[side]
        jaw_f = (1.0 - alpha) * prev_p + alpha * jaw_w
        quat_f = quat_slerp(prev_q, quat_des, alpha)
        self._filt[side] = (jaw_f.detach(), quat_f.detach())

        if side == "left":
            self._left_err = pos_err
        else:
            self._right_err = pos_err
        self._err_rot[side] = rot_err
        self._jaw_now[side] = jaw_pos.detach().clone()
        spin = self._spin_at_hover() if coupled else False
        if (
            spin
            and rot_err < 0.45
            and tip_err < 0.40
            and pos_err < 0.035
        ):
            # 这一步仍停在悬停点。下一拍才把目标改到抓取点往下降。
            self._descend_aligned = True
        elif (
            coupled
            and orient == "box"
            and self.phase == "descend"
            and self.robot != "piper"
            and rot_err < 0.35
            and tip_err < 0.15
        ):
            self._descend_aligned = True

        ids = self._arm_ids(side)
        q = robot.data.joint_pos[0, ids].clone()
        try:
            ee_idx = _body_index(robot, self._ee_name(side))
            jac_ee = extract_ee_jacobian_6d(robot, ee_idx, ids)
            jac = point_jacobian_6d(jac_ee, jaw_pos - ee_pos)
            err6 = pose_task_error(
                jaw_pos,
                ee_quat,
                jaw_f,
                quat_f,
                pos_weight=pos_w,
                rot_weight=rot_w,
                max_pos_step=max_pos_step,
                max_rot_step=max_rot_step,
            )
            if coupled and spin:
                # 位置优先，姿态只走不移动指缝的零空间，避免转腕时把悬停高度让掉。
                dq = prioritized_pose_dq(jac, err6[:3], err6[3:], primary="pos", max_dq=0.10)
                q = q + dq
                if side == self._pick_side and (self.t == 4 or self.t % 40 == 0):
                    gap = jaw_w - jaw_pos
                    print(
                        f"[coupled] t={self.t} {self.phase}/spin "
                        f"pos={pos_err:.3f} rot={rot_err:.3f} tip={tip_err:.3f} "
                        f"d=({float(gap[0]):+.3f},{float(gap[1]):+.3f},{float(gap[2]):+.3f}) "
                        f"|dq|={float(dq.norm()):.3f}",
                        flush=True,
                    )
            elif coupled:
                if orient == "tilt":
                    dr = self._tip_down_error(ee_quat) * rot_w
                    dr_n = torch.norm(dr)
                    if float(dr_n) > max_rot_step:
                        dr = dr * (max_rot_step / dr_n)
                    err6 = torch.cat([err6[:3], dr], dim=-1)
                elif orient == "free":
                    err6 = err6[:3]
                if orient == "free":
                    # 抬起不追姿态：平动交给大臂，避免腕关节用指缝偏移去“平移”。
                    jac_use = jac[:3]
                else:
                    jac_use = jac
                scale = torch.tensor(self._coupled_scales(orient), device=jac.device, dtype=jac.dtype)
                null_q = None
                null_gain = 0.0
                if orient == "free" and self.phase == "lift":
                    # 只在抬起时记下关节角。接近也只追位置，不能把这份快照提前占掉。
                    if side not in self._lift_q:
                        self._lift_q[side] = q.detach().clone()
                    null_q = self._lift_q[side] - q
                    null_gain = 0.35
                elif (
                    self.robot == "openarm"
                    and side in self._q_home
                    and q.numel() == scale.numel()
                ):
                    # 7 轴才有多余的 1 维：上臂滚转几乎不平移指缝，收回开局角。
                    # Piper 满 6 维没有这维，不再把 joint4 拉回开局角。
                    null_q = torch.zeros_like(q)
                    null_q[2] = self._q_home[side][2] - q[2]
                    null_gain = 0.35
                max_dq = 0.10 if self.robot == "piper" else 0.12
                dq = weighted_pose_dq(
                    jac_use,
                    err6,
                    scale,
                    max_dq=max_dq,
                    null_q_err=null_q,
                    null_gain=null_gain,
                    norm_clamp=self.robot == "piper",
                )
                if self.robot == "piper" and hasattr(robot.data, "soft_joint_pos_limits"):
                    lo = robot.data.soft_joint_pos_limits[0, ids, 0]
                    hi = robot.data.soft_joint_pos_limits[0, ids, 1]
                    blocked = ((q <= lo + 0.02) & (dq < 0)) | ((q >= hi - 0.02) & (dq > 0))
                    if bool(blocked.any()):
                        # 已顶到限位的关节不再参与，避免腕走不动时肘去补姿态、指缝离开路点。
                        scale = scale.clone()
                        scale[blocked] = 0.0
                        dq = weighted_pose_dq(
                            jac_use,
                            err6,
                            scale,
                            max_dq=max_dq,
                            null_q_err=null_q,
                            null_gain=null_gain,
                            norm_clamp=True,
                        )
                        dq = dq.clone()
                        dq[blocked] = 0.0
                q = q + dq
                if side == self._pick_side and (self.t == 4 or self.t % 40 == 0):
                    gap = jaw_w - jaw_pos
                    print(
                        f"[coupled] t={self.t} {self.phase}/{orient} "
                        f"pos={pos_err:.3f} rot={rot_err:.3f} tip={tip_err:.3f} "
                        f"d=({float(gap[0]):+.3f},{float(gap[1]):+.3f},{float(gap[2]):+.3f}) "
                        f"|dq|={float(dq.norm()):.3f}",
                        flush=True,
                    )
            else:
                max_dq = 0.10 if self.task == "nut_thread" else 0.16
                dq = prioritized_pose_dq(jac, err6[:3], err6[3:], primary=primary, max_dq=max_dq)
                q = q + dq
                if self.task == "nut_thread" and side == self._pick_side and self.t % 30 == 0:
                    gap = jaw_w - jaw_pos
                    print(
                        f"[nut-servo] t={self.t} {self.phase} pri={primary} "
                        f"pos={pos_err:.3f} rot={rot_err:.3f} tip={tip_err:.3f} "
                        f"d=({float(gap[0]):+.3f},{float(gap[1]):+.3f},{float(gap[2]):+.3f}) "
                        f"|dq|={float(dq.norm()):.3f}",
                        flush=True,
                    )
        except Exception as exc:
            if coupled and not getattr(self, "_servo_err_logged", False):
                self._servo_err_logged = True
                print(f"[servo-err] t={self.t} {type(exc).__name__}: {exc}", flush=True)
        if hasattr(robot.data, "soft_joint_pos_limits"):
            lo = robot.data.soft_joint_pos_limits[0, ids, 0]
            hi = robot.data.soft_joint_pos_limits[0, ids, 1]
            q = torch.clamp(q, lo, hi)
        self._q_cmd[side] = q

    def _build_action(self, robot) -> torch.Tensor:
        default = robot.data.default_joint_pos[0]
        a_l = (self._q_cmd["left"] - default[self.left_ids]) / _ARM_SCALE
        a_r = (self._q_cmd["right"] - default[self.right_ids]) / _ARM_SCALE
        g_l = torch.tensor([-1.0 if self._close_left else 1.0], device=robot.device)
        g_r = torch.tensor([-1.0 if self._close_right else 1.0], device=robot.device)
        return torch.cat([a_l, a_r, g_l, g_r]).unsqueeze(0)

    # ----------------------------------------------------------------- phases

    def _min_steps(self, name: str) -> int:
        if self._wrist_track:
            return {
                "approach_xy": 80,
                "descend": 28,
                "grasp": 12,
                "lift": 36,
                "place_xy": 24,
                "lower": 28,
                "release": 16,
            }.get(name, 10**9)
        return {
            "approach_xy": 12,
            "descend": 10,
            "grasp": 16,
            "lift": 12,
            "place_xy": 10,
            "lower": 10,
            "hold": 8,
            "align": 12,
            "seat": 36,
            "press": 36,
        }.get(name, 10**9)

    def _tracking_ok(self, pos_tol: float, rot_tol: float) -> bool:
        for side in self._active():
            err = self._left_err if side == "left" else self._right_err
            if err > pos_tol or self._err_rot[side] > rot_tol:
                return False
        return True

    def _tips_down(self, limit: float) -> bool:
        return all(self._tip_err[s] < limit for s in self._active())

    def _phase_satisfied(self, name: str) -> bool:
        if self._wrist_track:
            if name == "grasp":
                return self._grasp_latched
            if name in ("approach_xy", "descend", "lift", "place_xy", "lower", "release"):
                return self._piper_box_at_goal()
            return False
        if self.task == "nut_thread":
            return self._nut_phase_ok(name)
        if name in ("grasp", "align"):
            return self._grasp_latched
        if name == "press":
            return self._nut_threaded()
        if self._coupled_pose():
            if name == "approach_xy":
                if self.robot == "piper":
                    return self._pos_ok(0.03)
                return self._tips_down(0.12) and self._pos_ok(0.03)
            if name == "descend":
                # 开口沿短边之后，指缝要落到抓取点，而不是还停在转腕用的接近高度。
                # Piper 尖轴允许 0.40 rad，否则悬停转腕停在这个误差上进不了抓取。
                tip_limit = 0.40 if self.robot == "piper" else 0.12
                rot_limit = 0.45 if self.robot == "piper" else 0.40
                return (
                    self._descend_aligned
                    and self._near_named_wp("grasp", 0.03)
                    and self._tips_down(tip_limit)
                    and all(self._err_rot[s] < rot_limit for s in self._active())
                )
            if name == "lift":
                return self._pos_ok(0.035)
            if name == "place_xy":
                return self._pos_ok(0.04)
            if name in ("place_xy", "lower"):
                return self._tips_down(0.20) and self._pos_ok(0.04)
        if name == "approach_xy" and self.task == "pick_place" and not self.dual_side:
            # 尖轴与世界 −Z 的夹角 < 0.12 rad（约 7°）才算顶抓到位
            return self._tips_down(0.12) and self._tracking_ok(0.03, 0.55)
        if name == "approach_xy":
            return self._tracking_ok(0.025, 0.28)
        if name in ("descend", "lift", "place_xy", "lower", "hold"):
            return self._tracking_ok(0.03, 0.40)
        return False

    def _hold_until_done(self, name: str) -> bool:
        """顶抓抓放：这些阶段没完成就不要靠超时切走。"""
        if self._wrist_track:
            if name == "grasp":
                return not self._grasp_latched
            if name in ("approach_xy", "descend", "lift", "place_xy", "lower"):
                return not self._piper_box_at_goal()
            return False
        if self.task == "nut_thread":
            if name in ("approach_xy", "descend", "grasp", "lift", "align", "seat"):
                return not self._nut_phase_ok(name)
            return False
        if self.task == "soft_lift":
            # 接近/下降到位；grasp 闩锁后再轻压若干帧再抬，避免一合爪就抽离。
            if name in ("approach_xy", "descend"):
                return not self._tracking_ok(0.04, 1.5)
            if name == "grasp":
                return not (self._grasp_latched and self._soft_squeeze_t >= 18)
            if name == "lift":
                pos = self._object_pos()
                # 略高于成功线再切 hold，避免柔顺跟随回落擦线失败。
                high = pos is not None and float(pos[2]) > 0.32
                return not (self._grasp_latched and high)
            return False
        if self.task != "pick_place" or self.dual_side:
            return False
        if self._coupled_pose():
            if name in ("approach_xy", "descend", "lift", "place_xy", "lower"):
                return not self._phase_satisfied(name)
            if name == "grasp":
                return not self._grasp_latched
            return False
        if name == "approach_xy":
            return not self._phase_satisfied(name)
        if name == "grasp":
            return not self._grasp_latched
        if name == "lower":
            return not self._tracking_ok(0.04, 0.55)
        return False

    def _on_enter(self, name: str) -> None:
        if name == "approach_xy" and not self._frozen_locked:
            self._capture_frozen()
            self._frozen_locked = True
        self._box_sub = 0
        if name == "descend":
            self._descend_aligned = False
        if name == "press":
            pos = self._object_pos()
            self._press_z0 = float(pos[2]) if pos is not None else self._init_z
        if name == "approach_xy" and self.task == "nut_thread" and self.robot == "openarm":
            # 合爪之前先关掉螺母碰撞，指腹碰到对边时不会把螺母从托台上弹走。
            self._silence_nut_contacts()
        if name == "seat" and self.task == "nut_thread" and self.robot == "piper":
            # 抬起和对准留下的关节 2/3 积分会把落座终点压过螺栓尖端，修正时螺母再被抬回去。
            self._nut_q2_bias = 0.0
            self._nut_q3_bias = 0.0
            self._seat_q2_hold = None
        if name == "seat" and self.task == "nut_thread" and self.robot == "openarm":
            self._oa_q2 = 0.0
            self._oa_q4 = 0.0
            self._oa_q7 = 0.0

    def _maybe_advance(self) -> None:
        if self._sched_i >= len(self.schedule) - 1:
            return
        name, dur = self.schedule[self._sched_i]
        elapsed = self.t - self._phase_t0
        early = elapsed >= self._min_steps(name) and self._phase_satisfied(name)
        if self._hold_until_done(name):
            long = name == "approach_xy" or (
                self._coupled_pose() and name in ("descend", "lift", "place_xy", "lower")
            ) or (self.task == "nut_thread" and name in ("descend", "align", "seat"))
            cap = dur * (3 if long else 2)
            if elapsed < cap:
                return
        elif elapsed < dur and not early:
            return
        self._sched_i += 1
        self.phase = self.schedule[self._sched_i][0]
        self._phase_t0 = self.t
        self._on_enter(self.phase)
        if self._coupled_pose() or self.task == "nut_thread":
            print(
                f"[phase] t={self.t} -> {self.phase} "
                f"err={self._left_err if self._pick_side == 'left' else self._right_err:.3f} "
                f"rot={self._err_rot.get(self._pick_side, 0.0):.3f} "
                f"tip={self._tip_err.get(self._pick_side, 0.0):.3f} "
                f"latched={self._grasp_latched}",
                flush=True,
            )

    def _jaw_near(self, robot, side: str) -> bool:
        pos = self._object_pos()
        if pos is None:
            return False
        return float(torch.norm(self._jaw_pos(robot, side) - pos)) < float(self.spec.grasp_radius)

    def _all_near(self, robot) -> bool:
        return all(self._jaw_near(robot, side) for side in self._active())

    def _hands_on_box(self, robot) -> bool:
        """夹住之后：两腕还差不多同高，箱子还在两腕中间。"""
        pos = self._object_pos()
        if pos is None:
            return False
        left = self._jaw_pos(robot, "left")
        right = self._jaw_pos(robot, "right")
        if abs(float(left[2] - right[2])) > 0.08:
            return False
        mid = 0.5 * (left + right)
        return float(torch.norm(mid - pos)) < 0.08

    def _all_oriented(self, robot) -> bool:
        yaw = self._nut_yaw_now()
        for side in self._active():
            quat = self._ee_pose(robot, side)[1]
            err = float(torch.norm(quat_error_axis_angle(quat, self._grasp_quat(side, yaw))))
            if err > 0.65:
                return False
        return True

    def _supported(self) -> bool:
        pos = self._object_pos()
        if pos is None:
            return False
        return float(pos[2]) < self._init_z + 0.035

    def _ready_to_let_go(self) -> bool:
        if self.task in ("soft_lift", "nut_thread"):
            return False
        if not self._ever_latched:
            return False
        if self.task == "pick_place":
            return self.phase in ("release", "done")
        return self.phase in ("release", "done") and self._supported()

    def _jaw_at_goal(self, robot, tol: float) -> bool:
        for side in self._active():
            goal = self._jaw_goal(side)
            if goal is None:
                return False
            if float(torch.norm(self._jaw_pos(robot, side) - goal)) > tol:
                return False
        return True

    def _want_close(self, robot) -> bool:
        if self._ready_to_let_go():
            return False
        if self._grasp_latched:
            return True
        if self.task == "nut_thread":
            # 指缝到螺母中心、尖轴朝下才合爪。对准和旋入在闩锁之后保持闭合。
            if self.phase != "grasp":
                return False
            tip_lim = 0.30 if self.robot == "piper" else 0.35
            if self.robot == "piper":
                goal = self._jaw_goal(self._pick_side)
                if goal is None:
                    return False
                jaw = self._jaw_pos(robot, self._pick_side)
                return float(torch.norm(jaw - goal)) < 0.01 and self._tips_down(tip_lim)
            if self.robot == "openarm":
                goal = self._nut_contact_target("grasp")
                if goal is None:
                    return False
                tcp = self._nut_tcp(robot)
                return float(torch.norm(tcp - goal)) < 0.012 and self._tips_down(tip_lim)
            pos = self._object_pos()
            if pos is None:
                return False
            jaw = self._jaw_pos(robot, self._pick_side)
            return float(torch.norm(jaw - pos)) < 0.016 and self._tips_down(tip_lim)
        if self._wrist_track:
            # 腕侧面贴上箱子再合爪，不要求指尖朝向。
            if self.phase not in ("grasp", "lift", "place_xy", "lower"):
                return False
            return self._all_near(robot)
        if self.task == "soft_lift":
            # 可变形袋侧抓：姿态噪声大；指缝贴路点或到袋心即可合爪。
            if self.phase not in ("grasp", "lift", "hold"):
                return False
            return self._all_near(robot) or self._jaw_at_goal(robot, 0.06)
        if self.phase not in ("grasp", "align", "press", "lift", "hold"):
            return False
        if self.task == "pick_place" and not self.dual_side and self.phase == "grasp":
            # 指缝在盒顶抓取点、尖轴朝下、开口沿短边后再合爪。
            return self._jaw_at_goal(robot, 0.04) and self._box_grasp_ready(robot)
        return self._all_near(robot) and self._all_oriented(robot)

    def _set_grippers(self, robot) -> None:
        close = self._want_close(robot)
        if self.dual_side:
            self._close_left = close
            self._close_right = close
        else:
            self._close_left = close and self._pick_side == "left"
            self._close_right = close and self._pick_side == "right"

    def _holding_cmd(self) -> bool:
        if self.dual_side:
            return self._close_left and self._close_right
        return self._close_left if self._pick_side == "left" else self._close_right

    def _piper_press_u(self) -> float:
        if self.phase == "done":
            return 1.0
        if self.phase != "press":
            return 0.0
        return min(1.0, max(0.0, (self.t - self._phase_t0) / float(max(1, self._dur("press")))))

    def _servo_piper_nut(self, robot) -> None:
        """关节路点把指尖保持朝下。

        seat 停在螺栓顶端。press 先把指尖和螺母套上螺杆，再转关节 6，
        同时让指尖带着螺母沿螺纹下降。
        """
        dtype = as_torch(robot.data.joint_pos).dtype
        device = robot.device
        pressing = self.phase in ("press", "done")
        base_name = "seat" if pressing else (self.phase if self.phase in _PIPER_NUT_ARM else "done")
        nominal = self._nut_nominal(base_name, device, dtype)
        if pressing:
            _engage, screw = self._piper_press_split()
            seat_j6 = _PIPER_NUT_ARM["seat"][5]
            press_j6 = _PIPER_NUT_ARM["press"][5]
            nominal[5] = seat_j6 + (press_j6 - seat_j6) * screw
        key = "press" if pressing else base_name
        actual = robot.data.joint_pos[0, self.left_ids]
        if self._nut_arm_from is None or self._nut_arm_key != key:
            # 插值在未加高度修正的关节空间里走，避免换阶段时把修正量再加一遍。
            self._nut_arm_from = actual.detach().clone()
            self._nut_arm_from[1] = self._nut_arm_from[1] - self._nut_q2_bias
            self._nut_arm_from[2] = self._nut_arm_from[2] - self._nut_q3_bias
            self._nut_arm_key = key
            self._nut_arm_alpha = 0.0
        cmd_now = self._nut_arm_from + self._nut_arm_alpha * (nominal - self._nut_arm_from)
        # 关节 6 只转腕，不拿它卡住整段下降。
        if float(torch.max(torch.abs(cmd_now[:5] - actual[:5]))) < 0.30:
            step = 0.02 if pressing else 0.04
            self._nut_arm_alpha = min(1.0, self._nut_arm_alpha + step)
            cmd_now = self._nut_arm_from + self._nut_arm_alpha * (nominal - self._nut_arm_from)
        jaw = self._jaw_pos(robot, "left")
        goal = self._jaw_goal("left")
        # 路点把指根送到目标附近之后，再用关节 2 把指尖修到螺母上。大范围移动时不积分，避免卷进多余的下降。
        near = torch.abs(actual[:5] - nominal[:5])
        near[1] = 0.0
        near[2] = 0.0
        if goal is not None and float(torch.max(near)) < 0.12:
            ez = float(jaw[2]) - float(goal[2])
            ex = float(jaw[0]) - float(goal[0])
            dq2 = max(-0.006, min(0.006, ez / 0.36))
            # 关节 2 下降时会把指缝沿 X 带偏，关节 3 把螺母拉回螺栓轴。
            dq3 = max(-0.006, min(0.006, (ex + 0.08 * dq2) / 0.19))
            self._nut_q2_bias = max(-0.08, min(0.12, self._nut_q2_bias + dq2))
            self._nut_q3_bias = max(-0.10, min(0.10, self._nut_q3_bias + dq3))
        cmd_now = cmd_now.clone()
        cmd_now[1] = cmd_now[1] + self._nut_q2_bias
        cmd_now[2] = cmd_now[2] + self._nut_q3_bias
        if self.phase == "seat" and goal is not None:
            ez_seat = float(jaw[2]) - float(goal[2])
            # 只在落座窗口（±4 mm，与 _nut_at_seat 相同）内锁关节 2。
            # 冲过目标就放开，让上面的高度修正抬回来。锁在窗口外时修正被盖掉，只能干等到 3 倍超时。
            if self._seat_q2_hold is not None and abs(ez_seat) > 0.004:
                self._seat_q2_hold = None
            elif self._seat_q2_hold is None and abs(ez_seat) <= 0.004:
                self._seat_q2_hold = float(actual[1])
        if self.phase == "seat" and self._seat_q2_hold is not None:
            base_q2 = self._nut_arm_from[1] + self._nut_arm_alpha * (nominal[1] - self._nut_arm_from[1])
            self._nut_q2_bias = self._seat_q2_hold - float(base_q2)
            cmd_now[1] = self._seat_q2_hold
        if pressing:
            cmd_now[5] = nominal[5]
        ids = self.left_ids
        if hasattr(robot.data, "soft_joint_pos_limits"):
            lo = robot.data.soft_joint_pos_limits[0, ids, 0]
            hi = robot.data.soft_joint_pos_limits[0, ids, 1]
            cmd_now = torch.clamp(cmd_now, lo, hi)
        self._q_cmd["left"] = cmd_now
        self._left_err = float(torch.norm(jaw - goal)) if goal is not None else 1.0
        self._jaw_now["left"] = jaw.detach().clone()
        ee_quat = self._ee_pose(robot, "left")[1]
        z_w = quat_apply(ee_quat, ee_quat.new_tensor([0.0, 0.0, 1.0]))
        self._tip_err["left"] = math.acos(float(torch.clamp(-z_w[2], -1.0, 1.0)))
        des = self._grasp_quat("left", self._nut_yaw)
        self._err_rot["left"] = float(torch.norm(quat_error_axis_angle(ee_quat, des)))

    def _oa_along(self, knots: tuple, u: float, device, dtype) -> torch.Tensor:
        u = min(1.0, max(0.0, u))
        segments = max(1, len(knots) - 1)
        x = u * segments
        i = min(segments - 1, int(x))
        span = knots[i + 1] if i + 1 < len(knots) else knots[-1]
        a = torch.tensor(knots[i], device=device, dtype=dtype)
        b = torch.tensor(span, device=device, dtype=dtype)
        return a + (x - i) * (b - a)

    def _servo_openarm_nut(self, robot) -> None:
        """右臂沿关节路点走。到位后才慢慢修指腹，避免边走边积分把手臂晃起来。"""
        dtype = as_torch(robot.data.joint_pos).dtype
        device = robot.device
        side = "right"
        pressing = self.phase in ("press", "done")
        if pressing:
            engage, screw = self._piper_press_split()
            if screw <= 0.0 and self.phase != "done":
                nominal = self._oa_along(_OPENARM_PRESS_CHAIN[: _OPENARM_PRESS_DOWN + 1], engage, device, dtype)
                key = "engage"
            else:
                nominal = self._oa_along(_OPENARM_PRESS_CHAIN[_OPENARM_PRESS_DOWN :], screw, device, dtype)
                key = "screw"
        else:
            name = self.phase if self.phase in OPENARM_NUT_ARM else "descend"
            if self.phase == "grasp":
                name = "descend"
            nominal = self._nut_nominal(name, device, dtype)
            key = name
        ids = self.right_ids
        actual = robot.data.joint_pos[0, ids]
        if self._nut_arm_from is None or self._nut_arm_key != key:
            self._nut_arm_from = actual.detach().clone()
            self._oa_q2 = 0.0
            self._oa_q4 = 0.0
            self._oa_q7 = 0.0
            self._nut_arm_key = key
            self._nut_arm_alpha = 0.0
        if pressing:
            # 旋入目标本身随时间走，不再用一套追赶插值，避免追上去之后再抖。
            cmd_now = nominal
        else:
            cmd_now = self._nut_arm_from + self._nut_arm_alpha * (nominal - self._nut_arm_from)
            caught = (cmd_now - actual).abs()
            caught[5] = 0.0
            if float(torch.max(caught)) < 0.22:
                self._nut_arm_alpha = min(1.0, self._nut_arm_alpha + 0.014)
                cmd_now = self._nut_arm_from + self._nut_arm_alpha * (nominal - self._nut_arm_from)
        tcp = self._nut_tcp(robot)
        goal = self._nut_contact_target(self.phase)
        # 路点还没走到就不要积分修正。旋入链本身就在轴上，再积分会把手腕带偏。
        if goal is not None and not pressing and self._nut_arm_alpha > 0.92:
            ex = float(tcp[0] - goal[0])
            ey = float(tcp[1] - goal[1])
            ez = float(tcp[2] - goal[2])
            if abs(ez) > 0.005:
                step = max(-0.003, min(0.003, -ez / 0.16))
                self._oa_q4 = max(-0.18, min(0.18, self._oa_q4 + step))
            if abs(ey) > 0.005:
                step = max(-0.002, min(0.002, ey / 0.50))
                self._oa_q2 = max(-0.08, min(0.08, self._oa_q2 + step))
            if abs(ex) > 0.005:
                step = max(-0.002, min(0.002, -ex / 0.17))
                self._oa_q7 = max(-0.10, min(0.10, self._oa_q7 + step))
        # 抓取只允许停在托台上方。指腹低于目标时把关节 4 抬回去。
        if goal is not None and self.phase in ("descend", "grasp"):
            ez = float(tcp[2] - goal[2])
            if ez < -0.001:
                self._oa_q4 = max(self._oa_q4, min(0.10, -ez / 0.16))
        cmd_now = cmd_now.clone()
        cmd_now[1] = cmd_now[1] + self._oa_q2
        cmd_now[3] = cmd_now[3] + self._oa_q4
        cmd_now[6] = cmd_now[6] + self._oa_q7
        if self._oa_cmd is not None and self._oa_cmd.shape == cmd_now.shape:
            delta = (cmd_now - self._oa_cmd).clamp(-0.02, 0.02)
            cmd_now = self._oa_cmd + delta
        if hasattr(robot.data, "soft_joint_pos_limits"):
            lo = robot.data.soft_joint_pos_limits[0, ids, 0]
            hi = robot.data.soft_joint_pos_limits[0, ids, 1]
            cmd_now = torch.clamp(cmd_now, lo, hi)
        self._oa_cmd = cmd_now.detach().clone()
        self._q_cmd[side] = cmd_now
        self._right_err = float(torch.norm(tcp - goal)) if goal is not None else 1.0
        self._jaw_now[side] = tcp.detach().clone()
        ee_quat = self._ee_pose(robot, side)[1]
        z_w = quat_apply(ee_quat, ee_quat.new_tensor([0.0, 0.0, 1.0]))
        self._tip_err[side] = math.acos(float(torch.clamp(-z_w[2], -1.0, 1.0)))
        des = self._grasp_quat(side, self._nut_yaw)
        self._err_rot[side] = float(torch.norm(quat_error_axis_angle(ee_quat, des)))

    def act(self) -> torch.Tensor:
        self._maybe_advance()
        robot = self.env.scene["robot"]
        self._nut_yaw = self._nut_yaw_now()
        self._set_grippers(robot)
        for side in ("left", "right"):
            self._q_cmd[side] = self._q_home[side]
        # plan 只保持初始关节，让物体落稳后再锁抓取姿态
        if self.phase != "plan" and self._wrist_track:
            if self.robot == "openarm":
                self._servo_openarm_box(robot)
            else:
                self._servo_piper_box(robot)
        elif self.phase != "plan" and self.task == "nut_thread" and self.robot == "piper":
            # 6 轴从侧向姿态收不到竖直朝下，改走预先对齐指尖的关节路点。
            self._servo_piper_nut(robot)
        elif self.phase != "plan" and self.task == "nut_thread" and self.robot == "openarm":
            self._servo_openarm_nut(robot)
        elif self.phase != "plan":
            yaw = self._nut_yaw
            for side in self._active():
                jaw = self._jaw_goal(side)
                if jaw is None:
                    continue
                self._servo_side(robot, side, jaw, self._grasp_quat(side, yaw))
        if self.task == "nut_thread" and (self.t <= 2 or self.t % 40 == 0):
            pos = self._object_pos()
            tip = self._bolt_tip()
            side = self._pick_side

            def _fmt(p: torch.Tensor | None) -> str:
                if p is None:
                    return "none"
                return f"({float(p[0]):+.3f},{float(p[1]):+.3f},{float(p[2]):+.3f})"

            err = self._left_err if side == "left" else self._right_err
            print(
                f"[nut] t={self.t} {self.phase} yaw={self._nut_yaw:.2f} "
                f"latched={self._grasp_latched} close={self._holding_cmd()} "
                f"err={err:.3f} rot={self._err_rot.get(side, 0.0):.3f} "
                f"tip={self._tip_err.get(side, 0.0):.3f} nut={_fmt(pos)} bolt={_fmt(tip)}",
                flush=True,
            )
        self.t += 1
        return self._build_action(robot)

    def _piper_box_at_goal(self) -> bool:
        goals = openarm_phase_goals(self.phase) if self.robot == "openarm" else phase_goals(self.phase)
        if self._box_sub < len(goals) - 1:
            return False
        # 关节 6 只转腕侧面。差半弧度以内就继续，避免转腕误差把整段卡住。
        q6_ok = all(self._err_rot[s] < 0.8 for s in ("left", "right"))
        return self._left_err < 0.08 and self._right_err < 0.08 and q6_ok

    def _servo_piper_box(self, robot) -> None:
        """两臂共用插值。一边没跟上时，另一边停在同一进度，避免单臂先落。"""
        goals = phase_goals(self.phase)
        self._box_sub = min(self._box_sub, len(goals) - 1)
        goal = goals[self._box_sub]
        origin = self.env.scene.env_origins[0]
        key = (self.phase, self._box_sub)
        if self._box_key != key:
            self._box_from = {}
            for side in ("left", "right"):
                # 从上一次实际关节接着走。命令和手臂差一截时，不要卡在旧命令上。
                self._box_from[side] = robot.data.joint_pos[0, self._arm_ids(side)].detach().clone()
            self._box_alpha = 0.0
            self._box_key = key
            delta = self._object_shift()
            self._box_arm = {}
            wrists = {}
            for side in ("left", "right"):
                arm = piper_box_shifted(self.phase, goal, side, delta)
                arm = arm.to(device=origin.device, dtype=origin.dtype)
                self._box_arm[side] = arm
                q = torch.cat([arm, arm.new_zeros(1)])
                wrists[side] = fk_wrist(q, side, origin)[0]
            mid = 0.5 * (wrists["left"] + wrists["right"])
            self._box_q6 = {}
            for side in ("left", "right"):
                self._box_q6[side] = solve_joint6(
                    self._box_arm[side], side, mid, float(self._box_from[side][5]), origin
                )
        targets = {}
        for side in ("left", "right"):
            arm = self._box_arm[side]
            targets[side] = torch.cat([arm, arm.new_tensor([self._box_q6[side]])])

        def _command(alpha: float) -> dict[str, torch.Tensor]:
            out = {}
            for side in ("left", "right"):
                start = self._box_from[side].to(device=origin.device, dtype=origin.dtype)
                q = start + alpha * (targets[side] - start)
                ids = self._arm_ids(side)
                if hasattr(robot.data, "soft_joint_pos_limits"):
                    lo = robot.data.soft_joint_pos_limits[0, ids, 0]
                    hi = robot.data.soft_joint_pos_limits[0, ids, 1]
                    q = torch.clamp(q, lo, hi)
                out[side] = q
            return out

        cmd = _command(self._box_alpha)
        tracking = []
        for side in ("left", "right"):
            actual = robot.data.joint_pos[0, self._arm_ids(side)]
            # 只看带动腕部的关节。关节 6 转腕，误差大也不该把整段搬运停住。
            tracking.append(float(torch.max(torch.abs(cmd[side][:5] - actual[:5]))))
        if max(tracking) < 0.30:
            self._box_alpha = min(1.0, self._box_alpha + 0.035)
            cmd = _command(self._box_alpha)
        joint_err = {}
        for side in ("left", "right"):
            self._q_cmd[side] = cmd[side]
            self._box_hold[side] = cmd[side].detach().clone()
            actual = robot.data.joint_pos[0, self._arm_ids(side)]
            err = float(torch.max(torch.abs(targets[side][:5] - actual[:5])))
            joint_err[side] = err
            wrist = self._ee_pose(robot, side)[0]
            if side == "left":
                self._left_err = err
            else:
                self._right_err = err
            self._err_rot[side] = abs(float(actual[5]) - self._box_q6[side])
            self._jaw_now[side] = wrist.detach().clone()
        if (
            self._box_alpha >= 1.0
            and max(joint_err.values()) < 0.08
            and self._box_sub < len(goals) - 1
        ):
            self._box_sub += 1
            self._left_err = 1.0
            self._right_err = 1.0
        if self.t % 30 == 0:
            ql = robot.data.joint_pos[0, self.left_ids]
            qr = robot.data.joint_pos[0, self.right_ids]
            wl = self._ee_pose(robot, "left")[0] - origin
            wr = self._ee_pose(robot, "right")[0] - origin
            box = self._object_pos()
            if box is None:
                box = origin
            local = box - origin
            print(
                f"[piper-box] t={self.t} {self.phase}/{self._box_sub} "
                f"qL=({float(ql[0]):+.2f},{float(ql[1]):+.2f},{float(ql[2]):+.2f},"
                f"{float(ql[4]):+.2f},{float(ql[5]):+.2f}) "
                f"qR=({float(qr[0]):+.2f},{float(qr[1]):+.2f},{float(qr[2]):+.2f},"
                f"{float(qr[4]):+.2f},{float(qr[5]):+.2f}) "
                f"errL={self._left_err:.3f} errR={self._right_err:.3f} a={self._box_alpha:.2f} "
                f"wL=({float(wl[0]):+.3f},{float(wl[1]):+.3f},{float(wl[2]):+.3f}) "
                f"wR=({float(wr[0]):+.3f},{float(wr[1]):+.3f},{float(wr[2]):+.3f}) "
                f"box=({float(local[0]):+.3f},{float(local[1]):+.3f},{float(local[2]):+.3f}) "
                f"close={self._close_left}",
                flush=True,
            )

    def _servo_openarm_box(self, robot) -> None:
        """两臂共用插值。右臂是左臂的镜像，一边没跟上时另一边停在同一进度。"""
        goals = openarm_phase_goals(self.phase)
        self._box_sub = min(self._box_sub, len(goals) - 1)
        goal = goals[self._box_sub]
        origin = self.env.scene.env_origins[0]
        key = (self.phase, self._box_sub)
        if self._box_key != key:
            self._box_from = {}
            for side in ("left", "right"):
                self._box_from[side] = robot.data.joint_pos[0, self._arm_ids(side)].detach().clone()
            self._box_alpha = 0.0
            self._box_key = key
            delta = self._object_shift()
            self._box_arm = {}
            for side in ("left", "right"):
                arm = openarm_box_shifted(self.phase, goal, side, delta)
                self._box_arm[side] = arm.to(device=origin.device, dtype=origin.dtype)
        targets = {}
        for side in ("left", "right"):
            targets[side] = self._box_arm[side]

        def _command(alpha: float) -> dict[str, torch.Tensor]:
            out = {}
            for side in ("left", "right"):
                start = self._box_from[side].to(device=origin.device, dtype=origin.dtype)
                q = start + alpha * (targets[side] - start)
                ids = self._arm_ids(side)
                if hasattr(robot.data, "soft_joint_pos_limits"):
                    lo = robot.data.soft_joint_pos_limits[0, ids, 0]
                    hi = robot.data.soft_joint_pos_limits[0, ids, 1]
                    q = torch.clamp(q, lo, hi)
                out[side] = q
            return out

        cmd = _command(self._box_alpha)
        tracking = []
        for side in ("left", "right"):
            actual = robot.data.joint_pos[0, self._arm_ids(side)]
            # 关节 7 只调指尖朝向，不拿它卡住整段搬运。
            tracking.append(float(torch.max(torch.abs(cmd[side][:6] - actual[:6]))))
        if max(tracking) < 0.35:
            self._box_alpha = min(1.0, self._box_alpha + 0.035)
            cmd = _command(self._box_alpha)
        joint_err = {}
        for side in ("left", "right"):
            self._q_cmd[side] = cmd[side]
            self._box_hold[side] = cmd[side].detach().clone()
            actual = robot.data.joint_pos[0, self._arm_ids(side)]
            err = float(torch.max(torch.abs(targets[side][:6] - actual[:6])))
            joint_err[side] = err
            palm = self._ee_pose(robot, side)[0]
            if side == "left":
                self._left_err = err
            else:
                self._right_err = err
            self._err_rot[side] = abs(float(actual[6]) - float(targets[side][6]))
            self._jaw_now[side] = palm.detach().clone()
        if (
            self._box_alpha >= 1.0
            and max(joint_err.values()) < 0.08
            and self._box_sub < len(goals) - 1
        ):
            self._box_sub += 1
            self._left_err = 1.0
            self._right_err = 1.0
        if self.t % 30 == 0:
            ql = robot.data.joint_pos[0, self.left_ids]
            qr = robot.data.joint_pos[0, self.right_ids]
            pl = self._ee_pose(robot, "left")[0] - origin
            pr = self._ee_pose(robot, "right")[0] - origin
            box = self._object_pos()
            if box is None:
                box = origin
            local = box - origin
            print(
                f"[openarm-box] t={self.t} {self.phase}/{self._box_sub} "
                f"qL=({float(ql[0]):+.2f},{float(ql[1]):+.2f},{float(ql[3]):+.2f},{float(ql[6]):+.2f}) "
                f"qR=({float(qr[0]):+.2f},{float(qr[1]):+.2f},{float(qr[3]):+.2f},{float(qr[6]):+.2f}) "
                f"errL={self._left_err:.3f} errR={self._right_err:.3f} a={self._box_alpha:.2f} "
                f"pL=({float(pl[0]):+.3f},{float(pl[1]):+.3f},{float(pl[2]):+.3f}) "
                f"pR=({float(pr[0]):+.3f},{float(pr[1]):+.3f},{float(pr[2]):+.3f}) "
                f"box=({float(local[0]):+.3f},{float(local[1]):+.3f},{float(local[2]):+.3f}) "
                f"close={self._close_left}",
                flush=True,
            )

    # ----------------------------------------------------------------- contact

    def _latch(self, robot) -> None:
        pos = self._object_pos()
        if pos is None:
            return
        anchor = self._anchor(robot)
        self._latch_offset = (pos - anchor).detach().clone()
        side = self._active()[0]
        self._latch_ee_quat = self._ee_pose(robot, side)[1].detach().clone()
        self._latch_obj_quat = self._object_quat().detach().clone()
        self._grasp_latched = True
        self._ever_latched = True
        if self.task == "soft_lift":
            self._soft_squeeze_t = 0
            self._soft_z_off = float(self._latch_offset[2])
            self._follow_prev = pos.detach().clone()
        if self.task == "nut_thread" and self.robot in ("piper", "openarm"):
            # 合爪瞬间的偏移里带着穿模。螺母改由指尖带着走，棱边朝向保持不动。
            self._latch_offset = torch.zeros(3, device=pos.device, dtype=pos.dtype)
            delta = self._body_yaw(self._latch_obj_quat) - self._opening_yaw(robot, side)
            self._nut_spin_bias = math.atan2(math.sin(delta), math.cos(delta))
            self._silence_nut_contacts()

    def _follow_nut(self, robot) -> None:
        """螺母中心贴在指尖上，只绕竖直轴跟着开合方向转，轴始终朝上。"""
        side = self._pick_side
        jaw = self._jaw_pos(robot, side)
        # 指尖对准可见中心；写回的是 articulation 根，所以再扣掉网格中心偏移。
        if self.robot == "openarm":
            tip = self._nut_tcp(robot)
        else:
            tip = jaw - self._piper_tip_shift(jaw)
        tip = tip.clone()
        tip[2] = tip[2] - NUT_MESH_CENTER_Z
        if self.robot == "openarm":
            bolt = self._bolt_tip()
            if bolt is not None and self.phase == "align":
                # 平移到螺栓上方时，螺母不能先降进螺栓。
                floor = float(bolt[2]) + 0.028 - NUT_MESH_CENTER_Z
                if float(tip[2]) < floor:
                    tip[2] = floor
            if bolt is not None and self.phase in ("seat", "press", "done"):
                # 手已经在螺栓轴附近时，螺母 XY 锁在轴上，只沿轴向下降和转动。
                if float(torch.norm(tip[:2] - bolt[:2])) < 0.02:
                    tip[0] = bolt[0]
                    tip[1] = bolt[1]
        yaw = self._opening_yaw(robot, side) + self._nut_spin_bias
        quat = self._z_yaw_quat(yaw, jaw)
        cur = self._object_pos()
        pos = tip
        lin = None
        if cur is not None:
            delta = tip - cur
            dist = float(torch.norm(delta))
            cap = 0.018
            if dist > cap:
                pos = cur + delta * (cap / dist)
            dt = float(getattr(self.env, "step_dt", 1.0 / 30.0))
            if dt > 0.0:
                lin = ((pos - cur) / dt).clamp(-0.6, 0.6)
        self._write_root(self._get_object(), pos, quat, lin)

    def _follow_soft(self, robot) -> None:
        """软袋柔顺跟随：合爪期吸收压扁，抬升期锁定高度贴合指腹。

        - grasp：偏置向 (pos-anchor) 慢混，接触更软、减少顶开分离
        - lift/hold：横向微收、Z 偏置锁定闩锁值，避免袋心回落导致「抬起又掉」
        - 垫台刚体高度钳制；仅软袋可变形
        """
        if self._latch_offset is None:
            return
        obj = self._get_object()
        pos = self._object_pos()
        if obj is None or pos is None or not hasattr(obj.data, "nodal_pos_w"):
            return
        anchor = self._anchor(robot)
        live_off = (pos - anchor).detach()
        if self.phase == "grasp":
            # 合爪轻压：吸收压扁，保持贴合。
            blend = 0.14
            self._latch_offset = (1.0 - blend) * self._latch_offset + blend * live_off
            self._soft_z_off = float(self._latch_offset[2])
        else:
            # 抬升后不再把 Z 偏置往下混，否则袋会跟着滞后的质心掉下来。
            self._latch_offset = self._latch_offset.clone()
            self._latch_offset[0] *= 0.96
            self._latch_offset[1] *= 0.88
            self._latch_offset[2] = self._soft_z_off
        desired = anchor + self._latch_offset
        if self.phase in ("lift", "hold", "done"):
            # 高度严格跟指腹走，横向仍柔顺。
            desired = desired.clone()
            desired[2] = float(anchor[2]) + self._soft_z_off
        alpha = 0.50 if self.phase == "grasp" else 0.82
        desired = pos + alpha * (desired - pos)
        if self.phase in ("lift", "hold", "done"):
            desired = desired.clone()
            desired[2] = float(anchor[2]) + self._soft_z_off
        delta = desired - pos
        dist = float(torch.norm(delta))
        cap = 0.016 if self.phase == "grasp" else 0.024
        if dist > cap:
            desired = pos + delta * (cap / dist)
            if self.phase in ("lift", "hold", "done"):
                desired = desired.clone()
                desired[2] = float(anchor[2]) + self._soft_z_off
        nodes = obj.data.nodal_pos_w.clone()
        step = desired - pos
        nodes[0] = nodes[0] + step
        floor = float(self.env.scene.env_origins[0, 2]) + 0.18 + 0.002
        nodes[0, :, 2] = torch.clamp(nodes[0, :, 2], min=floor)
        obj.write_nodal_pos_to_sim_index(nodes)
        if hasattr(obj, "write_nodal_velocity_to_sim_index"):
            dt = float(getattr(self.env, "step_dt", 1.0 / 30.0))
            vel = torch.zeros_like(nodes)
            if dt > 1e-6:
                v = (step / dt).clamp(-0.55, 0.55)
                vel[0] = v.unsqueeze(0).expand_as(nodes[0])
            obj.write_nodal_velocity_to_sim_index(vel)
        self._follow_prev = desired.detach().clone()
        self._wrote = True

    def _follow(self, robot) -> None:
        if self.task == "nut_thread" and self.robot in ("piper", "openarm"):
            self._follow_nut(robot)
            return
        if self.task == "soft_lift":
            self._follow_soft(robot)
            return
        if self._latch_offset is None:
            return
        anchor = self._anchor(robot)
        if self.dual_side or self._latch_ee_quat is None:
            desired = anchor + self._latch_offset
            quat = self._frozen_quat if self._frozen_quat is not None else self._object_quat()
        else:
            quat_ee = self._ee_pose(robot, self._active()[0])[1]
            q_delta = quat_mul(quat_ee, quat_conjugate(self._latch_ee_quat))
            desired = anchor + quat_apply(q_delta, self._latch_offset)
            quat = quat_mul(q_delta, self._latch_obj_quat)
        lin_vel = None
        pos = desired
        if self._wrist_track:
            # 速度跟着腕中点走，避免每帧瞬移后再把速度清零，箱子和夹爪对打着抖。
            cur = self._object_pos()
            if cur is not None:
                pos = cur + 0.65 * (desired - cur)
            dt = float(getattr(self.env, "step_dt", 1.0 / 30.0))
            if self._follow_prev is not None and dt > 0.0:
                lin_vel = ((pos - self._follow_prev) / dt).clamp(-0.8, 0.8)
            self._follow_prev = pos.detach().clone()
        self._write_root(self._get_object(), pos, quat, lin_vel)

    def _track(self, pos: torch.Tensor) -> None:
        if self._prev is not None and self.phase != "plan":
            step = float(torch.norm(pos - self._prev))
            self._max_obj_step = max(self._max_obj_step, step)
        self._prev = pos.detach().clone()
        self._peak_z = max(self._peak_z, float(pos[2]))
        if self.phase == "plan" or self._frozen_pos is None or self._grasp_latched or self._released_at_goal:
            return
        if self._ever_latched:
            return
        drift = float(torch.norm(pos - self._frozen_pos))
        # 软袋合爪前允许小幅压扁；只有明显扫飞才计 precontact。
        thresh = 0.028 if self.task == "soft_lift" else 0.012
        if drift > thresh:
            self._precontact_moves += 1

    def _note_airborne(self, pos: torch.Tensor) -> None:
        if self.phase == "plan" or self._grasp_latched or self._released_at_goal:
            return
        if float(pos[2]) > self._init_z + 0.025:
            self._airborne_frames += 1

    def post_step(self) -> None:
        self._wrote = False
        self._pin_bolt()
        robot = self.env.scene["robot"]
        pos = self._object_pos()
        if pos is None:
            return
        # soft_lift：远处扫袋才回正；指腹已贴上后允许压扁，硬回正会造成「接触后分离」。
        if (
            self.task == "soft_lift"
            and not self._ever_latched
            and self._frozen_pos is not None
            and float(torch.norm(pos - self._frozen_pos)) > 0.012
            and not self._all_near(robot)
            and self.phase not in ("grasp", "lift", "hold")
        ):
            self._restore_frozen()
            pos = self._object_pos()
            if pos is None:
                return
        self._track(pos)
        if self._ready_to_let_go():
            self._grasp_latched = False
            self._released_at_goal = True
        elif self.task == "soft_lift":
            if self._grasp_latched:
                self._soft_squeeze_t += 1
                self._follow_soft(robot)
            elif self._holding_cmd() and (
                self._all_near(robot) or (self.phase == "grasp" and self._jaw_at_goal(robot, 0.06))
            ):
                self._latch(robot)
                self._soft_squeeze_t = 1
                self._follow_soft(robot)
        elif self.task == "nut_thread":
            if self._grasp_latched:
                self._follow(robot)
            elif self._nut_ready_to_latch(robot):
                self._latch(robot)
                self._follow(robot)
        elif self._grasp_latched and self._wrist_track and not self._hands_on_box(robot):
            # 两腕已经分开就松开跟随，否则箱子会被写到空中的中点上。
            self._grasp_latched = False
        elif self._grasp_latched:
            self._follow(robot)
        elif self._holding_cmd() and (
            self._all_near(robot) or (self.phase == "grasp" and self._jaw_at_goal(robot, 0.045))
        ):
            self._latch(robot)
            self._follow(robot)
        final = self._object_pos()
        if final is not None:
            self._note_airborne(final)
            self._peak_z = max(self._peak_z, float(final[2]))
        self._success_seen = self._success_seen or self._evaluate_success()
        if self._wrote:
            try:
                self.env.scene.write_data_to_sim()
            except Exception:
                pass

    # ----------------------------------------------------------------- score

    def _upright(self, quat: torch.Tensor) -> bool:
        x, y = float(quat[1]), float(quat[2])
        up = 1.0 - 2.0 * (x * x + y * y)
        return up > math.cos(0.4)

    def _nut_threaded(self) -> bool:
        pos = self._object_pos()
        tip = self._bolt_tip()
        if pos is None or tip is None or not self._grasp_latched:
            return False
        xy = float(torch.norm(pos[:2] - tip[:2]))
        z = float(pos[2])
        if self.robot in ("piper", "openarm"):
            _seat, engaged, final = self._piper_thread_z(float(tip[2]))
            # 螺母已经套在螺杆上，并随着转动降到旋入终点附近。
            z_ok = (final - 0.004) < z < (engaged + 0.003)
        else:
            target_z = float(tip[2]) - NUT_THREAD_SUCCESS_PITCHES * BOLT_THREAD_PITCH
            z_ok = (target_z - 4.0 * BOLT_THREAD_PITCH) < z < (target_z + 1.5 * BOLT_THREAD_PITCH)
        spun = self._nut_yaw > 0.7 and self._err_rot[self._pick_side] < 0.55
        return xy < 0.008 and z_ok and spun

    def _evaluate_success(self) -> bool:
        pos = self._object_pos()
        if pos is None:
            return False
        origin = self.env.scene.env_origins[0]
        local = pos - origin
        robot = self.env.scene["robot"]
        if self.task == "pick_place":
            tgt = torch.tensor(self.spec.place_pos[:2], device=local.device, dtype=local.dtype)
            xy = float(torch.norm(local[:2] - tgt)) < (0.18 if self.robot == "piper" else 0.16)
            lifted = self._peak_z >= self._init_z + 0.03
            return self._ever_latched and lifted and xy and float(pos[2]) < 0.45
        if self.task == "bimanual_box":
            if self._wrist_track:
                tgt = torch.tensor(self.spec.place_pos[:2], device=local.device, dtype=local.dtype)
                # OpenArm 箱子坐在加高垫台上，抬起高度跟着箱心走。
                z_min = 0.46 if self.robot == "openarm" else 0.42
                xy_tol, reach = 0.10, 0.16
            else:
                tgt = torch.tensor([0.38, 0.0], device=local.device, dtype=local.dtype)
                xy_tol, z_min, reach = 0.10, 0.34, 0.15
            xy = float(torch.norm(local[:2] - tgt)) < xy_tol
            high = float(pos[2]) > z_min
            both = all(float(torch.norm(self._jaw_pos(robot, s) - pos)) < reach for s in ("left", "right"))
            return self._grasp_latched and high and xy and both and self._upright(self._object_quat())
        if self.task == "soft_lift":
            return self._grasp_latched and float(pos[2]) > 0.30
        return self._nut_threaded()

    def physics_ok(self) -> bool:
        step_lim = 0.07 if self.task == "nut_thread" else 0.055
        # 软袋允许合爪前小幅压扁帧；扫飞仍由更高 thresh 与本上限兜住。
        pre_lim = 24 if self.task == "soft_lift" else 8
        return self._precontact_moves <= pre_lim and self._airborne_frames == 0 and self._max_obj_step <= step_lim

    def result(self) -> DemoResult:
        pos = self._object_pos()
        height = float(pos[2]) if pos is not None else 0.0
        success = self._success_seen or self._evaluate_success()
        phys = self.physics_ok()
        print(
            f"[demo] task={self.task} robot={self.robot} pick={self._pick_side} "
            f"latched={self._ever_latched} peak_z={self._peak_z:.3f} "
            f"errL={self._left_err:.3f} errR={self._right_err:.3f} "
            f"final_z={height:.3f} success={success} phase={self.phase} "
            f"precontact_moves={self._precontact_moves} airborne={self._airborne_frames} "
            f"max_obj_step={self._max_obj_step:.4f} physics_ok={phys}"
        )
        return DemoResult(
            success=success,
            phase=self.phase,
            steps=self.t,
            object_height=height,
            left_err=self._left_err,
            right_err=self._right_err,
            grasp_gated=self._grasp_latched or self._ever_latched,
            precontact_moves=self._precontact_moves,
            airborne_frames=self._airborne_frames,
            max_obj_step=self._max_obj_step,
            physics_ok=phys,
        )
