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
    OPENARM_LOGISTICS_BOX_SPEC,
    PIPER_LOGISTICS_BOX_SPEC,
    NUT_THREAD_SUCCESS_PITCHES,
    SOFT_BAG_SPEC,
    ObjectSpec,
    sugar_box_spec_for_arm,
)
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
    arm_joints as openarm_arm_joints,
    phase_goals as openarm_phase_goals,
    wrist_target as openarm_wrist_target,
)
from simulation_rl_infra.planning.piper_box_arm import (
    arm_joints,
    phase_goals,
    solve_joint6,
    wrist_target,
)
from simulation_rl_infra.planning.waypoints import TaskWaypoints, build_waypoints

_ARM_SCALE = 0.5  # 与 JointPositionActionCfg.scale 一致
# 糖盒顶面短边沿世界 X。局部 +Z 朝世界 −Z，对着盒顶。
# OpenArm 两指沿手局部 +Y，yaw=π/2 时这条轴对齐世界 +X。
_OPENARM_SUGAR_YAW = math.pi / 2
# Piper 指缝沿 link6 局部 +X。开局 joint6=1.57 时该轴已接近世界 −X，
# 与短边共线。yaw=π 复现这个朝向，避免从开局再转半圈。
_PIPER_SUGAR_YAW = math.pi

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
            "soft_lift": [
                ("plan", 4),
                ("approach_xy", 70 if piper else 45),
                ("descend", 70 if piper else 42),
                ("grasp", 75 if piper else 52),
                ("lift", 65 if piper else 55),
                ("hold", 40),
                ("done", 12),
            ],
            "nut_thread": [
                ("plan", 3),
                ("approach_xy", 35 if piper else 28),
                ("align", 40 if piper else 35),
                ("press", 130 if piper else 110),
                ("done", 18),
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
        return robot.data.body_pos_w[0, idx], robot.data.body_quat_w[0, idx]

    def _jaw_pos(self, robot, side: str) -> torch.Tensor:
        if self._wrist_track:
            # 搬箱的接触点是腕（link6），不是指缝。
            return self._ee_pose(robot, side)[0]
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
        obj = self._get_object()
        return obj is not None and not hasattr(obj.data, "root_pos_w") and hasattr(obj.data, "nodal_pos_w")

    def _object_pos(self) -> torch.Tensor | None:
        obj = self._get_object()
        if obj is None:
            return None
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
            return obj.data.root_quat_w[0]
        return torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)

    def _capture_bolt(self) -> None:
        try:
            bolt = self.env.scene["bolt"]
            self._bolt_pos = bolt.data.root_pos_w[0].detach().clone()
            self._bolt_quat = bolt.data.root_quat_w[0].detach().clone()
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
        if self._deformable:
            self._frozen_nodes = self._get_object().data.nodal_pos_w.detach().clone()
        self._rebuild_wp()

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
        pose = torch.cat([pos.reshape(3), quat.reshape(4)]).view(1, 7)
        vel = torch.zeros(1, 6, device=pos.device, dtype=pos.dtype)
        if lin_vel is not None:
            vel[0, :3] = lin_vel
        if hasattr(asset, "write_root_pose_to_sim"):
            asset.write_root_pose_to_sim(pose)
            if hasattr(asset, "write_root_velocity_to_sim"):
                asset.write_root_velocity_to_sim(vel)
        elif hasattr(asset, "write_root_state_to_sim"):
            asset.write_root_state_to_sim(torch.cat([pose, vel], dim=-1))
        self._wrote = True

    def _restore_frozen(self) -> None:
        if self._deformable and self._frozen_nodes is not None:
            obj = self._get_object()
            obj.write_nodal_pos_to_sim(self._frozen_nodes.clone())
            if hasattr(obj, "write_nodal_velocity_to_sim"):
                obj.write_nodal_velocity_to_sim(torch.zeros_like(self._frozen_nodes))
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

    def _nut_yaw_now(self) -> float:
        if self.task != "nut_thread" or self.phase != "press":
            return 0.0
        u = min(1.0, max(0.0, (self.t - self._phase_t0) / float(max(1, self._dur("press")))))
        return u * math.pi

    def _grasp_quat(self, side: str, yaw: float) -> torch.Tensor:
        pos = self._object_pos()
        device = pos.device if pos is not None else self.env.device
        dtype = pos.dtype if pos is not None else torch.float32
        if self.dual_side:
            return side_grasp_quat(device, dtype, side=side, yaw=yaw)
        return top_down_grasp_quat(device, dtype, yaw=yaw)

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
        if (
            phase == self.phase
            and phase == "approach_xy"
            and not self._coupled_pose()
            and any(self._tip_err[s] > 0.20 for s in self._active())
        ):
            # 尖轴还没朝下时多悬停一截，避免转腕时扫到物体
            point[2] = point[2] + 0.06
        return point

    def _nut_jaw(self, side: str, phase: str | None = None) -> torch.Tensor | None:
        phase = self.phase if phase is None else phase
        tip = self._bolt_tip()
        nut = self._object_pos()
        base = nut if nut is not None else tip
        if base is None:
            return self._wp_jaw(side, phase)
        if phase in ("plan", "approach_xy"):
            hover = base.clone()
            hover[2] = hover[2] + float(self.spec.approach_clearance)
            if phase == self.phase and phase == "approach_xy" and self._err_rot.get(side, 1.0) > 0.35:
                hover[2] = hover[2] + 0.06
            return hover
        if phase == "press" and tip is not None:
            z_goal = float(tip[2]) - NUT_THREAD_SUCCESS_PITCHES * BOLT_THREAD_PITCH
            des = tip.clone()
            if phase == self.phase:
                u = min(1.0, max(0.0, (self.t - self._phase_t0) / float(max(1, self._dur("press")))))
                des[2] = self._press_z0 + (z_goal - self._press_z0) * u
                if self._grasp_latched and self._latch_offset is not None and self._latch_ee_quat is not None:
                    q_des = self._grasp_quat(side, self._nut_yaw_now())
                    q_delta = quat_mul(q_des, quat_conjugate(self._latch_ee_quat))
                    return des - quat_apply(q_delta, self._latch_offset)
            else:
                des[2] = z_goal
            return des
        return base.clone()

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
        # 未做 6 维联立时：尖轴偏离竖直先转姿态，到位后锁住，只在零空间里保持。
        if (
            not coupled
            and not self.dual_side
            and self.phase in ("approach_xy", "descend", "grasp")
        ):
            if self._orient_lock[side]:
                if tip_err > 0.28:
                    self._orient_lock[side] = False
            elif tip_err < 0.12:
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
            if pos_err > 0.04:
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
                dq = prioritized_pose_dq(jac, err6[:3], err6[3:], primary=primary)
                q = q + dq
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

    def _maybe_advance(self) -> None:
        if self._sched_i >= len(self.schedule) - 1:
            return
        name, dur = self.schedule[self._sched_i]
        elapsed = self.t - self._phase_t0
        early = elapsed >= self._min_steps(name) and self._phase_satisfied(name)
        if self._hold_until_done(name):
            long = name == "approach_xy" or (
                self._coupled_pose() and name in ("descend", "lift", "place_xy", "lower")
            )
            cap = dur * (3 if long else 2)
            if elapsed < cap:
                return
        elif elapsed < dur and not early:
            return
        self._sched_i += 1
        self.phase = self.schedule[self._sched_i][0]
        self._phase_t0 = self.t
        self._on_enter(self.phase)
        if self._coupled_pose():
            print(
                f"[phase] t={self.t} -> {self.phase}/{self._coupled_orient()} "
                f"err={self._left_err if self._pick_side == 'left' else self._right_err:.3f} "
                f"rot={self._err_rot.get(self._pick_side, 0.0):.3f} "
                f"tip={self._tip_err.get(self._pick_side, 0.0):.3f}",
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
        if self._wrist_track:
            # 腕侧面贴上箱子再合爪，不要求指尖朝向。
            if self.phase not in ("grasp", "lift", "place_xy", "lower"):
                return False
            return self._all_near(robot)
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
        elif self.phase != "plan":
            yaw = self._nut_yaw
            for side in self._active():
                jaw = self._jaw_goal(side)
                if jaw is None:
                    continue
                self._servo_side(robot, side, jaw, self._grasp_quat(side, yaw))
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
            left_w = wrist_target(self.phase, "left", origin, which=self._box_sub)
            right_w = wrist_target(self.phase, "right", origin, which=self._box_sub)
            mid = 0.5 * (left_w + right_w)
            self._box_q6 = {}
            for side in ("left", "right"):
                arm = arm_joints(goal, side).to(device=origin.device, dtype=origin.dtype)
                self._box_q6[side] = solve_joint6(arm, side, mid, float(self._box_from[side][5]), origin)
        targets = {}
        for side in ("left", "right"):
            arm = arm_joints(goal, side).to(device=origin.device, dtype=origin.dtype)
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
        targets = {}
        for side in ("left", "right"):
            targets[side] = openarm_arm_joints(goal, side).to(device=origin.device, dtype=origin.dtype)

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

    def _follow(self, robot) -> None:
        if self._latch_offset is None:
            return
        anchor = self._anchor(robot)
        if self._deformable:
            pos = self._object_pos()
            if pos is None:
                return
            desired = anchor + self._latch_offset
            obj = self._get_object()
            nodes = obj.data.nodal_pos_w.clone()
            nodes[0] = nodes[0] + (desired - pos)
            obj.write_nodal_pos_to_sim(nodes)
            if hasattr(obj, "write_nodal_velocity_to_sim"):
                obj.write_nodal_velocity_to_sim(torch.zeros_like(nodes))
            self._wrote = True
            return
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
        if float(torch.norm(pos - self._frozen_pos)) > 0.012:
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
        self._track(pos)
        if self._ready_to_let_go():
            self._grasp_latched = False
            self._released_at_goal = True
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
        elif not self._ever_latched:
            # 真正夹住之前把物体拉回原位，避免合爪瞬间把箱子顶起来。
            if self._frozen_pos is not None and float(torch.norm(pos - self._frozen_pos)) > 0.012:
                self._restore_frozen()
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
        target_z = float(tip[2]) - NUT_THREAD_SUCCESS_PITCHES * BOLT_THREAD_PITCH
        xy = float(torch.norm(pos[:2] - tip[:2]))
        z = float(pos[2])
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
        return self._precontact_moves <= 8 and self._airborne_frames == 0 and self._max_obj_step <= step_lim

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
