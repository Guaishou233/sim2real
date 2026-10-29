"""把 7 维 Action Chunk 接到当前双臂环境的 RLinf 步进上。

单臂任务只驱动主臂（OpenArm 右臂、Piper 左臂）：6 维相对位姿 + 1 维夹爪。
双手任务把同一条 7 维指令展开成左右臂，对侧在 y / pitch 上取反。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

ACTION_DIM = 7


@dataclass(frozen=True)
class SideSpec:
    joints: tuple[str, ...]
    ee: str
    grip_patterns: tuple[str, ...]
    open_expr: tuple[tuple[str, float], ...]
    close_expr: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class ControlSpec:
    robot: str
    active_side: str
    bimanual: bool
    left: SideSpec
    right: SideSpec

    @property
    def active(self) -> SideSpec:
        return self.right if self.active_side == "right" else self.left

    @property
    def wrist_body(self) -> str:
        return self.active.ee

    @property
    def env_action_dim(self) -> int:
        return 14 if self.bimanual else ACTION_DIM


def _openarm_side(side: str) -> SideSpec:
    joints = tuple(f"openarm_{side}_joint{i}" for i in range(1, 8))
    finger = f"openarm_{side}_finger_joint.*"
    return SideSpec(
        joints=joints,
        ee=f"openarm_{side}_hand",
        grip_patterns=(finger,),
        open_expr=((finger, 0.044),),
        close_expr=((finger, 0.0),),
    )


def _piper_side(side: str) -> SideSpec:
    joints = tuple(f"{side}_joint{i}" for i in range(1, 7))
    return SideSpec(
        joints=joints,
        ee=f"{side}_link6",
        grip_patterns=(f"{side}_joint[7-8]",),
        open_expr=((f"{side}_joint7", 0.04), (f"{side}_joint8", -0.04)),
        close_expr=((f"{side}_joint7", 0.0), (f"{side}_joint8", 0.0)),
    )


def control_spec(env_id: str) -> ControlSpec:
    """由 Gym ID 决定机型、主臂和是否双手展开。"""
    piper = "Piper" in env_id or "piper" in env_id.lower()
    bimanual = "BimanualBox" in env_id or "SoftLift" in env_id
    robot = "piper" if piper else "openarm"
    side = _piper_side if piper else _openarm_side
    return ControlSpec(
        robot=robot,
        active_side="left" if piper else "right",
        bimanual=bimanual,
        left=side("left"),
        right=side("right"),
    )


def expand_policy_action(action: torch.Tensor | None, spec: ControlSpec) -> torch.Tensor | None:
    """模型输出 [..., 7]；双手环境展开成 [..., 14]，顺序为左臂、右臂、左爪、右爪。"""
    if action is None:
        return None
    if not isinstance(action, torch.Tensor):
        action = torch.as_tensor(action, dtype=torch.float32)
    elif not action.is_floating_point():
        action = action.float()
    dim = int(action.shape[-1])
    if dim == spec.env_action_dim:
        return action
    if dim != ACTION_DIM:
        raise ValueError(
            f"Policy action dim must be {ACTION_DIM} or {spec.env_action_dim}, got {dim}"
        )
    if not spec.bimanual:
        return action
    pose = action[..., :6]
    grip = action[..., 6:7]
    mirror = pose.clone()
    mirror[..., 1] = -mirror[..., 1]
    mirror[..., 4] = -mirror[..., 4]
    if spec.active_side == "right":
        left, right = mirror, pose
    else:
        left, right = pose, mirror
    return torch.cat([left, right, grip, grip], dim=-1)


def install_chunk_interface(
    cfg,
    spec: ControlSpec,
    height: int,
    width: int,
    enable_cameras: bool = True,
) -> None:
    """在 Isaac 进程里把动作改成主臂 IK，并挂上 RLinf 要的本体观测。

    MLP 冒烟训练把 ``enable_cameras`` 关掉，只保留 7 维末端状态。
    """
    if not hasattr(cfg, "actions") or not hasattr(cfg, "observations"):
        raise TypeError("VA/VAL 训练需要 ManagerBasedRLEnv 配置，当前配置没有 actions/observations")
    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import (
        BinaryJointPositionActionCfg,
        DifferentialInverseKinematicsActionCfg,
    )
    from isaaclab.managers import ObservationTermCfg as ObsTerm

    from simulation_rl_infra.rlinf.obs_terms import camera_rgb, eef_pos, eef_quat, gripper_width

    _install_actions(cfg, spec, DifferentialIKControllerCfg, DifferentialInverseKinematicsActionCfg, BinaryJointPositionActionCfg)
    if enable_cameras:
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import CameraCfg

        _install_cameras(cfg, spec, height, width, sim_utils, CameraCfg)
    _install_observations(
        cfg,
        spec,
        ObsTerm,
        camera_rgb,
        eef_pos,
        eef_quat,
        gripper_width,
        enable_cameras=enable_cameras,
    )


def _install_actions(cfg, spec, ik_cfg_cls, ik_action_cls, grip_cls) -> None:
    def arm(side: SideSpec):
        return ik_action_cls(
            asset_name="robot",
            joint_names=list(side.joints),
            body_name=side.ee,
            controller=ik_cfg_cls(command_type="pose", use_relative_mode=True, ik_method="dls"),
            scale=0.25,
        )

    def grip(side: SideSpec):
        return grip_cls(
            asset_name="robot",
            joint_names=list(side.grip_patterns),
            open_command_expr=dict(side.open_expr),
            close_command_expr=dict(side.close_expr),
        )

    actions = cfg.actions
    if spec.bimanual:
        actions.left_arm_action = arm(spec.left)
        actions.right_arm_action = arm(spec.right)
        actions.left_gripper_action = grip(spec.left)
        actions.right_gripper_action = grip(spec.right)
        return
    if spec.active_side == "right":
        actions.left_arm_action = None
        actions.left_gripper_action = None
        actions.right_arm_action = arm(spec.right)
        actions.right_gripper_action = grip(spec.right)
    else:
        actions.right_arm_action = None
        actions.right_gripper_action = None
        actions.left_arm_action = arm(spec.left)
        actions.left_gripper_action = grip(spec.left)


def _install_cameras(cfg, spec, height, width, sim_utils, camera_cfg_cls) -> None:
    scene = cfg.scene
    if getattr(scene, "front_camera", None) is None:
        scene.front_camera = camera_cfg_cls(
            prim_path="{ENV_REGEX_NS}/front_camera",
            update_period=0.0,
            height=height,
            width=width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=18.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.05, 12.0),
            ),
            offset=camera_cfg_cls.OffsetCfg(
                pos=(1.15, -0.85, 1.05),
                rot=(0.5, 0.5, -0.5, -0.5),
                convention="ros",
            ),
        )
    else:
        scene.front_camera.height = height
        scene.front_camera.width = width
    scene.wrist_camera = camera_cfg_cls(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{spec.wrist_body}/wrist_camera",
        update_period=0.0,
        height=height,
        width=width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=12.0,
            focus_distance=200.0,
            horizontal_aperture=20.955,
            clipping_range=(0.02, 4.0),
        ),
        offset=camera_cfg_cls.OffsetCfg(
            pos=(0.06, 0.0, 0.04),
            rot=(0.5, -0.5, 0.5, -0.5),
            convention="ros",
        ),
    )


def _install_observations(
    cfg,
    spec,
    obs_term_cls,
    camera_rgb,
    eef_pos,
    eef_quat,
    gripper_width,
    enable_cameras: bool = True,
) -> None:
    policy = cfg.observations.policy
    policy.concatenate_terms = False
    policy.enable_corruption = False
    if not spec.bimanual and spec.active_side == "right":
        policy.left_actions = None
        if hasattr(policy, "left_gripper_action"):
            policy.left_gripper_action = None
    if not spec.bimanual and spec.active_side == "left":
        policy.right_actions = None
        if hasattr(policy, "right_gripper_action"):
            policy.right_gripper_action = None
    if enable_cameras:
        policy.front_camera = obs_term_cls(func=camera_rgb, params={"sensor_name": "front_camera"})
        policy.wrist_camera = obs_term_cls(func=camera_rgb, params={"sensor_name": "wrist_camera"})
    policy.eef_pos = obs_term_cls(func=eef_pos, params={"body_name": spec.active.ee})
    policy.eef_quat = obs_term_cls(func=eef_quat, params={"body_name": spec.active.ee})
    policy.gripper_pos = obs_term_cls(
        func=gripper_width, params={"joint_names": list(spec.active.grip_patterns)}
    )
