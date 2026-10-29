"""Robot Asset Adapter：机型差异收敛层。

仿真挂载、关节位置 / 差分 IK、夹爪开合都从这里取，任务不再直接 import 某台臂的 ArticulationCfg。
"""

from __future__ import annotations

from typing import Any, Callable

from .types import RobotAssetConfig

_REGISTRY: dict[str, Callable[[], RobotAssetConfig]] = {}
_ARTICULATION: dict[str, Callable[..., Any]] = {}


def _ensure_defaults() -> None:
    if _REGISTRY:
        return
    from . import openarm as openarm_spec
    from . import piper as piper_spec

    _REGISTRY.update(
        {
            "openarm_uni": openarm_spec.unimanual_config,
            "openarm_bi": openarm_spec.bimanual_config,
            "piper_uni": piper_spec.unimanual_config,
            "piper_bi": piper_spec.bimanual_config,
        }
    )
    _ARTICULATION.update(
        {
            "openarm_uni": openarm_spec.unimanual_articulation_cfg,
            "openarm_bi": openarm_spec.bimanual_articulation_cfg,
            "piper_uni": piper_spec.unimanual_articulation_cfg,
            "piper_bi": piper_spec.bimanual_articulation_cfg,
        }
    )


def list_robot_assets() -> list[str]:
    _ensure_defaults()
    return sorted(_REGISTRY.keys())


def get_robot_asset(robot_asset_id: str) -> RobotAssetConfig:
    _ensure_defaults()
    if robot_asset_id not in _REGISTRY:
        raise KeyError(
            f"Unknown robot_asset_id={robot_asset_id!r}. Available: {list_robot_assets()}"
        )
    return _REGISTRY[robot_asset_id]()


def register_robot_asset(
    robot_asset_id: str,
    factory: Callable[[], RobotAssetConfig],
    articulation_factory: Callable[..., Any] | None = None,
) -> None:
    _ensure_defaults()
    _REGISTRY[robot_asset_id] = factory
    if articulation_factory is not None:
        _ARTICULATION[robot_asset_id] = articulation_factory


def get_articulation_cfg(robot_asset_id: str, *, high_pd: bool = True):
    """该机型的 Isaac ArticulationCfg。high_pd 是任务空间 / 关节伺服用的硬 PD。"""
    _ensure_defaults()
    if robot_asset_id not in _ARTICULATION:
        raise KeyError(
            f"No articulation cfg for robot_asset_id={robot_asset_id!r}. Available: {list_robot_assets()}"
        )
    return _detach_init_state(_ARTICULATION[robot_asset_id](high_pd=high_pd))


def _detach_init_state(cfg):
    """浅拷贝开局状态，避免任务改 joint_pos 时写回官方或上一次的共享配置。"""
    cfg = cfg.copy()
    init_state = getattr(cfg, "init_state", None)
    if init_state is not None and hasattr(init_state, "copy"):
        cfg.init_state = init_state.copy()
        joint_pos = getattr(cfg.init_state, "joint_pos", None)
        if isinstance(joint_pos, dict):
            cfg.init_state.joint_pos = dict(joint_pos)
    return cfg


def spawn_robot(
    env_cfg,
    robot_asset_id: str,
    *,
    high_pd: bool = True,
    prim_path: str = "{ENV_REGEX_NS}/Robot",
) -> None:
    """把机型 USD / PD 挂到 env_cfg.scene.robot。任务若要改开局角，在此之后改 init_state。"""
    env_cfg.scene.robot = get_articulation_cfg(robot_asset_id, high_pd=high_pd).replace(prim_path=prim_path)


def install_arm_control(
    env_cfg,
    robot_asset_id: str,
    *,
    mode: str = "joint",
    stand_top_z: float | None = None,
    workspace: bool = True,
    bimanual: bool = True,
) -> None:
    """按资产规格安装手臂与夹爪。

    mode="joint"：关节位置伺服，并铺桌面、绑定关节观测。训练 / 脚本演示走这条。
    mode="ik"：差分 IK，只替换动作，不重铺场景。RLinf 的 7 维 Action Chunk 走这条。
    bimanual=False 时 IK 只驱动 active_side，另一侧动作置空。
    """
    asset = get_robot_asset(robot_asset_id)
    if mode == "ik":
        _install_ik_actions(env_cfg, asset, bimanual=bimanual)
        return
    if mode != "joint":
        raise ValueError(f"Unknown arm control mode {mode!r}")
    if workspace:
        from simulation_rl_infra.tasks.common.bimanual import apply_table_workspace

        apply_table_workspace(env_cfg, robot=asset.workspace_name(), stand_top_z=stand_top_z)
    _install_joint_actions(env_cfg, asset)
    from simulation_rl_infra.tasks.common.bimanual import bind_arm_observations, bind_ee_commands

    bind_arm_observations(env_cfg, asset.arm_joints("left"), asset.arm_joints("right"))
    bind_ee_commands(env_cfg, asset.left_ee_body_name, asset.right_ee_body_name)


def _install_joint_actions(env_cfg, asset: RobotAssetConfig) -> None:
    from simulation_rl_infra.tasks import mdp as l_mdp

    scale = asset.joint_action_scale()
    actions = env_cfg.actions
    for side in ("left", "right"):
        joints = asset.arm_joints(side)
        grip = asset.gripper_expr(side)
        setattr(
            actions,
            f"{side}_arm_action",
            l_mdp.JointPositionActionCfg(
                asset_name="robot",
                joint_names=joints,
                scale=scale,
                use_default_offset=True,
            )
            if joints
            else None,
        )
        setattr(
            actions,
            f"{side}_gripper_action",
            l_mdp.BinaryJointPositionActionCfg(
                asset_name="robot",
                joint_names=grip,
                open_command_expr=asset.gripper_command(side, "open"),
                close_command_expr=asset.gripper_command(side, "close"),
            )
            if grip
            else None,
        )


def _install_ik_actions(env_cfg, asset: RobotAssetConfig, *, bimanual: bool) -> None:
    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import (
        BinaryJointPositionActionCfg,
        DifferentialInverseKinematicsActionCfg,
    )

    scale = asset.ik_action_scale()
    controller_kwargs = asset.ik_controller_kwargs()

    def arm(side: str):
        return DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=asset.arm_joints(side),
            body_name=asset.ee_body(side),
            controller=DifferentialIKControllerCfg(**controller_kwargs),
            scale=scale,
        )

    def grip(side: str):
        return BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=asset.gripper_expr(side),
            open_command_expr=asset.gripper_command(side, "open"),
            close_command_expr=asset.gripper_command(side, "close"),
        )

    actions = env_cfg.actions
    if bimanual:
        for side in ("left", "right"):
            setattr(actions, f"{side}_arm_action", arm(side))
            setattr(actions, f"{side}_gripper_action", grip(side))
        return
    inactive = "left" if asset.active_side == "right" else "right"
    active = asset.active_side
    setattr(actions, f"{inactive}_arm_action", None)
    setattr(actions, f"{inactive}_gripper_action", None)
    setattr(actions, f"{active}_arm_action", arm(active))
    setattr(actions, f"{active}_gripper_action", grip(active))


# 一期默认主用机型：OpenArm（Isaac Lab 内置资产可直接跑通）
DEFAULT_PRIMARY_ROBOT = "openarm_uni"
DEFAULT_BIMANUAL_ROBOT = "openarm_bi"
