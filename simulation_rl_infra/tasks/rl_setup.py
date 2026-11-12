"""给双臂桌面环境装上各任务的观测、奖励和成功条件。

基类 BimanualTabletopEnvCfg 没有随机末端目标。下面仍会清掉 Reach 遗留项，
避免某个任务又继承回 Isaac Lab 的 Reach 时把够点奖励带进训练。
"""

from __future__ import annotations

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab_physx.physics import PhysxCfg

from simulation_rl_infra.assets.objects import (
    BOLT_TIP_OFFSET_Z,
    OPENARM_LOGISTICS_BOX_SPEC,
    PICK_BIN_XY,
    PICK_PLACE_Z,
    PIPER_LOGISTICS_BOX_SPEC,
)
from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.tasks import mdp as l_mdp

# 奖励管理器会再乘 step_dt（约 1/30），PPO 的 gamma=0.98 作用在每个控制步上。
# 2000 的一次性成功奖励高于「一直把物体举在空中」的折扣回报，避免策略停在半空刷分。
SUCCESS_BONUS_WEIGHT = 2000.0

_REACH_REWARDS = (
    "left_end_effector_position_tracking",
    "left_end_effector_position_tracking_fine_grained",
    "left_end_effector_orientation_tracking",
    "right_end_effector_position_tracking",
    "right_end_effector_position_tracking_fine_grained",
    "right_end_effector_orientation_tracking",
)
_REACH_OBSERVATIONS = ("left_pose_command", "right_pose_command")
_REACH_COMMANDS = ("left_ee_pose", "right_ee_pose")
_REACH_CURRICULUM = ("action_rate", "joint_vel", "left_joint_vel", "right_joint_vel")


def apply_task_observations(cfg, *, task: str, robot: str) -> None:
    """安装与训练同源的策略观测。

    遥操和脚本演示只调用这一段，用来记录 BC 用的 policy 向量。
    奖励、成功终止和训练用的碰撞栈留在 ``apply_task_rl``。
    """
    if task not in {"pick_place", "bimanual_box", "soft_lift", "nut_thread"}:
        raise ValueError(f"Unknown task {task!r}")
    if robot not in {"openarm", "piper"}:
        raise ValueError(f"Unknown robot {robot!r}")
    _disable_reach_objective(cfg)
    arm = _arm_spec(robot)
    _add_arm_observations(cfg, arm)
    if task == "pick_place":
        _observe_pick_place(cfg)
    elif task == "bimanual_box":
        _observe_bimanual_box(cfg, robot)
    elif task == "soft_lift":
        _observe_soft_lift(cfg)
    else:
        _observe_nut_thread(cfg)


def apply_task_rl(cfg, *, task: str, robot: str) -> None:
    """安装该任务的策略观测、奖励和掉落终止。成功阈值与原先的 DoneTerm 一致。"""
    apply_task_observations(cfg, task=task, robot=robot)
    arm = _arm_spec(robot)
    if task == "pick_place":
        _setup_pick_place(cfg, robot, arm)
    elif task == "bimanual_box":
        _setup_bimanual_box(cfg, robot, arm)
    elif task == "soft_lift":
        _setup_soft_lift(cfg, arm)
    else:
        _setup_nut_thread(cfg, robot, arm)


def _arm_spec(robot: str) -> dict:
    asset = get_robot_asset(f"{robot}_bi")
    active = asset.active_side
    return {
        "left_ee": asset.left_ee_body_name,
        "right_ee": asset.right_ee_body_name,
        "left_grip": asset.gripper_expr("left"),
        "right_grip": asset.gripper_expr("right"),
        "active_ee": asset.ee_body(active),
        "active_grip": asset.gripper_expr(active),
    }


def _disable_reach_objective(cfg) -> None:
    _clear(getattr(cfg, "rewards", None), _REACH_REWARDS)
    observations = getattr(cfg, "observations", None)
    _clear(getattr(observations, "policy", None), _REACH_OBSERVATIONS)
    _clear(getattr(cfg, "commands", None), _REACH_COMMANDS)
    _clear(getattr(cfg, "curriculum", None), _REACH_CURRICULUM)


def _clear(group, names: tuple[str, ...]) -> None:
    if group is None:
        return
    for name in names:
        if hasattr(group, name):
            setattr(group, name, None)


def _add_arm_observations(cfg, arm: dict) -> None:
    policy = cfg.observations.policy
    both = arm["left_grip"] + arm["right_grip"]
    policy.object_position = ObsTerm(func=l_mdp.object_position_in_robot_root_frame)
    policy.left_ee_pos = ObsTerm(func=l_mdp.body_position_in_robot_root, params={"body_name": arm["left_ee"]})
    policy.right_ee_pos = ObsTerm(func=l_mdp.body_position_in_robot_root, params={"body_name": arm["right_ee"]})
    policy.gripper_pos = ObsTerm(func=l_mdp.gripper_joint_pos, params={"joint_names": both})
    policy.left_gripper_action = ObsTerm(
        func=l_mdp.last_action, params={"action_name": "left_gripper_action"}
    )
    policy.right_gripper_action = ObsTerm(
        func=l_mdp.last_action, params={"action_name": "right_gripper_action"}
    )


def _add_goal_observation(cfg, goal: tuple[float, float, float]) -> None:
    cfg.observations.policy.goal_position = ObsTerm(
        func=l_mdp.goal_position_in_robot_root,
        params={"goal_x": goal[0], "goal_y": goal[1], "goal_z": goal[2]},
    )


def _add_object_quat(cfg) -> None:
    cfg.observations.policy.object_quat = ObsTerm(func=l_mdp.object_quat_w)


def _drop_if_fallen(cfg) -> None:
    cfg.terminations.object_dropping = DoneTerm(
        func=l_mdp.root_height_below_minimum,
        params={"minimum_height": 0.05, "asset_cfg": SceneEntityCfg("object")},
    )


def _init_xyz(cfg) -> tuple[float, float, float]:
    pos = cfg.scene.object.init_state.pos
    return float(pos[0]), float(pos[1]), float(pos[2])


def _observe_pick_place(cfg) -> None:
    _add_goal_observation(cfg, (PICK_BIN_XY[0], PICK_BIN_XY[1], PICK_PLACE_Z))
    _add_object_quat(cfg)


def _setup_pick_place(cfg, robot: str, arm: dict) -> None:
    xy_threshold = 0.16 if robot == "openarm" else 0.18
    height_max = 0.45
    goal = (PICK_BIN_XY[0], PICK_BIN_XY[1], PICK_PLACE_Z)
    _clear(cfg.rewards, ("place_bonus",))
    cfg.rewards.reach = RewTerm(
        func=l_mdp.ee_object_distance_reward,
        weight=1.5,
        params={"std": 0.12, "ee_body": arm["active_ee"]},
    )
    cfg.rewards.grasp = RewTerm(
        func=l_mdp.gripper_closed_near_object,
        weight=3.0,
        params={"ee_body": arm["active_ee"], "joint_names": arm["active_grip"], "reach_threshold": 0.07},
    )
    cfg.rewards.lift = RewTerm(
        func=l_mdp.object_is_lifted, weight=6.0, params={"minimal_height": 0.30}
    )
    cfg.rewards.carry = RewTerm(
        func=l_mdp.object_goal_xy,
        weight=8.0,
        params={"std": 0.15, "goal_x": goal[0], "goal_y": goal[1], "minimal_height": 0.28},
    )
    cfg.rewards.release = RewTerm(
        func=l_mdp.place_and_release,
        weight=8.0,
        params={
            "goal_x": goal[0],
            "goal_y": goal[1],
            "xy_threshold": xy_threshold,
            "height_max": height_max,
            "joint_names": arm["active_grip"],
        },
    )
    success_params = {
        "target_x": goal[0],
        "target_y": goal[1],
        "xy_threshold": xy_threshold,
        "height_max": height_max,
    }
    cfg.rewards.success_bonus = RewTerm(
        func=l_mdp.pick_place_success_reward, weight=SUCCESS_BONUS_WEIGHT, params=success_params
    )
    cfg.terminations.success = DoneTerm(func=l_mdp.object_placed_absolute, params=success_params)
    _drop_if_fallen(cfg)


def _observe_bimanual_box(cfg, robot: str) -> None:
    spec = OPENARM_LOGISTICS_BOX_SPEC if robot == "openarm" else PIPER_LOGISTICS_BOX_SPEC
    target_height = 0.46 if robot == "openarm" else 0.42
    goal = (spec.place_pos[0], spec.place_pos[1], target_height)
    _add_goal_observation(cfg, goal)
    _add_object_quat(cfg)


def _setup_bimanual_box(cfg, robot: str, arm: dict) -> None:
    spec = OPENARM_LOGISTICS_BOX_SPEC if robot == "openarm" else PIPER_LOGISTICS_BOX_SPEC
    target_height = 0.46 if robot == "openarm" else 0.42
    rest_z = _init_xyz(cfg)[2]
    goal = (spec.place_pos[0], spec.place_pos[1], target_height)
    cfg.rewards.approach = RewTerm(
        func=l_mdp.dual_ee_distance_reward,
        weight=1.5,
        params={"std": 0.15, "left_body": arm["left_ee"], "right_body": arm["right_ee"]},
    )
    cfg.rewards.dual_grasp = RewTerm(
        func=l_mdp.dual_gripper_closed_near_object,
        weight=8.0,
        params={
            "left_body": arm["left_ee"],
            "right_body": arm["right_ee"],
            "left_joints": arm["left_grip"],
            "right_joints": arm["right_grip"],
            "reach_threshold": 0.16,
        },
    )
    cfg.rewards.height_align = RewTerm(
        func=l_mdp.bimanual_height_alignment,
        weight=2.0,
        params={"left_body": arm["left_ee"], "right_body": arm["right_ee"]},
    )
    cfg.rewards.lift_progress = RewTerm(
        func=l_mdp.object_lift_progress,
        weight=4.0,
        params={"rest_height": rest_z, "target_height": target_height},
    )
    cfg.rewards.box_lift = RewTerm(
        func=l_mdp.object_is_lifted, weight=8.0, params={"minimal_height": target_height}
    )
    cfg.rewards.carry = RewTerm(
        func=l_mdp.object_goal_xy,
        weight=8.0,
        params={
            "std": 0.12,
            "goal_x": goal[0],
            "goal_y": goal[1],
            "minimal_height": target_height - 0.04,
        },
    )
    cfg.rewards.tilt_penalty = RewTerm(func=l_mdp.box_tilt_penalty, weight=-2.0)
    success_params = {
        "left_body": arm["left_ee"],
        "right_body": arm["right_ee"],
        "target_height": target_height,
        "target_x": goal[0],
        "target_y": goal[1],
        "xy_threshold": 0.10,
        "reach_threshold": 0.16,
    }
    cfg.rewards.success_bonus = RewTerm(
        func=l_mdp.bimanual_box_success_reward, weight=SUCCESS_BONUS_WEIGHT, params=success_params
    )
    cfg.terminations.success = DoneTerm(func=l_mdp.bimanual_box_success, params=success_params)
    _drop_if_fallen(cfg)


def _observe_soft_lift(cfg) -> None:
    x, y, _rest_z = _init_xyz(cfg)
    _add_goal_observation(cfg, (x, y, 0.30))


def _setup_soft_lift(cfg, arm: dict) -> None:
    _x, _y, rest_z = _init_xyz(cfg)
    goal_z = 0.30
    cfg.rewards.approach = RewTerm(
        func=l_mdp.dual_ee_distance_reward,
        weight=2.0,
        params={"std": 0.12, "left_body": arm["left_ee"], "right_body": arm["right_ee"]},
    )
    cfg.rewards.dual_grasp = RewTerm(
        func=l_mdp.dual_gripper_closed_near_object,
        weight=6.0,
        params={
            "left_body": arm["left_ee"],
            "right_body": arm["right_ee"],
            "left_joints": arm["left_grip"],
            "right_joints": arm["right_grip"],
            "reach_threshold": 0.18,
        },
    )
    cfg.rewards.lift_progress = RewTerm(
        func=l_mdp.object_lift_progress,
        weight=6.0,
        params={"rest_height": rest_z, "target_height": goal_z},
    )
    cfg.rewards.bag_lift = RewTerm(
        func=l_mdp.object_is_lifted, weight=8.0, params={"minimal_height": 0.28}
    )
    cfg.rewards.success_bonus = RewTerm(
        func=l_mdp.soft_lift_success_reward,
        weight=SUCCESS_BONUS_WEIGHT,
        params={"minimal_height": goal_z},
    )
    cfg.terminations.success = DoneTerm(func=l_mdp.object_lifted, params={"minimal_height": goal_z})


def _setup_nut_thread(cfg, robot: str, arm: dict) -> None:
    # Factory 螺纹网格的窄相位接触很多。默认碰撞栈是 2**26（约 64MB），
    # 256 个环境训练时 PhysX 要求至少约 2.91e8 字节，不够就会丢接触。
    # 2**28 仍低于该峰值，这里用 2**30。
    physics = cfg.sim.physics
    if not isinstance(physics, PhysxCfg):
        physics = PhysxCfg()
        cfg.sim.physics = physics
    physics.gpu_collision_stack_size = 2**30
    rest_z = _init_xyz(cfg)[2]
    bolt_z = float(cfg.scene.bolt.init_state.pos[2]) + BOLT_TIP_OFFSET_Z
    ee_body = arm["active_ee"]
    distance_threshold = 0.12 if robot == "openarm" else 0.08
    cfg.rewards.reach = RewTerm(
        func=l_mdp.ee_object_distance_reward,
        weight=2.0,
        params={"std": 0.08, "ee_body": ee_body},
    )
    cfg.rewards.grasp = RewTerm(
        func=l_mdp.gripper_closed_near_object,
        weight=4.0,
        params={"ee_body": ee_body, "joint_names": arm["active_grip"], "reach_threshold": 0.05},
    )
    cfg.rewards.lift_progress = RewTerm(
        func=l_mdp.object_lift_progress,
        weight=4.0,
        params={"rest_height": rest_z, "target_height": bolt_z, "cap": 1.0},
    )
    cfg.rewards.align = RewTerm(func=l_mdp.nut_xy_alignment, weight=6.0, params={"std": 0.02})
    cfg.rewards.insert = RewTerm(func=l_mdp.nut_thread_insertion, weight=10.0, params={"xy_gate": 0.015})
    cfg.rewards.spin = RewTerm(func=l_mdp.nut_spin_when_seated, weight=1.5)
    success_params = {
        "right_body": ee_body,
        "distance_threshold": distance_threshold,
        "nut_to_bolt_threshold": 0.05,
    }
    cfg.rewards.success_bonus = RewTerm(
        func=l_mdp.nut_thread_success_reward, weight=SUCCESS_BONUS_WEIGHT, params=success_params
    )
    cfg.terminations.success = DoneTerm(func=l_mdp.nut_align_success, params=success_params)
    _drop_if_fallen(cfg)


def _observe_nut_thread(cfg) -> None:
    _add_object_quat(cfg)
    cfg.observations.policy.bolt_tip = ObsTerm(func=l_mdp.bolt_tip_in_robot_root)
    cfg.observations.policy.insertion_goal = ObsTerm(func=l_mdp.nut_insertion_goal_in_robot_root)
