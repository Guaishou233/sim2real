"""任务配置驱动：场景 USD、物理、机器人由同一份 YAML 决定。不启动 Kit。"""

from __future__ import annotations

from math import radians
from pathlib import Path

import torch
import pytest

from simulation_rl_infra.envs import build_scripted_cfg, build_teleop_cfg
from simulation_rl_infra.envs.usd_teleop_env import UsdTeleopEnv
from simulation_rl_infra.envs.scene import (
    build_scene_cfg,
    load_task_config,
    resolve_scene_usd,
    resolve_task_scene,
    robot_spawn_point_pose,
    task_config_path,
)
from simulation_rl_infra.envs.usd_task_env import task_cfg_from_rl
from simulation_rl_infra.robots.action_adapter import JointActionSpec
from types import SimpleNamespace
from simulation_rl_infra.tasks.box_flip.env_cfg import PiperBoxFlipEnvCfg

ROOT = Path(__file__).resolve().parents[1]


def test_task_yaml_declares_scene_physics_and_robot() -> None:
    path = task_config_path("box_flip", "piper")
    assert path.is_file()
    raw = load_task_config("box_flip", "piper")
    assert raw["scene"]["usd"].endswith("assets/Sences/ConveyorBelt.usd")
    assert raw["scene"]["robot_prim"] == ""
    assert raw["physics"]["backend"] == "physx"
    assert raw["physics"]["parser"] == "physx"
    assert raw["robot"]["asset_id"] == "lemo_bi"
    assert raw["robot"]["mode"] == "single"
    assert raw["robot"]["spawn_point"] == "/World/robopoint"
    assert not raw["robot"].get("child_prim")  # 默认按实际资产的机型生成子节点名。
    assert raw["robot"]["control"] == "joint"


def test_all_three_lines_read_the_same_task_config() -> None:
    spec = resolve_task_scene("box_flip", "piper")
    teleop = build_teleop_cfg("box_flip", "piper")
    scripted = build_scripted_cfg("box_flip", "piper")
    rl = task_cfg_from_rl(PiperBoxFlipEnvCfg())
    position, rotation = robot_spawn_point_pose(spec.usd_path, "/World/robopoint")

    for cfg in (teleop, scripted, rl):
        assert cfg.usd_path == spec.usd_path
        assert cfg.control_hz == 60
        assert cfg.robot_asset_id == "lemo_bi"
        assert len(cfg.robot_spawns) == 1
        spawn = cfg.robot_spawns[0]
        assert spawn.name == "robot"
        assert spawn.spawn_point == "/World/robopoint"
        assert spawn.prim_path.endswith("/ConveyorBelt/robopoint/lemo")
        assert spawn.base_pos == pytest.approx(position)
        assert spawn.base_rot == pytest.approx(rotation)


def test_control_period_matches_the_rigid_reference_after_increasing_the_solver_rate():
    from simulation_rl_infra.envs.scene.physics_cfg import physics_steps_per_action

    assert physics_steps_per_action(1 / 60, 60) == 1
    assert physics_steps_per_action(1 / 120, 60) == 2
    assert physics_steps_per_action(1 / 120, 30) == 4
    assert task_cfg_from_rl(PiperBoxFlipEnvCfg(control_hz=30)).control_hz == 30


def test_late_newton_selection_uses_the_rigid_view_of_the_same_scene():
    from simulation_rl_infra.envs.scene import SceneRuntime, read_scene
    from simulation_rl_infra.envs.scene.physics_cfg import build_simulation_cfg
    from simulation_rl_infra.physics_select import apply_physics_selection

    spec = resolve_task_scene("box_flip")
    sim = build_simulation_cfg(read_scene(spec.usd_path).physics, device="cuda:0")
    apply_physics_selection(SimpleNamespace(sim=sim), "newton", "newton")
    runtime = SceneRuntime(spec, simulation_cfg=sim)
    assert Path(runtime.usd_path).name == "ConveyorBeltRigid.usda"
    assert runtime.simulation_cfg.dt == pytest.approx(1 / 60)
    assert not runtime.deformable_suffixes
    assert runtime.robot_spawns == spec.robot_spawns


def test_teleop_uses_bimanual_actions_on_one_robot() -> None:
    env = UsdTeleopEnv(build_teleop_cfg("box_flip", "piper"))
    assert env.action_space.shape == (14,)
    assert env.arm_joint_names == tuple([f"{side}_arm_joint{i}" for i in range(1, 7)] for side in ("L", "R"))


def test_isaac_env_cfg_is_filled_from_the_task_config() -> None:
    cfg = PiperBoxFlipEnvCfg()
    assert cfg.usd_path.endswith("ConveyorBelt.usd")
    assert cfg.scene_usd.endswith("ConveyorBelt.usd")
    assert cfg.physics_backend == "physx"
    assert cfg.physics_parser == "physx"
    assert cfg.robot_asset_id == "lemo_bi"
    assert len(cfg.robot_spawns) == 1
    assert cfg.robot_spawn is cfg.robot_spawns[0]


def test_scene_cfg_declares_one_robot_at_the_spawn_point() -> None:
    spec = resolve_task_scene("box_flip", "piper")
    scene = build_scene_cfg(spec, num_envs=2)
    assert scene.robot is not None
    assert scene.robot_left is None and scene.robot_right is None
    assert scene.robot.prim_path.endswith("/ConveyorBelt/robopoint/lemo")
    # 机器人是生成点的子节点，spawn 使用局部坐标，不再叠加生成点的世界位置。
    assert scene.robot.init_state.pos == pytest.approx((0.0, 0.0, 0.0))
    # 零局部旋转，完整继承生成点的世界朝向；Isaac Lab 用 xyzw。
    assert scene.robot.init_state.rot == pytest.approx((0.0, 0.0, 0.0, 1.0))
    assert scene.robot.init_state.joint_pos["L_arm_joint2"] == pytest.approx(radians(77.05664))
    assert scene.robot.init_state.joint_pos["R_arm_joint2"] == pytest.approx(radians(73.47210))


def test_robot_spawn_pose_uses_the_single_usd_point() -> None:
    from pxr import Usd, UsdGeom

    path = resolve_scene_usd(None)
    position, rotation = robot_spawn_point_pose(
        path,
        "/World/robopoint",
    )
    stage = Usd.Stage.Open(str(path))
    world = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/robopoint"))
    expected = world.RemoveScaleShear().ExtractRotationQuat()
    assert position == pytest.approx(tuple(world.ExtractTranslation()))
    assert rotation == pytest.approx((expected.GetReal(), *expected.GetImaginary()))


def test_joint_adapter_maps_targets_to_piper_left_arm() -> None:
    class _Data:
        default_joint_pos = torch.zeros(1, 16)
        soft_joint_pos_limits = torch.zeros(1, 16, 2)
        soft_joint_pos_limits[:, :, 0] = -3.0
        soft_joint_pos_limits[:, :, 1] = 3.0
        soft_joint_pos_limits[:, 12:16, 0] = -0.05
        soft_joint_pos_limits[:, 12:16, 1] = 0.05
    class _Robot:
        # 和 piper_dual.usd 一致：左右关节交错排列。
        joint_names = [
            name
            for index in range(1, 9)
            for name in (f"left_joint{index}", f"right_joint{index}")
        ]

        def __init__(self) -> None:
            self.data = _Data()
            self.target = None

        def set_joint_position_target(self, target) -> None:
            self.target = target.clone()

    robot = _Robot()
    controller = JointActionSpec({"units": "radians", "arms": [{"robot": "robot", "asset_side": "left"}]},
                                 [SimpleNamespace(name="robot", asset_id="piper_bi")]).bind({"robot": robot})
    action = torch.zeros(1, 7)
    action[:, :6] = 0.2
    action[:, 6] = 100.0
    controller.apply(action)
    assert robot.target is not None
    # 左臂接收弧度目标；右臂保持默认。
    for index in (0, 2, 4, 6, 8, 10):
        assert torch.isclose(robot.target[0, index], torch.tensor(0.2), atol=1e-6)
    for index in (1, 3, 5, 7, 9, 11):
        assert torch.isclose(robot.target[0, index], torch.tensor(0.0), atol=1e-6)
    # 夹爪打开指令（left_joint7 在 12，left_joint8 在 14）。
    assert torch.isclose(robot.target[0, 12], torch.tensor(0.04), atol=1e-6)
    assert torch.isclose(robot.target[0, 14], torch.tensor(-0.04), atol=1e-6)


def test_robot_uses_unimanual_piper_joint_names() -> None:
    class _Data:
        default_joint_pos = torch.zeros(1, 8)
        soft_joint_pos_limits = torch.zeros(1, 8, 2)
        soft_joint_pos_limits[:, :, 0] = -3.0
        soft_joint_pos_limits[:, :, 1] = 3.0
        soft_joint_pos_limits[:, 6:8, 0] = -0.05
        soft_joint_pos_limits[:, 6:8, 1] = 0.05

    class _Robot:
        joint_names = [f"joint{index}" for index in range(1, 9)]

        def __init__(self) -> None:
            self.data = _Data()
            self.target = None

        def set_joint_position_target(self, target) -> None:
            self.target = target.clone()

    robot = _Robot()
    controller = JointActionSpec({"units": "radians", "arms": [{"robot": "robot", "asset_side": "left"}]},
                                 [SimpleNamespace(name="robot", asset_id="piper_uni")]).bind({"robot": robot})
    action = torch.zeros(1, 7)
    action[:, :6] = 0.2
    action[:, 6] = 100.0
    controller.apply(action)
    assert robot.target is not None
    for index in range(6):
        assert torch.isclose(robot.target[0, index], torch.tensor(0.2), atol=1e-6)
    assert torch.isclose(robot.target[0, 6], torch.tensor(0.04), atol=1e-6)
    assert torch.isclose(robot.target[0, 7], torch.tensor(-0.04), atol=1e-6)
