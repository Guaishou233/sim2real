"""场景运行时：``SimulationContext`` + ``InteractiveScene`` 的标准生命周期。

三条线路共用同一个运行时。``open`` 只做一次；之后的 ``reset`` 把 USD 里写好的
开局位姿和速度写回动态刚体，不重开 USD，也不按配置重搭场景。
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from simulation_rl_infra.physics_select import apply_physics_selection
from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.sim_tensors import as_torch
from .rigid_bodies import SceneRigidBodies, configure_rigid_bodies
from .catalog import TaskSceneSpec, scene_for_backend
from .conveyor import ConveyorModel, ConveyorSurface, cloned_conveyors, configure_conveyors
from .physics_cfg import assert_simulation_matches_usd, build_simulation_cfg, dt_from_facts
from .read import (
    DriveJoint,
    PhysicsSceneFacts,
    auto_compute_mass_bodies,
    default_env_spacing,
    read_scene,
    resolve_scene_usd,
    saved_camera_view,
    scene_footprint,
)
from .scene_cfg import ENV_PRIM_TEMPLATE, build_scene_cfg, env_scene_roots, remap_scene_prim


def _default_device() -> str:
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def as_env_ids(env_ids, num_envs: int) -> list[int] | None:
    """把 RLinf / gym 传进来的 env_ids 归一成环境号列表；``None`` 表示全部。"""
    if env_ids is None:
        return None
    if isinstance(env_ids, slice):
        return list(range(num_envs))[env_ids]
    if isinstance(env_ids, (int, np.integer)):
        return [int(env_ids)]
    if hasattr(env_ids, "detach"):
        values = env_ids.detach().reshape(-1).cpu().tolist()
    else:
        values = np.asarray(env_ids).reshape(-1).tolist()
    return [int(value) for value in values]


class SceneRuntime:
    """一份任务 USD 的标准 Isaac Lab 运行时。

    构建阶段只读文件（不需要 Kit），``open`` 之后才有物理。
    """

    def __init__(
        self,
        spec: TaskSceneSpec,
        *,
        num_envs: int = 1,
        device: str | None = None,
        env_spacing: float | None = None,
        simulation_cfg: Any | None = None,
    ) -> None:
        # RL can override the configured backend after constructing the task cfg.
        backend = spec.physics.backend
        if simulation_cfg is not None:
            backend = type(simulation_cfg.physics).__module__.split(".")[0].removeprefix("isaaclab_")
        requested_path = spec.usd_path
        spec = scene_for_backend(spec, backend)
        self.spec = spec
        # 机器人可以由任务配置从 Asset Adapter 挂进来；USD 自带机械臂时只读驱动。
        self.robot_spawns = tuple(spec.robot_spawns) or (
            (spec.robot_spawn,) if spec.robot_spawn is not None else ()
        )
        self.robot_spawn = spec.robot_spawn or (self.robot_spawns[0] if self.robot_spawns else None)
        read_robot_prim = None if self.robot_spawns else (spec.robot_prim_path or None)
        self.readout = read_scene(spec.usd_path, robot_prim_path=read_robot_prim)
        self.physics_facts: PhysicsSceneFacts = self.readout.physics
        self.drives: tuple[DriveJoint, ...] = self.readout.drives
        self.num_envs = int(num_envs)
        self.device = device or _default_device()
        self.env_roots = env_scene_roots(self.num_envs, spec.asset_name)
        self.scene_root = self.env_roots[0]
        self.robot_roots = tuple(
            spawn_path.replace("{ENV_REGEX_NS}", ENV_PRIM_TEMPLATE.format(index))
            for spawn in self.robot_spawns
            for spawn_path in [spawn.prim_path]
            for index in range(self.num_envs)
        )
        # 整份 USD 都是克隆对象（仓库 22×22 m），间距太大会浪费摄像机构图，
        # 太小会让各环境的墙体穿插；默认按场景足迹自动给。
        self.env_spacing = (
            float(env_spacing) if env_spacing is not None else default_env_spacing(self.spec.usd_path)
        )
        self.simulation_cfg = simulation_cfg or build_simulation_cfg(self.physics_facts, device=self.device)
        if simulation_cfg is not None and spec.usd_path != requested_path:
            self.simulation_cfg = simulation_cfg.replace(dt=dt_from_facts(self.physics_facts))
        self.scene_cfg = build_scene_cfg(
            spec,
            num_envs=self.num_envs,
            env_spacing=self.env_spacing,
            light=self.readout.light,
        )
        if simulation_cfg is None:
            apply_physics_selection(SimpleNamespace(sim=self.simulation_cfg, scene=self.scene_cfg),
                                    spec.physics.backend, spec.physics.parser)
        self.sim: Any = None
        self.scene: Any = None
        self.robot: Any = None
        self.robots: dict[str, Any] = {}
        self.gravity_feedforward_joint_ids: dict[str, torch.Tensor] = {}
        self._initial_robot_poses: dict[str, torch.Tensor] = {}
        self.auto_masses: dict[str, float] = {}
        self.conveyor_surfaces: list[ConveyorSurface] = []
        self.conveyors = ConveyorModel([])
        self._body_bindings, self.parcel_supports = configure_rigid_bodies(self.scene_cfg, self.usd_path)
        self.deformable_suffixes = tuple(
            suffix for suffix, name in self._body_bindings.items() if name.startswith("usd_deformable_")
        )
        if self.deformable_suffixes and (type(self.simulation_cfg.physics).__name__ != "PhysxCfg"
                                         or not str(self.simulation_cfg.device).startswith("cuda")):
            raise ValueError("任务 USD 包含形变纸箱，当前接入需要 PhysX GPU（backend: physx，device: cuda）。")
        self.bodies: SceneRigidBodies | None = None
        self._opened = False
        self._owns_sim = False
        self._collider_view = None
        self.camera_capture = nullcontext

    # ------------------------------------------------------------------
    # 只读信息
    # ------------------------------------------------------------------
    @property
    def usd_path(self) -> str:
        return self.readout.usd_path

    @property
    def robot_prim_path(self) -> str:
        if self.robot_spawn is not None and self.robot_roots:
            return self.robot_roots[0]
        return remap_scene_prim(self.spec.robot_prim_path, self.scene_root)

    @property
    def robot_prim_paths(self) -> tuple[str, ...]:
        """重建后每个环境里机器人根的实际路径。"""
        return self.robot_roots

    @property
    def physics_sim_view(self):
        if self.sim is None:
            raise RuntimeError("场景还没有 open()，没有 physics view。")
        return self.sim.physics_sim_view

    def remap(self, usd_prim_path: str) -> str:
        return remap_scene_prim(usd_prim_path, self.scene_root)

    def _assert_physx_parity(self, sim_cfg: Any) -> None:
        """PhysX 后端必须和 USD 对齐；换 Newton 等后端时不套这个检查。"""
        physics = getattr(sim_cfg, "physics", None)
        if physics is None or type(physics).__name__ != "PhysxCfg":
            return
        assert_simulation_matches_usd(sim_cfg, self.physics_facts)

    def auto_mass_paths(self) -> list[str]:
        """USD 里靠 PhysX 自动算质量的刚体，按环境名册展开成重建后的路径。"""
        from pxr import Usd

        stage = Usd.Stage.Open(str(resolve_scene_usd(self.spec.usd_path)))
        if stage is None:
            return []
        prefix = str(stage.GetDefaultPrim().GetPath())
        suffixes = [path.removeprefix(prefix) for path in auto_compute_mass_bodies(stage)]
        return [root + suffix for root in self.env_roots for suffix in suffixes]

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def open(self) -> None:
        """创建 ``SimulationContext`` 与 ``InteractiveScene``，并开始播放。"""
        if self._opened:
            return
        import omni.usd
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext

        self.sim = SimulationContext.instance()
        if self.sim is None:
            self.sim = SimulationContext(self.simulation_cfg)
            self._owns_sim = True
        else:
            actual, requested = self.sim.cfg.physics, self.simulation_cfg.physics
            if (type(actual) is not type(requested)
                    or type(getattr(actual, "solver_cfg", None)) is not type(getattr(requested, "solver_cfg", None))):
                raise RuntimeError(f"已有 SimulationContext 使用 {actual}，与任务请求的 {requested} 不一致")
            self._assert_physx_parity(self.sim.cfg)
        view = saved_camera_view(self.usd_path)
        if view is not None:
            self.sim.set_camera_view(*view)
        if self.num_envs > 1 and type(self.sim.cfg.physics).__name__ == "PhysxCfg":
            if self.deformable_suffixes or any(not get_robot_asset(spawn.asset_id).physx_replication_compatible
                   for spawn in self.robot_spawns):
                # 个别多物理资产无法可靠地套用源环境的快速 PhysX 复制模板。
                # 保留整场景 USD 克隆和 GPU 仿真，每份环境单独解析物理。
                self.scene_cfg.replicate_physics = False
        is_newton = self.sim.physics_manager.__module__.split(".")[0] == "isaaclab_newton"
        # Kamino accepts a prescribed twist on a kinematic cube. PhysX needs a
        # dynamic cube for its solver to transfer the plate velocity by friction.
        plate_bindings = configure_conveyors(self.scene_cfg, self.usd_path, kinematic=is_newton)
        if is_newton:
            for spawn in self.robot_spawns:
                asset_cfg = getattr(self.scene_cfg, spawn.name, None)
                if asset_cfg and hasattr(asset_cfg.spawn, "filter_pairs_on_bodies"):
                    asset_cfg.spawn.filter_pairs_on_bodies = True
        self.scene = InteractiveScene(self.scene_cfg)
        self.robots = {}
        for spawn in self.robot_spawns:
            robot = self._scene_asset(spawn.name)
            if robot is not None:
                self.robots[spawn.name] = robot
        self.robot = self.robots.get(self.robot_spawn.name) if self.robot_spawn else None
        if self.robot is None and self.robots:
            self.robot = next(iter(self.robots.values()))
        if self.num_envs > 1:
            self._frame_env_grid()
        stage = omni.usd.get_context().get_stage()
        from .robot_mounts import prepare_robot_mounts

        prepare_robot_mounts(stage, self.robot_roots)
        if not is_newton:
            self._prepare_robot_collisions(stage)
        self._capture_robot_poses(stage)
        self.conveyor_surfaces = cloned_conveyors(stage, self.env_roots)
        self.conveyors = ConveyorModel(self.conveyor_surfaces)
        plates = SceneRigidBodies(self.scene, plate_bindings, self.env_roots, stage, self.device)
        self.bodies = SceneRigidBodies(self.scene, self._body_bindings, self.env_roots, stage, self.device)
        self.sim.reset()
        for spawn in self.robot_spawns:
            if spawn.arm_gravity_feedforward:
                robot = self.robots[spawn.name]
                asset = get_robot_asset(spawn.asset_id)
                ids, _ = robot.find_joints(asset.left_arm_joints + asset.right_arm_joints, as_proxy=True)
                self.gravity_feedforward_joint_ids[spawn.name] = ids.torch
        self.conveyors.bind(plates, physx_sim_view=None if is_newton else self.physics_sim_view)
        self.conveyors.drive()
        self.bodies.validate()
        if self.sim.has_gui:
            if is_newton:
                from .newton_collider_view import NewtonColliderViewportControl

                self._collider_view = NewtonColliderViewportControl(self.sim)
            else:
                from .collider_view import PhysxColliderViewportControl

                self._collider_view = PhysxColliderViewportControl(self.scene.sensors.values())
                self.camera_capture = self._collider_view.camera_capture
        self._opened = True
        # PhysX publishes articulated meshes to RTX on its first simulation step.
        # Prime that stream before restoring the authored initial state for camera observations.
        if not is_newton and self.robots and self.scene.sensors:
            from isaaclab.sensors import Camera

            if any(isinstance(sensor, Camera) for sensor in self.scene.sensors.values()):
                self._reset_robots()
                self.step()
                self.conveyors.drive()
        if self.robots:
            # 关节目标和根位姿都回到任务配置的开局值，避免第一帧被零目标拽走。
            self._reset_robots()
        self._confirm_auto_mass()
        # reset() 已经让仿真 走了几帧；把 USD 里写的开局位姿写回去，第一局也从
        # 文件状态开始，和 Isaac Sim 里点 Play 等价。
        self.bodies.reset()
        self.sim.forward()
        self.scene.update(0.0)

    def _prepare_robot_collisions(self, stage) -> None:
        """补齐所有克隆的碰撞过滤；USD spawner 可能已提前克隆了源机器人。"""
        from .robot_collisions import prepare_robot_collision_filters

        for spawn in self.robot_spawns:
            roots = tuple(
                spawn.prim_path.replace("{ENV_REGEX_NS}", ENV_PRIM_TEMPLATE.format(index))
                for index in range(self.num_envs)
            )
            prepare_robot_collision_filters(
                stage, roots, get_robot_asset(spawn.asset_id).self_collision_filtered_pairs,
            )

    def _scene_asset(self, name: str) -> Any:
        try:
            return self.scene[name]
        except (KeyError, TypeError):
            return None

    def _frame_env_grid(self) -> None:
        """多环境时把视口拉到能看全整个环境网格。"""
        cols = int(math.ceil(math.sqrt(self.num_envs)))
        rows = int(math.ceil(self.num_envs / cols))
        size_x, size_y = scene_footprint(self.usd_path)
        radius = 0.5 * max(
            (cols - 1) * self.env_spacing + size_x,
            (rows - 1) * self.env_spacing + size_y,
        )
        self.sim.set_camera_view(eye=(0.0, -1.15 * radius, 0.6 * radius), target=(0.0, 0.0, 0.0))

    def reset(self, env_ids=None) -> None:
        """重置到 USD 的初始状态。第一次会自动 ``open``。"""
        if not self._opened:
            self.open()
            return
        if self.robots:
            self._reset_robots(env_ids)
        ids = as_env_ids(env_ids, self.num_envs)
        self.bodies.reset(ids)
        self.conveyors.drive(ids)
        self.scene.update(0.0)

    def step(self, frames: int = 1, *, render: bool = True) -> None:
        """推进物理，并让场景把状态写回。"""
        if not self._opened:
            self.open()
        dt = self.sim.get_physics_dt()
        for _ in range(int(frames)):
            for name, joint_ids in self.gravity_feedforward_joint_ids.items():
                robot = self.robots[name]
                # The generalized force tensor also includes base DoFs for floating robots.
                gravity = as_torch(robot.data.gravity_compensation_forces)[:, -robot.num_joints:]
                robot.actuators.target_command.set_effort_index(value=gravity, joint_ids=joint_ids, full_data=True)
            self.scene.write_data_to_sim()
            self.conveyors.drive_step()
            self.sim.step(render=render)
            self.scene.update(dt)

    def close(self) -> None:
        if self._collider_view is not None:
            self._collider_view.close()
            self._collider_view = None
            self.camera_capture = nullcontext
        self.scene = None
        self.robot = None
        self.robots = {}
        self.gravity_feedforward_joint_ids.clear()
        self._initial_robot_poses = {}
        if self._owns_sim and self.sim is not None:
            from isaaclab.sim import SimulationContext

            try:
                SimulationContext.clear_instance()
            except Exception:
                pass
        self.sim = None
        self.conveyor_surfaces = []
        self.conveyors = ConveyorModel([])
        self.bodies = None
        self._opened = False
        self._owns_sim = False

    # ------------------------------------------------------------------
    # 初始位姿
    # ------------------------------------------------------------------
    def _capture_robot_poses(self, stage) -> None:
        """在物理开始前保存机器人在重建 stage 中的世界位姿。

        spawn 的 init_state 是父节点局部变换，不能直接用于 PhysX 世界坐标复位。
        这里以实际 stage 为准，包含生成点、场景引用根和每个克隆环境的变换。
        """
        from pxr import Usd, UsdGeom

        self._initial_robot_poses = {}
        for spawn in self.robot_spawns:
            if spawn.name not in self.robots:
                continue
            poses = []
            for index in range(self.num_envs):
                path = spawn.prim_path.replace("{ENV_REGEX_NS}", ENV_PRIM_TEMPLATE.format(index))
                prim = stage.GetPrimAtPath(path)
                matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                rotation = matrix.RemoveScaleShear().ExtractRotationQuat()
                poses.append((*matrix.ExtractTranslation(), *rotation.GetImaginary(), rotation.GetReal()))
            self._initial_robot_poses[spawn.name] = torch.tensor(poses, device=self.device, dtype=torch.float32)

    def _reset_robots(self, env_ids=None) -> None:
        """把所有已挂载机器人写回任务配置的开局关节角与根位姿。"""
        for name, robot in self.robots.items():
            self._reset_articulation(robot, self._initial_robot_poses[name], env_ids)

    def _reset_articulation(self, robot: Any, root_poses: torch.Tensor, env_ids=None) -> None:
        """把一台机器人写回开局关节角与根位姿。

        Lab 3 的 ``Articulation.reset`` 只复位执行器缓冲，不写关节状态；这里显式
        写入仿真，保证第一次 reset 和之后每次 reset 都从配置的开局角开始。
        """
        if robot is None:
            return
        rows = as_env_ids(env_ids, self.num_envs)
        data = robot.data
        if rows == []:
            return
        selection = slice(None) if rows is None else rows
        joint_pos = as_torch(data.default_joint_pos)[selection]
        joint_vel = as_torch(data.default_joint_vel)[selection]
        root_state = as_torch(data.default_root_state)[selection]
        root_pose = root_poses[selection]
        robot.reset(rows)
        robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=rows)
        robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=rows)
        robot.set_joint_position_target(joint_pos, env_ids=rows)
        robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=rows)
        robot.write_root_velocity_to_sim_index(root_velocity=root_state[:, 7:], env_ids=rows)

    def _confirm_auto_mass(self) -> None:
        wanted = set(self.auto_mass_paths())
        masses = {}
        for suffix, asset in self.bodies.assets.items():
            paths = [root + suffix for root in self.env_roots]
            if wanted.intersection(paths):
                values = as_torch(asset.data.body_mass).reshape(self.num_envs).tolist()
                masses.update((p, m) for p, m in zip(paths, values) if p in wanted)
        invalid = [p for p in wanted if not math.isfinite(masses.get(p, 0)) or masses.get(p, 0) <= 0]
        if invalid:
            raise RuntimeError("仿真刚体没有有效的自动质量：" + ", ".join(sorted(invalid)))
        self.auto_masses = masses


def open_scene(
    usd_path: str | Path | None = None,
    robot_prim_path: str | None = None,
    *,
    device: str | None = None,
) -> SceneRuntime:
    """读场景 USD、按标准链路重建，并开始播放。调用时 Kit 必须已经在跑。"""
    from .catalog import TaskSceneSpec
    from .read import resolve_scene_usd

    if usd_path is None:
        usd_path = resolve_scene_usd(None)
    spec = TaskSceneSpec(
        task="",
        robot="",
        usd_path=str(usd_path),
        robot_prim_path=robot_prim_path or "",
    )
    runtime = SceneRuntime(spec, device=device)
    runtime.open()
    return runtime
