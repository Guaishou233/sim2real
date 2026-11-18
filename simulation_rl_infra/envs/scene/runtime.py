"""场景运行时：``SimulationContext`` + ``InteractiveScene`` 的标准生命周期。

三条线路共用同一个运行时。``open`` 只做一次；之后的 ``reset`` 把 USD 里写好的
开局位姿和速度写回动态刚体，不重开 USD，也不按配置重搭场景。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import TaskSceneSpec
from .conveyor import ConveyorModel, ConveyorSurface, prepare_conveyors
from .physics_cfg import assert_simulation_matches_usd, build_simulation_cfg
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
from .scene_cfg import ENV_PRIM_TEMPLATE, build_scene_cfg, env_scene_root, env_scene_roots, remap_scene_prim


def _default_device() -> str:
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _set_view_state(view: Any, method: str, values: np.ndarray, indices: np.ndarray, device: str) -> None:
    """写回刚体状态。warp 前端只收 ``wp.array``，torch/numpy 前端收 ndarray。"""
    setter = getattr(view, method)
    try:
        setter(values, indices)
        return
    except TypeError:
        pass
    import warp as wp

    warp_device = device if device.startswith("cuda") else "cpu"
    setter(
        wp.array(np.ascontiguousarray(values, dtype=np.float32), dtype=wp.float32, device=warp_device),
        wp.array(np.ascontiguousarray(indices, dtype=np.uint32), dtype=wp.uint32, device=warp_device),
    )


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
        self.scene_root = env_scene_root(0)
        self.env_roots = env_scene_roots(self.num_envs)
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
        self.scene_cfg = build_scene_cfg(
            spec,
            num_envs=self.num_envs,
            env_spacing=self.env_spacing,
            light=self.readout.light,
        )
        self.sim: Any = None
        self.scene: Any = None
        self.robot: Any = None
        self.robots: dict[str, Any] = {}
        self._initial_robot_poses: dict[str, np.ndarray] = {}
        self.auto_masses: dict[str, float] = {}
        self.conveyor_surfaces: list[ConveyorSurface] = []
        self.conveyors = ConveyorModel([])
        self._reset_view: Any = None
        self._reset_indices: Any = None
        self._reset_paths: tuple[str, ...] = ()
        self._initial_transforms: Any = None
        self._initial_velocities: Any = None
        self._opened = False
        self._owns_sim = False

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
        relative = auto_compute_mass_bodies(stage)
        return [remap_scene_prim(path, root) for root in self.env_roots for path in relative]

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
            self._assert_physx_parity(self.sim.cfg)
        view = saved_camera_view(self.usd_path)
        if view is not None:
            self.sim.set_camera_view(*view)
        if self.num_envs > 1 and type(self.sim.cfg.physics).__name__ == "PhysxCfg":
            from simulation_rl_infra.robots import get_robot_asset

            if any(not get_robot_asset(spawn.asset_id).physx_replication_compatible
                   for spawn in self.robot_spawns):
                # 个别多物理资产无法可靠地套用源环境的快速 PhysX 复制模板。
                # 保留整场景 USD 克隆和 GPU 仿真，每份环境单独解析物理。
                self.scene_cfg.replicate_physics = False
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
        # Isaac Lab 3 + PhysX GPU 下，带 physics:velocity 的运动学 Mesh 不产生接触。
        # 生成阶段先改成静态碰撞体，再用运行时传送带模型复现 0.25 m/s 的输送。
        stage = omni.usd.get_context().get_stage()
        from .robot_mounts import prepare_robot_mounts

        prepare_robot_mounts(stage, self.robot_roots)
        self._prepare_robot_collisions(stage)
        self._capture_robot_poses(stage)
        self.conveyor_surfaces = prepare_conveyors(stage, self.env_roots)
        self.conveyors = ConveyorModel(self.conveyor_surfaces)

        self.sim.reset()
        self._opened = True
        if self.robots:
            # 关节目标和根位姿都回到任务配置的开局值，避免第一帧被零目标拽走。
            self._reset_robots()
        self.conveyors.bind(self.sim, stage, self.device, exclude_prefixes=tuple(self.robot_roots))
        self._capture_initial_states()
        self._confirm_auto_mass()
        # reset() 已经让 PhysX 走了几帧；把 USD 里写的开局位姿写回去，第一局也从
        # 文件状态开始，和 Isaac Sim 里点 Play 等价。
        self._restore_initial_states()
        self.scene.update(0.0)

    def _prepare_robot_collisions(self, stage) -> None:
        """补齐所有克隆的碰撞过滤；USD spawner 可能已提前克隆了源机器人。"""
        from simulation_rl_infra.robots import get_robot_asset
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
        self._confirm_auto_mass()
        if self.robots:
            self._reset_robots(env_ids)
        self._restore_initial_states(env_ids)
        # 只复位被重置环境里的刚体：别的环境可能正被带面输送。
        rows = self._rows_for_envs(env_ids)
        self.conveyors.reset_state(tuple(self._reset_paths[int(row)] for row in rows))
        self.scene.update(0.0)

    def step(self, frames: int = 1) -> None:
        """推进物理，并让场景把状态写回。"""
        if not self._opened:
            self.open()
        dt = self.sim.get_physics_dt()
        for _ in range(int(frames)):
            # 机器人位置目标写在 scene 的缓冲里，必须先落到 PhysX 再步进。
            self.scene.write_data_to_sim()
            self.sim.step()
            self.conveyors.apply(dt)
            self.scene.update(dt)

    def close(self) -> None:
        self.scene = None
        self.robot = None
        self.robots = {}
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
        self._reset_view = None
        self._reset_indices = None
        self._initial_transforms = None
        self._initial_velocities = None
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
            self._initial_robot_poses[spawn.name] = np.asarray(poses, dtype=np.float32)

    def _reset_robots(self, env_ids=None) -> None:
        """把所有已挂载机器人写回任务配置的开局关节角与根位姿。"""
        for name, robot in self.robots.items():
            self._reset_articulation(robot, self._initial_robot_poses[name], env_ids)

    def _reset_articulation(self, robot: Any, root_poses: np.ndarray, env_ids=None) -> None:
        """把一台机器人写回开局关节角与根位姿。

        Lab 3 的 ``Articulation.reset`` 只复位执行器缓冲，不写关节状态；这里显式
        写 PhysX，保证第一次 reset 和之后每次 reset 都从配置的开局角开始。
        """
        if robot is None:
            return
        import torch

        rows = as_env_ids(env_ids, self.num_envs)
        data = robot.data
        if rows is None:
            joint_pos = data.default_joint_pos
            joint_vel = data.default_joint_vel
            root_state = data.default_root_state
        else:
            if not rows:
                return
            joint_pos = data.default_joint_pos[rows]
            joint_vel = data.default_joint_vel[rows]
            root_state = data.default_root_state[rows]
        root_pose = torch.as_tensor(root_poses, dtype=torch.float32, device=self.device)
        if rows is not None:
            root_pose = root_pose[rows]
        robot.reset(rows)
        robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=rows)
        robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=rows)
        robot.set_joint_position_target(joint_pos, env_ids=rows)
        robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=rows)
        robot.write_root_velocity_to_sim_index(root_velocity=root_state[:, 7:], env_ids=rows)

    def _capture_initial_states(self) -> None:
        """记录重建后所有动态刚体的开局位姿。

        位姿直接读 USD 的世界变换，速度归零。``SimulationContext.reset()`` 之后
        PhysX 已经走了几帧，从物理视图反读会把下落中的状态当成开局。
        """
        import omni.usd
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return
        robot_roots = tuple(self.robot_roots)
        paths = []
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            if prim.GetAttribute("physics:kinematicEnabled").Get():
                continue
            path = str(prim.GetPath())
            # 机器人由 Articulation 自己 reset；不要把它塞进刚体视图里和关节状态打架。
            if robot_roots and path.startswith(robot_roots):
                continue
            paths.append(path)
        if not paths:
            return
        view = self.sim.physics_sim_view.create_rigid_body_view(paths)
        view_paths = [str(path) for path in view.prim_paths]
        if len(view_paths) != len(paths):
            return
        transforms = np.zeros((len(view_paths), 7), dtype=np.float32)
        for index, path in enumerate(view_paths):
            xformable = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            matrix = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            translation = matrix.ExtractTranslation()
            quat = matrix.ExtractRotationQuat()
            imaginary = quat.GetImaginary()
            transforms[index] = (
                translation[0],
                translation[1],
                translation[2],
                imaginary[0],
                imaginary[1],
                imaginary[2],
                quat.GetReal(),
            )
        self._reset_view = view
        self._reset_indices = np.arange(len(view_paths), dtype=np.uint32)
        self._reset_paths = tuple(view_paths)
        self._initial_transforms = transforms
        self._initial_velocities = np.zeros((len(view_paths), 6), dtype=np.float32)

    def _rows_for_envs(self, env_ids=None) -> np.ndarray:
        """环境号 → 刚体视图行号。``None`` 表示全部。"""
        if not self._reset_paths:
            return np.zeros(0, dtype=np.uint32)
        wanted = as_env_ids(env_ids, self.num_envs)
        if wanted is None:
            return np.arange(len(self._reset_paths), dtype=np.uint32)
        prefixes = tuple(f"{ENV_PRIM_TEMPLATE.format(index)}/" for index in wanted)
        rows = [row for row, path in enumerate(self._reset_paths) if path.startswith(prefixes)]
        return np.asarray(rows, dtype=np.uint32)

    def _restore_initial_states(self, env_ids=None) -> None:
        if self._reset_view is None:
            return
        rows = self._rows_for_envs(env_ids)
        if rows.size == 0:
            return
        _set_view_state(self._reset_view, "set_velocities", self._initial_velocities, rows, self.device)
        _set_view_state(self._reset_view, "set_transforms", self._initial_transforms, rows, self.device)

    # ------------------------------------------------------------------
    # auto compute 质量
    # ------------------------------------------------------------------
    def _confirm_auto_mass(self) -> None:
        """确认 PhysX 解析器给 auto compute 刚体算出了质量。"""
        paths = self.auto_mass_paths()
        if not paths:
            self.auto_masses = {}
            return
        from omni.physx import get_physxunittests_interface

        parser = get_physxunittests_interface()
        pending = list(paths)
        settled: dict[str, float] = {}
        for _ in range(8):
            still: list[str] = []
            for path in pending:
                mass = float(parser.get_mass_information(path).get("mass") or 0.0)
                if mass <= 0.0:
                    still.append(path)
                    continue
                settled[path] = mass
            pending = still
            if not pending:
                break
            self.sim.step()
        if pending:
            raise RuntimeError(
                "PhysX 解析器没有给这些 auto compute 刚体算出质量：" + ", ".join(pending)
            )
        self.auto_masses = settled
        preview = list(settled.items())[:3]
        for path, mass in preview:
            print(
                f"[scene] auto compute 质量留在刚体里 {path} {mass:.4f} kg，USD 密度和质量仍是 0",
                flush=True,
            )
        if len(settled) > len(preview):
            print(f"[scene] 另有 {len(settled) - len(preview)} 个 auto compute 刚体同样保留了质量", flush=True)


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
