"""键盘遥操直接打开场景 USD，再让时间轴播放。

不创建 Isaac Lab 的 SimulationContext，因此不会删掉 USD 里的 PhysicsScene，
也不会按配置重刷关节刚度、阻尼或碰撞。每步只写关节位置目标。
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch

from simulation_rl_infra.envs.usd_scene import (
    ACTION_DIM,
    LEFT_ARM_JOINTS,
    RIGHT_ARM_JOINTS,
    DriveJoint,
    load_physics_scene,
    load_robot_drives,
    physics_scene_facts,
    position_targets,
    resolve_teleop_usd,
    same_physics_scene,
    zero_mass_collision_bodies,
)


@dataclass
class UsdTeleopCfg:
    """遥操只记录要打开的 USD。场景内容以文件为准。"""

    usd_path: str
    robot_prim_path: str = "/World/piper_dual"
    task_name: str = "conveyor_demo"
    robot_asset_id: str = "piper_bi"
    default_instruction: str = "打开传送带场景 USD 后遥操 Piper"
    line: str = "teleop"
    seed: int | None = None
    class_type: str = "simulation_rl_infra.envs.usd_teleop_env:UsdTeleopEnv"


class _RobotData:
    def __init__(self, count: int) -> None:
        self.joint_pos = torch.zeros(1, count)
        self.default_joint_pos = torch.zeros(1, count)
        self.soft_joint_pos_limits = torch.zeros(1, count, 2)


class _Robot:
    def __init__(self, names: list[str]) -> None:
        self.joint_names = list(names)
        self.data = _RobotData(len(names))

    def find_joints(self, names: list[str], preserve_order: bool = True):
        del preserve_order
        missing = [name for name in names if name not in self.joint_names]
        if missing:
            raise KeyError(f"USD 机器人没有关节 {missing}，已有 {self.joint_names}")
        ids = [self.joint_names.index(name) for name in names]
        return ids, list(names)


class _Scene:
    def __init__(self, robot: _Robot) -> None:
        self.sensors: dict = {}
        self.env_origins = torch.zeros(1, 3)
        self._robot = robot

    def __getitem__(self, key: str):
        if key == "robot":
            return self._robot
        raise KeyError(key)


class _Sim:
    def render(self):
        return None


class UsdTeleopEnv:
    """打开一份场景 USD 并播放。接口只覆盖采集循环要用的部分。"""

    robot_kind = "piper"
    arm_joint_names = (LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS)

    def __init__(self, cfg: UsdTeleopCfg, seed: int | None = None) -> None:
        self.cfg = cfg
        self.usd_path = str(resolve_teleop_usd(cfg.usd_path))
        self.robot_prim_path = cfg.robot_prim_path
        self.drives = load_robot_drives(self.usd_path, self.robot_prim_path)
        self._file_physics = load_physics_scene(self.usd_path)
        self.action_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(ACTION_DIM,), dtype=np.float32)
        self.num_envs = 1
        self.sim = _Sim()
        self._closed = False
        self._view = None
        self._sim_view = None
        self._indices = None
        self._dof_names: list[str] = []
        self._defaults: dict[str, float] = {}
        self._stiffness = None
        self.parsed_masses: dict[str, float] = {}
        self._sim_time = 0.0
        robot = _Robot([drive.name for drive in self.drives])
        self.scene = _Scene(robot)
        del seed

    @property
    def device(self) -> str:
        return "cpu"

    def reset(self, seed: int | None = None):
        del seed
        self._open_and_play()
        self._bind_articulation()
        self._remember_stiffness()
        self._refresh_state()
        robot = self.scene["robot"]
        self._defaults = {
            name: float(robot.data.joint_pos[0, index]) for index, name in enumerate(self._dof_names)
        }
        robot.data.default_joint_pos = robot.data.joint_pos.clone()
        self._write_targets(self._defaults)
        return {"policy": robot.data.joint_pos[0].clone()}, {}

    def step(self, action):
        array = action.detach().cpu().numpy() if hasattr(action, "detach") else np.asarray(action)
        targets = position_targets(array, self._defaults, self.drives)
        self._write_targets(targets)
        self._pump(1)
        self._assert_drive_gains_unchanged()
        self._refresh_state()
        reward = torch.zeros(1)
        terminated = torch.zeros(1, dtype=torch.bool)
        truncated = torch.zeros(1, dtype=torch.bool)
        return {"policy": self.scene["robot"].data.joint_pos[0].clone()}, reward, terminated, truncated, {}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            import omni.timeline

            omni.timeline.get_timeline_interface().stop()
        except Exception:
            pass
        self._view = None
        self._sim_view = None

    def _open_and_play(self) -> None:
        import omni.kit.app
        import omni.timeline
        import omni.usd

        context = omni.usd.get_context()
        opened = context.open_stage(self.usd_path)
        if opened is False:
            raise RuntimeError(f"Kit 拒绝打开场景 USD: {self.usd_path}")
        app = omni.kit.app.get_app()
        stage = None
        for _ in range(1200):
            app.update()
            pending = context.get_stage_loading_status()[2]
            stage = context.get_stage()
            robot_ready = stage is not None and stage.GetPrimAtPath(self.robot_prim_path).IsValid()
            if robot_ready and pending == 0:
                break
        else:
            raise TimeoutError(f"打开场景 USD 超时: {self.usd_path}")
        stage = context.get_stage()
        if stage is None:
            raise RuntimeError(f"打开场景 USD 后没有舞台: {self.usd_path}")
        live = physics_scene_facts(stage)
        if not same_physics_scene(live, self._file_physics):
            raise RuntimeError(
                "打开 USD 后物理场景和文件不一致："
                f"文件 {self._file_physics}，舞台 {live}。"
                "遥操已停止，避免和 Isaac Sim 里点 Play 的结果分叉。"
            )
        self._attach_physics(stage)
        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        timeline.set_current_time(0.0)
        self._step_physics(2)
        for _ in range(2):
            app.update()
        self._confirm_auto_mass(context.get_stage())
        self._reject_rebuilt_stage(context.get_stage())
        self._show_saved_view(context.get_stage())

    def _confirm_auto_mass(self, stage) -> None:
        """确认解析器已经按 Auto Compute 把质量放进刚体。不写回 USD。"""
        from omni.physx import get_physxunittests_interface

        paths = zero_mass_collision_bodies(stage)
        if not paths:
            return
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
            self._step_physics(1)
        if pending:
            raise RuntimeError(
                "PhysX 解析器没有给这些 Auto Compute 刚体算出质量，遥操已停止：" + ", ".join(pending)
            )
        self.parsed_masses = settled
        for path, mass in settled.items():
            print(
                f"[teleop] Auto Compute 质量留在刚体里 {path} {mass:.4f} kg，USD 密度和质量仍是 0",
                flush=True,
            )

    def _attach_physics(self, stage) -> None:
        """把 PhysX 接到已经打开的舞台上，不新建物理场景。"""
        import carb.settings
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdUtils

        settings = carb.settings.get_settings()
        # 播放器不再推一次。位姿交给 Fabric，和点 Play 时不写回 USD 属性一样。
        settings.set("/app/player/playSimulations", False)
        settings.set("/physics/updateToUsd", False)
        settings.set("/physics/fabricUpdateTransformations", True)
        cache = UsdUtils.StageCache.Get()
        stage_id = cache.GetId(stage).ToLongInt()
        if stage_id < 0:
            cache.Insert(stage)
            stage_id = cache.GetId(stage).ToLongInt()
        if stage_id < 0:
            raise RuntimeError("场景 USD 没有进入 USD stage cache，PhysX 无法播放。")
        simulation = get_physx_simulation_interface()
        if simulation.get_attached_stage() != stage_id:
            simulation.attach_stage(stage_id)
        from omni.physxfabric import get_physx_fabric_interface

        self._fabric = get_physx_fabric_interface()
        self._fabric.attach_stage(stage_id)

    def _step_physics(self, frames: int) -> None:
        """推进一帧物理，并把位姿送进 Fabric。不改 USD 上的质量属性。"""
        from omni.physx import get_physx_interface

        physx = get_physx_interface()
        for _ in range(frames):
            self._sim_time += 1.0 / 60.0
            physx.update_simulation(1.0 / 60.0, self._sim_time)
            physx.update_transformations(True, False, False, False)
            self._fabric.force_update(self._sim_time, 1.0 / 60.0)

    def _reject_rebuilt_stage(self, stage) -> None:
        if stage.GetPrimAtPath("/physicsScene").IsValid():
            raise RuntimeError("舞台上出现了 Isaac Lab 的 /physicsScene。遥操不应重搭物理场景。")
        if not stage.GetPrimAtPath(self._file_physics.prim_path).IsValid():
            raise RuntimeError(f"USD 物理场景 {self._file_physics.prim_path} 在播放前消失了。")
        if stage.GetPrimAtPath("/World/envs").IsValid():
            raise RuntimeError("舞台上出现了 /World/envs。遥操不应再克隆一套环境。")

    def _show_saved_view(self, stage) -> None:
        data = stage.GetRootLayer().customLayerData or {}
        perspective = (data.get("cameraSettings") or {}).get("Perspective")
        if not perspective:
            return
        position = perspective.get("position")
        target = perspective.get("target")
        if position is None or target is None:
            return
        try:
            from pxr import Gf
            import omni.kit.viewport.utility as viewport_utils
            from omni.kit.viewport.utility.camera_state import ViewportCameraState

            viewport = viewport_utils.get_active_viewport()
            if viewport is None:
                return
            camera = ViewportCameraState(viewport=viewport)
            camera.set_position_world(Gf.Vec3d(float(position[0]), float(position[1]), float(position[2])), True)
            camera.set_target_world(Gf.Vec3d(float(target[0]), float(target[1]), float(target[2])), True)
        except Exception as exc:
            print(f"[teleop] 视口仍用 Kit 默认相机: {exc}", flush=True)

    def _bind_articulation(self) -> None:
        import omni.physics.tensors as tensors

        patterns = (
            f"{self.robot_prim_path}/root_joint",
            self.robot_prim_path,
            f"{self.robot_prim_path}/world",
        )
        last_error: Exception | None = None
        for _ in range(8):
            try:
                sim_view = tensors.create_simulation_view("torch")
                for pattern in patterns:
                    view = sim_view.create_articulation_view(pattern)
                    if int(getattr(view, "count", 0) or 0) < 1:
                        continue
                    names = [str(name) for name in view.get_metatype(0).dof_names]
                    self._require_known_joints(names)
                    self._sim_view = sim_view
                    self._view = view
                    self._dof_names = names
                    self._indices = torch.tensor([0], dtype=torch.int32)
                    self._install_robot(names)
                    return
                last_error = RuntimeError(f"没有在 {patterns} 找到 articulation")
            except Exception as exc:
                last_error = exc
            self._pump(3)
        raise RuntimeError(f"播放后仍无法绑定 USD 里的机器人 {self.robot_prim_path}: {last_error}") from last_error

    def _require_known_joints(self, names: list[str]) -> None:
        needed = [drive.name for drive in self.drives]
        missing = [name for name in needed if name not in names]
        if missing:
            raise RuntimeError(f"PhysX 关节名和 USD 不一致，缺少 {missing}，实际 {names}")

    def _install_robot(self, names: list[str]) -> None:
        robot = _Robot(names)
        by_name = {drive.name: drive for drive in self.drives}
        for index, name in enumerate(names):
            drive: DriveJoint | None = by_name.get(name)
            if drive is None:
                continue
            robot.data.soft_joint_pos_limits[0, index, 0] = drive.lower
            robot.data.soft_joint_pos_limits[0, index, 1] = drive.upper
        self.scene = _Scene(robot)

    def _remember_stiffness(self) -> None:
        stiffness = self._view.get_dof_stiffnesses()
        self._stiffness = stiffness.detach().clone() if hasattr(stiffness, "detach") else np.array(stiffness, copy=True)

    def _write_targets(self, targets: dict[str, float]) -> None:
        current = self._view.get_dof_position_targets()
        if hasattr(current, "detach"):
            buffer = current.detach().clone()
        else:
            buffer = np.array(current, copy=True)
        for name, value in targets.items():
            buffer[0, self._dof_names.index(name)] = value
        indices = self._indices
        if hasattr(buffer, "device"):
            indices = indices.to(device=buffer.device)
        self._view.set_dof_position_targets(buffer, indices)

    def _assert_drive_gains_unchanged(self) -> None:
        stiffness = self._view.get_dof_stiffnesses()
        if hasattr(stiffness, "detach"):
            same = torch.allclose(stiffness, self._stiffness)
        else:
            same = np.allclose(np.asarray(stiffness), np.asarray(self._stiffness))
        if not same:
            raise RuntimeError("播放过程中关节刚度被改写。遥操只允许写位置目标。")

    def _refresh_state(self) -> None:
        positions = self._view.get_dof_positions()
        if hasattr(positions, "detach"):
            values = positions.detach().to(device="cpu", dtype=torch.float32).reshape(1, -1)
        else:
            values = torch.as_tensor(np.asarray(positions), dtype=torch.float32).reshape(1, -1)
        self.scene["robot"].data.joint_pos = values

    def _pump(self, frames: int) -> None:
        import omni.kit.app

        app = omni.kit.app.get_app()
        for _ in range(frames):
            self._step_physics(1)
            if not app.is_running():
                break
            app.update()
