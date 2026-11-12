"""按 Isaac Sim 界面里点击 Play 的方式打开并播放场景 USD。

不创建 Isaac Lab 的 SimulationContext，因此不会删掉 USD 里的 PhysicsScene，
也不会按配置重刷关节刚度、阻尼或碰撞。
"""

from __future__ import annotations

from pathlib import Path

from simulation_rl_infra.envs.resolve_scenes.read import (
    DriveJoint,
    PhysicsSceneFacts,
    physics_scene_facts,
    read_scene,
    same_physics_scene,
    zero_mass_collision_bodies,
)


class ResolvedScene:
    """打开一份场景 USD，接上文件里的 PhysX，并从第 0 秒开始播放。

    强化学习、策略脚本、遥操加载已写好的场景时都用这个对象。
    ``open`` 之前只读文件；``open`` 之后才需要已经在跑的 Kit。
    """

    def __init__(self, usd_path: str | Path | None = None, robot_prim_path: str | None = None) -> None:
        readout = read_scene(usd_path, robot_prim_path=robot_prim_path)
        self.usd_path = readout.usd_path
        self.robot_prim_path = readout.robot_prim_path
        self.physics: PhysicsSceneFacts = readout.physics
        self.drives: list[DriveJoint] = list(readout.drives)
        self.parsed_masses: dict[str, float] = {}
        self._file_physics = readout.physics
        self._closed = False
        self._sim_time = 0.0
        self._fabric = None
        self._stage = None

    def open(self) -> None:
        """打开舞台并播放。效果对齐在 Isaac Sim 里打开同一文件后点击 Play。"""
        self._closed = False
        self._open_and_play()

    def step(self, frames: int = 1) -> None:
        """推进物理，并把位姿送进 Fabric。不改 USD 上的质量或驱动增益。"""
        if self._closed or self._fabric is None:
            raise RuntimeError("场景还没有按 Play 接上物理。先调用 open()。")
        import omni.kit.app

        app = omni.kit.app.get_app()
        for _ in range(frames):
            self._step_physics(1)
            if not app.is_running():
                break
            app.update()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            import omni.timeline

            omni.timeline.get_timeline_interface().stop()
        except Exception:
            pass
        self._fabric = None
        self._stage = None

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
            robot_ready = stage is not None and (
                self.robot_prim_path is None or stage.GetPrimAtPath(self.robot_prim_path).IsValid()
            )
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
                "已停止播放，避免和 Isaac Sim 里点 Play 的结果分叉。"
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
        self._stage = context.get_stage()

    def _confirm_auto_mass(self, stage) -> None:
        """确认解析器已经按 Auto Compute 把质量放进刚体。不写回 USD。"""
        from omni.physx import get_physxunittests_interface

        paths = zero_mass_collision_bodies(stage)
        if not paths:
            self.parsed_masses = {}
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
                "PhysX 解析器没有给这些 Auto Compute 刚体算出质量，播放已停止：" + ", ".join(pending)
            )
        self.parsed_masses = settled
        for path, mass in settled.items():
            print(
                f"[play] Auto Compute 质量留在刚体里 {path} {mass:.4f} kg，USD 密度和质量仍是 0",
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
            raise RuntimeError("舞台上出现了 Isaac Lab 的 /physicsScene。播放不应重搭物理场景。")
        if not stage.GetPrimAtPath(self._file_physics.prim_path).IsValid():
            raise RuntimeError(f"USD 物理场景 {self._file_physics.prim_path} 在播放前消失了。")
        if stage.GetPrimAtPath("/World/envs").IsValid():
            raise RuntimeError("舞台上出现了 /World/envs。播放不应再克隆一套环境。")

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
            print(f"[play] 视口仍用 Kit 默认相机: {exc}", flush=True)


def open_scene(usd_path: str | Path | None = None, robot_prim_path: str | None = None) -> ResolvedScene:
    """读场景 USD，并按点击 Play 的方式开始播放。调用时 Kit 必须已经在跑。"""
    scene = ResolvedScene(usd_path, robot_prim_path=robot_prim_path)
    scene.open()
    return scene
