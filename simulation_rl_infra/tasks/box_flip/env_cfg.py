"""传送带翻快递盒。场景内容以 ``ConveyorBelt.usd`` 为准，这里不摆物体。

``sim`` 留空时由 ``SceneRuntime`` 按 USD 的 ``PhysicsScene`` 自动生成
``SimulationCfg``。RLinf 传入 ``physics_backend`` 时会在这里替换后端。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BoxFlipEnvCfg:
    task_name: str = "box_flip"
    robot_asset_id: str = ""
    robot: str | None = None
    default_instruction: str = "Flip the parcels on the conveyor."
    usd_path: str = ""
    scene_usd: str = ""
    robot_prim_path: str = ""
    robot_spawn: Any | None = None
    robot_spawns: Any = ()
    physics_backend: str | None = None
    physics_parser: str | None = None
    seed: int | None = None
    num_envs: int = 1
    device: str | None = None
    sim: Any | None = None
    action_adapter: dict = field(default_factory=dict)
    cameras: dict = field(default_factory=dict)
    reward_config: dict = field(default_factory=dict)
    control_hz: float | None = None

    def __post_init__(self) -> None:
        """从任务配置补齐场景 USD、物理和机器人，保持配置是唯一来源。"""
        from simulation_rl_infra.envs.scene import resolve_task_scene
        spec = resolve_task_scene(
            self.task_name,
            self.robot,
            self.usd_path or self.scene_usd or None,
            robot_asset_id=self.robot_asset_id or None,
        )
        if not self.usd_path:
            self.usd_path = spec.usd_path
        if not self.scene_usd:
            self.scene_usd = spec.usd_path
        if not self.robot_prim_path:
            self.robot_prim_path = spec.robot_prim_path
        if self.robot_spawn is None:
            self.robot_spawn = spec.robot_spawn
        if not self.robot_spawns:
            self.robot_spawns = spec.robot_spawns
        if spec.robot_spawns:
            self.robot_asset_id = spec.robot_spawns[0].asset_id
        self.robot = spec.robot
        if self.physics_backend is None:
            self.physics_backend = spec.physics.backend
        if self.physics_parser is None:
            self.physics_parser = spec.physics.parser
        if self.control_hz is None:
            self.control_hz = spec.control_hz


# 保留旧 Gym 注册表及下游导入路径；机型由任务配置选择。
PiperBoxFlipEnvCfg = BoxFlipEnvCfg
