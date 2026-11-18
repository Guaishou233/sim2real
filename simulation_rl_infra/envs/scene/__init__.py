"""任务场景的标准 Isaac Lab 构建。

- ``catalog``：任务 → 场景 USD + 机器人根
- ``read``：只读 USD 里已经写好的物理事实
- ``physics_cfg``：把 USD 的 ``PhysicsScene`` 对齐成 ``SimulationCfg`` / ``PhysxCfg``
- ``scene_cfg``：``InteractiveSceneCfg`` + ``UsdFileCfg`` 引用
- ``runtime``：``SimulationContext`` + ``InteractiveScene`` 生命周期
"""

from .catalog import (
    PhysicsChoice,
    RobotSpawnCfg,
    TaskSceneSpec,
    load_task_config,
    resolve_task_scene,
    task_config_path,
)
from .conveyor import ConveyorModel, ConveyorSurface, prepare_conveyors, rotate_vector
from .physics_cfg import (
    DEFAULT_GRAVITY,
    DEFAULT_TIME_STEP,
    assert_simulation_matches_usd,
    build_simulation_cfg,
    dt_from_facts,
    gravity_from_facts,
    physx_kwargs_from_facts,
    simulation_mismatches,
)
from .read import (
    DriveJoint,
    LightFacts,
    PhysicsSceneFacts,
    RobotSpawnPose,
    SceneReadout,
    auto_compute_mass_bodies,
    default_env_spacing,
    default_scene_usd,
    load_default_light,
    load_physics_scene,
    load_robot_drives,
    physics_scene_facts,
    read_scene,
    resolve_scene_usd,
    robot_spawn_point_pose,
    robot_spawn_pose,
    saved_camera_view,
    scene_footprint,
)
from .runtime import SceneRuntime, as_env_ids, open_scene
from .scene_cfg import (
    ENV_PRIM_TEMPLATE,
    SCENE_ASSET_NAME,
    authored_scene_cfg_class,
    build_scene_cfg,
    env_scene_root,
    env_scene_roots,
    remap_scene_prim,
    scene_asset_expr,
)

__all__ = [
    "DEFAULT_GRAVITY",
    "DEFAULT_TIME_STEP",
    "ENV_PRIM_TEMPLATE",
    "SCENE_ASSET_NAME",
    "DriveJoint",
    "LightFacts",
    "ConveyorModel",
    "ConveyorSurface",
    "prepare_conveyors",
    "rotate_vector",
    "PhysicsSceneFacts",
    "PhysicsChoice",
    "RobotSpawnCfg",
    "RobotSpawnPose",
    "SceneReadout",
    "SceneRuntime",
    "as_env_ids",
    "TaskSceneSpec",
    "assert_simulation_matches_usd",
    "authored_scene_cfg_class",
    "auto_compute_mass_bodies",
    "default_env_spacing",
    "build_scene_cfg",
    "build_simulation_cfg",
    "default_scene_usd",
    "dt_from_facts",
    "env_scene_root",
    "env_scene_roots",
    "gravity_from_facts",
    "load_default_light",
    "load_physics_scene",
    "load_robot_drives",
    "load_task_config",
    "open_scene",
    "physics_scene_facts",
    "physx_kwargs_from_facts",
    "read_scene",
    "remap_scene_prim",
    "resolve_scene_usd",
    "resolve_task_scene",
    "robot_spawn_point_pose",
    "robot_spawn_pose",
    "saved_camera_view",
    "scene_footprint",
    "scene_asset_expr",
    "simulation_mismatches",
    "task_config_path",
]
