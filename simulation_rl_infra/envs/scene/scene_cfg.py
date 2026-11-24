"""官方标准场景构建：``InteractiveSceneCfg`` + ``UsdFileCfg`` 引用任务 USD。

和以前"直接 open_stage 播放"不同，这里走 Isaac Lab 的标准链路：

``SimulationContext`` → ``InteractiveScene`` → 物理视图。

为了不在重建时丢掉 USD 里的物理，spawn 配置里**不**写死任何刚体/质量/碰撞/
关节属性。刚体级物理全部由 USD 引用带进来，场景级物理由 ``physics_cfg`` 对齐。
机器人 articulation 的自碰撞开关由共享任务配置统一指定。
"""

from __future__ import annotations

from .catalog import DEFAULT_SCENE_ASSET_NAME, TaskSceneSpec
from .read import SCENE_DEFAULT_PRIM, LightFacts, default_env_spacing

# 和 Isaac Lab cloner 的默认模板保持一致：一个环境一个 ``/World/envs/env_<i>``。
ENV_PRIM_TEMPLATE = "/World/envs/env_{}"
SCENE_ASSET_NAME = DEFAULT_SCENE_ASSET_NAME


def env_scene_root(env_index: int = 0, asset_name: str = SCENE_ASSET_NAME) -> str:
    """重建后第 ``env_index`` 个环境的场景内容根路径。"""
    return f"{ENV_PRIM_TEMPLATE.format(env_index)}/{asset_name}"


def env_scene_roots(num_envs: int, asset_name: str = SCENE_ASSET_NAME) -> tuple[str, ...]:
    """每个环境里场景内容的世界根路径。"""
    return tuple(env_scene_root(index, asset_name) for index in range(int(num_envs)))


def scene_asset_expr(asset_name: str = SCENE_ASSET_NAME) -> str:
    """给 ``AssetBaseCfg.prim_path`` 用的环境命名空间表达式。"""
    return f"{{ENV_REGEX_NS}}/{asset_name}"


def remap_scene_prim(usd_prim_path: str, scene_root: str | None = None) -> str:
    """把 USD 里的 ``/World/...`` 路径映射到重建后的场景根下。

    USD 的默认 prim 是 ``/World``，引用到 ``{ENV_REGEX_NS}/ConveyorBelt`` 之后，
    ``/World/longbox_a10`` 变成 ``/World/envs/env_0/ConveyorBelt/longbox_a10``。
    """
    if not usd_prim_path:
        return usd_prim_path
    root = env_scene_root() if scene_root is None else scene_root
    if usd_prim_path == SCENE_DEFAULT_PRIM:
        return root
    prefix = f"{SCENE_DEFAULT_PRIM}/"
    if usd_prim_path.startswith(prefix):
        return f"{root}/{usd_prim_path[len(prefix):]}"
    return usd_prim_path


def authored_scene_cfg_class():
    """延迟构造 ``InteractiveSceneCfg`` 子类，模块导入时不需要 isaaclab。"""
    from dataclasses import MISSING

    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass

    @configclass
    class AuthoredSceneCfg(InteractiveSceneCfg):
        """一份已经写好的 USD 场景。没有地形，地面/墙体都在 USD 里。"""

        stage: AssetBaseCfg = MISSING
        light: AssetBaseCfg = MISSING
        # 可选：USD 里没有机械臂时，由任务配置指定 Asset Adapter 并在这里挂上。
        robot: object = None
        robot_left: object = None
        robot_right: object = None

    return AuthoredSceneCfg


def _robot_cfg(spawn, usd_path: str):
    """按任务配置生成机器人 ArticulationCfg。"""
    if spawn is None or spawn.control == "none":
        return None
    from dataclasses import fields
    from simulation_rl_infra.robots import get_articulation_cfg, get_robot_asset
    from simulation_rl_infra.sim_schema import set_articulation_self_collisions

    robot_cfg = get_articulation_cfg(spawn.asset_id)
    if spawn.initial_joint_positions:
        robot_cfg.init_state.joint_pos.update(spawn.initial_joint_positions)
    set_articulation_self_collisions(robot_cfg.spawn, spawn.self_collisions)
    from isaaclab.sim import UsdFileCfg
    from .robot_mounts import spawn_mounted_robot
    from .robot_spawner_cfg import MountedRobotUsdCfg

    if isinstance(robot_cfg.spawn, UsdFileCfg):
        robot_cfg.spawn = MountedRobotUsdCfg(**{
            field.name: getattr(robot_cfg.spawn, field.name) for field in fields(robot_cfg.spawn)
        })
        robot_cfg.spawn.func = spawn_mounted_robot
        asset = get_robot_asset(spawn.asset_id)
        robot_cfg.spawn.self_collision_filtered_pairs = tuple(asset.self_collision_filtered_pairs)
        robot_cfg.spawn.arm_spacing = spawn.arm_spacing
        robot_cfg.spawn.arm_mount_joint_paths = tuple(
            asset.arm_mount_joint_paths[side] for side in ("left", "right")
            if side in asset.arm_mount_joint_paths
        )
    elif spawn.arm_spacing is not None:
        raise ValueError(f"{spawn.asset_id} 的 spawner 不支持 robot.arm_spacing")
    robot_cfg.prim_path = spawn.prim_path
    robot_cfg.init_state.pos = spawn.base_pos
    # 任务配置和 USD 用 wxyz；Isaac Lab 的 InitialStateCfg.rot 要 xyzw。
    qw, qx, qy, qz = spawn.base_rot
    robot_cfg.init_state.rot = (qx, qy, qz, qw)
    point_path = spawn.spawn_point
    if not point_path and spawn.side in {"left", "right"}:
        point_path = spawn.left_point if spawn.side == "left" else spawn.right_point
    if point_path:
        from pxr import Gf, Usd, UsdGeom

        # 机器人已经是生成点的子节点。配置记录的是源 USD 世界位姿，
        # spawner 却把 init_state 当作父节点局部变换；必须先消去生成点的变换。
        stage = Usd.Stage.Open(usd_path)
        parent = UsdGeom.Xformable(stage.GetPrimAtPath(point_path))
        parent_world = parent.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        world = Gf.Matrix4d(1.0)
        world.SetRotate(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
        world.SetTranslateOnly(Gf.Vec3d(*spawn.base_pos))
        local = world * parent_world.GetInverse()
        rotation = local.RemoveScaleShear().ExtractRotationQuat()
        robot_cfg.init_state.pos = tuple(local.ExtractTranslation())
        robot_cfg.init_state.rot = (*rotation.GetImaginary(), rotation.GetReal())
    return robot_cfg


def _light_cfg(light: LightFacts | None):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    if light is None:
        return AssetBaseCfg(
            prim_path="/World/DistantLight",
            spawn=sim_utils.DistantLightCfg(intensity=3000.0, angle=0.53),
        )
    return AssetBaseCfg(
        prim_path="/World/DistantLight",
        spawn=sim_utils.DistantLightCfg(
            intensity=light.intensity,
            color=light.color,
            angle=light.angle,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=light.position, rot=light.rotation_wxyz),
    )


def build_scene_cfg(
    spec: TaskSceneSpec,
    *,
    num_envs: int = 1,
    env_spacing: float | None = None,
    light: LightFacts | None = None,
):
    """按任务 USD 生成官方的 ``InteractiveSceneCfg``。

    每个环境都是同一份 USD 的克隆，环境数由 RL 配置决定。
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    count = int(num_envs)
    if count < 1:
        raise ValueError(f"num_envs 必须 >= 1，收到 {num_envs}")
    # 克隆的是整份 USD（这份场景是 22×22 m 的仓库），间距按场景足迹自动给，
    # 否则多个环境的墙体互相穿插，看起来像“只有一份场景”。
    spacing = float(env_spacing) if env_spacing is not None else default_env_spacing(spec.usd_path)
    cfg = authored_scene_cfg_class()(num_envs=count, env_spacing=spacing)
    cfg.stage = AssetBaseCfg(
        prim_path=scene_asset_expr(spec.asset_name),
        # 全部留空：rigid_props / mass_props / collision_props / articulation_props
        # 一旦填值就会覆盖 USD 里已经写好的物理，auto compute 质量也会被顶掉。
        spawn=sim_utils.UsdFileCfg(usd_path=spec.usd_path),
    )
    cfg.light = _light_cfg(light)
    spawns = spec.robot_spawns or ((spec.robot_spawn,) if spec.robot_spawn is not None else ())
    for spawn in spawns:
        setattr(cfg, spawn.name, _robot_cfg(spawn, spec.usd_path))
    return cfg
