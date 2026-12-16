"""每个任务进入哪一份场景 USD、用哪套物理、挂哪台机器人。

配置的唯一来源是 ``simulation_rl_infra/rlinf/configs/env/<task>_<robot>.yaml``。
强化学习、策略脚本、遥操三条线路都从同一份文件读取，避免三份配置各自跑偏。

没有配置文件时回退到下面的 ``_SCENES`` 表（只保留历史任务，方便旧测试/旧脚本）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any, cast

import yaml

from simulation_rl_infra.paths import assets_dir, repo_root
from simulation_rl_infra.robots import get_robot_asset, resolve_robot_asset_id

from .read import read_scene, resolve_scene_usd, robot_spawn_point_pose, robot_spawn_pose

# 兜底表：相对 assets 目录。新任务请写 rlinf/configs/env/<task>_<robot>.yaml。
_SCENES = {
    ("box_flip", "piper"): ("Sences/ConveyorBelt.usd", ""),
}

TASK_CONFIG_DIR = Path(__file__).resolve().parents[2] / "rlinf" / "configs" / "env"
DEFAULT_ROBOT_PRIM = "{ENV_REGEX_NS}/Robot"
DEFAULT_SCENE_ASSET_NAME = "ConveyorBelt"
DEFAULT_TASK_CONFIGS = {"box_flip": "box_flip_piper.yaml", "pick_place": "pick_place_piper.yaml"}


@dataclass(frozen=True)
class PhysicsChoice:
    """任务配置里的物理选择。场景级刚体参数仍以 USD 的 ``PhysicsScene`` 为准。"""

    backend: str = "physx"
    parser: str = "physx"
    device: str | None = None


@dataclass(frozen=True)
class RobotSpawnCfg:
    """从机器人资产适配器生成的机型配置。

    USD 里已经带机械臂时，``robot_prim_path`` 指向 USD 的机器人根，不需要这里的
    spawn 配置；USD 里没有机械臂时由这里把 Asset Adapter 的 ArticulationCfg 挂进
    ``InteractiveScene``。``base_rot`` 是 wxyz，和 USD 的 ``xformOp:orient`` 一致。
    """

    asset_id: str
    prim_path: str = DEFAULT_ROBOT_PRIM
    base_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    control: str = "joint"
    active_side: str | None = None
    left_point: str = ""
    right_point: str = ""
    name: str = "robot"
    side: str = ""
    spawn_point: str = ""
    self_collisions: bool = True
    arm_spacing: float | None = None
    initial_joint_positions: tuple[tuple[str, float], ...] = ()
    arm_gravity_feedforward: bool = False


@dataclass(frozen=True)
class TaskSceneSpec:
    task: str
    robot: str
    usd_path: str
    robot_prim_path: str
    robot_spawn: RobotSpawnCfg | None = None
    robot_spawns: tuple[RobotSpawnCfg, ...] = ()
    physics: PhysicsChoice = PhysicsChoice()
    env_spacing: float | None = None
    instruction: str = ""
    asset_name: str = DEFAULT_SCENE_ASSET_NAME
    control_hz: float | None = None


def task_config_path(task: str, robot: str | None = None) -> Path:
    """优先显式任务/机型配置，否则复用任务的唯一场景配置。"""
    if robot and (TASK_CONFIG_DIR / f"{task}_{robot}.yaml").is_file():
        return TASK_CONFIG_DIR / f"{task}_{robot}.yaml"
    if (TASK_CONFIG_DIR / f"{task}.yaml").is_file():
        return TASK_CONFIG_DIR / f"{task}.yaml"
    return TASK_CONFIG_DIR / DEFAULT_TASK_CONFIGS.get(task, f"{task}_{robot}.yaml")


def load_task_config(task: str, robot: str | None = None) -> dict[str, Any]:
    """读取任务配置；没有文件时返回空字典。"""
    path = task_config_path(task, robot)
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"任务配置 {path} 必须是 YAML 映射")
    return data


def _as_floats(value: Any, length: int, default: tuple[float, ...], name: str) -> tuple[float, ...]:
    if value is None:
        return default
    values = tuple(float(item) for item in value)
    if len(values) != length:
        raise ValueError(f"{name} 需要 {length} 个数，收到 {values}")
    return values


def _scene_path(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    # 先按仓库根解析（assets/Sences/...），再兼容相对 assets 目录的旧写法。
    root_candidate = repo_root() / path
    if root_candidate.is_file():
        return root_candidate
    return assets_dir() / path


def scene_for_backend(spec: TaskSceneSpec, backend: str) -> TaskSceneSpec:
    """Select the backend's view of the configured warehouse. Keep custom stages explicit."""
    scene = load_task_config(spec.task, spec.robot).get("scene") or {}
    alternate = (scene.get("usd_by_backend") or {}).get(backend.lower())
    if alternate and scene.get("usd"):
        configured = _scene_path(scene["usd"]).resolve()
        if Path(spec.usd_path).resolve() == configured:
            return replace(spec, usd_path=str(resolve_scene_usd(_scene_path(alternate))))
    return spec


def _scene_expr(raw: dict[str, Any]) -> str:
    scene = raw.get("scene") or {}
    asset_name = str(scene.get("asset_name") or DEFAULT_SCENE_ASSET_NAME)
    return f"{{ENV_REGEX_NS}}/{asset_name}"


def _point_child_prim(scene_expr: str, point_path: str, child_name: str) -> str:
    if point_path != "/World" and not point_path.startswith("/World/"):
        raise ValueError(f"生成点 {point_path!r} 必须以 /World 开头")
    return f"{scene_expr}{point_path[len('/World'):]}/{child_name}"


def _scene_arm_spacing(block: dict[str, Any], asset_id: str, scene_path: Path) -> Any:
    """按机型和 USD 图层选择臂座间距。派生试验层继承源场景的标定。"""
    default = block.get("arm_spacing")
    by_asset = block.get("arm_spacing_by_scene", {})
    if not isinstance(by_asset, dict):
        raise ValueError("robot.arm_spacing_by_scene 需要按机型配置场景路径和间距")
    entries = by_asset.get(asset_id, {})
    if not isinstance(entries, dict) or any(not isinstance(key, str) or not key for key in entries):
        raise ValueError(f"robot.arm_spacing_by_scene.{asset_id} 需要按场景路径配置间距")
    if not entries:
        return default

    from pxr import Usd

    overrides = {str(_scene_path(key).resolve()): value for key, value in entries.items()}
    stage = Usd.Stage.Open(str(scene_path), load=Usd.Stage.LoadNone)
    # 只匹配本场景及其子层，按 USD 强到弱排列，不匹配同名文件或引用的道具。
    for layer in stage.GetLayerStack(False):
        if layer.realPath in overrides:
            return overrides[layer.realPath]
    return default


def _resolve_robot_spawns(
    raw: dict[str, Any],
    task: str,
    robot: str,
    scene_path: Path,
) -> tuple[RobotSpawnCfg, ...]:
    init = raw.get("init_params") or {}
    block = raw.get("robot")
    if isinstance(block, str):
        block = {"name": block, "asset_id": init.get("robot_asset_id") or f"{block}_bi"}
    if not isinstance(block, dict):
        block = {}
    mode = str(block.get("mode", "single")).lower()
    split = mode in {"split", "dual", "separate", "two_arm"}
    enabled = block.get("spawn", block.get("enabled", bool(block)))
    if not bool(enabled):
        return ()
    asset_id = resolve_robot_asset_id(str(
        block.get("asset_id") or init.get("robot_asset_id") or block.get("name") or robot
    ))
    asset = get_robot_asset(asset_id)
    control = str(block.get("control", "joint")).lower()
    if control not in {"joint", "ik", "none"}:
        raise ValueError(f"{task}/{robot} 的 robot.control 只能是 joint / ik / none，收到 {control!r}")
    active = block.get("active_side")
    active_side = None if active is None else str(active)
    self_collisions = block.get("self_collisions", True)
    if not isinstance(self_collisions, bool):
        raise ValueError(f"{task}/{robot} 的 robot.self_collisions 必须是布尔值")
    feedforward = block.get("arm_gravity_feedforward", {})
    if not isinstance(feedforward, dict) or not all(isinstance(v, bool) for v in feedforward.values()):
        raise ValueError("robot.arm_gravity_feedforward 必须按机器人资产名配置布尔值")
    arm_gravity_feedforward = feedforward.get(asset_id, False)
    positions_by_asset = block.get("initial_joint_positions", {})
    if not isinstance(positions_by_asset, dict):
        raise ValueError("robot.initial_joint_positions 必须按机器人资产名配置")
    positions = positions_by_asset.get(asset_id, {})
    if not isinstance(positions, dict) or any(
        not isinstance(name, str) or not isinstance(value, (int, float))
        or isinstance(value, bool) or not math.isfinite(value) for name, value in positions.items()
    ):
        raise ValueError(f"robot.initial_joint_positions.{asset_id} 必须是关节名到有限数值的映射")
    initial_positions = tuple(positions.items())
    arm_spacing = _scene_arm_spacing(block, asset_id, scene_path)
    if arm_spacing is not None:
        if (isinstance(arm_spacing, bool) or not isinstance(arm_spacing, (int, float))
                or not math.isfinite(arm_spacing) or arm_spacing <= 0):
            raise ValueError("robot.arm_spacing 必须是正的有限数值（米），或 null 保留资产间距")
        if split:
            raise ValueError("robot.arm_spacing 仅用于单个双臂机器人实例，不支持 split 模式")
        if set(asset.arm_mount_joint_paths) != {"left", "right"}:
            raise ValueError(f"{asset_id} 尚未配置左右臂座固定关节，不支持 robot.arm_spacing")
        arm_spacing = float(arm_spacing)

    points = block.get("spawn_points") or {}
    if not isinstance(points, dict):
        raise ValueError(f"{task}/{robot} 的 robot.spawn_points 必须是 left/right 映射")
    left_point = str(points.get("left") or block.get("left_point") or "")
    right_point = str(points.get("right") or block.get("right_point") or "")
    spawn_point = str(block.get("spawn_point") or "")
    if spawn_point:
        if split or left_point or right_point:
            raise ValueError(f"{task}/{robot} 的 robot.spawn_point 不能与 split 或左右生成点同时配置")
        point_pos, point_rot = robot_spawn_point_pose(scene_path, spawn_point)
        offset = _as_floats(block.get("base_offset"), 3, (0.0, 0.0, 0.0), "robot.base_offset")
        return (
            RobotSpawnCfg(
                asset_id=asset_id,
                prim_path=_point_child_prim(_scene_expr(raw), spawn_point, str(block.get("child_prim") or asset.workspace_name())),
                base_pos=tuple(point_pos[i] + offset[i] for i in range(3)),
                base_rot=point_rot,
                control=control,
                active_side=active_side,
                spawn_point=spawn_point,
                self_collisions=self_collisions,
                arm_spacing=arm_spacing,
                initial_joint_positions=initial_positions,
                arm_gravity_feedforward=arm_gravity_feedforward,
            ),
        )
    if bool(left_point) != bool(right_point):
        raise ValueError(f"{task}/{robot} 的 robot.spawn_points 必须同时给 left 和 right")

    if split:
        if not (left_point and right_point):
            raise ValueError(f"{task}/{robot} 的 robot.mode=split 需要 left/right 两个生成点")
        offset = cast(
            tuple[float, float, float],
            _as_floats(block.get("base_offset"), 3, (0.0, 0.0, 0.0), "robot.base_offset"),
        )
        pose = robot_spawn_pose(scene_path, left_point, right_point)
        child = block.get("child_prims") or {}
        if not isinstance(child, dict):
            raise ValueError(f"{task}/{robot} 的 robot.child_prims 必须是 left/right 映射")
        left_child = str(child.get("left") or f"{asset.workspace_name()}_left")
        right_child = str(child.get("right") or f"{asset.workspace_name()}_right")
        scene_expr = _scene_expr(raw)
        return (
            RobotSpawnCfg(
                name="robot_left",
                side="left",
                asset_id=asset_id,
                prim_path=_point_child_prim(scene_expr, left_point, left_child),
                base_pos=tuple(pose.left_position[i] + offset[i] for i in range(3)),  # type: ignore[arg-type]
                base_rot=pose.rotation_wxyz,
                control=control,
                active_side=active_side,
                left_point=left_point,
                right_point=right_point,
                self_collisions=self_collisions,
                initial_joint_positions=initial_positions,
                arm_gravity_feedforward=arm_gravity_feedforward,
            ),
            RobotSpawnCfg(
                name="robot_right",
                side="right",
                asset_id=asset_id,
                prim_path=_point_child_prim(scene_expr, right_point, right_child),
                base_pos=tuple(pose.right_position[i] + offset[i] for i in range(3)),  # type: ignore[arg-type]
                base_rot=pose.rotation_wxyz,
                control=control,
                active_side=active_side,
                left_point=left_point,
                right_point=right_point,
                self_collisions=self_collisions,
                initial_joint_positions=initial_positions,
                arm_gravity_feedforward=arm_gravity_feedforward,
            ),
        )

    base_pos = _as_floats(block.get("base_pos"), 3, (0.0, 0.0, 0.0), "robot.base_pos")
    base_rot = _as_floats(block.get("base_rot"), 4, (1.0, 0.0, 0.0, 0.0), "robot.base_rot")
    if left_point and right_point:
        offset = cast(
            tuple[float, float, float],
            _as_floats(block.get("base_offset"), 3, (0.0, 0.0, 0.0), "robot.base_offset"),
        )
        pose = robot_spawn_pose(
            scene_path,
            left_point,
            right_point,
            base_offset=offset,
        )
        base_pos, base_rot = pose.position, pose.rotation_wxyz

    return (
        RobotSpawnCfg(
            name="robot",
            side="",
            asset_id=asset_id,
            prim_path=str(block.get("prim") or block.get("prim_path") or DEFAULT_ROBOT_PRIM),
            base_pos=cast(tuple[float, float, float], base_pos),
            base_rot=cast(tuple[float, float, float, float], base_rot),
            control=control,
            active_side=active_side,
            left_point=left_point,
            right_point=right_point,
            self_collisions=self_collisions,
            arm_spacing=arm_spacing,
            initial_joint_positions=initial_positions,
            arm_gravity_feedforward=arm_gravity_feedforward,
        ),
    )


def resolve_task_scene(
    task: str, robot: str | None = None, usd_path: str | Path | None = None,
    *, robot_asset_id: str | None = None,
) -> TaskSceneSpec:
    """读取任务配置里的场景 USD / 物理 / 机器人。显式 USD 路径优先。不启动仿真。"""
    raw = load_task_config(task, robot)
    if not raw and (task, robot) not in _SCENES:
        raise KeyError(f"Unknown task/robot pair {(task, robot)}; missing {task_config_path(task, robot)}")
    # 没有独立机型配置时，显式机型复用任务场景，只替换资产。默认调用完全由 YAML 决定。
    if robot_asset_id is None and robot and not (TASK_CONFIG_DIR / f"{task}_{robot}.yaml").is_file():
        robot_asset_id = resolve_robot_asset_id(robot)
    if robot_asset_id is not None:
        block = raw.get("robot") or {}
        block = dict(block) if isinstance(block, dict) else {}
        block["asset_id"] = resolve_robot_asset_id(robot_asset_id)
        raw = {**raw, "robot": block}
    try:
        fallback = _SCENES[(task, robot)]
    except KeyError as exc:
        if not raw:
            raise KeyError(
                f"Unknown task/robot pair {(task, robot)}, expect one of {list(_SCENES)} "
                f"or {task_config_path(task, robot)}"
            ) from exc
        fallback = ("Sences/ConveyorBelt.usd", "")

    scene = raw.get("scene") or {}
    init = raw.get("init_params") or {}
    physics = raw.get("physics") or {}
    path = resolve_scene_usd(usd_path or _scene_path(scene.get("usd") or fallback[0]))
    robot_prim = str(scene.get("robot_prim") or scene.get("robot_prim_path") or fallback[1] or "")
    spawns = _resolve_robot_spawns(raw, task, robot, path)
    primary = spawns[0] if spawns else None
    readout = read_scene(path, robot_prim_path=None if spawns else (robot_prim or None))
    return TaskSceneSpec(
        task=task,
        robot=(get_robot_asset(primary.asset_id).workspace_name() if primary else (robot or "")),
        usd_path=readout.usd_path,
        robot_prim_path=robot_prim,
        robot_spawn=primary,
        robot_spawns=spawns,
        physics=PhysicsChoice(
            backend=str(physics.get("backend") or init.get("physics_backend") or "physx"),
            parser=str(physics.get("parser") or init.get("physics_parser") or "physx"),
            device=physics.get("device") or init.get("device"),
        ),
        env_spacing=None if scene.get("env_spacing") is None else float(scene["env_spacing"]),
        instruction=str(init.get("task_description") or raw.get("instruction") or ""),
        asset_name=str(scene.get("asset_name") or DEFAULT_SCENE_ASSET_NAME),
        control_hz=physics.get("control_hz"),
    )
