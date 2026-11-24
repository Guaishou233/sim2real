"""只读任务场景 USD。不创建仿真，不改文件。

这里读出的都是 Isaac Lab 重建场景时必须手动对齐的事实：``PhysicsScene``
的重力/求解器属性、刚体的质量来源、机器人的关节驱动。读文件时不需要 Kit。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from simulation_rl_infra.paths import assets_dir

# 场景 USD 的默认 prim。Isaac Lab 以引用方式把它挂到 ``{ENV_REGEX_NS}/<名字>`` 下。
SCENE_DEFAULT_PRIM = "/World"


def default_scene_usd() -> Path:
    """当前可直接打开并点 Play 的场景。"""
    return assets_dir() / "Sences" / "ConveyorBelt.usd"


def resolve_scene_usd(usd_path: str | Path | None = None) -> Path:
    """解析场景 USD。省略路径时用 :func:`default_scene_usd`。"""
    path = Path(usd_path).expanduser() if usd_path else default_scene_usd()
    if not path.is_file():
        raise FileNotFoundError(f"场景 USD 不存在: {path}")
    return path.resolve()


def scene_footprint(usd_path: str | Path | None = None) -> tuple[float, float]:
    """整个场景（默认 prim）的世界包围盒的 X/Y 尺寸。不启动仿真。"""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(resolve_scene_usd(usd_path)))
    prim = stage.GetDefaultPrim()
    if prim is None:
        return (0.0, 0.0)
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rng = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
    size = rng.GetMax() - rng.GetMin()
    return (float(size[0]), float(size[1]))


def default_env_spacing(usd_path: str | Path | None = None, *, margin: float = 4.0) -> float:
    """整场景按环境克隆时的建议间距：水平最大尺寸 + 余量。

    这份 USD 是 22 m × 22 m 的仓库，间距给 2 m 会让多个环境的墙互相穿插，
    看起来像「只有一个场景，只多了传送带和箱子」。
    """
    size_x, size_y = scene_footprint(usd_path)
    return float(max(size_x, size_y) + float(margin))


@dataclass(frozen=True)
class PhysicsSceneFacts:
    """``PhysicsScene`` prim 上已经写好的物理场景事实。

    ``gravity_magnitude`` 为 ``±inf`` 时表示 USD 没有指定重力，PhysX 用默认
    9.81 m/s²（方向沿舞台 up 轴向下）。``physx_attrs`` 是其余 ``physxScene:*``
    已写属性，按 ``(名字, 值)`` 保存，保证可哈希。
    """

    prim_path: str
    gravity_direction: tuple[float, float, float]
    gravity_magnitude: float
    gpu_dynamics: bool | None
    time_steps_per_second: int | None = None
    physx_attrs: tuple[tuple[str, Any], ...] = ()

    def attr(self, name: str, default: Any = None) -> Any:
        """取一个已写的 ``physxScene:*`` 属性。"""
        for key, value in self.physx_attrs:
            if key == name:
                return value
        return default

    @property
    def uses_default_gravity(self) -> bool:
        return math.isinf(self.gravity_magnitude)


@dataclass(frozen=True)
class LightFacts:
    """场景里那盏转场平行光。重建场景时用同样的参数补一盏。"""

    prim_path: str
    intensity: float
    color: tuple[float, float, float]
    angle: float
    position: tuple[float, float, float]
    rotation_wxyz: tuple[float, float, float, float]


@dataclass(frozen=True)
class DriveJoint:
    name: str
    prim_path: str
    motion: str
    lower: float
    upper: float
    stiffness: float
    damping: float
    target: float


@dataclass(frozen=True)
class SceneReadout:
    """一份场景 USD 里已经写好的物理事实。"""

    usd_path: str
    physics: PhysicsSceneFacts
    drives: tuple[DriveJoint, ...]
    robot_prim_path: str | None
    light: LightFacts | None = None


def physics_scene_facts(stage) -> PhysicsSceneFacts:
    from pxr import UsdPhysics

    scenes = [prim for prim in stage.Traverse() if prim.GetTypeName() == "PhysicsScene"]
    if len(scenes) != 1:
        paths = [str(prim.GetPath()) for prim in scenes]
        raise RuntimeError(f"场景 USD 应只有一个 PhysicsScene，实际是 {paths}")
    prim = scenes[0]
    scene = UsdPhysics.Scene(prim)
    direction = scene.GetGravityDirectionAttr().Get()
    magnitude = scene.GetGravityMagnitudeAttr().Get()
    gpu = prim.GetAttribute("physxScene:enableGPUDynamics").Get()
    steps = prim.GetAttribute("physxScene:timeStepsPerSecond").Get()
    attrs = []
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if not name.startswith("physxScene:"):
            continue
        if name in {"physxScene:enableGPUDynamics", "physxScene:timeStepsPerSecond"}:
            continue
        attrs.append((name, attr.Get()))
    return PhysicsSceneFacts(
        prim_path=str(prim.GetPath()),
        gravity_direction=(float(direction[0]), float(direction[1]), float(direction[2])),
        gravity_magnitude=float(magnitude),
        gpu_dynamics=None if gpu is None else bool(gpu),
        time_steps_per_second=None if steps is None else int(steps),
        physx_attrs=tuple(sorted(attrs)),
    )


def load_physics_scene(usd_path: str | Path | None = None) -> PhysicsSceneFacts:
    from pxr import Usd

    path = resolve_scene_usd(usd_path)
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"无法打开场景 USD: {path}")
    return physics_scene_facts(stage)


def _drive_motion(prim) -> str | None:
    schemas = set(prim.GetAppliedSchemas())
    if "PhysicsDriveAPI:angular" in schemas:
        return "revolute"
    if "PhysicsDriveAPI:linear" in schemas:
        return "prismatic"
    return None


def _si_limit(value, motion: str) -> float:
    number = float(value)
    if motion == "revolute":
        return math.radians(number)
    return number


def load_robot_drives(usd_path: str | Path | None = None, robot_prim: str = "/World/piper_dual") -> list[DriveJoint]:
    """读取已经写在关节上的驱动。返回值用弧度或米，和 PhysX 运行时一致。"""
    from pxr import Usd

    path = resolve_scene_usd(usd_path)
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"无法打开场景 USD: {path}")
    joints = stage.GetPrimAtPath(f"{robot_prim}/joints")
    if not joints.IsValid():
        raise RuntimeError(f"{robot_prim}/joints 不存在，这份 USD 不能当作可播放场景打开")
    drives: list[DriveJoint] = []
    for prim in joints.GetChildren():
        motion = _drive_motion(prim)
        if motion is None:
            continue
        prefix = "angular" if motion == "revolute" else "linear"
        lower = prim.GetAttribute("physics:lowerLimit").Get()
        upper = prim.GetAttribute("physics:upperLimit").Get()
        drives.append(
            DriveJoint(
                name=prim.GetName(),
                prim_path=str(prim.GetPath()),
                motion=motion,
                lower=_si_limit(lower, motion),
                upper=_si_limit(upper, motion),
                stiffness=float(prim.GetAttribute(f"drive:{prefix}:physics:stiffness").Get()),
                damping=float(prim.GetAttribute(f"drive:{prefix}:physics:damping").Get()),
                target=_si_limit(prim.GetAttribute(f"drive:{prefix}:physics:targetPosition").Get(), motion),
            )
        )
    if not drives:
        raise RuntimeError(f"{robot_prim} 上没有关节驱动，打开后点 Play 也不会有可驱动的机械臂")
    return drives


def load_default_light(usd_path: str | Path | None = None) -> LightFacts | None:
    """读场景里的平行光。没有就不补灯。"""
    from pxr import Usd, UsdGeom

    path = resolve_scene_usd(usd_path)
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        return None
    for prim in stage.Traverse():
        if prim.GetTypeName() != "DistantLight":
            continue
        get = lambda name: prim.GetAttribute(name).Get()  # noqa: E731
        position = (0.0, 0.0, 0.0)
        rotation = (1.0, 0.0, 0.0, 0.0)
        translate = prim.GetAttribute("xformOp:translate").Get()
        orient = prim.GetAttribute("xformOp:orient").Get()
        if translate is not None:
            position = (float(translate[0]), float(translate[1]), float(translate[2]))
        if orient is not None:
            imaginary = orient.GetImaginary()
            rotation = (
                float(orient.GetReal()),
                float(imaginary[0]),
                float(imaginary[1]),
                float(imaginary[2]),
            )
        elif UsdGeom.Xformable(prim):
            matrix = UsdGeom.Xformable(prim).GetLocalTransformation()
            quat = matrix.ExtractRotationQuat()
            imaginary = quat.GetImaginary()
            rotation = (float(quat.GetReal()), float(imaginary[0]), float(imaginary[1]), float(imaginary[2]))
        color = get("inputs:color") or (1.0, 1.0, 1.0)
        return LightFacts(
            prim_path=str(prim.GetPath()),
            intensity=float(get("inputs:intensity") or 0.0),
            color=(float(color[0]), float(color[1]), float(color[2])),
            angle=float(get("inputs:angle") or 1.0),
            position=position,
            rotation_wxyz=rotation,
        )
    return None


@dataclass(frozen=True)
class RobotSpawnPose:
    """由 USD 里左右机器人生成点推出的机器人根位姿。

    ``position`` 是左右点的中点，``rotation_wxyz`` 只取绕世界 Z 的偏航，
    让机器人局部 +Y（左侧基座）指向 USD 的 ``left`` 点。
    """

    position: tuple[float, float, float]
    rotation_wxyz: tuple[float, float, float, float]
    left_position: tuple[float, float, float]
    right_position: tuple[float, float, float]
    spacing: float


def robot_spawn_point_pose(
    usd_path: str | Path | None,
    prim_path: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """读取单个生成点的世界位置和完整朝向（wxyz），不修改 USD。"""
    from pxr import Usd, UsdGeom

    path = resolve_scene_usd(usd_path)
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"无法打开场景 USD: {path}")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"{path} 里没有机器人生成点 {prim_path!r}")
    xformable = UsdGeom.Xformable(prim)
    if not xformable:
        raise ValueError(f"机器人生成点 {prim_path!r} 不是可变换的 prim")
    matrix = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pos = matrix.ExtractTranslation()
    quat = matrix.RemoveScaleShear().ExtractRotationQuat()
    qx, qy, qz = quat.GetImaginary()
    return (float(pos[0]), float(pos[1]), float(pos[2])), (float(quat.GetReal()), float(qx), float(qy), float(qz))


def robot_spawn_pose(
    usd_path: str | Path | None,
    left_prim: str,
    right_prim: str,
    *,
    base_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> RobotSpawnPose:
    """读取 USD 里左右机器人生成点的世界变换，给出机器人根位姿。"""
    from pxr import Usd, UsdGeom

    path = resolve_scene_usd(usd_path)
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"无法打开场景 USD: {path}")

    def world_position(prim_path: str) -> tuple[float, float, float]:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise ValueError(f"{path} 里没有机器人生成点 {prim_path!r}")
        xformable = UsdGeom.Xformable(prim)
        if not xformable:
            raise ValueError(f"机器人生成点 {prim_path!r} 不是可变换的 prim")
        translation = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        return (float(translation[0]), float(translation[1]), float(translation[2]))

    left = world_position(left_prim)
    right = world_position(right_prim)
    dx = left[0] - right[0]
    dy = left[1] - right[1]
    horizontal = math.hypot(dx, dy)
    if horizontal <= 1.0e-6:
        raise ValueError(
            f"机器人左右生成点 {left_prim!r} / {right_prim!r} 在水平面上重合，无法确定朝向"
        )
    # 机器人局部 +Y 是左侧基座；让它指向 USD 的 left 点。
    yaw = math.atan2(-dx, dy)
    half = 0.5 * yaw
    qw, qz = math.cos(half), math.sin(half)
    # 四元数 q 与 -q 等价；统一成 w >= 0，180° 偏航时取 z=+1。
    if qw < -1.0e-12 or (abs(qw) <= 1.0e-12 and qz < 0.0):
        qw, qz = -qw, -qz
    position = (
        0.5 * (left[0] + right[0]) + float(base_offset[0]),
        0.5 * (left[1] + right[1]) + float(base_offset[1]),
        0.5 * (left[2] + right[2]) + float(base_offset[2]),
    )
    spacing = math.sqrt(dx * dx + dy * dy + (left[2] - right[2]) ** 2)
    return RobotSpawnPose(
        position=position,
        rotation_wxyz=(qw, 0.0, 0.0, qz),
        left_position=left,
        right_position=right,
        spacing=spacing,
    )


def saved_camera_view(usd_path: str | Path | None = None) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """读 ``customLayerData`` 里保存的透视相机，用于重建场景后回到同一视角。"""
    from pxr import Usd

    path = resolve_scene_usd(usd_path)
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        return None
    perspective = next((
        layer.customLayerData["cameraSettings"]["Perspective"]
        for layer in stage.GetLayerStack()
        if "Perspective" in layer.customLayerData.get("cameraSettings", {})
    ), None)
    if not perspective:
        return None
    position = perspective.get("position")
    target = perspective.get("target")
    if position is None or target is None:
        return None
    return (
        (float(position[0]), float(position[1]), float(position[2])),
        (float(target[0]), float(target[1]), float(target[2])),
    )


def _authored_float(prim, name: str) -> float | None:
    attr = prim.GetAttribute(name)
    if not attr.IsValid() or not attr.HasAuthoredValue():
        return None
    value = attr.Get()
    if value is None:
        return None
    return float(value)


def _has_collision(prim) -> bool:
    from pxr import Usd, UsdPhysics

    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if child.HasAPI(UsdPhysics.CollisionAPI):
            return True
    return False


def is_deformable_body(prim):
    # Standalone usd-core can read authored API names without loading Kit's schemas.
    return bool(prim) and "OmniPhysicsDeformableBodyAPI" in prim.GetPrimTypeInfo().GetAppliedAPISchemas()


def dynamic_body_prims(root, *, include_deformables=False):
    """Yield enabled rigid bodies and, when requested, deformable body roots."""
    from pxr import Usd, UsdPhysics

    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            body = UsdPhysics.RigidBodyAPI(prim)
            if body.GetRigidBodyEnabledAttr().Get() and not body.GetKinematicEnabledAttr().Get():
                yield prim
        elif include_deformables and is_deformable_body(prim):
            if prim.GetAttribute("omniphysics:deformableBodyEnabled").Get() is not False:
                yield prim


def auto_compute_mass_bodies(stage) -> list[str]:
    """质量和密度都不是正数、又带碰撞的动态刚体。

    点 Play 时 PhysX 解析器对这种刚体用默认密度乘碰撞体积。Isaac Lab 重建场景
    时必须保持这种 auto compute：不能给这些 prim 写 ``MassPropertiesCfg``，否则
    质量会被配置值顶掉。运动学传送带和已经写了质量的连杆不在这里。
    """
    paths: list[str] = []
    for prim in dynamic_body_prims(stage.GetDefaultPrim() or stage.GetPseudoRoot()):
        mass = _authored_float(prim, "physics:mass")
        density = _authored_float(prim, "physics:density")
        if (mass is not None and mass > 0.0) or (density is not None and density > 0.0):
            continue
        if not _has_collision(prim):
            continue
        paths.append(str(prim.GetPath()))
    return sorted(paths)


def read_scene(usd_path: str | Path | None = None, robot_prim_path: str | None = None) -> SceneReadout:
    """读取场景 USD 的物理场景；给出机器人根时再读关节驱动。不启动仿真。"""
    path = resolve_scene_usd(usd_path)
    drives = tuple(load_robot_drives(path, robot_prim_path)) if robot_prim_path else ()
    return SceneReadout(
        usd_path=str(path),
        physics=load_physics_scene(path),
        drives=drives,
        robot_prim_path=robot_prim_path,
        light=load_default_light(path),
    )
