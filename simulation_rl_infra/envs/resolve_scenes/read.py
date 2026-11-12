"""只读场景 USD。不创建仿真，不改文件。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from simulation_rl_infra.paths import assets_dir


def default_scene_usd() -> Path:
    """当前可直接打开并点 Play 的场景。"""
    return assets_dir() / "Sences" / "ConveyorBeltdemo.usd"


def resolve_scene_usd(usd_path: str | Path | None = None) -> Path:
    """解析场景 USD。省略路径时用 :func:`default_scene_usd`。"""
    path = Path(usd_path).expanduser() if usd_path else default_scene_usd()
    if not path.is_file():
        raise FileNotFoundError(f"场景 USD 不存在: {path}")
    return path.resolve()


@dataclass(frozen=True)
class PhysicsSceneFacts:
    prim_path: str
    gravity_direction: tuple[float, float, float]
    gravity_magnitude: float
    gpu_dynamics: bool | None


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
    return PhysicsSceneFacts(
        prim_path=str(prim.GetPath()),
        gravity_direction=(float(direction[0]), float(direction[1]), float(direction[2])),
        gravity_magnitude=float(magnitude),
        gpu_dynamics=None if gpu is None else bool(gpu),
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


def same_physics_scene(left: PhysicsSceneFacts, right: PhysicsSceneFacts) -> bool:
    if left.prim_path != right.prim_path or left.gpu_dynamics != right.gpu_dynamics:
        return False
    if any(abs(a - b) > 1.0e-6 for a, b in zip(left.gravity_direction, right.gravity_direction)):
        return False
    if math.isinf(left.gravity_magnitude) or math.isinf(right.gravity_magnitude):
        return math.copysign(1.0, left.gravity_magnitude) == math.copysign(1.0, right.gravity_magnitude)
    return abs(left.gravity_magnitude - right.gravity_magnitude) <= 1.0e-6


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


def zero_mass_collision_bodies(stage) -> list[str]:
    """质量和密度都不是正数、又带碰撞的动态刚体。

    点 Play 时 PhysX 解析器对这种刚体用默认密度乘碰撞体积。
    运动学传送带和已经写了质量的连杆不在这里。
    """
    from pxr import UsdPhysics

    paths: list[str] = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if prim.GetAttribute("physics:kinematicEnabled").Get():
            continue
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
    )
