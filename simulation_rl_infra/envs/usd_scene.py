"""从场景 USD 读取物理事实，并把遥操动作换成关节目标。

这里不创建仿真、不改 USD。关节刚度和阻尼只读出来做对照，不会写回。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simulation_rl_infra.paths import assets_dir
from simulation_rl_infra.robots.piper import bimanual_config

_PIPER = bimanual_config()
ARM_ACTION_SCALE = _PIPER.joint_action_scale()
LEFT_ARM_JOINTS = list(_PIPER.left_arm_joints)
RIGHT_ARM_JOINTS = list(_PIPER.right_arm_joints)
GRIPPER_OPEN = dict(_PIPER.gripper_open)
GRIPPER_CLOSE = dict(_PIPER.gripper_close)
ACTION_DIM = len(LEFT_ARM_JOINTS) + len(RIGHT_ARM_JOINTS) + 2


def default_teleop_usd() -> Path:
    """和 Isaac Sim 里直接打开后点 Play 的那份场景。"""
    return assets_dir() / "Sences" / "ConveyorBeltdemo.usd"


def resolve_teleop_usd(usd_path: str | Path | None = None) -> Path:
    path = Path(usd_path).expanduser() if usd_path else default_teleop_usd()
    if not path.is_file():
        raise FileNotFoundError(f"遥操场景 USD 不存在: {path}")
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


def load_physics_scene(usd_path: str | Path) -> PhysicsSceneFacts:
    from pxr import Usd

    stage = Usd.Stage.Open(str(resolve_teleop_usd(usd_path)))
    if stage is None:
        raise RuntimeError(f"无法打开场景 USD: {usd_path}")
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


def load_robot_drives(usd_path: str | Path, robot_prim: str = "/World/piper_dual") -> list[DriveJoint]:
    """读取已经写在关节上的驱动。返回值用弧度或米，和 PhysX 运行时一致。"""
    from pxr import Usd

    stage = Usd.Stage.Open(str(resolve_teleop_usd(usd_path)))
    if stage is None:
        raise RuntimeError(f"无法打开场景 USD: {usd_path}")
    joints = stage.GetPrimAtPath(f"{robot_prim}/joints")
    if not joints.IsValid():
        raise RuntimeError(f"{robot_prim}/joints 不存在，这份 USD 不能当作遥操场景打开")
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
        raise RuntimeError(f"{robot_prim} 上没有关节驱动，打开后点 Play 也不会有可遥操的机械臂")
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


def position_targets(action: np.ndarray, defaults: dict[str, float], drives: list[DriveJoint]) -> dict[str, float]:
    """把 14 维关节动作换成位置目标。不返回、不修改刚度或阻尼。"""
    raw = np.asarray(action, dtype=np.float32).reshape(-1)
    if raw.shape[0] != ACTION_DIM:
        raise ValueError(f"遥操动作应为 {ACTION_DIM} 维，收到 {raw.shape[0]}")
    by_name = {drive.name: drive for drive in drives}
    targets = {name: float(value) for name, value in defaults.items()}
    arm_names = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
    for index, name in enumerate(arm_names):
        drive = by_name[name]
        target = float(defaults[name]) + ARM_ACTION_SCALE * float(raw[index])
        targets[name] = float(np.clip(target, drive.lower, drive.upper))
    side_commands = (
        ("left_", GRIPPER_OPEN if float(raw[-2]) >= 0.0 else GRIPPER_CLOSE),
        ("right_", GRIPPER_OPEN if float(raw[-1]) >= 0.0 else GRIPPER_CLOSE),
    )
    for prefix, command in side_commands:
        for name, value in command.items():
            if not name.startswith(prefix) or name not in by_name:
                continue
            drive = by_name[name]
            targets[name] = float(np.clip(float(value), drive.lower, drive.upper))
    return targets
