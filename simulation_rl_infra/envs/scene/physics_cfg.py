"""把 USD 里写好的物理场景翻译成 Isaac Lab 的 ``SimulationCfg`` / ``PhysxCfg``。

Isaac Lab 的 ``SimulationContext`` 会删掉 USD 里的 ``PhysicsScene`` 再新建一个，
所以场景级物理必须在这里显式对齐，否则强化学习/脚本/遥操的结果会和 Isaac Sim
里点 Play 分叉。

对齐边界：

- 保真：重力、时间步、GPU 动力学、求解器类型、迭代次数、CCD、稳定化、
  反弹阈值、摩擦偏移/合并距离、默认物理材质。
- 不保真：``physicsScene:*`` 之外的面板级渲染设置；GPU 缓冲区容量（只影响
  上限，不影响动力学）。
- 刚体级物理（质量/惯量/碰撞/材质/关节驱动）不在这里写，由 USD 引用保留。
"""

from __future__ import annotations

import math
from typing import Any

from .read import PhysicsSceneFacts

DEFAULT_TIME_STEP = 1.0 / 60.0
DEFAULT_GRAVITY = (0.0, 0.0, -9.81)
_GRAVITY_EPS = 1.0e-9


def physics_steps_per_action(physics_dt: float, control_hz: float | None) -> int:
    if control_hz is None:
        return 1
    if not math.isfinite(control_hz) or control_hz <= 0:
        raise ValueError("control_hz must be positive and finite")
    frames = round(1.0 / (control_hz * physics_dt))
    if frames < 1 or abs(frames * physics_dt * control_hz - 1.0) > 1.e-5:
        raise ValueError("control_hz must divide the USD physics frequency")
    return frames


def dt_from_facts(facts: PhysicsSceneFacts) -> float:
    """USD 没写 ``timeStepsPerSecond`` 时用 Isaac Sim 默认的 60 Hz。"""
    steps = facts.time_steps_per_second
    if steps is None or steps <= 0:
        return DEFAULT_TIME_STEP
    return 1.0 / float(steps)


def gravity_from_facts(facts: PhysicsSceneFacts) -> tuple[float, float, float]:
    """把 ``gravityDirection`` / ``gravityMagnitude`` 变成 Isaac Lab 的向量。

    ``-inf`` 是 Isaac Sim 面板的"用默认重力"，PhysX 解析成沿 up 轴向下 9.81。
    ``0`` 是明确关闭重力。其余按 ``direction * magnitude``。
    """
    magnitude = float(facts.gravity_magnitude)
    if math.isinf(magnitude):
        return DEFAULT_GRAVITY
    if abs(magnitude) <= _GRAVITY_EPS:
        return (0.0, 0.0, 0.0)
    direction = tuple(float(value) for value in facts.gravity_direction)
    norm = math.sqrt(sum(value * value for value in direction))
    if norm <= _GRAVITY_EPS:
        return (0.0, 0.0, -abs(magnitude))
    return (
        direction[0] / norm * magnitude,
        direction[1] / norm * magnitude,
        direction[2] / norm * magnitude,
    )


def _bool_attr(facts: PhysicsSceneFacts, name: str, default: bool) -> bool:
    value = facts.attr(name, default)
    return bool(value)


def _float_attr(facts: PhysicsSceneFacts, name: str, default: float) -> float:
    value = facts.attr(name, default)
    return float(value)


def _int_attr(facts: PhysicsSceneFacts, name: str, default: int) -> int:
    value = facts.attr(name, default)
    return int(value)


def physx_kwargs_from_facts(facts: PhysicsSceneFacts) -> dict[str, Any]:
    """把已写的 ``physxScene:*`` 属性映射成 ``PhysxCfg`` 字段。

    GPU 缓冲区容量不映射：它们只决定上限，改了不会改变同一场景的动力学。
    """
    solver = str(facts.attr("physxScene:solverType", "TGS")).upper()
    return {
        "solver_type": 0 if solver == "PGS" else 1,
        "solve_articulation_contact_last": _bool_attr(facts, "physxScene:solveArticulationContactLast", False),
        "min_position_iteration_count": _int_attr(facts, "physxScene:minPositionIterationCount", 1),
        "max_position_iteration_count": _int_attr(facts, "physxScene:maxPositionIterationCount", 255),
        "min_velocity_iteration_count": _int_attr(facts, "physxScene:minVelocityIterationCount", 0),
        "max_velocity_iteration_count": _int_attr(facts, "physxScene:maxVelocityIterationCount", 255),
        "enable_ccd": _bool_attr(facts, "physxScene:enableCCD", False),
        "enable_stabilization": _bool_attr(facts, "physxScene:enableStabilization", False),
        "enable_enhanced_determinism": _bool_attr(facts, "physxScene:enableEnhancedDeterminism", False),
        "enable_external_forces_every_iteration": _bool_attr(
            facts, "physxScene:enableExternalForcesEveryIteration", True
        ),
        "bounce_threshold_velocity": _float_attr(facts, "physxScene:bounceThreshold", 0.5),
        "friction_offset_threshold": _float_attr(facts, "physxScene:frictionOffsetThreshold", 0.04),
        "friction_correlation_distance": _float_attr(facts, "physxScene:frictionCorrelationDistance", 0.025),
    }


def build_simulation_cfg(
    facts: PhysicsSceneFacts,
    *,
    device: str = "cuda:0",
    physics_prim_path: str | None = None,
) -> Any:
    """按 USD 事实构造 ``SimulationCfg``。

    ``physics_material`` 用 Isaac Lab 的默认材质（静摩擦 0.5 / 动摩擦 0.5 /
    恢复 0），供未绑定物理材质的形状使用。盒子的材质由 USD 引用。
    """
    from isaaclab.sim import SimulationCfg
    from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialBaseCfg
    from isaaclab_physx.physics import PhysxCfg

    if not device.startswith("cuda") and facts.gpu_dynamics is True:
        raise ValueError(
            f"场景 USD 要求 PhysX GPU 动力学，但 device={device!r}。"
            "请用 cuda 设备，或先改 USD 里的 physxScene:enableGPUDynamics。"
        )
    if device.startswith("cuda") and facts.gpu_dynamics is False:
        raise ValueError(
            "场景 USD 关闭了 physxScene:enableGPUDynamics，Isaac Lab 的 cuda 设备会打开它。"
            "请改 USD，或显式传 cpu 设备。"
        )
    return SimulationCfg(
        device=device,
        dt=dt_from_facts(facts),
        gravity=gravity_from_facts(facts),
        physics_prim_path=physics_prim_path or facts.prim_path,
        physics_material=RigidBodyMaterialBaseCfg(),
        physics=PhysxCfg(**physx_kwargs_from_facts(facts)),
    )


def simulation_mismatches(cfg: Any, facts: PhysicsSceneFacts) -> list[str]:
    """返回 ``SimulationCfg`` 与 USD 事实不一致的项，空列表表示对齐。"""
    problems: list[str] = []
    expected_dt = dt_from_facts(facts)
    if abs(float(cfg.dt) - expected_dt) > 1.0e-9:
        problems.append(f"dt: cfg={cfg.dt} usd={expected_dt}")
    expected_gravity = gravity_from_facts(facts)
    actual_gravity = tuple(float(value) for value in cfg.gravity)
    if any(abs(a - b) > 1.0e-6 for a, b in zip(actual_gravity, expected_gravity)):
        problems.append(f"gravity: cfg={actual_gravity} usd={expected_gravity}")
    if facts.gpu_dynamics is not None:
        wants_gpu = bool(str(cfg.device).startswith("cuda"))
        if wants_gpu != facts.gpu_dynamics:
            problems.append(f"gpu_dynamics: cfg={wants_gpu} usd={facts.gpu_dynamics}")
    expected_prim = facts.prim_path
    if str(cfg.physics_prim_path) != expected_prim:
        problems.append(f"physics_prim_path: cfg={cfg.physics_prim_path} usd={expected_prim}")
    return problems


def assert_simulation_matches_usd(cfg: Any, facts: PhysicsSceneFacts) -> None:
    """物理场景和 USD 不一致时直接失败，避免静默分叉。"""
    problems = simulation_mismatches(cfg, facts)
    if problems:
        raise RuntimeError("SimulationCfg 和场景 USD 不一致：" + "；".join(problems))
