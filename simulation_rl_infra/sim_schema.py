"""Isaac Lab 3 物理模式片段。

Lab 2 的 ``*PropertiesCfg`` 把多个 USD 命名空间捆在一个类里，3.2 会删掉。
生成器现在收片段列表：每个片段只写一个命名空间。
"""

from __future__ import annotations


def rigid_body_props(
    *,
    kinematic_enabled: bool | None = None,
    disable_gravity: bool | None = None,
    **physx,
):
    """刚体：``physics:*`` + ``physxRigidBody:*``。"""
    from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg
    from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

    usd = {"rigid_body_enabled": True}
    if kinematic_enabled is not None:
        usd["kinematic_enabled"] = kinematic_enabled
    fragments = [UsdPhysicsRigidBodyCfg(**usd)]
    body = {}
    if disable_gravity is not None:
        body["disable_gravity"] = disable_gravity
    body.update(physx)
    if body:
        fragments.append(PhysxRigidBodyCfg(**body))
    return fragments


def collision_props(*, contact_offset: float | None = None, rest_offset: float | None = None):
    """碰撞：``physics:*`` + ``physxCollision:*``。"""
    from isaaclab.sim.schemas import UsdPhysicsCollisionCfg
    from isaaclab_physx.sim.schemas import PhysxCollisionCfg

    physx = {}
    if contact_offset is not None:
        physx["contact_offset"] = contact_offset
    if rest_offset is not None:
        physx["rest_offset"] = rest_offset
    return [UsdPhysicsCollisionCfg(), PhysxCollisionCfg(**physx)]


def mass_props(mass: float):
    from isaaclab.sim.schemas import MassCfg

    return [MassCfg(mass=mass)]


def articulation_props(
    *,
    enabled_self_collisions: bool,
    solver_position_iteration_count: int,
    solver_velocity_iteration_count: int,
):
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg

    return [
        PhysxArticulationCfg(
            enabled_self_collisions=enabled_self_collisions,
            solver_position_iteration_count=solver_position_iteration_count,
            solver_velocity_iteration_count=solver_velocity_iteration_count,
        )
    ]


def rigid_material(**kwargs):
    from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg

    return PhysxRigidBodyMaterialCfg(**kwargs)


def set_disable_gravity(spawn, enabled: bool) -> None:
    from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

    for fragment in spawn.rigid_props:
        if isinstance(fragment, PhysxRigidBodyCfg):
            fragment.disable_gravity = enabled
            return
    raise RuntimeError("rigid_props 里没有 PhysxRigidBodyCfg")


def set_articulation_position_iterations(spawn, count: int) -> None:
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg

    for fragment in spawn.articulation_props:
        if isinstance(fragment, PhysxArticulationCfg):
            fragment.solver_position_iteration_count = count
            return
    raise RuntimeError("articulation_props 里没有 PhysxArticulationCfg")
