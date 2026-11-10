"""把启动配置里的物理后端和解析器落到 Isaac Lab 的 ``sim.physics``。

RLinf 读 ``simulation_rl_infra/rlinf/configs/physics.yaml``，也可以在命令后追加 Hydra 覆盖。
<<<<<<< HEAD
``./scripts/train_rlinf.sh`` 接受 ``physics_backend=`` / ``physics_parser=``。
没有命令行覆盖时，也可以读环境变量 ``SIMRL_PHYSICS_BACKEND`` / ``SIMRL_PHYSICS_PARSER``。
=======
RSL-RL 读环境变量 ``SIMRL_PHYSICS_BACKEND`` / ``SIMRL_PHYSICS_PARSER``，
``./scripts/train_rsl_rl.sh`` 也接受同样的 ``physics_backend=`` / ``physics_parser=``。
>>>>>>> 575071c (修复openarm的urdf补上夹爪的质量和惯量。多后端接通rsl库)
创建环境前按组合换成对应配置：

- ``physx`` + ``physx``：保留任务自己写好的 PhysX 配置
- ``newton`` + ``newton``：Newton 自己的 USD 解析器。刚体求解用 Kamino；场景里有软体时改用 VBD
- ``newton`` + ``mujoco_warp``：Newton 后端，求解和 schema 走 MuJoCo Warp
"""

from __future__ import annotations

import os
from typing import Any

_PHYSX = "physx"
_NEWTON = "newton"
_MJWARP = "mujoco_warp"
_MJWARP_ALIASES = {"mujoco_warp", "mujocowarp", "mjwarp", "mujoco-warp"}


def resolve_physics_selection(backend: str, parser: str) -> str:
    """返回 ``physx``、``newton`` 或 ``newton_mjwarp``。无法配对时抛出 ``ValueError``。"""
    backend_name = str(backend).strip().lower()
    parser_name = str(parser).strip().lower().replace(" ", "")
    if backend_name == _PHYSX and parser_name == _PHYSX:
        return _PHYSX
    if backend_name == _NEWTON and parser_name == _NEWTON:
        return _NEWTON
    if backend_name == _NEWTON and parser_name in _MJWARP_ALIASES:
        return "newton_mjwarp"
    raise ValueError(
        f"不支持的物理组合 backend={backend!r} parser={parser!r}。"
        "可选组合：physx + physx，newton + newton，newton + mujoco_warp。"
    )


def physics_choice_from_cfg(cfg: Any) -> tuple[str, str]:
    """从 RLinf 的 env 配置读取后端和解析器。缺省是 PhysX。"""
    backend = _lookup(cfg, "physics_backend")
    parser = _lookup(cfg, "physics_parser")
    return backend or _PHYSX, parser or _PHYSX


def describe_physics_choice(cfg: Any) -> str:
    backend, parser = physics_choice_from_cfg(cfg)
    kind = resolve_physics_selection(backend, parser)
    return f"backend={backend} parser={parser} selection={kind}"


_kamino_mass_repair_installed = False


def repair_kamino_singular_bodies(builder: Any) -> int:
    """给挂在可动刚体上、惯量奇异的坐标系补极小质量。

    Kamino 不能积分这类零质量固定框（OpenArm 的 hand / ee_tcp）。
    焊在世界上的静态刚体保持原样。补上的质量是 1e-4 kg，不改变任务观测里的刚体名字。
    """
    import numpy as np
    import warp as wp
    from newton import JointType

    body_count = int(builder.body_count)
    if body_count <= 0:
        return 0
    fixed = int(JointType.FIXED)
    free = int(JointType.FREE)
    welded: dict[int, list[int]] = {}
    coupling = [0] * body_count
    for joint, parent, child in zip(builder.joint_type, builder.joint_parent, builder.joint_child, strict=True):
        parent_id = int(parent)
        child_id = int(child)
        kind = int(joint)
        if kind == fixed:
            welded.setdefault(parent_id, []).append(child_id)
            welded.setdefault(child_id, []).append(parent_id)
        elif kind == free and parent_id == -1:
            continue
        for endpoint in (parent_id, child_id):
            if endpoint >= 0:
                coupling[endpoint] += 1

    welded_to_world = {-1}
    stack = [-1]
    while stack:
        for neighbor in welded.get(stack.pop(), ()):
            if neighbor not in welded_to_world:
                welded_to_world.add(neighbor)
                stack.append(neighbor)

    mass = 1.0e-4
    radius = 1.0e-2
    inertia_diag = 0.4 * mass * radius * radius
    tiny_inertia = wp.mat33(inertia_diag, 0.0, 0.0, 0.0, inertia_diag, 0.0, 0.0, 0.0, inertia_diag)
    repaired = 0
    for index in range(body_count):
        if index in welded_to_world or coupling[index] == 0:
            continue
        body_mass = float(builder.body_mass[index])
        inertia = builder.body_inertia[index]
        matrix = np.array([[float(inertia[row, col]) for col in range(3)] for row in range(3)])
        if body_mass > 0.0 and np.linalg.matrix_rank(matrix, tol=1.0e-12) >= 3:
            continue
        builder._update_body_mass(index, mass, tiny_inertia, wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
        builder.body_lock_inertia[index] = True
        repaired += 1
    return repaired


def ensure_orphan_fixed_articulations(builder: Any) -> int:
    """把焊在世界上、但没有 articulation 的固定关节补成 articulation。

    Factory 螺栓只有一根 ``root_joint`` 固定关节。Newton 会导入这根关节和刚体，
    却不建 articulation，Isaac Lab 随后按 ``.../Bolt/root_joint`` 查找就会失败。
    """
    from newton import JointType

    assigned = getattr(builder, "joint_articulation", None)
    if not assigned:
        return 0
    fixed = int(JointType.FIXED)
    created = 0
    for index, owner in enumerate(list(assigned)):
        if int(owner) >= 0:
            continue
        if int(builder.joint_type[index]) != fixed or int(builder.joint_parent[index]) != -1:
            continue
        label = builder.joint_label[index]
        builder.add_articulation([index], label=label if isinstance(label, str) and label else None)
        created += 1
    if created:
        print(f"[simrl] 把 {created} 个焊在世界上的固定关节补成 articulation")
    return created


def install_kamino_body_mass_repair() -> None:
    """在 Newton 导入 USD 之后补质量，并补上缺失的固定关节 articulation。只安装一次。"""
    global _kamino_mass_repair_installed
    if _kamino_mass_repair_installed:
        return
    from newton import ModelBuilder

    original = ModelBuilder.add_usd

    def add_usd(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        repaired = repair_kamino_singular_bodies(self)
        if repaired:
            print(f"[simrl] 给 {repaired} 个零惯量固定框补了 1e-4 kg，避免求解器拒绝模型")
        ensure_orphan_fixed_articulations(self)
        return result

    ModelBuilder.add_usd = add_usd
    _kamino_mass_repair_installed = True


def enable_newton_scene_replication(env_cfg: Any) -> bool:
    """Newton 只有在复制物理时才会把每个 env 的关节导进求解器。"""
    scene = getattr(env_cfg, "scene", None)
    if scene is None or getattr(scene, "replicate_physics", True) is not False:
        return False
    scene.replicate_physics = True
    print("[simrl] Newton 需要复制物理场景，已把 replicate_physics 设为 True")
    return True


def scene_has_volume_deformable(env_cfg: Any) -> bool:
    scene = getattr(env_cfg, "scene", None)
    if scene is None:
        return False
    for asset in vars(scene).values():
        spawn = getattr(asset, "spawn", None)
        if spawn is None:
            continue
        if getattr(spawn, "volume_deformable_props", None) or getattr(spawn, "deformable_props", None):
            return True
    return False


def retarget_newton_deformables(env_cfg: Any) -> int:
    """把 PhysX 软体材料换成 Newton 的四面体材料。密度按杨氏模量旁边的缺省补上。"""
    from isaaclab_newton.sim.schemas import NewtonDeformableBodyPropertiesCfg
    from isaaclab_newton.sim.spawners.materials import NewtonDeformableBodyMaterialCfg

    scene = getattr(env_cfg, "scene", None)
    if scene is None:
        return 0
    retargeted = 0
    for asset in vars(scene).values():
        spawn = getattr(asset, "spawn", None)
        if spawn is None:
            continue
        if not (getattr(spawn, "volume_deformable_props", None) or getattr(spawn, "deformable_props", None)):
            continue
        material = getattr(spawn, "physics_material", None)
        young = float(getattr(material, "youngs_modulus", None) or 9.0e3)
        poisson = float(getattr(material, "poissons_ratio", None) or 0.42)
        poisson = min(max(poisson, 0.0), 0.45)
        lame_mu = young / (2.0 * (1.0 + poisson))
        lame_lambda = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        density = getattr(material, "density", None)
        # volume_deformable_props 只接受 fragment。Newton 的属性配置走 legacy 的 deformable_props。
        if hasattr(spawn, "volume_deformable_props"):
            spawn.volume_deformable_props = None
        spawn.deformable_props = NewtonDeformableBodyPropertiesCfg()
        spawn.physics_material = NewtonDeformableBodyMaterialCfg(
            density=190.0 if density is None else float(density),
            k_mu=lame_mu,
            k_lambda=lame_lambda,
            k_damp=20.0,
        )
        retargeted += 1
    if retargeted:
        print(f"[simrl] 已把 {retargeted} 个软体换成 Newton 四面体材料")
    return retargeted


def apply_physics_selection(env_cfg: Any, backend: str, parser: str) -> str:
    """按组合替换 ``env_cfg.sim.physics``。PhysX 组合保持任务原配置。"""
    kind = resolve_physics_selection(backend, parser)
    if kind == _PHYSX:
        return kind
    install_kamino_body_mass_repair()
    enable_newton_scene_replication(env_cfg)
    deformable = scene_has_volume_deformable(env_cfg)
    if deformable:
        retarget_newton_deformables(env_cfg)
    if kind == _NEWTON and deformable:
        from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg

        # Kamino 明确拒绝四面体。软体走 Newton 自己的 VBD。
        env_cfg.sim.physics = NewtonCfg(
            solver_cfg=VBDSolverCfg(iterations=20),
            num_substeps=2,
            use_cuda_graph=True,
        )
        print("[simrl] 软体场景使用 Newton VBD。Kamino 不积分四面体。")
        return "newton_vbd"
    if kind == _NEWTON:
        from isaaclab_newton.physics import KaminoPADMMSolverCfg, NewtonCfg

<<<<<<< HEAD
        # The warehouse mesh count overestimates simultaneous contacts; unrestricted
        # allocation overflows Warp's 32-bit array dimensions in the Kamino solver.
        env_cfg.sim.physics = NewtonCfg(
            solver_cfg=KaminoPADMMSolverCfg(sparse_jacobian=True, integrator="euler", max_contacts_per_world=2048),
=======
        env_cfg.sim.physics = NewtonCfg(
            solver_cfg=KaminoPADMMSolverCfg(sparse_jacobian=True),
>>>>>>> 575071c (修复openarm的urdf补上夹爪的质量和惯量。多后端接通rsl库)
            use_cuda_graph=True,
        )
        return kind
    from isaaclab_newton.physics import (
        MJWarpSolverCfg,
        NewtonCfg,
        NewtonCollisionPipelineCfg,
        NewtonShapeCfg,
    )

    # 接触密集的抓取场景用隐式积分和 Newton 碰撞管线，避免 MuJoCo 默认欧拉积分把观测打成 NaN。
    env_cfg.sim.physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            solver="newton",
            integrator="implicitfast",
            njmax=300,
            nconmax=200,
            impratio=10.0,
            cone="elliptic",
            update_data_interval=2,
            iterations=100,
            # 15 步线搜索在螺纹和抓取接触上会耗尽，MuJoCo 会按环境刷屏。
            # 50 是 MJWarpSolverCfg 的默认值。
            ls_iterations=50,
            use_mujoco_contacts=False,
            ccd_iterations=35,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(),
        default_shape_cfg=NewtonShapeCfg(),
        num_substeps=2,
        use_cuda_graph=True,
    )
    return kind


def apply_physics_from_environ(env_cfg: Any) -> str:
    """按 ``SIMRL_PHYSICS_BACKEND`` / ``SIMRL_PHYSICS_PARSER`` 改仿真配置。缺省 PhysX。"""
    backend = os.environ.get("SIMRL_PHYSICS_BACKEND", _PHYSX)
    parser = os.environ.get("SIMRL_PHYSICS_PARSER", _PHYSX)
    kind = apply_physics_selection(env_cfg, backend, parser)
    physics_cfg = getattr(getattr(env_cfg, "sim", None), "physics", None)
    solver_cfg = getattr(physics_cfg, "solver_cfg", None)
    solver = getattr(solver_cfg, "solver_type", "") if solver_cfg is not None else ""
    if not solver or solver == "None":
        solver = type(solver_cfg).__name__ if solver_cfg is not None else kind
    print(
        f"[simrl] physics backend={backend} parser={parser} "
        f"selection={kind} cfg={type(physics_cfg).__name__} solver={solver or kind}"
    )
    return kind


def _lookup(cfg: Any, key: str) -> str | None:
    value = _read(cfg, key)
    if value is not None:
        return value
    return _read(_child(cfg, "init_params"), key)


def _child(cfg: Any, key: str) -> Any:
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        return cfg.get(key)
    get = getattr(cfg, "get", None)
    if callable(get):
        try:
            if key not in cfg:
                return None
        except TypeError:
            return getattr(cfg, key, None)
        return get(key)
    return getattr(cfg, key, None)


def _read(cfg: Any, key: str) -> str | None:
    value = _child(cfg, key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None
