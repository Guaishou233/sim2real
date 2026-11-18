"""将资产中挂到非刚体 Xform 的固定基座锚点转换为当前环境的世界锚点。"""

from __future__ import annotations


def spawn_mounted_robot(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """克隆前过滤源碰撞体，克隆后规范基座；原始 USD 保持只读。"""
    from isaaclab.sim.utils import clone

    # spawn_from_usd 自身已经带 clone 装饰器，在它返回后改源 prim 就太晚了：
    # 其余环境及 PhysX 复制模板已经生成。把过滤放进一次标准 clone 调用内部。
    prim = clone(_spawn_robot_source)(
        prim_path, cfg, translation=translation, orientation=orientation, **kwargs,
    )
    prepare_robot_mounts(prim.GetStage(), (str(prim.GetPath()),))
    return prim


def _spawn_robot_source(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
    from .robot_collisions import prepare_robot_collision_filters
    from .robot_layout import apply_arm_spacing

    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    apply_arm_spacing(
        prim.GetStage(), str(prim.GetPath()), cfg.arm_spacing, cfg.arm_mount_joint_paths,
    )
    prepare_robot_collision_filters(
        prim.GetStage(), (str(prim.GetPath()),), getattr(cfg, "self_collision_filtered_pairs", ()),
        body_endpoints=getattr(cfg, "filter_pairs_on_bodies", False),
    )
    return prim


def prepare_robot_mounts(stage, robot_roots: tuple[str, ...]) -> None:
    """只改重建后的内存 stage，保留资产原有的固定连接与相对位姿。"""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    for root in robot_roots:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if not prim.IsA(UsdPhysics.FixedJoint):
                continue
            joint = UsdPhysics.FixedJoint(prim)
            targets = joint.GetBody0Rel().GetTargets()
            if len(targets) != 1:
                continue
            parent = stage.GetPrimAtPath(targets[0])
            if not parent or parent.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            # LEMO 的 root_joint.body0 指向资产根 Xform。PhysX 把它视为世界，
            # 但克隆时不会为这种非刚体目标更新 localPose，需显式合成每环境锚点。
            xform = UsdGeom.Xformable(parent)
            if not xform:
                continue
            local = Gf.Matrix4d(1.0)
            local.SetRotate(Gf.Quatd(joint.GetLocalRot0Attr().Get()))
            local.SetTranslateOnly(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
            world = local * cache.GetLocalToWorldTransform(parent)
            # 显式空列表覆盖引用资产中的目标；ClearTargets 会重新暴露弱层目标。
            joint.GetBody0Rel().SetTargets([])
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(world.ExtractTranslation()))
            joint.GetLocalRot0Attr().Set(Gf.Quatf(world.RemoveScaleShear().ExtractRotationQuat()))
            bodies = joint.GetBody1Rel().GetTargets()
            if len(bodies) == 1:
                body = stage.GetPrimAtPath(bodies[0])
                if body.HasAPI(UsdPhysics.ArticulationRootAPI):
                    # 固定基座的 articulation root 放在世界固定关节上。根 API 留在
                    # 刚体上时 PhysX 会把它解析成带外部约束的浮动基座，克隆后不稳定。
                    UsdPhysics.ArticulationRootAPI.Apply(prim)
                    for attr in body.GetAttributes():
                        if attr.GetName().startswith("physxArticulation:"):
                            prim.CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
                    if "PhysxArticulationAPI" in body.GetAppliedSchemas():
                        prim.AddAppliedSchema("PhysxArticulationAPI")
                        body.RemoveAppliedSchema("PhysxArticulationAPI")
                    # 多物理 USD 的 Newton root schema 继承 USD root API；只移除
                    # USD API 仍会留下第二个 root，必须连同其已写配置一起迁移。
                    newton_root = "NewtonArticulationRootAPI"
                    if (newton_root in body.GetAppliedSchemas()
                            or body.GetAttribute("newton:selfCollisionEnabled").IsAuthored()):
                        prim.AddAppliedSchema(newton_root)
                        definition = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(newton_root)
                        # 纯 USD 进程可能未注册 Newton schema，仍需迁移已写入的自碰撞字段。
                        names = set(definition.GetPropertyNames()) if definition is not None else set()
                        names.add("newton:selfCollisionEnabled")
                        for name in names:
                            prop = body.GetProperty(name)
                            if prop and prop.IsAuthored():
                                prop.FlattenTo(prim)
                                body.RemoveProperty(name)
                        body.RemoveAppliedSchema(newton_root)
                    body.RemoveAPI(UsdPhysics.ArticulationRootAPI)
