"""按资产元数据过滤指定碰撞几何对，避免过滤嵌套连杆的整个子树。"""

from __future__ import annotations


def prepare_robot_collision_filters(stage, robot_roots, body_pairs, *, body_endpoints=False) -> None:
    """只写内存 stage；保留其他同臂、跨臂以及与场景的碰撞。"""
    if not body_pairs:
        return
    from pxr import Usd, UsdPhysics

    for root in robot_roots:
        bodies = {}
        shapes = {}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                name = prim.GetName()
                if name in bodies:
                    raise ValueError(f"机器人 {root} 有重名刚体 {name}，无法解析碰撞过滤")
                bodies[name] = prim
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                body = prim
                while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                    body = body.GetParent()
                if body:
                    shapes.setdefault(body.GetName(), []).append(prim)
        for first, second in body_pairs:
            for name in (first, second):
                if name not in bodies or not shapes.get(name):
                    raise ValueError(f"机器人 {root} 的碰撞过滤找不到刚体或碰撞几何 {name}")
            if body_endpoints:
                # Newton expands a body endpoint to that body's shapes after convex decomposition.
                relation = UsdPhysics.FilteredPairsAPI.Apply(bodies[first]).CreateFilteredPairsRel()
                relation.AddTarget(bodies[second].GetPath())
                continue
            # PhysX 的 body 层过滤会作用到整棵子树，LEMO 的后续连杆都嵌套在其下。
            # 必须写到各刚体自身的 CollisionAPI 几何，不能屏蔽后续连杆。
            for collider in shapes[first]:
                relation = UsdPhysics.FilteredPairsAPI.Apply(collider).CreateFilteredPairsRel()
                for other in shapes[second]:
                    relation.AddTarget(other.GetPath())
