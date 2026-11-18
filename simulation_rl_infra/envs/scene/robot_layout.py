"""克隆前调整双臂安装中心距，只覆盖内存 stage，不修改源机器人 USD。"""

from __future__ import annotations

import math


def apply_arm_spacing(stage, root: str, spacing: float | None, mount_paths: tuple[str, ...]) -> None:
    """沿资产原有左右臂座连线对称移动完整运动链，并同步安装关节锚点。

    通过关节拓扑寻找整条臂，因此同时支持嵌套连杆和扁平 USD 层级。
    spacing 为两臂座刚体原点的距离（米），不缩放连杆、网格或碰撞体。
    """
    if spacing is None:
        return
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    if not math.isfinite(spacing) or spacing <= 0 or len(mount_paths) != 2:
        raise ValueError("robot.arm_spacing 需要正的有限米数和左右臂座固定关节")
    root_path = Sdf.Path(root)
    cache = UsdGeom.XformCache()
    mounts, bases, parents = [], [], []
    for relative_path in mount_paths:
        joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath(root_path.AppendPath(relative_path)))
        if not joint:
            raise ValueError(f"双臂安装固定关节不存在：{root}/{relative_path}")
        targets = [rel.GetTargets() for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())]
        if any(len(paths) != 1 or not paths[0].HasPrefix(root_path) for paths in targets):
            raise ValueError(f"臂座关节必须连接机器人内部两个刚体：{joint.GetPath()}")
        parent, base = (stage.GetPrimAtPath(paths[0]) for paths in targets)
        if not all(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in (parent, base)):
            raise ValueError(f"臂座关节必须连接刚体：{joint.GetPath()}")
        mounts.append(joint)
        parents.append(parent)
        bases.append(base)

    # 先收集源位姿和完整运动链，再编辑，防止嵌套连杆重复累加位移。
    children = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            first, second = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if len(first) == len(second) == 1:
                children.setdefault(first[0], []).append(second[0])
    branches = []
    for base in bases:
        branch, pending = set(), [base.GetPath()]
        while pending:
            path = pending.pop()
            if path in branch:
                continue
            if not path.HasPrefix(root_path):
                raise ValueError(f"双臂运动链越过机器人根：{path}")
            branch.add(path)
            pending.extend(children.get(path, ()))
        branches.append(branch)
    moving = branches[0] | branches[1]
    if branches[0] & branches[1] or any(p.GetPath() in moving for p in parents):
        raise ValueError("左右臂运动链必须独立，且不包含安装母体")

    positions = [cache.GetLocalToWorldTransform(base).ExtractTranslation() for base in bases]
    separation = positions[0] - positions[1]
    distance = separation.GetLength()
    if distance < 1e-9:
        raise ValueError("两臂座重合，无法确定 robot.arm_spacing 的调整方向")
    target = spacing / UsdGeom.GetStageMetersPerUnit(stage)
    delta = separation * (0.5 * (target - distance) / distance)
    if delta.GetLength() < 1e-10:
        return
    for branch, joint, parent, shift in zip(branches, mounts, parents, (delta, -delta)):
        worlds = {path: cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)) for path in branch}
        parent_world = cache.GetLocalToWorldTransform(parent)
        anchor = Gf.Vec3d(joint.GetLocalPos0Attr().Get()) + parent_world.GetInverse().TransformDir(shift)
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(anchor))
        current = UsdGeom.XformCache()
        for path in sorted(branch, key=lambda p: p.pathElementCount):
            prim = stage.GetPrimAtPath(path)
            xform = UsdGeom.Xformable(prim)
            world = Gf.Matrix4d(worlds[path])
            world.SetTranslateOnly(world.ExtractTranslation() + shift)
            parent_matrix = (Gf.Matrix4d(1.0) if xform.GetResetXformStack()
                             else current.GetLocalToWorldTransform(prim.GetParent()))
            local = world * parent_matrix.GetInverse()
            # 嵌套臂只需移动臂座，子连杆继承它；扁平臂的每个刚体都需要移动。
            if not Gf.IsClose(local, xform.GetLocalTransformation(), 1e-10):
                reset = xform.GetResetXformStack()
                xform.ClearXformOpOrder()
                attr = prim.GetAttribute("xformOp:transform:armSpacing")
                op = UsdGeom.XformOp(attr) if attr else xform.AddTransformOp(opSuffix="armSpacing")
                op.Set(local)
                xform.SetXformOpOrder([op], resetXformStack=reset)
                current.Clear()
