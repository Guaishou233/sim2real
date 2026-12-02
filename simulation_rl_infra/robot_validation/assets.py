"""Compare named URDF and composed USD attributes in SI and link-local frames."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


def vector(node, key, default="0 0 0"):
    return np.array([float(v) for v in (node.get(key, default) if node is not None else default).split()])


def quat(q):
    return Rotation.from_quat([*q.GetImaginary(), q.GetReal()])


def rotated_tensor(rotation, tensor):
    matrix = rotation.as_matrix()
    return (matrix @ tensor @ matrix.T).tolist()


def read_urdf(path):
    root = ET.parse(path)
    links, joints = {}, {}
    for node in root.findall("link"):
        item = {
            "colliders": [ET.tostring(c, encoding="unicode").strip() for c in node.findall("collision/geometry")]
        }
        inertial = node.find("inertial")
        if inertial is not None:
            origin = inertial.find("origin")
            a = inertial.find("inertia").attrib
            tensor = [[float(a["i" + "".join(sorted((i, j)))]) for j in "xyz"] for i in "xyz"]
            item.update(
                mass_kg=float(inertial.find("mass").get("value")),
                com_m=vector(origin, "xyz").tolist(),
                inertia_kg_m2=rotated_tensor(Rotation.from_euler("xyz", vector(origin, "rpy")), tensor),
            )
        links[node.get("name")] = item
    for node in root.findall("joint"):
        origin, limit, dynamics = node.find("origin"), node.find("limit"), node.find("dynamics")
        joint = {
            "kind": node.get("type"),
            "parent": node.find("parent").get("link"),
            "child": node.find("child").get("link"),
            "origin_m": vector(origin, "xyz").tolist(),
            "rotation_xyzw": Rotation.from_euler("xyz", vector(origin, "rpy")).as_quat().tolist(),
        }
        if joint["kind"] != "fixed":
            axis = vector(node.find("axis"), "xyz", "1 0 0")
            joint.update(axis=(axis / np.linalg.norm(axis)).tolist())
        if limit is not None:
            joint.update({key: float(value) for key, value in limit.attrib.items()})
        joint["dynamics"] = {} if dynamics is None else {k: float(v) for k, v in dynamics.attrib.items()}
        joints[node.get("name")] = joint
    return {"links": links, "joints": joints}


def read_usd(path):
    stage = Usd.Stage.Open(str(Path(path).resolve()))
    length, mass = UsdGeom.GetStageMetersPerUnit(stage), UsdPhysics.GetStageKilogramsPerUnit(stage)
    links, joints = {}, {}
    bodies = {}
    frames = {}
    for p in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Xform):
            mat = UsdGeom.Xformable(p).GetLocalTransformation()
            frames[p.GetName()] = dict(
                parent=p.GetParent().GetName(),
                origin_m=list(mat.ExtractTranslation()),
                rotation_xyzw=quat(mat.RemoveScaleShear().ExtractRotationQuat()).as_quat().tolist(),
            )
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            api = UsdPhysics.MassAPI(p)
            item = {
                "colliders": [],
                "path": str(p.GetPath()),
                "enabled": UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get(),
            }
            bodies[str(p.GetPath())] = links[p.GetName()] = item
            m, com, diag, axes = [
                attr.Get()
                for attr in (
                    api.GetMassAttr(),
                    api.GetCenterOfMassAttr(),
                    api.GetDiagonalInertiaAttr(),
                    api.GetPrincipalAxesAttr(),
                )
            ]
            if m is not None and m > 0:
                item["mass_kg"] = m * mass
            if com is not None and np.isfinite(com).all():
                item["com_m"] = (np.array(com) * length).tolist()
            if diag is not None and min(diag) > 0 and axes is not None and axes.GetLength() > 0:
                item["inertia_kg_m2"] = rotated_tensor(quat(axes), np.diag(diag) * mass * length**2)
                item.update(
                    principal_axes_xyzw=quat(axes).as_quat().tolist(),
                    principal_moments_kg_m2=(np.array(diag) * mass * length**2).tolist(),
                )
        if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
            for prefix in p.GetPath().GetPrefixes()[::-1]:
                if str(prefix) in bodies:
                    bodies[str(prefix)]["colliders"].append(str(p.GetPath()))
                    break
        if not p.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(p)
        parents, children = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not parents or not children or parents[0] == stage.GetDefaultPrim().GetPath():  # world anchor
            continue
        r0, r1 = quat(j.GetLocalRot0Attr().Get()), quat(j.GetLocalRot1Attr().Get())
        rot = r0 * r1.inv()
        pos = np.array(j.GetLocalPos0Attr().Get()) - rot.apply(j.GetLocalPos1Attr().Get())
        item = {
            "parent": parents[0].name,
            "child": children[0].name,
            "origin_m": (pos * length).tolist(),
            "rotation_xyzw": rot.as_quat().tolist(),
            "kind": p.GetTypeName(),
            "path": str(p.GetPath()),
        }
        joints[p.GetName()] = item
        if p.IsA(UsdPhysics.FixedJoint):
            item["kind"] = "fixed"
            continue
        angular = p.IsA(UsdPhysics.RevoluteJoint)
        if not angular and not p.IsA(UsdPhysics.PrismaticJoint):
            continue
        dof = UsdPhysics.RevoluteJoint(p) if angular else UsdPhysics.PrismaticJoint(p)
        unit = math.pi / 180 if angular else length
        item.update(
            kind="revolute" if angular else "prismatic",
            axis=r1.apply(np.eye(3)["XYZ".index(dof.GetAxisAttr().Get())]).tolist(),
        )
        for key, attr, scale in (
            ("lower", dof.GetLowerLimitAttr(), unit),
            ("upper", dof.GetUpperLimitAttr(), unit),
            ("velocity", p.GetAttribute("newton:velocityLimit"), unit),
            ("velocity", p.GetAttribute("physxJoint:maxJointVelocity"), unit),
            ("source_effort", p.GetAttribute("urdf:limit:effort"), mass * length ** (2 if angular else 1)),
            ("friction", p.GetAttribute("physxJoint:jointFriction"), 1),
        ):
            if attr and attr.HasAuthoredValueOpinion():
                item[key] = float(attr.Get()) * scale
        drive_type = "angular" if angular else "linear"
        if p.HasAPI(UsdPhysics.DriveAPI, drive_type):
            drive = UsdPhysics.DriveAPI.Get(p, drive_type)
            force = mass * length ** (2 if angular else 1)
            item["drive_type"] = drive.GetTypeAttr().Get()
            for key, attr, scale in (
                ("effort", drive.GetMaxForceAttr(), force),
                ("stiffness", drive.GetStiffnessAttr(), force / unit),
                ("damping", drive.GetDampingAttr(), force / unit),
            ):
                if attr.HasAuthoredValueOpinion() and math.isfinite(attr.Get()):
                    item[key] = attr.Get() * scale
    return {
        "frames": frames,
        "meters_per_unit": length,
        "kilograms_per_unit": mass,
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "links": links,
        "joints": joints,
    }


def audit(urdf, usd):
    issues = []
    for category in ("links", "joints"):
        for name in sorted(urdf[category].keys() | usd[category].keys()):
            src, dest = urdf[category].get(name), usd[category].get(name)
            # The converter preserves massless fixed camera links as local Xforms.
            if dest is None and src is not None:
                if category == "links" and "mass_kg" not in src and name in usd["frames"]:
                    continue
                if category == "joints" and src["kind"] == "fixed" and src["child"] in usd["frames"]:
                    dest = dict(usd["frames"][src["child"]], kind="fixed", child=src["child"])
            if src is None or dest is None:
                issues.append(f"{name} 仅存在于 {'USD' if src is None else 'URDF'}")
                continue
            if category == "links":
                if bool(src["colliders"]) != bool(dest["colliders"]) or not dest["enabled"]:
                    issues.append(f"{name} 碰撞体存在性或刚体启用状态不同")
                fields = ["mass_kg", "com_m", "inertia_kg_m2"]
                if src.get("mass_kg", 0) <= 0:
                    issues.append(f"{name} URDF 质量缺失或非正")
                if "inertia_kg_m2" in src:
                    moments = np.linalg.eigvalsh(src["inertia_kg_m2"])
                    if min(moments) <= 0 or moments[2] > moments[0] + moments[1] + 1e-8:
                        issues.append(f"{name} URDF 主惯量不满足刚体条件")
            else:
                fields = [
                    k
                    for k in (
                        "parent",
                        "child",
                        "kind",
                        "origin_m",
                        "rotation_xyzw",
                        "axis",
                        "lower",
                        "upper",
                        "velocity",
                        "effort",
                    )
                    if k in src
                ]
            for key in fields:
                a, b = src.get(key), dest.get(key)
                if key == "effort" and "source_effort" in dest:
                    b = dest["source_effort"]
                if a is None or b is None:
                    issues.append(f"{name}.{key} 缺少显式值或使用自动计算")
                    continue
                if isinstance(a, str):
                    same = a == b
                elif key == "rotation_xyzw":
                    same = (Rotation.from_quat(a).inv() * Rotation.from_quat(b)).magnitude() <= 1e-4
                else:
                    same = np.allclose(a, b, rtol=1e-4, atol=5e-8 if key == "inertia_kg_m2" else 1e-5)
                if not same:
                    issues.append(f"{name}.{key} 超出转换容差")
    return issues
