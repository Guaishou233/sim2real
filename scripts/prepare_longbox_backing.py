#!/usr/bin/env python3
"""Generate a freely moving internal travel stop for the deformable parcel."""
from pathlib import Path

import numpy as np
from pxr import Ar, Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

ASSETS = Path(__file__).resolve().parents[1] / "assets"
DIRECTORY = ASSETS / "objects" / "longbox"
SOURCE = DIRECTORY / "longbox_a10_surface.usd"
OUTPUT = DIRECTORY / "longbox_a10_backed.usda"
SURFACE_MASS_FRACTION = 0.40
# Geometric recess from the wall mid-surface. After the rigid rest offset,
# external objects can indent a 3 mm wall by about 2 mm before the stop bears load.
GAP_M = 0.0037


def prepare():
    source = Usd.Stage.Open(str(SOURCE))
    mesh = UsdGeom.Mesh(source.GetDefaultPrim().GetChild("SimMesh"))
    points = np.asarray(mesh.GetPointsAttr().Get()).astype(np.float64)
    triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    low, high = points.min(0), points.max(0)
    center = (low + high) / 2

    scene = Usd.Stage.OpenMasked(str(ASSETS / "Sences" / "ConveyorBeltRigid.usda"),
                                Usd.StagePopulationMask([Sdf.Path("/World/Object_point/longbox_a10")]))
    original = UsdPhysics.MassAPI(scene.GetPrimAtPath("/World/Object_point/longbox_a10"))
    mass = original.GetMassAttr().Get()
    shell_mass = mass * SURFACE_MASS_FRACTION
    core_mass = mass - shell_mass
    original_center = np.asarray(original.GetCenterOfMassAttr().Get())
    principal_axes = original.GetPrincipalAxesAttr().Get()
    axes = np.asarray(Gf.Matrix3d(Gf.Quatd(principal_axes)))

    # Integrate the shell's uniform areal mass on its explicit triangles. Assign
    # the remaining first and second mass moments to the dynamic internal stop.
    corners = points[triangles]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=-1) / 2
    triangle_masses = shell_mass * areas / areas.sum()
    shell_center = np.average(corners.mean(1), axis=0, weights=triangle_masses)
    core_center = (mass * original_center - shell_mass * shell_center) / core_mass
    vertices = (corners - original_center) @ axes.T
    sums = vertices.sum(1)
    second_moment = ((vertices ** 2).sum(1) + sums ** 2) / 12
    shell_moment = np.sum(triangle_masses[:, None] * second_moment, axis=0)
    offset = (core_center - original_center) @ axes.T
    moment = shell_moment + core_mass * offset ** 2
    core_inertia = np.asarray(original.GetDiagonalInertiaAttr().Get()) - (moment.sum() - moment)
    if np.any(core_inertia <= 0):
        raise ValueError("Internal backing must have positive principal inertia")

    resolver = Ar.DefaultResolverContext([str(DIRECTORY)])
    stage = Usd.Stage.CreateInMemory(OUTPUT.name, Ar.ResolverContext(resolver))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    parcel = UsdGeom.Xform.Define(stage, "/Parcel")
    stage.SetDefaultPrim(parcel.GetPrim())
    shell = UsdGeom.Xform.Define(stage, "/Parcel/Shell")
    shell.GetPrim().GetReferences().AddReference(SOURCE.name)
    shell.GetPrim().GetAttribute("omniphysics:mass").Set(shell_mass)

    backing = UsdGeom.Xform.Define(stage, "/Parcel/Backing")
    backing.AddTranslateOp().Set(Gf.Vec3d(*center))
    backing.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    backing.GetPrim().CreateRelationship("simrl:parcelOwner").SetTargets([shell.GetPath()])
    UsdPhysics.RigidBodyAPI.Apply(backing.GetPrim())
    # The guard takes external contact loads through the rim attachments.
    # Its rigid contact margin must not inflate the adjacent flexible panels.
    UsdPhysics.FilteredPairsAPI.Apply(backing.GetPrim()).CreateFilteredPairsRel().SetTargets([shell.GetPath()])
    backing.GetPrim().AddAppliedSchema("PhysxRigidBodyAPI")
    for name, value in (("solverPositionIterationCount", 64), ("solverVelocityIterationCount", 8)):
        backing.GetPrim().CreateAttribute("physxRigidBody:" + name, Sdf.ValueTypeNames.UInt, custom=False).Set(value)
    inertia = UsdPhysics.MassAPI.Apply(backing.GetPrim())
    inertia.CreateMassAttr(core_mass)
    inertia.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, core_center - center)))
    inertia.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, core_inertia)))
    inertia.CreatePrincipalAxesAttr(principal_axes)
    collider = UsdGeom.Cube.Define(stage, "/Parcel/Backing/Collision")
    collider.CreateSizeAttr(1)
    collider.AddScaleOp().Set(Gf.Vec3f(*map(float, high - low - 2 * GAP_M)))
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    collider.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
    # The rigid rest contact plane is 0.5 mm inside the undeformed mid-surface.
    # Low loads are carried by the flexible panel; higher loads engage this stop.
    for name, value in (("restOffset", 0.0032), ("contactOffset", 0.0065)):
        collider.GetPrim().CreateAttribute("physxCollision:" + name, Sdf.ValueTypeNames.Float, custom=False).Set(value)

    boundary_axes = np.isclose(points, low, atol=1e-6) | np.isclose(points, high, atol=1e-6)
    indices = np.flatnonzero(boundary_axes.sum(1) >= 2).astype(np.int32)
    mounts = stage.DefinePrim("/Parcel/EdgeAttachments", "OmniPhysicsVtxXformAttachment")
    mounts.CreateRelationship("omniphysics:src0", custom=False).SetTargets([shell.GetPath().AppendChild("SimMesh")])
    mounts.CreateRelationship("omniphysics:src1", custom=False).SetTargets([backing.GetPath()])
    mounts.CreateAttribute("omniphysics:vtxIndicesSrc0", Sdf.ValueTypeNames.IntArray, custom=False).Set(
        Vt.IntArray.FromNumpy(indices))
    mounts.CreateAttribute("omniphysics:localPositionsSrc1", Sdf.ValueTypeNames.Point3fArray, custom=False).Set(
        Vt.Vec3fArray.FromNumpy((points[indices] - center).astype(np.float32)))
    if not stage.GetRootLayer().Export(str(OUTPUT)):
        raise OSError(f"Could not write {OUTPUT}")
    print(f"{len(indices)} attached rim nodes, {shell_mass:.3f} kg shell and {core_mass:.3f} kg backing")


if __name__ == "__main__":
    prepare()
