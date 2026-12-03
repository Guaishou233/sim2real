#!/usr/bin/env python3
"""Build a sealed, elastic surface parcel with the existing longbox render meshes."""
from pathlib import Path

import numpy as np
from pxr import Ar, Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ASSETS = Path(__file__).resolve().parents[1] / "assets"
DIRECTORY = ASSETS / "objects" / "longbox"
SOURCE_SKIN = "longbox_a10_inst.usd"
OUTPUT = DIRECTORY / "longbox_a10_surface.usd"
VISUAL = DIRECTORY / "longbox_a10_visual.usd"
WALL_M = 0.003
MAX_EDGE_M = 0.018


def surface_grid(low, high):
    """Weld the six face grids by integer coordinates, including all twelve folds."""
    divisions = np.ceil((high - low) / MAX_EDGE_M).astype(int)
    node_index = {}
    triangles = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for side in (0, 1):
            for i in range(divisions[u]):
                for j in range(divisions[v]):
                    quad = []
                    for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        key = [0, 0, 0]
                        key[axis], key[u], key[v] = side * divisions[axis], i + du, j + dv
                        quad.append(node_index.setdefault(tuple(key), len(node_index)))
                    if (i + j) % 2:
                        quad = quad[1:] + quad[:1]
                    if not side:
                        quad.reverse()
                    a, b, c, d = quad
                    triangles.extend(((a, b, c), (a, c, d)))
    points = low + (high - low) * np.array(list(node_index)) / divisions
    return points.astype(np.float32), np.asarray(triangles, dtype=np.int32)


def transfer_shell_uv(source, points, triangles):
    """Project each facet onto an outward-facing CAD triangle, preserving its UV island."""
    mesh = UsdGeom.Mesh(source)
    # SimMesh points are in parcel space, whereas CAD points precede the resize transform.
    to_parcel, _ = UsdGeom.XformCache().ComputeRelativeTransform(source, source.GetStage().GetDefaultPrim())
    vertices = np.array([to_parcel.Transform(Gf.Vec3d(p)) for p in mesh.GetPointsAttr().Get()])
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    st = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").ComputeFlattened())
    corners, offset = [], 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        corners.extend((offset, offset + j, offset + j + 1) for j in range(1, count - 1))
        offset += count
    corners = np.asarray(corners)
    cad = vertices[indices[corners]].astype(np.float64)
    cad_uv = st[corners]
    normals = np.cross(cad[:, 1] - cad[:, 0], cad[:, 2] - cad[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-14)
    facets = points[triangles]
    result = np.empty((len(facets), 3, 2), dtype=np.float32)
    face_normals = np.cross(facets[:, 1] - facets[:, 0], facets[:, 2] - facets[:, 0])
    for axis in range(3):
        planar = [(axis + 1) % 3, (axis + 2) % 3]
        for sign in (-1, 1):
            candidates = np.flatnonzero(normals[:, axis] * sign > 0.8)
            coords = cad[candidates][:, :, planar]
            inverse = np.linalg.inv(np.stack((coords[:, 1] - coords[:, 0], coords[:, 2] - coords[:, 0]), axis=2))
            for idx in np.flatnonzero(face_normals[:, axis] * sign > 0):
                xy = facets[idx][:, planar]
                bary = np.einsum("nij,nj->ni", inverse, xy.mean(0) - coords[:, 0])
                weights = np.column_stack((1 - bary.sum(1), bary))
                # Outside its face, the UV map should extrapolate as little as possible.
                outside = np.maximum(0, -weights.min(1))
                depth_error = np.abs(cad[candidates, :, axis].mean(1) - facets[idx, 0, axis])
                donor = np.argmin(outside + depth_error)
                uv = cad_uv[candidates[donor]]
                bary = (xy - coords[donor, 0]) @ inverse[donor].T
                result[idx] = uv[0] + bary @ (uv[1:] - uv[0])
    return result.reshape(-1, 2)


def attribute(prim, name, value_type, value):
    prim.CreateAttribute(name, value_type, custom=False).Set(value)


def bind_pose(mesh):
    prim = mesh.GetPrim()
    prim.AddAppliedSchema("OmniPhysicsDeformablePoseAPI:default")
    attribute(prim, "deformablePose:default:omniphysics:purposes", Sdf.ValueTypeNames.TokenArray, ["bindPose"])
    attribute(prim, "deformablePose:default:omniphysics:points", Sdf.ValueTypeNames.Point3fArray,
              mesh.GetPointsAttr().Get())


def prepare():
    source_stage = Usd.Stage.Open(str(DIRECTORY / SOURCE_SKIN))
    source_root = source_stage.GetDefaultPrim()
    source = source_root.GetChild("SM_LongBox_A10_Body_01").GetChild("M_LongBox_A01_Body")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    bounds = cache.ComputeRelativeBound(source, source_root).ComputeAlignedRange()
    # Nodes represent the mid-surface. Contact rest offset puts the exterior at the CAD dimensions.
    low = np.array(bounds.GetMin()) + WALL_M / 2
    high = np.array(bounds.GetMax()) - WALL_M / 2
    points, triangles = surface_grid(low, high)

    scene = Usd.Stage.OpenMasked(str(ASSETS / "Sences" / "ConveyorBeltRigid.usda"),
                                 Usd.StagePopulationMask([Sdf.Path("/World/Object_point/longbox_a10")]))
    mass = scene.GetPrimAtPath("/World/Object_point/longbox_a10").GetAttribute("physics:mass").Get()
    if not mass or mass <= 0:
        raise ValueError("Expected a positive parcel mass in the task USD")

    stage = Usd.Stage.CreateInMemory("parcel.usda", Ar.ResolverContext(Ar.DefaultResolverContext([str(DIRECTORY)])))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/Parcel").GetPrim()
    stage.SetDefaultPrim(root)
    for schema in ("OmniPhysicsDeformableBodyAPI", "PhysxSurfaceDeformableBodyAPI"):
        root.AddAppliedSchema(schema)
    types = Sdf.ValueTypeNames
    attribute(root, "omniphysics:mass", types.Float, mass)
    for name, value in (("solverPositionIterationCount", 96), ("collisionPairUpdateFrequency", 12),
                        ("collisionIterationMultiplier", 8)):
        attribute(root, "physxDeformableBody:" + name, types.UInt, value)
    attribute(root, "physxDeformableBody:selfCollision", types.Bool, True)
    attribute(root, "physxDeformableBody:enableSpeculativeCCD", types.Bool, True)

    # Both parcel models render the same triangles and face UVs.
    visual = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(visual, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(visual, 1)
    mesh = UsdGeom.Mesh.Define(visual, "/Visual")
    visual.SetDefaultPrim(mesh.GetPrim())
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.ravel()))
    mesh.CreateExtentAttr([Gf.Vec3f(*low), Gf.Vec3f(*high)])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    uv = transfer_shell_uv(source, points, triangles)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", types.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(uv))
    if not visual.GetRootLayer().Export(str(VISUAL)):
        raise OSError(f"Unable to export {VISUAL}")
    mesh = UsdGeom.Mesh.Define(stage, "/Parcel/SimMesh")
    mesh.GetPrim().GetReferences().AddReference(VISUAL.name)
    prim = mesh.GetPrim()
    prim.AddAppliedSchema("OmniPhysicsSurfaceDeformableSimAPI")
    attribute(prim, "omniphysics:restShapePoints", types.Point3fArray, mesh.GetPointsAttr().Get())
    attribute(prim, "omniphysics:restTriVtxIndices", types.Int3Array, Vt.Vec3iArray.FromNumpy(triangles))
    attribute(prim, "omniphysics:restBendAnglesDefault", types.Token, "restShapeDefault")
    bind_pose(mesh)
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    attribute(prim, "physxCollision:restOffset", types.Float, WALL_M / 2)
    attribute(prim, "physxCollision:contactOffset", types.Float, 0.006)

    material = UsdShade.Material.Define(stage, "/Parcel/Paperboard")
    for schema in ("OmniPhysicsDeformableMaterialAPI", "OmniPhysicsSurfaceDeformableMaterialAPI",
                   "PhysxSurfaceDeformableMaterialAPI"):
        material.GetPrim().AddAppliedSchema(schema)
    # Effective isotropic parameters for the assembled board, pending measured force/deflection curves.
    youngs_modulus, poisson = 3.0e7, 0.25
    bend = youngs_modulus / (12 * (1 - poisson**2))
    for name, value in (("youngsModulus", youngs_modulus), ("poissonsRatio", poisson),
                        ("surfaceBendStiffness", bend), ("surfaceThickness", WALL_M), ("dynamicFriction", 0.7)):
        attribute(material.GetPrim(), "omniphysics:" + name, types.Float, value)
    for name, value in (("elasticityDamping", 0.005), ("bendDamping", 0.005)):
        attribute(material.GetPrim(), "physxDeformableMaterial:" + name, types.Float, value)
    UsdShade.MaterialBindingAPI.Apply(root).Bind(material, materialPurpose="physics")

    # Surface tensor rendering supports a single visual mesh with native node topology.
    # Render SimMesh itself, with the existing photo-textured CAD material (including the tape).
    look = UsdShade.Material.Define(stage, "/Parcel/CardboardLook")
    cad_material = UsdShade.MaterialBindingAPI(source).ComputeBoundMaterial()[0]
    look.GetPrim().GetReferences().AddReference(SOURCE_SKIN, cad_material.GetPath())
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(look)
    if not stage.GetRootLayer().Export(str(OUTPUT)):
        raise OSError(f"Unable to export {OUTPUT}")
    print(f"{OUTPUT}: {len(points)} welded nodes, {len(triangles)} triangles, {mass:.3f} kg")


if __name__ == "__main__":
    from prepare_longbox_backing import prepare as prepare_backing

    prepare()
    prepare_backing()
