#!/usr/bin/env python3
"""Split the upright conveyor into centred equipment modules and CAD parts.

Writes a separate scene by default. Each part has paired visual/collision meshes,
with the source materials, face UVs and physical settings preserved. No dynamics
or conveyor drive is added. All pivots use the corresponding bounding-box centre.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt

from assembly_line_materials import MESH_PATH, PROFILE, mesh_hash

ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROFILE.parent / "split_modules.json"
PART_LABELS = {"Belts": "带面", "Guards": "护板", "Worktop": "台面", "Covers": "端罩",
               "Feet": "支脚", "Caps": "端盖", "Drive": "驱动部件", "Frame": "框架",
               "Rollers": "滚筒", "Panels": "托板", "Hardware": "连接件"}
ROLLERS = {19, 257, 115, 185, 69, 8, 233, 267, 116}
PANELS = {104, 315, 255, 161, 71, 296, 210, 298, 138, 322, 146}


def role(part):
    if part.get("top_material"):
        return "Worktop"
    if part.get("rubber_foot") or part.get("rubber_wheel"):
        return "Feet"
    if part["id"] in ROLLERS:
        return "Rollers"
    if part["id"] in PANELS:
        return "Panels"
    return {"BeltRubber": "Belts", "YellowGuard": "Guards", "WhiteEnamel": "Covers",
            "BlackPolymer": "Caps", "DriveMetal": "Drive", "AnodizedAluminum": "Frame"}.get(
                part["material"], "Hardware")


def transform_points(points, matrix):
    m = np.asarray(matrix)
    return np.asarray(points, dtype=np.float64) @ m[:3, :3] + m[3, :3]


def part_faces(mesh, profile):
    points = np.asarray(mesh.GetPointsAttr().Get())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    t = trimesh.Trimesh(points, faces, process=False)
    components = trimesh.graph.connected_components(t.face_adjacency, nodes=np.arange(len(faces)), min_len=1)
    lookup = {(c["faces"], *np.round(c["min"] + c["max"], 5)): c for c in profile["components"]}
    result = {}
    for indices in components:
        p = points[faces[indices]].reshape(-1, 3)
        key = (len(indices), *np.round(np.r_[p.min(0), p.max(0)].astype(float), 5))
        part = lookup.pop(key)
        result[part["id"]] = np.sort(indices)
    if lookup:
        raise ValueError("Source components do not match the material profile")
    return result


def author_mesh(stage, path, points, faces, normals):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, dtype=np.float32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, dtype=np.int32).reshape(-1)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(0).tolist()), Gf.Vec3f(*points.max(0).tolist())])
    return mesh


def split(source, destination):
    if source == destination:
        raise ValueError("Use a different output file to preserve the source assembly")
    original = Usd.Stage.Open(str(source))
    visual = UsdGeom.Mesh(original.GetPrimAtPath(MESH_PATH))
    collision = UsdGeom.Mesh(original.GetPrimAtPath(MESH_PATH.replace("visual_0", "collision_0")))
    profile = json.loads(PROFILE.read_text())
    config = json.loads(CONFIG.read_text())
    if mesh_hash(visual) != profile["mesh_sha256"] or mesh_hash(visual) != config["source_geometry_sha256"]:
        raise ValueError("The part/module profile does not match this source mesh")
    if any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in original.Traverse()):
        raise ValueError("This splitter expects a static scene")
    cache = UsdGeom.XformCache()
    matrix = cache.GetLocalToWorldTransform(visual.GetPrim())
    if not Gf.IsClose(matrix, cache.GetLocalToWorldTransform(collision.GetPrim()), 1e-10):
        raise ValueError("Visual/collision transforms differ")
    for name in ("points", "faceVertexCounts", "faceVertexIndices"):
        if not np.array_equal(np.asarray(visual.GetPrim().GetAttribute(name).Get()),
                              np.asarray(collision.GetPrim().GetAttribute(name).Get())):
            raise ValueError(f"Visual/collision topology differs: {name}")
    if matrix.TransformDir(Gf.Vec3d(0, 0, -1))[2] < .999:
        raise ValueError("Normalize the source with assembly_line_frame.py first")
    points = transform_points(visual.GetPointsAttr().Get(), matrix)
    faces = np.asarray(visual.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    normals = np.asarray(visual.GetNormalsAttr().Get()) @ np.linalg.inv(np.asarray(matrix)[:3, :3]).T
    uv = np.asarray(UsdGeom.PrimvarsAPI(visual).GetPrimvar("st").ComputeFlattened()).reshape(-1, 3, 2)
    colors = np.asarray(visual.GetDisplayColorAttr().Get())
    material_paths = np.empty(len(faces), dtype=object)
    material_paths[:] = None
    for subset in UsdShade.MaterialBindingAPI(visual).GetMaterialBindSubsets():
        material = UsdShade.MaterialBindingAPI(subset).ComputeBoundMaterial()[0]
        material_paths[np.asarray(subset.GetIndicesAttr().Get())] = str(material.GetPath())
    if any(path is None for path in material_paths):
        raise ValueError("Every source face must have a material")
    components = part_faces(visual, profile)
    parts = {c["id"]: c for c in profile["components"]}
    all_ids = [i for m in config["modules"].values() for i in m["components"]]
    if sorted(all_ids) != sorted(parts):
        raise ValueError("Modules must partition all CAD components exactly once")

    stage = Usd.Stage.CreateInMemory()
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetStartTimeCode(original.GetStartTimeCode())
    stage.SetEndTimeCode(original.GetEndTimeCode())
    stage.SetTimeCodesPerSecond(original.GetTimeCodesPerSecond())
    stage.SetFramesPerSecond(original.GetFramesPerSecond())
    assembly = UsdGeom.Xform.Define(stage, "/World/AssemblyLine")
    assembly.GetPrim().SetDisplayName("流水线（模块与零件）")
    Sdf.CopySpec(original.GetRootLayer(), "/World/Looks", stage.GetRootLayer(), "/World/Looks")
    # Relocate texture paths if the output is placed in another directory.
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Looks")):
        for attr in prim.GetAttributes():
            if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                value = attr.Get()
                if value and value.path:
                    resolved = Path(value.resolvedPath or source.parent / value.path).resolve()
                    attr.Set(Sdf.AssetPath(os.path.relpath(resolved, destination.parent)))
    records, module_records = [], []
    for module_name, module in config["modules"].items():
        indices = np.concatenate([components[i] for i in module["components"]])
        p = points[faces[indices]].reshape(-1, 3)
        centre = (p.min(0) + p.max(0)) / 2
        module_path = f"/World/AssemblyLine/{module_name}"
        xf = UsdGeom.Xform.Define(stage, module_path)
        xf.AddTranslateOp().Set(Gf.Vec3d(*centre.tolist()))
        xf.GetPrim().SetDisplayName(module["label"])
        xf.GetPrim().SetCustomDataByKey("pivotConvention", "local_bbox_center")
        module_records.append({"name": module_name, "label": module["label"], "prim": module_path,
                               "pivot_world_m": centre.tolist(), "parts": len(module["components"])})
        for component_id in sorted(module["components"]):
            part = parts[component_id]
            selected = components[component_id]
            vertices, remap = np.unique(faces[selected], return_inverse=True)
            piece_points = points[vertices]
            pivot = (piece_points.min(0) + piece_points.max(0)) / 2
            local_points = np.asarray(piece_points - pivot, dtype=np.float32)
            local_faces = remap.reshape(-1, 3)
            category = role(part)
            category_path = f"{module_path}/{category}"
            UsdGeom.Xform.Define(stage, category_path).GetPrim().SetDisplayName(PART_LABELS[category])
            part_path = f"{category_path}/Part_{component_id:03d}"
            part_xf = UsdGeom.Xform.Define(stage, part_path)
            part_xf.AddTranslateOp().Set(Gf.Vec3d(*(pivot - centre).tolist()))
            part_xf.GetPrim().SetDisplayName(f"{PART_LABELS[category]} {component_id:03d}")
            part_xf.GetPrim().SetCustomDataByKey("sourceComponentId", component_id)
            v = author_mesh(stage, part_path + "/Visual", local_points, local_faces, normals[selected])
            v.CreateDisplayColorAttr(Vt.Vec3fArray.FromNumpy(colors[selected]))
            UsdGeom.PrimvarsAPI(v).GetPrimvar("displayColor").SetInterpolation(UsdGeom.Tokens.uniform)
            v.CreateDisplayOpacityAttr(visual.GetDisplayOpacityAttr().Get())
            st = UsdGeom.PrimvarsAPI(v).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
            st.Set(Vt.Vec2fArray.FromNumpy(uv[selected].reshape(-1, 2)))
            used = sorted(set(material_paths[selected]))
            binding = UsdShade.MaterialBindingAPI.Apply(v.GetPrim())
            binding.Bind(UsdShade.Material(stage.GetPrimAtPath(used[0])))
            if len(used) > 1:
                for mat_path in used:
                    mask = np.flatnonzero(material_paths[selected] == mat_path).astype(np.int32)
                    subset = binding.CreateMaterialBindSubset(Sdf.Path(mat_path).name, Vt.IntArray.FromNumpy(mask))
                    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(mat_path)))
                binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)
            c = author_mesh(stage, part_path + "/Collision", local_points, local_faces, normals[selected])
            c.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(c.GetPrim())
            for attr in collision.GetPrim().GetAttributes():
                if attr.GetName().startswith(("physics:", "physx")) and attr.HasAuthoredValueOpinion():
                    c.GetPrim().CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
            records.append({"source_component": component_id, "prim": part_path, "module": module_name,
                            "role": category, "triangles": len(selected), "pivot_world_m": pivot.tolist()})

    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(".pending.usd")
    try:
        stage.GetRootLayer().Export(str(pending), args={"format": "usdc"})
        loaded = Usd.Stage.Open(str(pending))
        loaded_cache = UsdGeom.XformCache()
        max_error = 0.0
        for record in records:
            selected = components[record["source_component"]]
            for name in ("Visual", "Collision"):
                mesh = UsdGeom.Mesh(loaded.GetPrimAtPath(record["prim"] + "/" + name))
                actual = transform_points(mesh.GetPointsAttr().Get(), loaded_cache.GetLocalToWorldTransform(mesh.GetPrim()))
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                error = float(np.max(np.abs(actual[indices] - points[faces[selected]])))
                max_error = max(error, max_error)
                if error > 5e-7:
                    raise ValueError(f"Split moved geometry: {mesh.GetPath()}, {error}")
                if name == "Collision":
                    assert UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get()
                    assert UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get() == "none"
                else:
                    assert np.array_equal(np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get()).reshape(-1,3,2), uv[selected])
                    actual_materials = np.full(len(selected), str(UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0].GetPath()), dtype=object)
                    for subset in UsdShade.MaterialBindingAPI(mesh).GetMaterialBindSubsets():
                        actual_materials[np.asarray(subset.GetIndicesAttr().Get())] = str(UsdShade.MaterialBindingAPI(subset).ComputeBoundMaterial()[0].GetPath())
                    assert np.array_equal(actual_materials, material_paths[selected])
            part_prim = loaded.GetPrimAtPath(record["prim"])
            box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(part_prim).ComputeAlignedRange()
            assert np.allclose(box.GetMidpoint(), record["pivot_world_m"], atol=5e-7, rtol=0)
        for record in module_records:
            box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(loaded.GetPrimAtPath(record["prim"])).ComputeAlignedRange()
            assert np.allclose(box.GetMidpoint(), record["pivot_world_m"], atol=5e-7, rtol=0)
        assert sum(r["triangles"] for r in records) == len(faces)
        _, assets, unresolved = UsdUtils.ComputeAllDependencies(str(pending))
        if unresolved:
            raise ValueError(f"Missing split-scene dependencies: {unresolved}")
        report = {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "usd": str(destination), "modules": module_records,
                  "part_count": len(records), "visual_meshes": len(records), "collision_meshes": len(records),
                  "triangles_per_visual_or_collision": len(faces), "max_world_geometry_error_m": max_error,
                  "resolved_textures": len(assets), "parts": records,
                  "checks": ["all_source_faces_preserved_once", "world_geometry_preserved", "centred_module_pivots",
                             "centred_part_pivots", "visual_collision_alignment", "static_collision_settings",
                             "face_materials_preserved", "face_uvs_preserved", "resolved_dependencies"]}
        os.replace(pending, destination)
    finally:
        pending.unlink(missing_ok=True)
    report["usd_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix(".validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "parts"}, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "assets/Sences/流水线.usd")
    parser.add_argument("--output", type=Path, default=ROOT / "assets/Sences/流水线_拆分.usd")
    args = parser.parse_args()
    split(args.source.resolve(strict=True), args.output.resolve())
