#!/usr/bin/env python3
"""Convert the SolidWorks single-link assembly URDF into a static USD scene.

Run with ~/.venvs/lab3/bin/python. Geometry is embedded with metre units and the
source scale. The CAD is rotated upright and centred on the root Xform; visual
and collision meshes share the same correction. The default photo profile uses
relative textures in materials/assembly_line; --source-material restores the
plain URDF colour. Exact triangle collisions keep
the assembly's openings intact. This is scenery, without a dynamic rigid body
or an invented conveyor drive. Source inertia is recorded in the JSON report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt

ROOT = Path(__file__).resolve().parents[1]


def numbers(value: str, count: int) -> np.ndarray:
    result = np.array([float(v) for v in value.split()])
    if result.shape != (count,) or not np.isfinite(result).all():
        raise ValueError(f"Expected {count} finite numbers: {value}")
    return result


def read_geometry(element: ET.Element, urdf: Path, package_name: str):
    mesh = element.find("geometry/mesh")
    if mesh is None:
        raise ValueError("This scene converter requires mesh geometry")
    uri = mesh.attrib["filename"]
    prefix = f"package://{package_name}/"
    if uri.startswith(prefix):
        path = urdf.parent.parent / uri.removeprefix(prefix)
    elif uri.startswith("package://"):
        raise ValueError(f"Mesh belongs to an unexpected ROS package: {uri}")
    elif uri.startswith("file://"):
        path = Path(uri.removeprefix("file://"))
    else:
        path = urdf.parent / uri
    path = path.resolve(strict=True)
    source = trimesh.load_mesh(path, process=False)
    scale = numbers(mesh.get("scale", "1 1 1"), 3)
    if np.any(scale <= 0):
        raise ValueError("Mesh scale must be positive")
    vertices = np.asarray(source.vertices * scale, dtype=np.float32)
    if not len(source.faces) or not np.isfinite(vertices).all():
        raise ValueError(f"Empty or invalid mesh: {path}")
    # Weld only exactly equal positions; do not simplify or discard triangles.
    points, inverse = np.unique(vertices, axis=0, return_inverse=True)
    faces = inverse[source.faces].astype(np.int32)
    tri = points[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    nonzero = lengths > 0
    normals[nonzero] /= lengths[nonzero, None]
    origin = element.find("origin")
    xyz = numbers(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", 3)
    rpy = numbers(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", 3)
    return path, points, faces, normals, xyz, rpy


def convert(urdf: Path, destination: Path, photo_materials: bool = True) -> dict:
    robot = ET.parse(urdf).getroot()
    links = robot.findall("link")
    if len(links) != 1 or robot.findall("joint"):
        raise ValueError("Expected a single-link, joint-free scenery URDF")
    link = links[0]
    visuals, collisions = link.findall("visual"), link.findall("collision")
    if not visuals or not collisions:
        raise ValueError("Both visual and collision geometry are required")

    stage = Usd.Stage.CreateInMemory()
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(1000)
    stage.SetTimeCodesPerSecond(60)
    stage.SetFramesPerSecond(60)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    assembly = UsdGeom.Xform.Define(stage, "/World/AssemblyLine")
    assembly.GetPrim().SetDisplayName(robot.attrib["name"])
    base_path = "/World/AssemblyLine/base_link"
    base = UsdGeom.Xform.Define(stage, base_path)
    base.GetPrim().SetCustomDataByKey("sourceLink", link.attrib["name"])
    records, expected = [], {}

    for kind, elements in (("visual", visuals), ("collision", collisions)):
        for index, element in enumerate(elements):
            path, points, faces, normals, xyz, rpy = read_geometry(element, urdf, robot.attrib["name"])
            mesh = UsdGeom.Mesh.Define(stage, f"{base_path}/{kind}_{index}")
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0).tolist()), Gf.Vec3f(*points.max(axis=0).tolist())])
            mesh.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*xyz.tolist()))
            mesh.AddRotateXYZOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*np.degrees(rpy).tolist()))
            if kind == "visual":
                material_element = element.find("material")
                color = material_element.find("color") if material_element is not None else None
                if color is None and material_element is not None:
                    named = robot.find(f"material[@name='{material_element.get('name', '')}']")
                    color = named.find("color") if named is not None else None
                rgba = numbers(color.get("rgba") if color is not None else "0.8 0.8 0.8 1", 4)
                mesh.CreateDisplayColorAttr([Gf.Vec3f(*rgba[:3].tolist())])
                mesh.CreateDisplayOpacityAttr([float(rgba[3])])
                material = UsdShade.Material.Define(stage, f"/World/Looks/Material_{index}")
                shader = UsdShade.Shader.Define(stage, f"{material.GetPath()}/Surface")
                shader.CreateIdAttr("UsdPreviewSurface")
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgba[:3].tolist()))
                shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
                material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            else:
                mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.none)
            expected[str(mesh.GetPath())] = (points, faces)
            records.append({"prim": str(mesh.GetPath()), "kind": kind, "source_mesh": str(path),
                            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "vertices": len(points), "triangles": len(faces),
                            "zero_area_triangles": int(np.count_nonzero(np.linalg.norm(normals, axis=1) == 0))})

    appearance = None
    if photo_materials:
        from assembly_line_materials import apply_materials
        appearance = apply_materials(stage, destination)
    from assembly_line_frame import normalize_asset_frame, validate_asset_frame
    asset_frame = normalize_asset_frame(stage)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(".pending.usd")
    try:
        stage.GetRootLayer().Export(str(pending), args={"format": "usdc"})
        loaded = Usd.Stage.Open(str(pending))
        validate_asset_frame(loaded)
        assert loaded and loaded.GetDefaultPrim().GetPath() == Sdf.Path("/World")
        assert UsdGeom.GetStageUpAxis(loaded) == UsdGeom.Tokens.z
        assert UsdGeom.GetStageMetersPerUnit(loaded) == 1.0
        assert not any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in loaded.Traverse())
        for prim_path, (points, faces) in expected.items():
            mesh = UsdGeom.Mesh(loaded.GetPrimAtPath(prim_path))
            assert np.array_equal(np.asarray(mesh.GetPointsAttr().Get()), points)
            assert np.array_equal(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), faces.reshape(-1))
            assert np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3)
        for record in records:
            prim = loaded.GetPrimAtPath(record["prim"])
            if record["kind"] == "collision":
                assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "none"
            else:
                assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(pending))
        assert len(layers) == 1 and not unresolved, (layers, assets, unresolved)
        if appearance:
            from assembly_line_materials import validate_materials
            assert validate_materials(loaded) == len(appearance["materials"])
            assert {str(Path(p).resolve()) for p in assets} == {
                str((destination.parent / p).resolve()) for p in appearance["textures"]
            }
        else:
            assert not assets, assets
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
            loaded.GetDefaultPrim()).ComputeAlignedRange()
        report = {"urdf": str(urdf), "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
                  "usd": str(destination), "default_prim": "/World", "up_axis": "Z", "meters_per_unit": 1.0,
                  "static_scene": True, "collision_approximation": "none", "conveyor_motion": False,
                  "bounds_min_m": list(bounds.GetMin()), "bounds_max_m": list(bounds.GetMax()),
                  "size_m": list(bounds.GetSize()), "meshes": records,
                  "asset_frame": asset_frame,
                  "external_dependencies": appearance["textures"] if appearance else [],
                  "source_inertial_xml": ET.tostring(link.find("inertial"), encoding="unicode")
                  if link.find("inertial") is not None else None,
                  "checks": ["reopen_usd", "exact_mesh_positions_and_topology", "static_collisions",
                             "visual_materials", "default_prim", "units", "resolved_relative_dependencies",
                             "upright_z_up", "centred_root_pivot", "visual_collision_frame_alignment"]}
        if appearance:
            report["appearance"] = appearance
            report["checks"].append("material_subsets_partition")
        os.replace(pending, destination)
    finally:
        pending.unlink(missing_ok=True)
    report["usd_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix(".validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=ROOT.parent / "流水线.SLDASM/urdf/流水线.SLDASM.urdf")
    parser.add_argument("--output", type=Path, default=ROOT / "assets/Sences/流水线.usd")
    parser.add_argument("--source-material", action="store_true", help="Use the original single URDF colour")
    args = parser.parse_args()
    result = convert(args.urdf.resolve(strict=True), args.output.resolve(), photo_materials=not args.source_material)
    print(json.dumps({key: result[key] for key in ("usd", "size_m", "static_scene", "checks")}, ensure_ascii=False, indent=2))
