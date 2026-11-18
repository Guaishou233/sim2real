#!/usr/bin/env python3
"""Apply the photographed conveyor finishes without changing geometry or physics.

The STL has no part names. The profile identifies connected CAD shells by their
face count and bounds, and is guarded by a hash of the complete visual mesh.
Textures use relative paths; keep materials/assembly_line beside the scene USD.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils, Vt

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "assets/Sences/materials/assembly_line/profile.json"
MESH_PATH = "/World/AssemblyLine/base_link/visual_0"
# Colour swatches are sRGB; USD shader constants are authored in linear space.
FINISHES = {
    "AnodizedAluminum": ("#C4C9CC", 0.90, 0.32, "metal"),
    "StainlessSteel": ("#BCC1C3", 1.00, 0.25, "metal"),
    "BeltRubber": ("#292C2E", 0.00, 0.70, "rubber"),
    "YellowGuard": ("#F3C400", 0.00, 0.30, None),
    "WhiteEnamel": ("#E9E8E2", 0.00, 0.34, None),
    "PurplePVC": ("#453090", 0.00, 0.38, "pvc"),
    "BlackPolymer": ("#202326", 0.00, 0.53, None),
    "DriveMetal": ("#50565B", 0.55, 0.39, None),
}


def linear_rgb(hex_color):
    c = np.array([int(hex_color[i:i+2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def mesh_hash(mesh):
    p = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
    f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    return hashlib.sha256(p.tobytes() + f.tobytes()).hexdigest()


def create_textures(directory):
    """Small deterministic tileable microstructure maps, not photo projections."""
    rng = np.random.default_rng(20261117)
    n = 512
    for name, amplitude, roughness in (("rubber", .065, .70), ("metal", .035, .29), ("pvc", .018, .38)):
        noise = rng.normal(size=(n, n))
        if name == "metal":
            height = .85 * rng.normal(size=(n, 1)) + .15 * noise
        else:
            height = (noise + np.roll(noise, 1, 0) + np.roll(noise, 1, 1)) / 3
        dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * amplitude
        dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * amplitude
        normal = np.stack([-dx, -dy, np.ones_like(dx)], -1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        Image.fromarray(np.uint8(np.clip(normal * .5 + .5, 0, 1) * 255)).save(directory / f"{name}_normal.png")
        values = np.clip(roughness + noise * .025, 0, 1)
        Image.fromarray(np.uint8(values * 255)).save(directory / f"{name}_roughness.png")


def texture(shader, name, path, uv, channels="rgb", normal=False):
    stage = shader.GetPrim().GetStage()
    tex = UsdShade.Shader.Define(stage, f"{shader.GetPath().GetParentPath()}/{name}")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(path))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    if normal:
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
    out_type = Sdf.ValueTypeNames.Float3 if channels == "rgb" else Sdf.ValueTypeNames.Float
    tex.CreateOutput(channels, out_type)
    shader.CreateInput("normal" if normal else "roughness", out_type).ConnectToSource(tex.ConnectableAPI(), channels)


def apply_materials(stage, destination: Path, profile_path=PROFILE):
    profile = json.loads(profile_path.read_text())
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(MESH_PATH))
    if not mesh or mesh_hash(mesh) != profile["mesh_sha256"]:
        raise ValueError("Photo material profile does not match this visual mesh; reassess the CAD parts first")
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1, 3)
    geometry = trimesh.Trimesh(points, faces, process=False)
    components = trimesh.graph.connected_components(geometry.face_adjacency, nodes=np.arange(len(faces)), min_len=1)
    if len(components) != len(profile["components"]):
        raise ValueError("Unexpected number of connected CAD shells")
    names = list(FINISHES)
    material_ids = np.full(len(faces), -1, dtype=np.int32)
    signatures = {}
    for item in profile["components"]:
        key = (item["faces"], *np.round(item["min"] + item["max"], 5))
        if key in signatures:
            raise ValueError(f"Ambiguous component signature: {key}")
        signatures[key] = item
    for indices in components:
        triangle_points = points[faces[indices]]
        lo, hi = triangle_points.min(axis=(0, 1)), triangle_points.max(axis=(0, 1))
        key = (len(indices), *np.round(np.r_[lo, hi].astype(float), 5))
        item = signatures.pop(key)
        material_ids[indices] = names.index(item["material"])
        if item.get("top_material"):
            top = (geometry.face_normals[indices, 2] < -.9) & (triangle_points[:, :, 2].mean(1) < lo[2] + .002)
            material_ids[indices[top]] = names.index(item["top_material"])
        if item.get("rubber_foot"):
            pad = triangle_points[:, :, 2].mean(1) > hi[2] - .004
            material_ids[indices[pad]] = names.index("BlackPolymer")
        if item.get("rubber_wheel"):
            tire = triangle_points[:, :, 2].mean(1) > hi[2] - .035
            material_ids[indices[tire]] = names.index("BlackPolymer")
    if signatures or np.any(material_ids < 0):
        raise ValueError("Unassigned faces or components")

    texture_dir = destination.parent / "materials/assembly_line"
    texture_dir.mkdir(parents=True, exist_ok=True)
    create_textures(texture_dir)
    # Dominant-axis box projection, measured in metres, with a 10 cm repeat.
    tri = points[faces]
    axes = np.argmax(np.abs(geometry.face_normals), axis=1)
    uv = np.zeros((len(faces), 3, 2), dtype=np.float32)
    for axis, projection in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))):
        mask = axes == axis
        uv[mask] = tri[mask][:, :, projection] * 10
    primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    primvar.Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2)))

    palette_root = "/World/Looks/AssemblyLine"
    stage.RemovePrim(palette_root)
    for subset in UsdShade.MaterialBindingAPI(mesh).GetMaterialBindSubsets():
        stage.RemovePrim(subset.GetPath())
    materials = {}
    for name, (color, metallic, roughness, microstructure) in FINISHES.items():
        mat = UsdShade.Material.Define(stage, f"{palette_root}/{name}")
        shader = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear_rgb(color).tolist()))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        if name in ("YellowGuard", "WhiteEnamel", "PurplePVC"):
            shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(.12)
            shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(.3)
        if microstructure:
            reader = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/UV")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            rel = "materials/assembly_line/" + microstructure
            texture(shader, "Normal", rel + "_normal.png", reader, normal=True)
            texture(shader, "Roughness", rel + "_roughness.png", reader, channels="r")
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[name] = mat
        indices = np.flatnonzero(material_ids == names.index(name)).astype(np.int32)
        subset = UsdShade.MaterialBindingAPI(mesh).CreateMaterialBindSubset(name, Vt.IntArray.FromNumpy(indices))
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat)
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)
    binding.Bind(materials["AnodizedAluminum"])
    colors = np.array([linear_rgb(FINISHES[name][0]) for name in names], dtype=np.float32)[material_ids]
    mesh.CreateDisplayColorAttr(Vt.Vec3fArray.FromNumpy(colors))
    UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor").SetInterpolation(UsdGeom.Tokens.uniform)
    stage.RemovePrim("/World/Looks/Material_0")
    return {"profile": str(profile_path.relative_to(ROOT)), "connected_parts": len(components),
            "materials": {name: {"color_srgb": values[0], "metallic": values[1], "roughness": values[2],
                                  "faces": int(np.sum(material_ids == names.index(name)))}
                          for name, values in FINISHES.items()},
            "textures": [f"materials/assembly_line/{p.name}" for p in sorted(texture_dir.glob("*.png"))],
            "source_geometry_sha256": profile["mesh_sha256"]}


def validate_materials(stage):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(MESH_PATH))
    subsets = UsdShade.MaterialBindingAPI(mesh).GetMaterialBindSubsets()
    faces = np.concatenate([np.asarray(s.GetIndicesAttr().Get()) for s in subsets])
    if not np.array_equal(np.sort(faces), np.arange(len(mesh.GetFaceVertexCountsAttr().Get()))):
        raise ValueError("Material subsets must cover every triangle exactly once")
    for subset in subsets:
        mat, _ = UsdShade.MaterialBindingAPI(subset).ComputeBoundMaterial()
        if not mat:
            raise ValueError(f"Unbound subset: {subset.GetPath()}")
    return len(subsets)


def main(destination):
    stage = Usd.Stage.Open(str(destination))
    # Editing a temporary export makes reruns safe and preserves existing transforms.
    def protected_content(current):
        result = {}
        protected_names = {"points", "faceVertexCounts", "faceVertexIndices", "normals", "extent", "purpose", "visibility"}
        for prim in current.Traverse():
            for attr in prim.GetAttributes():
                name = attr.GetName()
                if name in protected_names or name.startswith(("xform", "physics:", "physx")):
                    result[str(attr.GetPath())] = str(attr.Get())
        return result
    before = protected_content(stage)
    report = apply_materials(stage, destination)
    pending = destination.with_suffix(".materials.pending.usd")
    try:
        stage.GetRootLayer().Export(str(pending))
        loaded = Usd.Stage.Open(str(pending))
        report["material_subsets"] = validate_materials(loaded)
        if protected_content(loaded) != before:
            raise ValueError("Material edit changed protected geometry, transforms or physics")
        report["geometry_transforms_physics_unchanged"] = True
        assert mesh_hash(UsdGeom.Mesh(loaded.GetPrimAtPath(MESH_PATH))) == report["source_geometry_sha256"]
        _, assets, unresolved = UsdUtils.ComputeAllDependencies(str(pending))
        if unresolved:
            raise ValueError(f"Missing textures: {unresolved}")
        report["resolved_textures"] = len(assets)
        os.replace(pending, destination)
    finally:
        pending.unlink(missing_ok=True)
    validation = destination.with_suffix(".validation.json")
    data = json.loads(validation.read_text()) if validation.exists() else {}
    data["appearance"] = report
    data["usd_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    data["external_dependencies"] = report["textures"]
    data["checks"] = [c for c in data.get("checks", []) if c != "standalone_dependencies"]
    for check in ("photo_materials", "material_subsets_partition", "resolved_relative_textures"):
        if check not in data["checks"]:
            data["checks"].append(check)
    validation.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", type=Path, default=ROOT / "assets/Sences/流水线.usd")
    main(parser.parse_args().usd.resolve())
