"""Portable, measured USD timelines. All references resolve within recovery/assets."""

import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from simulation_rl_infra.paths import assets_dir

from .layout import digest

CAMERAS = ("head", "left_wrist", "right_wrist")
TARGET = "/World/MedicineBoxes/M"
SURFACES = (
    ("wood", "solid_wood"),
    ("stone", "granite"),
    ("metal", "stainless_steel"),
    ("plastic", "abs"),
    ("wood", "plywood"),
    ("stone", "marble"),
    ("composite", "terrazzo"),
    ("rubber", "fine_grip"),
)


def link(source, dest):
    if not dest.exists():
        try:
            os.link(source, dest)
        except OSError:
            shutil.copyfile(source, dest)


def prepare_robot(path):
    if path.exists():
        return
    s = Usd.Stage.Open(str(assets_dir() / "robots/atom/atom_tabletop.usda"))
    s.SetEditTarget(s.GetSessionLayer())
    s.GetPrimAtPath("/ATOM/Physics").SetActive(False)
    for prim in list(s.Traverse()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.IsA(UsdGeom.Camera):
            cam = UsdGeom.Camera(prim)
            cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 100))
            cam.CreateFocalLengthAttr().Set(20)
            prefix = "omni:lensdistortion:opencvPinhole:"
            cam.CreateHorizontalApertureAttr().Set(640 * 20 / prim.GetAttribute(prefix + "fx").Get())
            cam.CreateVerticalApertureAttr().Set(480 * 20 / prim.GetAttribute(prefix + "fy").Get())
            cam.CreateHorizontalApertureOffsetAttr().Set(0.0)
            cam.CreateVerticalApertureOffsetAttr().Set(0.0)
    s.Flatten().Export(str(path))


def table_assets(cache, group, seed):
    from med_box_sdg.scene.reference.table_maps import generate_tabletop_maps
    from med_box_sdg.scene.reference.tabletop import sample_table_surface

    order = np.random.default_rng(seed).permutation(len(SURFACES))
    if group.get("route") in ("handoff", "stage"):
        kind, sub = {"handoff": ("wood", "veneer"), "stage": ("stone", "quartz")}[group["route"]]
    else:
        kind, sub = SURFACES[order[group["group"] - 1]]
    rng = np.random.default_rng(group["appearance_seed"])
    options = {"material_weights": {kind: 1}, "colorful_probability": 0.0}
    meta = sample_table_surface({"table": {"appearance": options}}, rng, kind, sub)
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / "table.usdc"
    if not path.exists():
        maps = generate_tabletop_maps(
            kind, sub, meta["pattern_variant"], surface_finish=meta.get("surface_finish")
        )
        table = Usd.Stage.Open(str(assets_dir() / "Sences/TableV1.usd"))
        table.SetEditTarget(table.GetSessionLayer())
        shader = table.GetPrimAtPath("/World/Task/Looks/PhotoTabletop/Shader")
        for k, prop in (
            ("albedo", "diffuse"),
            ("roughness", "reflectionroughness"),
            ("metallic", "metallic"),
            ("normal", "normalmap"),
        ):
            name = k + ".png"
            Image.fromarray(maps[k]).save(cache / name)
            shader.GetAttribute(f"inputs:{prop}_texture").Set(Sdf.AssetPath("./" + name))
        for key, value in {
            "diffuse_tint": Gf.Vec3f(*meta["base_color_rgb"]),
            "metallic_constant": meta["metallic"],
            "reflection_roughness_constant": meta["roughness"],
            "clearcoat_weight": meta["clearcoat"],
            "clearcoat_reflection_roughness": meta["clearcoat_roughness"],
        }.items():
            shader.GetAttribute("inputs:" + key).Set(value)
        layer = table.Flatten()
        # Flatten resolves asset paths against the generating layer. Restore portable names.
        from pxr import UsdUtils

        UsdUtils.ModifyAssetPaths(layer, lambda a: "./" + Path(a).name if a.endswith(".png") else a)
        layer.Export(str(path))
    meta["texture_sha256"] = {p.name: digest(p) for p in sorted(cache.glob("*.png"))}
    return meta


def print_material(stage, root, texture):
    mat = UsdShade.Material.Define(stage, root)
    surface = UsdShade.Shader.Define(stage, root + "/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    types = Sdf.ValueTypeNames
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    surface.CreateInput("roughness", types.Float).Set(0.55)
    color = surface.CreateInput("diffuseColor", types.Color3f)
    if not texture:
        color.Set(Gf.Vec3f(0.86, 0.86, 0.82))
        return mat
    read = UsdShade.Shader.Define(stage, root + "/Read")
    read.CreateIdAttr("UsdPrimvarReader_float2")
    read.CreateInput("varname", types.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, root + "/Print")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", types.Asset).Set(Sdf.AssetPath(texture))
    tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
    tex.CreateInput("st", types.Float2).ConnectToSource(read.ConnectableAPI(), "result")
    color.ConnectToSource(tex.ConnectableAPI(), "rgb")
    return mat


def add_carton(stage, path, model, v3, assets):
    obj = UsdGeom.Xform.Define(stage, path)
    # Face axes are right-handed, with the front artwork facing upwards.
    x, y, z = np.diag(np.array(model["size_m"]) / 2)
    faces = {
        "front": (z, -x, -y),
        "back": (-z, x, -y),
        "top": (-y, x, z),
        "bottom": (y, -x, z),
        "left": (x, y, z),
        "right": (-x, -y, z),
    }
    materials = {}
    for name, (center, u, v) in faces.items():
        part = UsdGeom.Mesh.Define(stage, f"{path}/{name}")
        points = np.array([center - u - v, center + u - v, center + u + v, center - u + v], dtype=np.float32)
        part.CreatePointsAttr(points)
        part.CreateFaceVertexCountsAttr([4])
        part.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        part.CreateSubdivisionSchemeAttr("none")
        part.CreateExtentAttr([points.min(0).tolist(), points.max(0).tolist()])
        face = model["faces"].get(name)
        if face is None and name in ("top", "bottom"):
            face = model["faces"].get("strip")
        uv = [(0, 0), (1, 0), (1, 1), (0, 1)]
        texture = None
        if face:
            source = v3 / face["path"]
            dest = assets / (face["sha256"] + source.suffix)
            if not dest.exists():
                shutil.copyfile(source, dest)
            if digest(dest) != face["sha256"]:
                raise ValueError(f"Unexpected texture hash for {dest}")
            texture = "./" + dest.name
            if (face["size"][0] < face["size"][1]) != (np.linalg.norm(u) < np.linalg.norm(v)):
                uv = uv[1:] + uv[:1]
        UsdGeom.PrimvarsAPI(part).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(uv)
        if texture not in materials:
            materials[texture] = print_material(stage, path + "/Mat_" + name, texture)
        UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(materials[texture])
    return obj.GetPrim()


def measured(prim, poses):
    obj = UsdGeom.Xformable(prim)
    obj.ClearXformOpOrder()
    op = obj.AddTransformOp(opSuffix="measured")
    obj.SetResetXformStack(True)
    mats = np.tile(np.eye(4), (len(poses), 1, 1))
    mats[:, 3, :3] = poses[:, :3]
    mats[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix().transpose(0, 2, 1)
    op.Set(Gf.Matrix4d(mats[0].tolist()))
    for i, m in enumerate(mats, 1):
        op.Set(Gf.Matrix4d(m.tolist()), i)


def build_replay(work, recovery, cfg, group, row, raw, v3):
    assets = recovery / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    prepare_robot(work / "robot.usdc")
    link(work / "robot.usdc", assets / "robot.usdc")
    cache = work / f"table_{group['group']:02}"
    appearance = table_assets(cache, group, cfg["seed"])
    for f in cache.iterdir():
        link(f, assets / f.name)
    stage = Usd.Stage.CreateNew(str(assets / "motion.usdc"))
    layer = stage.GetRootLayer()
    stage.SetDefaultPrim(stage.DefinePrim("/World", "Xform"))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(30)
    stage.SetFramesPerSecond(30)
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(len(raw["poses"]))
    robot = stage.DefinePrim("/World/Robot", "Xform")
    robot.GetReferences().AddReference("./robot.usdc")
    links = {p.GetName(): p for p in Usd.PrimRange(robot) if p.GetName() in raw["link_names"]}
    for i, name in enumerate(raw["link_names"]):
        measured(links[name], raw["links"][:, i])
    physics = Sdf.Layer.FindOrOpen(str(work / "physics.usda"))
    table = stage.DefinePrim("/World/TableV1", "Xform")
    table.GetReferences().AddReference("./table.usdc")
    for a in physics.GetPrimAtPath("/World/TableV1").attributes.values():
        Sdf.CopySpec(physics, a.path, layer, a.path)
    path = "/World/" + row["bin"]
    Sdf.CopySpec(physics, path, layer, path)
    stage.GetPrimAtPath(path).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*raw["bin_pose"][:3]))
    for child in stage.GetPrimAtPath(path).GetChildren():
        UsdPhysics.RigidBodyAPI(child).CreateRigidBodyEnabledAttr(False)
    for i, key in enumerate(row["ids"]):
        obj = add_carton(
            stage, "/World/MedicineBoxes/" + ("M", "D1", "D2")[i], cfg["models"][key], v3, assets
        )
        measured(obj, raw["poses"][:, i])
    floor = UsdGeom.Cube.Define(stage, "/World/Floor")
    floor.CreateSizeAttr(1)
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.78))
    floor.AddScaleOp().Set(Gf.Vec3f(12, 12, 0.02))
    floor.CreateDisplayColorAttr([(0.27, 0.33, 0.37)])
    UsdLux.DomeLight.Define(stage, "/World/Ambient").CreateIntensityAttr(430)
    fill = UsdLux.DistantLight.Define(stage, "/World/Fill")
    fill.CreateIntensityAttr(950)
    fill.CreateAngleAttr(12)
    UsdGeom.Xformable(fill).AddRotateXYZOp().Set(Gf.Vec3f(-24, 28, 0))
    layer.Save()
    main = Usd.Stage.CreateNew(str(recovery / "replay_with_cameras.usda"))
    main.GetRootLayer().subLayerPaths = ["assets/motion.usdc"]
    main.SetDefaultPrim(main.GetPrimAtPath("/World"))
    main.SetStartTimeCode(1)
    main.SetEndTimeCode(len(raw["poses"]))
    main.SetFramesPerSecond(30)
    main.SetTimeCodesPerSecond(30)
    main.GetRootLayer().Save()
    return appearance


def build_batch(work, output, v3):
    import json

    from .layout import dump

    cfg = json.loads((work / "config.json").read_text())
    for g in cfg["groups"]:
        group = f"S{g['group']:02}"
        for src in sorted((work / group).glob("R*/record.json")):
            rec = output / group / src.parent.name / "recovery"
            if (rec / "appearance.json").exists():
                continue
            print("USD", rec, flush=True)
            row = json.loads(src.read_text())["layout"]
            with np.load(src.parent / "raw.npz") as f:
                meta = build_replay(work, rec, cfg, g, row, dict(f), v3)
            dump(rec / "appearance.json", meta)
