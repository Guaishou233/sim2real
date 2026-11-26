"""Author LEMO's AZ1 photo finish on render meshes in the standalone USD."""

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt


# Approximate sRGB, metallic and roughness from the AZ1 head and wrist photos.
FINISHES = {
    "Platform": ((0.35, 0.36, 0.38), 0.42, 0.38),
    "Graphite": ((0.21, 0.22, 0.24), 0.22, 0.39),
    "SilverShell": ((0.74, 0.75, 0.77), 0.56, 0.32),
    "JointCover": ((0.14, 0.145, 0.155), 0.0, 0.44),
    "Grip": ((0.115, 0.115, 0.12), 0.0, 0.80),
}
ARM_FINISHES = {
    "arm_base_link": "Graphite", "arm_link1": "JointCover", "arm_link2": "Graphite",
    "arm_link3": "SilverShell", "arm_link4": "SilverShell", "arm_link5": "JointCover",
    "arm_link6": "JointCover", "gripper_finger_left_link": "Grip", "gripper_finger_rIght_link": "Grip",
}


def add_lemo_appearance(stage):
    """Install the photo and URDF material choices on an already flattened stage."""
    root = stage.GetDefaultPrim()
    variants = root.GetVariantSets().AddVariantSet("appearance")
    variants.AddVariant("urdf")
    variants.SetVariantSelection("urdf")
    finish_by_link = {"base_link": "Platform"}
    finish_by_link.update({f"{side}_{link}": finish for side in ("L", "R") for link, finish in ARM_FINISHES.items()})
    meshes = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        link = prim.GetParent().GetName()
        if link in ("L_camera_link", "R_camera_link"):
            # Both appearances use the white material supplied with the wrist camera CAD.
            continue
        if link not in finish_by_link or link in meshes:
            raise ValueError(f"Unexpected LEMO visual mesh {prim.GetPath()}")
        binding = UsdShade.MaterialBindingAPI(prim)
        original, _ = binding.ComputeBoundMaterial()
        if not original:
            raise ValueError(f"Missing URDF material on {prim.GetPath()}")
        # Local bindings outrank variants. Move the original target into the URDF choice.
        prim.RemoveProperty("material:binding")
        with variants.GetVariantEditContext():
            binding.Bind(original)
        meshes[link] = prim
    if meshes.keys() != finish_by_link.keys():
        raise ValueError(f"Missing LEMO visual links: {finish_by_link.keys() - meshes.keys()}")

    variants.AddVariant("az1_photo")
    variants.SetVariantSelection("az1_photo")
    with variants.GetVariantEditContext():
        scope = UsdGeom.Scope.Define(stage, root.GetPath().AppendChild("AZ1Looks"))
        materials = {}
        for name, (srgb, metallic, roughness) in FINISHES.items():
            material = UsdShade.Material.Define(stage, scope.GetPath().AppendChild(name))
            shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("PreviewSurface"))
            shader.CreateIdAttr("UsdPreviewSurface")
            rgb = np.array(srgb)
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear))
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
            materials[name] = material
        for link, prim in meshes.items():
            binding = UsdShade.MaterialBindingAPI(prim)
            binding.Bind(materials[finish_by_link[link]])
            if link in ("L_arm_link6", "R_arm_link6"):
                # The G1Z housing flares towards the fingers along local +X.
                # Select the distal shell past that shoulder for the silver finger carrier.
                mesh = UsdGeom.Mesh(prim)
                if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
                    raise ValueError(f"Expected a triangulated G1Z wrist: {prim.GetPath()}")
                points = np.asarray(mesh.GetPointsAttr().Get())
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                indices = np.flatnonzero(points[faces, 0].mean(axis=1) >= 0.052).astype(np.int32)
                if not 0 < len(indices) < len(faces):
                    raise ValueError(f"Could not locate the distal wrist housing on {prim.GetPath()}")
                subset = binding.CreateMaterialBindSubset("FingerCarrier", Vt.IntArray.FromNumpy(indices))
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(materials["SilverShell"])
