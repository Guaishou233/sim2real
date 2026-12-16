"""Check the composed ATOM asset without starting Isaac Sim or loading SDG."""

from collections import Counter
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from simulation_rl_infra.robots import get_robot_asset


def test_atom_appearance_bindings_and_face_partitions():
    asset = Path(get_robot_asset("atom_bi").urdf_or_usd_path)
    stage = Usd.Stage.Open(str(asset))
    assert not stage.GetCompositionErrors()
    base, accents = Counter(), Counter()
    accent_faces = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        binding = UsdShade.MaterialBindingAPI(prim)
        material, _ = binding.ComputeBoundMaterial()
        if not material or material.GetPath().GetParentPath() != "/ATOM/PhotoAppearance":
            continue
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdGeom.Imageable(prim).ComputePurpose() != "guide"
        base[material.GetPrim().GetName()] += 1
        subsets = {s.GetPrim().GetName(): s for s in binding.GetMaterialBindSubsets()}
        if not subsets:
            continue
        assert set(subsets) == {"PhotoShell", "PhotoAccent"}
        assert binding.GetMaterialBindSubsetsFamilyType() == UsdGeom.Tokens.partition
        valid, reason = UsdGeom.Subset.ValidateFamily(UsdGeom.Mesh(prim), "face", "materialBind")
        assert valid, reason
        shell, accent = (subsets[k] for k in ("PhotoShell", "PhotoAccent"))
        assert UsdShade.MaterialBindingAPI(shell).ComputeBoundMaterial()[0].GetPath() == material.GetPath()
        detail = UsdShade.MaterialBindingAPI(accent).ComputeBoundMaterial()[0]
        accents[detail.GetPrim().GetName()] += 1
        accent_faces += len(accent.GetIndicesAttr().Get())
    assert base == {"robot_graphite": 20, "robot_black": 3, "hand_silver": 22}
    assert accents == {"robot_black": 1, "wheel_orange": 2, "rubber_pad": 18}
    assert accent_faces == 94214


def test_atom_sdg_surface_parameters():
    stage = Usd.Stage.Open(str(get_robot_asset("atom_bi").urdf_or_usd_path))
    for name, srgb, roughness, metallic in [
        ("robot_graphite", [0.34, 0.38, 0.43], 0.39, 0.25),
        ("robot_black", [0.075, 0.095, 0.12], 0.5, 0.12),
        ("wheel_orange", [0.96, 0.39, 0.12], 0.48, 0.12),
        ("hand_silver", [0.84, 0.86, 0.9], 0.34, 0.36),
        ("rubber_pad", [0.11, 0.13, 0.16], 0.74, 0.0),
    ]:
        mat = UsdShade.Material.Get(stage, f"/ATOM/PhotoAppearance/{name}")
        shader = mat.ComputeSurfaceSource()[0]
        assert shader.GetIdAttr().Get() == "UsdPreviewSurface"
        linear = ((np.array(srgb) + 0.055) / 1.055) ** 2.4
        assert np.allclose(shader.GetInput("diffuseColor").Get(), linear)
        assert np.isclose(shader.GetInput("roughness").Get(), roughness)
        assert np.isclose(shader.GetInput("metallic").Get(), metallic)
