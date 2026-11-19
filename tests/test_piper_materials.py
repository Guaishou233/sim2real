"""Piper's joint covers and markings use the colors of individual DAE parts."""

import pytest
from pxr import Usd, UsdGeom, UsdShade

from simulation_rl_infra.robots import get_robot_asset


@pytest.mark.parametrize("asset_id,link", [
    ("piper_uni", "link2"), ("piper_bi", "left_link2"), ("piper_bi", "right_link2"),
])
def test_joint_cover_retains_dae_colors_when_referenced(asset_id, link):
    stage = Usd.Stage.CreateInMemory()
    robot = stage.DefinePrim("/World/Robot")
    robot.GetReferences().AddReference(get_robot_asset(asset_id).urdf_or_usd_path)
    colors = set()
    for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or link not in str(prim.GetPath()).split("/"):
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        subsets = UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()
        for part in [s.GetPrim() for s in subsets] or [prim]:
            material, _ = UsdShade.MaterialBindingAPI(part).ComputeBoundMaterial()
            shader, _, _ = material.ComputeSurfaceSource()
            assert shader.GetIdAttr().Get() == "UsdPreviewSurface"
            color_attr, = shader.GetInput("diffuseColor").GetValueProducingAttributes()
            rgb = color_attr.Get()
            mdl = material.GetSurfaceOutput("mdl")
            if mdl:
                mdl_shader, _, _ = material.ComputeSurfaceSource("mdl")
                assert mdl_shader.GetInput("diffuse_color_constant").Get() == pytest.approx(tuple(rgb))
            colors.add(tuple(round(v, 3) for v in rgb))
    # Linear RGB for the red markings, dark plastic and light gray housing.
    assert {(0.631, 0.019, 0.019), (0.026, 0.026, 0.026), (0.578, 0.578, 0.578)} <= colors
