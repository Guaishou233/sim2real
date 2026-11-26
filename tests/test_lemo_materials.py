"""Check the default AZ1 photo finish and the original URDF appearance."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from simulation_rl_infra.envs.scene import build_scene_cfg, resolve_task_scene
from simulation_rl_infra.robots import get_robot_asset


def assert_lemo_urdf_colors(robot):
    asset_dir = Path(get_robot_asset("lemo_bi").urdf_or_usd_path).parents[1]
    urdf = ET.parse(asset_dir / "urdf/LEMO.urdf").getroot()
    checked = set()
    for mesh in Usd.PrimRange(robot, Usd.TraverseInstanceProxies()):
        if not mesh.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(mesh).ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        link = mesh.GetParent().GetName()
        material = urdf.find(f"link[@name='{link}']/visual/material")
        color = material.find("color")
        if color is None:
            color = urdf.find(f"material[@name='{material.get('name')}']/color")
        r, g, b, alpha = map(float, color.attrib["rgba"].split())
        bound, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
        assert bound, mesh.GetPath()
        shader, _, _ = bound.ComputeSurfaceSource()
        assert shader.GetIdAttr().Get() == "UsdPreviewSurface"
        rgb_attr, = shader.GetInput("diffuseColor").GetValueProducingAttributes()
        alpha_attr, = shader.GetInput("opacity").GetValueProducingAttributes()
        srgb = np.array([r, g, b])
        linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        np.testing.assert_allclose(rgb_attr.Get(), linear, atol=1e-6)
        np.testing.assert_allclose(alpha_attr.Get(), alpha, atol=1e-6)
        checked.add(link)
    assert checked == {link.attrib["name"] for link in urdf.findall("link") if link.find("visual") is not None}


def assert_lemo_photo_materials(robot):
    assert robot.GetVariantSet("appearance").GetVariantSelection() == "az1_photo"
    finishes = {}
    for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        binding = UsdShade.MaterialBindingAPI(prim)
        material, _ = binding.ComputeBoundMaterial()
        name = prim.GetParent().GetName()
        shader, _, _ = material.ComputeSurfaceSource()
        assert shader.GetIdAttr().Get() == "UsdPreviewSurface"
        finishes[name] = material.GetPrim().GetName()
        if name in ("L_camera_link", "R_camera_link"):
            rgb, = shader.GetInput("diffuseColor").GetValueProducingAttributes()
            np.testing.assert_allclose(rgb.Get(), [1, 1, 1], atol=1e-6)
            continue
        assert material.GetPath().HasPrefix(robot.GetPath().AppendChild("AZ1Looks"))
        if name in ("L_arm_link6", "R_arm_link6"):
            collar, = binding.GetMaterialBindSubsets()
            assert 0 < len(collar.GetIndicesAttr().Get()) < len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get())
            carrier, _ = UsdShade.MaterialBindingAPI(collar.GetPrim()).ComputeBoundMaterial()
            assert carrier.GetPrim().GetName() == "SilverShell"
    assert len(finishes) == 21
    assert {"L_camera_link", "R_camera_link"} <= finishes.keys()
    assert finishes["base_link"] == "Platform"
    for side in ("L", "R"):
        assert finishes[f"{side}_arm_link2"] == "Graphite"
        assert finishes[f"{side}_arm_link3"] == "SilverShell"
        assert finishes[f"{side}_arm_link6"] == "JointCover"
        assert finishes[f"{side}_gripper_finger_left_link"] == "Grip"
        assert finishes[f"{side}_gripper_finger_rIght_link"] == "Grip"


def test_lemo_materials_at_task_spawn_point():
    spec = resolve_task_scene("box_flip", robot_asset_id="lemo_bi")
    cfg = build_scene_cfg(spec)
    assert cfg.robot.spawn.visual_material is None
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World").GetReferences().AddReference(spec.usd_path)
    robot = stage.DefinePrim(spec.robot_spawn.spawn_point + "/lemo")
    robot.GetReferences().AddReference(cfg.robot.spawn.usd_path)
    assert_lemo_photo_materials(robot)
    robot.GetVariantSet("appearance").SetVariantSelection("urdf")
    assert_lemo_urdf_colors(robot)
