#!/usr/bin/env python3
"""Rebuild the sealed cardboard parcel's collision panels, contact material and shell inertia."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


ASSETS = Path(__file__).resolve().parents[1] / "assets"
OUTER_SIZE_XYZ_M = (0.10, 0.17, 0.12)  # CAD axes: width, length, height
WALL_THICKNESS_M = 0.003
CONTACT_STIFFNESS_N_PER_M = 160_000.0
CONTACT_DAMPING_NS_PER_M = 85.0


def prepare() -> None:
    mesh_stage = Usd.Stage.Open(str(ASSETS / "objects/longbox/longbox_a10_inst.usd"))
    root = mesh_stage.GetDefaultPrim()
    variant = root.GetVariantSet("PhysicsVariant")
    # Select only for editing. The standalone asset still opens in its visual variant.
    mesh_stage.SetEditTarget(mesh_stage.GetSessionLayer())
    variant.SetVariantSelection("RigidBody")
    mesh = root.GetChild("SM_LongBox_A10_Body_01").GetChild("M_LongBox_A01_Body")
    material = UsdShade.Material(root.GetChild("PhysicsMaterials").GetChild("cardboard"))
    # The CAD meshes share a coordinate frame. Size their original geometry
    # about the footprint center and bottom, leaving the rigid body's pose intact.
    low, high = np.asarray(UsdGeom.Mesh(mesh).GetExtentAttr().Get(), dtype=np.float64)
    outer = np.array(OUTER_SIZE_XYZ_M)
    scale = outer / (high - low)
    anchor = (low + high) / 2
    anchor[2] = low[2]
    center = anchor + [0, 0, outer[2] / 2]
    inner = outer - 2 * WALL_THICKNESS_M
    if np.any(inner <= 0) or not material:
        raise ValueError("Expected a cardboard material and an exterior wider than two walls")

    mesh_layer = mesh_stage.GetRootLayer()
    original_spec = mesh_layer.ExportToString()
    with Usd.EditContext(mesh_stage, mesh_layer):
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh):
                prim.GetAttribute("xformOp:scale").Set(Gf.Vec3f(*scale))
                prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*(anchor * (1 - scale))))
    with variant.GetVariantEditContext(mesh_layer):
        # Give this parcel a damped normal response when squeezed between a
        # finger and the table. Other assets referencing cardboard keep their
        # own material settings. Raw schema attributes also work in plain USD.
        cardboard = material.GetPrim()
        cardboard.AddAppliedSchema("PhysxMaterialAPI")
        cardboard.CreateAttribute(
            "physxMaterial:compliantContactStiffness", Sdf.ValueTypeNames.Float, custom=False
        ).Set(CONTACT_STIFFNESS_N_PER_M)
        cardboard.CreateAttribute(
            "physxMaterial:compliantContactDamping", Sdf.ValueTypeNames.Float, custom=False
        ).Set(CONTACT_DAMPING_NS_PER_M)
        UsdPhysics.CollisionAPI(mesh).CreateCollisionEnabledAttr(False)
        shell = UsdGeom.Xform.Define(mesh_stage, root.GetPath().AppendChild("Shell"))
        shell.CreatePurposeAttr(UsdGeom.Tokens.guide)
        shell.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        # Top and bottom own the full footprint. Each remaining pair fits between
        # earlier panels, so they share edges without duplicating wall volume.
        spans = outer.copy()
        for axis, names in ((2, ("Bottom", "Top")), (0, ("Left", "Right")), (1, ("Back", "Front"))):
            size = spans.copy()
            size[axis] = WALL_THICKNESS_M
            for sign, name in zip((-1, 1), names):
                position = center.copy()
                position[axis] += sign * (outer[axis] - WALL_THICKNESS_M) / 2
                panel = UsdGeom.Cube.Define(mesh_stage, shell.GetPath().AppendChild(name))
                panel.CreateSizeAttr(1)
                panel.CreateExtentAttr([Gf.Vec3f(-0.5), Gf.Vec3f(0.5)])
                transform = UsdGeom.XformCommonAPI(panel)
                transform.SetTranslate(Gf.Vec3d(*position))
                transform.SetScale(Gf.Vec3f(*size))
                UsdPhysics.CollisionAPI.Apply(panel.GetPrim())
                binding = UsdShade.MaterialBindingAPI.Apply(panel.GetPrim())
                binding.Bind(material, materialPurpose="physics")
            spans[axis] = inner[axis]

    scene = Usd.Stage.OpenMasked(
        str(ASSETS / "Sences/ConveyorBelt.usd"),
        Usd.StagePopulationMask([Sdf.Path("/World/longbox_a10")]),
    )
    parcel = scene.GetPrimAtPath("/World/longbox_a10")
    # Read the single-body reference while writing the shared, parcel-local
    # mass properties. Selecting the variant in the session preserves the
    # default model when the generated scene is next opened.
    with Usd.EditContext(scene, scene.GetSessionLayer()):
        models = parcel.GetVariantSet("parcelModel")
        if "rigid" not in models.GetVariantNames():
            raise ValueError("Task scene is missing the rigid parcel model")
        models.SetVariantSelection("rigid")
    mass_api = UsdPhysics.MassAPI(parcel)
    mass = mass_api.GetMassAttr().Get()
    # Uniform wall mass: subtract the central void's inertia at the same density.
    def unit_density_inertia(dimensions):
        squared = dimensions**2
        return dimensions.prod() * (squared.sum() - squared) / 12

    shell_density = mass / (outer.prod() - inner.prod())
    inertia = shell_density * (unit_density_inertia(outer) - unit_density_inertia(inner))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf.GetIdentity())
    if mesh_layer.ExportToString() != original_spec:
        mesh_layer.Save()
    scene.GetRootLayer().Save()


if __name__ == "__main__":
    prepare()
