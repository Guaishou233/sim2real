from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from simulation_rl_infra.paths import assets_dir
from simulation_rl_infra.tasks.atom_medicines import MedicinePool, medicine_catalog


@pytest.fixture
def stage():
    mask = Usd.StagePopulationMask(["/World/MedicinePool", "/World/MedicineStorageShelf", "/World/objectpoint"])
    scene = assets_dir() / "Sences/AtomMedicineTable.usda"
    stage = Usd.Stage.OpenMasked(str(scene), mask)
    assert not stage.GetCompositionErrors()
    marker = stage.GetPrimAtPath("/World/objectpoint")
    assert not marker or not marker.IsActive()
    stage.SetEditTarget(stage.GetSessionLayer())
    return stage


def test_catalog_cartons_keep_original_prints_and_metric_physics(stage):
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"], useExtentsHint=False, ignoreVisibility=True)
    shelf = stage.GetPrimAtPath("/World/MedicineStorageShelf")
    shelf_bounds = bounds.ComputeWorldBound(shelf).ComputeAlignedRange()
    assert shelf.HasAPI(UsdPhysics.CollisionAPI)
    catalog = medicine_catalog()
    assert len(catalog) == len(stage.GetPrimAtPath("/World/MedicinePool").GetChildren()) == 32
    for medicine in catalog:
        prim = stage.GetPrimAtPath("/World" + medicine.suffix)
        children = list(Usd.PrimRange(prim))
        assert [p for p in children if p.HasAPI(UsdPhysics.RigidBodyAPI)] == [prim]
        assert not any(p.IsA(UsdPhysics.Joint) for p in children)
        assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(0.025)
        collider, = [p for p in children if p.HasAPI(UsdPhysics.CollisionAPI)]
        contact_material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
        assert contact_material.GetPrim().HasAPI(UsdPhysics.MaterialAPI)
        assert contact_material.GetPrim().GetName() == "Contact_carton"
        collider_bounds = bounds.ComputeWorldBound(collider).ComputeAlignedRange()
        assert tuple(collider_bounds.GetSize()) == pytest.approx(medicine.size_m)
        assert collider_bounds.GetMin()[2] == pytest.approx(shelf_bounds.GetMax()[2], abs=1e-8)
        for axis in (0, 1):
            assert shelf_bounds.GetMin()[axis] < collider_bounds.GetMin()[axis]
            assert collider_bounds.GetMax()[axis] < shelf_bounds.GetMax()[axis]
        # Original printed panels align to the catalog box within 0.1 mm.
        visual_bounds = bounds.ComputeWorldBound(prim.GetChild("Source")).ComputeAlignedRange()
        assert tuple(visual_bounds.GetMin()) == pytest.approx(tuple(collider_bounds.GetMin()), abs=1e-4)
        assert tuple(visual_bounds.GetMax()) == pytest.approx(tuple(collider_bounds.GetMax()), abs=1e-4)
        textures = [p.GetAttribute("inputs:file").Get() for p in children
                    if p.IsA(UsdShade.Shader) and p.HasAttribute("inputs:file")]
        assert len(textures) == 6
        assert all(isinstance(t, Sdf.AssetPath) and Path(t.resolvedPath).is_file() for t in textures)


def test_episode_reselection_changes_visible_originals_and_keeps_colliders_hidden(stage):
    bodies = {m.suffix: None for m in medicine_catalog()}
    runtime = SimpleNamespace(bodies=SimpleNamespace(assets=bodies), scene_root="/World",
                              sim=SimpleNamespace(stage=stage))
    pool = MedicinePool(runtime)
    rng = np.random.default_rng(13)
    draws = []
    for _ in range(2):
        selected = {m.suffix for m in pool.select(rng)}
        assert len(selected) == 3
        visible = set()
        for suffix in bodies:
            prim = stage.GetPrimAtPath("/World" + suffix)
            if UsdGeom.Imageable(prim.GetChild("Source")).ComputeVisibility() == "inherited":
                visible.add(suffix)
            assert UsdGeom.Imageable(prim.GetChild("Collider")).ComputeVisibility() == "invisible"
        assert visible == selected
        draws.append(selected)
    assert draws[0] != draws[1]
    assert {m.suffix for m in pool.select(np.random.default_rng(13))} == draws[0]
