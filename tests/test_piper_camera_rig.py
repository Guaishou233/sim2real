import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.robots import get_robot_asset


def test_camera_assets_share_optics_and_only_the_physical_rig_changes_dynamics():
    asset = get_robot_asset("piper_uni")
    original, optics, rig = (Usd.Stage.Open(path) for path in (
        asset.urdf_or_usd_path, asset.camera_optics_usd, asset.camera_rig_usd))
    for stage in (optics, rig):
        assert not stage.GetCompositionErrors()
        assert stage.GetDefaultPrim().GetName() == "piper"
    for role, extra_mass in (("overview_rgb", 0.689), ("wrist_rgb", 0.062)):
        path = "/piper/" + asset.camera_calibrations[role]["camera_prim_path"]
        camera = rig.GetPrimAtPath(path)
        optical_camera = optics.GetPrimAtPath(path)
        assert camera.IsA(UsdGeom.Camera) and optical_camera.IsA(UsdGeom.Camera)
        assert not original.GetPrimAtPath(path)
        cache = UsdGeom.XformCache()
        assert np.allclose(cache.GetLocalToWorldTransform(camera), cache.GetLocalToWorldTransform(optical_camera))
        frame = camera.GetParent()
        for name in ("Housing", "Lens"):
            piece = frame.GetChild(name)
            assert piece.HasAPI(UsdPhysics.CollisionAPI)
            assert not optical_camera.GetParent().GetChild(name)
            # The pinhole and forward half-space (-Z) are in front of both solids.
            relative = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeRelativeBound(piece, frame)
            assert relative.ComputeAlignedRange().GetMin()[2] > 0
        link_path = frame.GetParent().GetPath()
        assert rig.GetPrimAtPath(link_path).HasAPI(UsdPhysics.RigidBodyAPI)
        old = UsdPhysics.MassAPI(original.GetPrimAtPath(link_path))
        bare = UsdPhysics.MassAPI(optics.GetPrimAtPath(link_path))
        mounted = UsdPhysics.MassAPI(rig.GetPrimAtPath(link_path))
        assert bare.GetMassAttr().Get() == old.GetMassAttr().Get()
        assert bare.GetDiagonalInertiaAttr().Get() == old.GetDiagonalInertiaAttr().Get()
        assert mounted.GetMassAttr().Get() == pytest.approx(old.GetMassAttr().Get() + extra_mass)
        assert np.all(np.asarray(mounted.GetDiagonalInertiaAttr().Get()) > 0.)
