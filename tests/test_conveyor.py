"""USD plate geometry and the commands sent to belt rigid bodies; no simulator required."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from simulation_rl_infra.envs.scene import (
    ConveyorModel, ConveyorSurface, prepare_conveyors, resolve_scene_usd, rotate_vector,
)
from simulation_rl_infra.envs.scene.conveyor import PLATE_MASS_KG, PLATE_THICKNESS_M

ROOT = "/World/envs/env_0/ConveyorBelt"


def test_rotate_vector_preserves_public_quaternion_convention():
    half = 0.5 ** 0.5
    assert rotate_vector((half, 0, 0, half), (1, 0, 0)) == pytest.approx((0, 1, 0))


def test_plates_match_the_collision_geometry_and_authored_velocity():
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim(ROOT, "Xform")
    root.GetReferences().AddReference(str(resolve_scene_usd(None)))
    expected = {}
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["guide", "default", "proxy", "render"])
    for prim in Usd.PrimRange(root):
        body = UsdPhysics.RigidBodyAPI(prim)
        if body and body.GetKinematicEnabledAttr().Get():
            top = bbox.ComputeWorldBound(prim.GetChild("Collision")).ComputeAlignedRange().GetMax()[2]
            expected[str(prim.GetPath())] = tuple(body.GetVelocityAttr().Get()), top

    surfaces = prepare_conveyors(stage, ROOT)
    assert len(surfaces) == len(expected) == 6
    by_name = {s.name: s for s in surfaces}
    for surface in surfaces:
        velocity, top = expected[surface.prim_path]
        assert surface.top_z == pytest.approx(top, abs=1.e-5)
        assert surface.velocity == pytest.approx(velocity)
        plate = stage.GetPrimAtPath(surface.proxy_path)
        assert plate.IsA(UsdGeom.Cube)
        assert plate.HasAPI(UsdPhysics.CollisionAPI)
        assert plate.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not UsdPhysics.RigidBodyAPI(plate).GetKinematicEnabledAttr().Get()
        assert UsdPhysics.MassAPI(plate).GetMassAttr().Get() == PLATE_MASS_KG
        assert UsdGeom.Imageable(plate).ComputeVisibility() == UsdGeom.Tokens.invisible
        matrix = UsdGeom.Xformable(plate).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        assert matrix.ExtractTranslation()[2] == pytest.approx(top - PLATE_THICKNESS_M / 2, abs=1.e-5)
        tangent = matrix.TransformDir(Gf.Vec3d.XAxis()).GetNormalized()
        assert tangent == pytest.approx(Gf.Vec3d(*velocity).GetNormalized())
        filtered = UsdPhysics.FilteredPairsAPI(plate).GetFilteredPairsRel().GetTargets()
        assert all("longbox" not in str(path) and "robopoint" not in str(path) for path in filtered)

    for name in ("Part_045", "Part_171"):
        plate = stage.GetPrimAtPath(by_name[name].proxy_path)
        matrix = UsdGeom.Xformable(plate).GetLocalTransformation()
        assert matrix.TransformDir(Gf.Vec3d.YAxis()).GetLength() == pytest.approx(0.335, abs=1.e-4)


class RecordingPlate:
    def __init__(self):
        self.poses = []
        self.speeds = []

    def write_root_link_pose_to_sim_index(self, *, root_pose, env_ids):
        self.poses.append((env_ids, root_pose.clone()))

    def write_root_com_velocity_to_sim_index(self, *, root_velocity, env_ids):
        self.speeds.append((env_ids, root_velocity.clone()))


def test_drive_reanchors_only_plates_with_their_own_world_velocities():
    paths = [f"/env_{env}/plate_{plate}" for plate in range(2) for env in range(2)]
    origin = torch.tensor([[0., 0, 1, 0, 0, 0, 1], [26., 0, 1, 0, 0, 0, 1],
                           [1., 1, 2, 0, 0, 0, 1], [27., 1, 2, 0, 0, 0, 1]])
    surfaces = [ConveyorSurface("belt", (0, 0), (1, 1), 1, v, proxy_path=path)
                for path, v in zip(paths, [(0.25, 0, 0), (0, 0, 0), (-0.18, 0.18, 0), (0, -0.25, 0)])]
    first, second = RecordingPlate(), RecordingPlate()
    plates = SimpleNamespace(validate=lambda: None, assets={"plate_0": first, "plate_1": second},
                             paths=paths, initial_poses=origin, num_envs=2)
    model = ConveyorModel(surfaces[::-1])
    model.bind(plates)
    model.drive()
    model.drive()
    for index, plate in enumerate((first, second)):
        rows = slice(2 * index, 2 * index + 2)
        for ids, pose in plate.poses:
            assert ids is None and torch.equal(pose, origin[rows])
        for ids, velocity in plate.speeds:
            assert ids is None
            assert torch.equal(velocity[:, :3], torch.tensor([s.velocity for s in surfaces[rows]]))
            assert not velocity[:, 3:].any()

    model.drive([1])
    model.drive([])
    for index, plate in enumerate((first, second)):
        assert len(plate.poses) == len(plate.speeds) == 3
        assert plate.poses[-1][0] == plate.speeds[-1][0] == [1]
        assert torch.equal(plate.poses[-1][1], origin[[2 * index + 1]])
    broken = ConveyorModel([replace(surfaces[0], proxy_path="/cargo")])
    with pytest.raises(ValueError):
        broken.bind(plates)


def test_empty_scene_has_no_belt_writes():
    model = ConveyorModel([])
    assert not model.enabled
    assert model.status() == []
    model.drive()
