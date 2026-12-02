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
from simulation_rl_infra.envs.scene.conveyor import cloned_conveyors

ROOT = "/World/envs/env_0/ConveyorBelt"


def test_rotate_vector_preserves_public_quaternion_convention():
    half = 0.5 ** 0.5
    assert rotate_vector((half, 0, 0, half), (1, 0, 0)) == pytest.approx((0, 1, 0))


def test_mailer_playback_composes_only_in_the_standalone_scene():
    source = resolve_scene_usd(None)
    stage = Usd.Stage.Open(str(source))
    playback = stage.GetPrimAtPath("/ConveyorPlayback")
    script, = playback.GetAttribute("omni:scripting:scripts").Get()
    assert script.resolvedPath == str(source.with_name("conveyor_playback.py"))
    bag = stage.GetPrimAtPath("/ConveyorPlayback/Mailer/Generate_a_SimReady")
    assert bag.GetAttribute("omniphysics:deformableBodyEnabled").Get()
    assert bag.GetAttribute("omniphysics:mass").Get() == pytest.approx(0.30)
    assert bag.GetAttribute("physxDeformableBody:enableSpeculativeCCD").Get()
    assert not playback.GetPath().HasPrefix(stage.GetDefaultPrim().GetPath())
    for name in ("ConveyorBeltAZ1", "ConveyorBeltBox", "ConveyorBeltRigid", "ConveyorBeltSurface"):
        carton_stage = Usd.Stage.Open(str(source.with_name(name + ".usda")))
        assert not carton_stage.GetPrimAtPath(bag.GetPath())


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


def test_discharge_roller_is_tangent_and_turns_downstream_in_each_clone():
    stage = Usd.Stage.CreateInMemory()
    source = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    source.GetReferences().AddReference(str(resolve_scene_usd(None)))
    prepare_conveyors(stage, ROOT)
    UsdGeom.Xform.Define(stage, "/World/envs/env_1").AddTranslateOp().Set((26., 0., 0.))
    clone = UsdGeom.Xform.Define(stage, ROOT.replace("env_0", "env_1"))
    clone.GetPrim().GetReferences().AddInternalReference(ROOT)
    centers = []
    for root in (ROOT, str(clone.GetPath())):
        surfaces = cloned_conveyors(stage, [root])
        belt, = [s for s in surfaces if s.roller_path]
        plate = stage.GetPrimAtPath(belt.proxy_path)
        roll = UsdGeom.Capsule(stage.GetPrimAtPath(belt.roller_path))
        assert roll.GetPath().GetParentPath() == plate.GetPath().GetParentPath()
        rel = stage.GetPrimAtPath(belt.prim_path).GetRelationship("simrl:dischargeRoller")
        steel, = rel.GetTargets()
        assert str(steel) == root + "/pipline/AssemblyLine/WideConveyor/Rollers/Part_233/Collision"
        assert not UsdPhysics.CollisionAPI(stage.GetPrimAtPath(steel)).GetCollisionEnabledAttr().Get()
        table = stage.GetPrimAtPath(root + "/pipline/AssemblyLine/TransferTable/Worktop/Part_250/Collision")
        assert UsdPhysics.CollisionAPI(table).GetCollisionEnabledAttr().Get()
        assert roll.GetPath() in UsdPhysics.FilteredPairsAPI(plate).GetFilteredPairsRel().GetTargets()
        radius = roll.GetRadiusAttr().Get()
        assert radius == pytest.approx(.04, abs=1e-5)
        axis_center = roll.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        end = UsdGeom.Xformable(plate).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).Transform(
            Gf.Vec3d(.5, 0., .5))
        top = Gf.Vec3d(0., 0., radius)
        assert end == pytest.approx(axis_center + top, abs=1e-6)
        assert Gf.Cross(Gf.Vec3d(*belt.roller_omega), top) == pytest.approx(belt.velocity)
        centers.append(axis_center)
    assert centers[1] - centers[0] == pytest.approx((26., 0., 0.))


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
    model.drive_step()


def test_physx_step_writes_only_plates_in_backend_order_and_keeps_reset_selective():
    import warp as wp

    wp.init()
    paths = [f"/env_{env}/plate_{plate}" for plate in range(2) for env in range(2)]
    order = [2, 0, 3, 1]
    poses = torch.tensor([[i, 2 * i, 1, 0, 0, 0, 1] for i in range(4)], dtype=torch.float32)
    surfaces = [ConveyorSurface("belt", (0, 0), (1, 1), 1, (0, i + 1, 0), proxy_path=paths[i],
                                roller_path=paths[2 + i], roller_omega=(-(i + 1), 0, 0)) for i in range(2)]
    writes = []

    def record(data, ids):
        writes.append((wp.to_torch(data).clone(), wp.to_torch(ids).tolist()))

    view = SimpleNamespace(prim_paths=[paths[i] for i in order], set_transforms=record, set_velocities=record)

    def create_view(requested):
        assert requested == paths
        return view

    first, second = RecordingPlate(), RecordingPlate()
    plates = SimpleNamespace(validate=lambda: None, assets={"a": first, "b": second},
                             paths=paths, initial_poses=poses, num_envs=2)
    model = ConveyorModel(surfaces)
    model.bind(plates, physx_sim_view=SimpleNamespace(create_rigid_body_view=create_view))
    model.drive_step()
    assert torch.equal(writes[0][0], poses[order])
    assert writes[1][0].tolist() == [[0, 0, 0, -1, 0, 0], [0, 1, 0, 0, 0, 0],
                                     [0, 0, 0, -2, 0, 0], [0, 2, 0, 0, 0, 0]]
    assert writes[0][1] == writes[1][1] == [0, 1, 2, 3]
    model.drive([1])
    assert len(writes) == 2
    assert first.poses[-1][0] == second.poses[-1][0] == [1]
    assert torch.equal(second.poses[-1][1], poses[[3]])
    assert second.speeds[-1][1].tolist() == [[0, 0, 0, -2, 0, 0]]
