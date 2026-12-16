from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from simulation_rl_infra.envs import atom_medicine_env
from simulation_rl_infra.envs.atom_medicine_env import AtomMedicineEnv
from simulation_rl_infra.tasks.lemo_tabletop import SQUARE_CORNERS, Tabletop


def test_atom_v1_table_uses_matching_visual_and_support_geometry():
    from pathlib import Path
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    from simulation_rl_infra.paths import assets_dir

    scene = assets_dir() / "Sences/AtomMedicineTable.usda"
    mask = Usd.StagePopulationMask(["/World/TableV1", "/World/GroundPlane", "/World/atompoint"])
    stage = Usd.Stage.OpenMasked(str(scene), mask)
    assert not stage.GetCompositionErrors()
    assert not stage.GetRootLayer().GetPrimAtPath("/World/table_low_327").active
    env = object.__new__(AtomMedicineEnv)
    top = stage.GetPrimAtPath(env.table_path)
    table = top.GetParent()
    visual = table.GetChild("PhotoTop")
    assert UsdGeom.Imageable(top).ComputeVisibility() == "invisible"
    assert not visual.HasAPI(UsdPhysics.CollisionAPI)
    assert sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in table.GetChildren()) == 7
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"], False, True)
    slab = bounds.ComputeWorldBound(visual).ComputeAlignedRange()
    surface = env._read_tabletop(top)
    assert surface.height == pytest.approx(slab.GetMax()[2])
    assert tuple(slab.GetSize()) == pytest.approx((1.3, .4, .02))
    vertices = surface.triangles_xy.reshape(-1, 2)
    np.testing.assert_allclose(vertices.min(0), np.array(slab.GetMin())[:2])
    np.testing.assert_allclose(vertices.max(0), np.array(slab.GetMax())[:2])
    floor = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/GroundPlane"))
    assert surface.height - floor.ExtractTranslation()[2] == pytest.approx(.897474285)
    assert bounds.ComputeWorldBound(table).ComputeAlignedRange().GetMin()[2] == pytest.approx(floor.ExtractTranslation()[2])
    material, _ = UsdShade.MaterialBindingAPI(top).ComputeBoundMaterial("physics")
    contact = UsdPhysics.MaterialAPI(material.GetPrim())
    assert contact.GetStaticFrictionAttr().Get() == pytest.approx(.32)
    assert contact.GetDynamicFrictionAttr().Get() == pytest.approx(.22)
    assert contact.GetRestitutionAttr().Get() == pytest.approx(.18)
    visual_material, _ = UsdShade.MaterialBindingAPI(visual).ComputeBoundMaterial()
    shader = visual_material.GetPrim().GetChild("Shader")
    textures = [attr.Get() for attr in shader.GetAttributes() if attr.GetName().endswith("_texture")]
    assert len(textures) == 4 and all(Path(tex.resolvedPath).is_file() for tex in textures)


def make_scene(seed):
    env = object.__new__(AtomMedicineEnv)
    env.rng = np.random.default_rng(seed)
    # A translated tabletop, including candidate cells outside its safe edge.
    rectangle = np.array([[3., -2.], [4., -2.], [4., -1.], [3., -1.]])
    env.tabletop = Tabletop(.7, rectangle[[[0, 1, 2], [0, 2, 3]]])
    centers = np.array([[x, y] for x in np.linspace(3.01, 3.99, 10) for y in np.linspace(-1.99, -1.01, 9)])
    tiles = centers[:, None, :] + SQUARE_CORNERS * .0085
    env.projection = (np.pad(tiles, ((0, 0), (0, 0), (0, 1))), np.where(centers[:, 0] < 3.5, 1, 2))
    env.dimensions = np.array([[.13, .06, .03], [.09, .065, .05], [.11, .07, .04]])
    env.object_paths = ["A", "B", "C"]
    env.arm_slices = [slice(0, 8), slice(8, 16)]
    env.arms = [SimpleNamespace(origin=[x, -1.5, 1.], grasp_plan=Mock(side_effect=
                lambda xyz, quat, q, size: [q, q, q] if size[2] < .1 and xyz[1] > -1.8 else None))
                for x in (3., 4.)]
    env.adapter = SimpleNamespace(observe=lambda: torch.zeros((1, 16)))
    env.runtime = SimpleNamespace(bodies=SimpleNamespace(
        pose=lambda path: torch.empty((1, 7)), assets={p: Mock() for p in env.object_paths}))
    return env


def test_boxes_sample_ik_feasible_translated_tiles_with_free_yaw():
    env = make_scene(42)
    assert env._randomize()
    corners, masks = env.projection
    cosines = []
    for i, (pose, side, size) in enumerate(zip(env.spawn_poses, env.spawn_sides, env.dimensions, strict=True)):
        xy, rotation = pose[:2], Rotation.from_quat(pose[3:])
        covered = ((xy >= corners[:, :, :2].min(axis=1)) & (xy <= corners[:, :, :2].max(axis=1))).all(axis=1)
        assert masks[covered].tolist() == [1 << side]
        assert pose[1] > -1.8 and pose[2] == env.tabletop.height + size[2] / 2
        assert env.tabletop.contains(xy + (SQUARE_CORNERS * size[:2] / 2) @ rotation.as_matrix()[:2, :2].T).all()
        for other, other_size in zip(env.spawn_poses[:i], env.dimensions[:i], strict=True):
            assert np.linalg.norm(xy - other[:2]) > (np.linalg.norm(size[:2]) + np.linalg.norm(other_size[:2])) / 2
        np.testing.assert_allclose(rotation.apply([0., 0., 1.]), [0., 0., 1.])
        cosines.append(rotation.as_matrix()[0, 0])
    assert np.ptp(cosines) > .2
    repeat = make_scene(42)
    assert repeat._randomize()
    np.testing.assert_array_equal(repeat.spawn_poses, env.spawn_poses)


def test_infeasible_third_carton_does_not_partially_write_layout():
    env = make_scene(42)
    env.dimensions[-1, 2] = .12
    assert not env._randomize()
    for body in env.runtime.bodies.assets.values():
        body.write_root_link_pose_to_sim_index.assert_not_called()


@pytest.mark.parametrize("hand,side", [("left", 0), ("right", 1)])
def test_bin_committed_only_after_complete_route(monkeypatch, hand, side):
    env = make_scene(42)
    assert env._randomize()
    env.place_hand, env.initial, env.dt, env.episode = hand, np.zeros(16), .05, 0
    env.names = env.object_paths
    env.arms[0].side, env.arms[1].side = "left", "right"
    centers = [np.array([3.3, -1.4]), np.array([3.25, -1.4])]
    env.bin = Mock(floor_thickness=.008, rim_height=.032, inner_xy=np.full(2, .228))
    env.bin.candidates.return_value = iter(centers)
    env.bin.contains.return_value = True
    path = SimpleNamespace(donor=side, receiver=side, route="direct", waypoint=None, clearance_m=None,
                           keyframes=[("approach", np.ones(16), .1)])
    plan = Mock(side_effect=[None, path])
    monkeypatch.setattr(atom_medicine_env, "plan_transfer", plan)
    env._plan_selected({"medicine_poses": env.spawn_poses})
    env.bin.place.assert_called_once()
    np.testing.assert_allclose(env.bin.place.call_args.args[0], centers[1])
    assert env.bin.place.call_args.args[1] == env.tabletop.height
    assert env.bin.candidates.call_args.args[3] == side
    assert env.target is not None and env.plan == path and len(env.phases) == 2
    np.testing.assert_allclose(plan.call_args.args[5][:2], centers[1])
    assert plan.call_args.args[5][2] == pytest.approx(env.tabletop.height + .008 + env.dimensions[env.target, 2] / 2)
    assert env.route_metadata["placement_arm"] == hand


def test_handoff_release_and_staging_require_current_physical_evidence():
    env = make_scene(2)
    env.plan = SimpleNamespace(donor=1, receiver=0)
    env.metrics = SimpleNamespace(grasped=True, dual_grasp=True, can_release_donor=False,
                                  can_regrasp_stage=False, can_carry_receiver=False, donor_at_home=False)
    obs = {}
    assert env._phase_failure("verify_dual_grasp", obs) == "receiver_grip_unconfirmed"
    env.metrics.can_release_donor = True
    assert env._phase_failure("verify_dual_grasp", obs) is None
    assert env._phase_failure("verify_receiver_hold", obs) == "receiver_hold_failed"
    assert env._phase_failure("donor_return_home", obs) == "receiver_hold_failed"
    env.metrics.can_carry_receiver = True
    assert env._phase_failure("donor_return_home", obs) == "donor_home_failed"
    assert env._phase_failure("verify_stage", obs) == "stage_not_settled"
    env.metrics.can_regrasp_stage = True
    env._stage_regrasp = Mock(side_effect=[True, False])
    # The carton has settled and the hands are clear. The donor can still
    # be away from home when the measured regrasp begins.
    assert env._phase_failure("verify_stage", obs) is None
    env._stage_regrasp.assert_called_once_with(obs)
    env.metrics.donor_at_home = True
    assert env._phase_failure("donor_return_home", obs) is None
    assert env._phase_failure("verify_stage", obs) == "stage_regrasp_unreachable"
    assert env._stage_regrasp.call_count == 2


def test_staggered_receiver_waits_for_the_loaded_donor_to_reach_its_target():
    env = make_scene(3)
    env.tick, env.plan = 0, SimpleNamespace(donor=1, receiver=0)
    env.metrics = SimpleNamespace(can_present=True)
    commanded = np.r_[np.ones(7), 100., np.full(7, 12.), 50.]
    observed = commanded.copy()
    observed[8] -= 8.
    env.phases = [("handoff_carry_alone", commanded)]
    obs = {"joint_state": observed[None]}
    assert env._phase_failure("handoff_carry_alone", obs) == "donor_wait_pose_missed"
    observed[8] = commanded[8]
    assert env._phase_failure("handoff_carry_alone", obs) is None
    env.metrics.can_present = False
    assert env._phase_failure("handoff_carry_alone", obs) == "donor_hold_lost"


def test_reset_counts_only_planned_episodes_and_explains_exhausted_retries():
    env = make_scene(2)
    env.episode, env.dt = 0, .01
    env.runtime.sim, env.runtime.reset, env.adapter.reset = object(), Mock(), Mock()
    env._select_objects, env._bind_selected = Mock(), Mock()
    env._settle_on_table = Mock(return_value=True)
    env._observation = lambda: {"joint_state": np.zeros((1, 16)), "medicine_poses": env.spawn_poses}
    env.names = env.object_paths
    def decide(obs):
        env.target = None if env._select_objects.call_count == 1 else 0
    env._plan_selected = Mock(side_effect=decide)
    _, info = env.reset()
    assert info["planned"] and env.episode == 1 and env._select_objects.call_count == 2
    env._plan_selected = Mock(side_effect=lambda obs: setattr(env, "target", None))
    with pytest.raises(RuntimeError, match="选中的物体无完整可达的抓取及放置路径"):
        env.reset()
    assert env.episode == 1 and env._plan_selected.call_count == env.max_layout_attempts


@pytest.mark.parametrize("receiver_ready", [False, True])
def test_missed_airborne_reception_stages_only_a_still_held_carton(monkeypatch, receiver_ready):
    env = make_scene(13)
    env.target, env.tick = 0, 0
    env.initial = np.zeros(16)
    env.place_pose = np.array([3.3, -1.5, .73, 0., 0., 0., 1.])
    env.bin_xy = env.place_pose[:2]
    live = np.array([3.5, -1.5, .9, 0., 0., 0., 1.])
    obs = {"joint_state": env.initial[None], "medicine_poses": live[None]}
    stage = SimpleNamespace(waypoint=np.array([3.48, -1.5, .72]), keyframes=[("stage_transfer", env.initial, .5)],
                            receiver_wait_action=np.r_[np.ones(7), 100.])
    env.dt, env.plan = .05, SimpleNamespace(route="handoff", donor=1, receiver=0)
    env.phases = [("handoff_transfer", env.initial), ("receiver_approach", env.initial)]
    env.measured_transfer = {}
    env._shared_points = Mock(return_value=([], [stage.waypoint]))
    env._placement_constraints = Mock(return_value={})
    env.metrics = Mock(can_present=False, receiver_ready=receiver_ready)
    receive = Mock(return_value=None)
    fallback = Mock(return_value=stage)
    monkeypatch.setattr(atom_medicine_env, "plan_handoff_reception", receive)
    monkeypatch.setattr(atom_medicine_env, "plan_held_staging", fallback)

    assert env._phase_failure("handoff_transfer", obs) == "donor_hold_lost"
    receive.assert_not_called()
    fallback.assert_not_called()
    env.metrics.can_present = True
    assert env._phase_failure("handoff_transfer", obs) is None
    assert receive.call_count == int(receiver_ready)
    np.testing.assert_array_equal(fallback.call_args.args[3], live)
    assert env.plan is stage and all(p == "stage_transfer" for p, _ in env.phases[1:])
    env.metrics.switch_to_stage.assert_called_once()
    assert env.measured_transfer["route_change"] == "handoff_to_stage"
    np.testing.assert_array_equal(env.measured_transfer["receiver_wait_action"], stage.receiver_wait_action)
