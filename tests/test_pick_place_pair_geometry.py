"""Box-frame pair commands and private USD perturbations preserve paired scenes."""
import json
from collections import Counter

import numpy as np
import pytest
from pxr import Usd, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from simulation_rl_infra.envs.scene import load_task_config, resolve_task_scene
from simulation_rl_infra.tasks.pick_place.policy import (
    NOMINAL_QUAT_XYZW, box_grasp_geometry, calibrated_approach_offset, plan_pick_place,
)
from simulation_rl_infra.tasks.pick_place.randomization import write_episode_scene


def _plan(**kwargs):
    arguments = dict(
        initial_action=[0., 42.97, -54.43, 0., 31.51, 0., 87.5],
        object_position_w=[.30, .145, .2265], goal_position_w=[.32, -.15, .2425],
        base_position_w=[.02, 0., .18], base_quat_xyzw=[0., 0., 0., 1.],
        object_quat_xyzw=(Rotation.from_euler('z', 25, degrees=True)
                          * Rotation.from_quat(NOMINAL_QUAT_XYZW)).as_quat(),
        dt=1 / 60, seed=1, alignment_radius_m=0.,
    )
    arguments.update(kwargs)
    return plan_pick_place(**arguments)


def test_pair_offset_rotates_with_box_and_has_no_seed_noise():
    commands = dict(alignment_offset_cl_m=[.012, -.008], align_place_box_center=True)
    plan = _plan(**commands)
    other_seed = _plan(seed=9021, **commands)
    np.testing.assert_array_equal(plan.actions, other_seed.actions)
    rotation = Rotation.from_euler('z', 25, degrees=True).as_matrix()[:2, :2]
    np.testing.assert_allclose(plan.offset_xy_m, rotation @ [.012, -.008], atol=1e-12)
    np.testing.assert_allclose(plan.alignment_point_w[:2], [.30, .145] + plan.offset_xy_m)
    assert len(plan.actions) == 519
    assert Counter(plan.phases) == dict(approach=99, descend=54, close=36, lift=54,
                                      transfer=111, lower=51, release=30, retreat=48, settle=36)


def test_box_center_release_compensates_long_axis_offset():
    plan = _plan(alignment_offset_cl_m=[.005, .045], align_place_box_center=True)
    phases = np.array(plan.phases)
    for phase in ('transfer', 'lower', 'release', 'retreat', 'settle'):
        tcp_xy = plan.tcp_targets_w[np.flatnonzero(phases == phase)[-1], :2]
        np.testing.assert_allclose(tcp_xy - plan.offset_xy_m, [.32, -.15], atol=.0004)
    legacy = _plan(alignment_offset_cl_m=[.005, .045])
    np.testing.assert_allclose(legacy.tcp_targets_w[-1, :2], [.32, -.15], atol=.0004)


def test_explicit_pair_offset_rejects_random_sampling_and_bad_values():
    with pytest.raises(ValueError, match='alignment_radius_m=0'):
        _plan(alignment_offset_cl_m=[0., 0.], alignment_radius_m=.06)
    for bad in ([0.], [0., 0., 0.], [float('nan'), 0.]):
        with pytest.raises(ValueError, match='finite closure and long'):
            _plan(alignment_offset_cl_m=bad)


def test_zero_approach_compensation_preserves_the_original_commands_exactly():
    arguments = dict(alignment_offset_cl_m=[.012, -.008], align_place_box_center=True)
    original = _plan(**arguments)
    zero = _plan(approach_offset_cl_m=[0., 0.], **arguments)
    np.testing.assert_array_equal(zero.actions, original.actions)
    np.testing.assert_array_equal(zero.tcp_targets_w, original.tcp_targets_w)
    np.testing.assert_array_equal(zero.phase_progress, original.phase_progress)
    assert zero.phases == original.phases


def test_approach_compensation_changes_only_approach_and_descent_targets():
    arguments = dict(alignment_offset_cl_m=[.022, .0065], align_place_box_center=True)
    original = _plan(**arguments)
    correction = np.array([-.00443, .00392])
    calibrated = _plan(approach_offset_cl_m=correction, **arguments)
    frame = Rotation.from_euler('z', 25, degrees=True).as_matrix()[:2, :2]
    phases = np.array(calibrated.phases)
    end_approach = np.flatnonzero(phases == 'approach')[-1]
    np.testing.assert_allclose(calibrated.tcp_targets_w[end_approach, :2]
                               - original.tcp_targets_w[end_approach, :2],
                               frame @ correction, atol=2.e-6)
    assert not np.allclose(calibrated.tcp_targets_w[phases == 'descend'],
                           original.tcp_targets_w[phases == 'descend'])
    end_descent = np.flatnonzero(phases == 'descend')[-1]
    np.testing.assert_allclose(calibrated.tcp_targets_w[end_descent], original.alignment_point_w,
                               atol=2.e-6)
    later = ~np.isin(phases, ['approach', 'descend'])
    np.testing.assert_allclose(calibrated.tcp_targets_w[later], original.tcp_targets_w[later], atol=2.e-6)
    np.testing.assert_array_equal(calibrated.alignment_point_w, original.alignment_point_w)
    np.testing.assert_array_equal(calibrated.offset_xy_m, original.offset_xy_m)
    np.testing.assert_array_equal(calibrated.phase_progress, original.phase_progress)
    assert calibrated.phases == original.phases
    assert len(calibrated.actions) == 519


@pytest.mark.parametrize('offset', [[0.], [0., 0., 0.], [float('nan'), 0.]])
def test_approach_compensation_rejects_invalid_offsets(offset):
    with pytest.raises(ValueError, match='approach_offset_cl_m must contain finite'):
        _plan(approach_offset_cl_m=offset)


def test_affine_approach_calibration_corrects_cross_axis_tracking_response():
    # A constant bias alone cannot correct the cross-axis and gain errors over
    # a margin sweep or the C group's long-axis offsets.
    response = np.array([[.982, .018], [-.013, 1.024]])
    bias = np.array([.0044, -.0039])
    for target in ([.032, -.009], [-.031, .010], [.005, .065], [0., 0.]):
        target = np.asarray(target)
        correction = calibrated_approach_offset(target, response_cl=response, bias_cl_m=bias)
        measured = response @ (target + correction) + bias
        np.testing.assert_allclose(measured, target, atol=1.e-15)
        assert not np.allclose(response @ (target - bias) + bias, target, atol=1.e-5)


def test_identity_approach_calibration_needs_no_compensation():
    target = np.array([.027, -.008])
    correction = calibrated_approach_offset(target, response_cl=np.eye(2), bias_cl_m=[0., 0.])
    np.testing.assert_array_equal(correction, [0., 0.])


@pytest.mark.parametrize('overrides,match', [
    ({'offset_cl_m': [0.]}, 'two-vector'),
    ({'bias_cl_m': [0., 0., 0.]}, 'two-vector'),
    ({'response_cl': [1., 0., 0., 1.]}, '2x2'),
    ({'offset_cl_m': [float('nan'), 0.]}, 'finite'),
    ({'bias_cl_m': [0., float('inf')]}, 'finite'),
    ({'response_cl': [[1., float('nan')], [0., 1.]]}, 'finite'),
    ({'response_cl': [[1., 1.], [1., 1.]]}, 'well-conditioned'),
    ({'response_cl': [[1., 0.], [0., 1.e-8]]}, 'well-conditioned'),
])
def test_affine_approach_calibration_rejects_unusable_fits(overrides, match):
    arguments = dict(offset_cl_m=[.01, -.01], response_cl=np.eye(2), bias_cl_m=[.004, -.004])
    arguments.update(overrides)
    with pytest.raises(ValueError, match=match):
        calibrated_approach_offset(**arguments)


def test_settled_geometry_projects_actual_box_dimensions():
    yaw = Rotation.from_euler('z', -31, degrees=True)
    quat = (yaw * Rotation.from_quat(NOMINAL_QUAT_XYZW)).as_quat()
    geometry = box_grasp_geometry([.093, .176, .045], quat)
    np.testing.assert_allclose(geometry['horizontal_axes_w'], yaw.as_matrix()[:2, :2], atol=1e-12)
    assert geometry['width_m'] == pytest.approx(.045)
    assert geometry['length_m'] == pytest.approx(.176)
    assert geometry['height_m'] == pytest.approx(.093)


def test_saved_scene_pose_and_physics_replay_exactly_without_resampling(tmp_path):
    source = resolve_task_scene('pick_place').usd_path
    settings = load_task_config('pick_place')['pick_place']
    original_bytes = open(source, 'rb').read()
    reference = write_episode_scene(source, tmp_path / 'base.usda', settings, seed=14)
    # An explicit saved pose must be used, including Z, rather than reconstructed
    # from yaw and the current support height.
    reference['position_w_m'][2] += .001
    reference['mass_kg'] *= 1.04
    reference['inertia_local_kg_m2'] = (np.array(reference['inertia_local_kg_m2']) * 1.04).tolist()
    loaded = json.loads(json.dumps(reference))
    replay = write_episode_scene(source, tmp_path / 'saved.usda', settings, seed=910, recorded=loaded)
    assert replay == reference
    variant = write_episode_scene(source, tmp_path / 'jitter.usda', settings, seed=999,
                                  recorded=loaded, mass_scale=1.07, friction_scale=.93)
    assert variant['position_w_m'] == reference['position_w_m']
    assert variant['orientation_xyzw'] == reference['orientation_xyzw']
    assert variant['mass_kg'] == pytest.approx(reference['mass_kg'] * 1.07)
    assert variant['physics_material']['static_friction'] == pytest.approx(.465)
    assert variant['physics_material']['dynamic_friction'] == pytest.approx(.465)
    assert write_episode_scene(source, tmp_path / 'replayed_jitter.usda', settings,
                               seed=0, recorded=variant) == variant
    stage = Usd.Stage.Open(str(tmp_path / 'jitter.usda'))
    box = stage.GetPrimAtPath(settings['object_path'])
    material, _ = UsdShade.MaterialBindingAPI(box).ComputeBoundMaterial('physics')
    assert material
    assert str(material.GetPath()).startswith(settings['object_path'] + '/')
    assert UsdPhysics.MaterialAPI(material.GetPrim()).GetStaticFrictionAttr().Get() == pytest.approx(.465)
    assert UsdPhysics.MassAPI(box).GetMassAttr().Get() == pytest.approx(variant['mass_kg'])
    for path in settings['pick_support_paths'] + settings['support_paths']:
        other, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial('physics')
        assert not other
    assert open(source, 'rb').read() == original_bytes


def test_shared_material_is_cloned_before_scaling(tmp_path):
    source = resolve_task_scene('pick_place').usd_path
    settings = load_task_config('pick_place')['pick_place']
    stage = Usd.Stage.Open(source)
    # Flatten to keep the temporary test asset self-contained.
    stage = Usd.Stage.Open(stage.Flatten())
    material = UsdShade.Material.Define(stage, '/World/SharedMaterial')
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(.8)
    physics.CreateDynamicFrictionAttr(.6)
    physics.CreateRestitutionAttr(.1)
    for path in [settings['object_path'], *settings['pick_support_paths']]:
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(material, materialPurpose='physics')
    custom = tmp_path / 'shared.usda'
    stage.GetRootLayer().Export(str(custom))
    result = write_episode_scene(custom, tmp_path / 'scaled.usda', settings, seed=10, friction_scale=1.1)
    assert result['physics_material']['static_friction'] == pytest.approx(.88)
    stage = Usd.Stage.Open(str(tmp_path / 'scaled.usda'))
    shared = UsdPhysics.MaterialAPI(stage.GetPrimAtPath('/World/SharedMaterial'))
    assert shared.GetStaticFrictionAttr().Get() == pytest.approx(.8)
    material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(settings['object_path'])).ComputeBoundMaterial('physics')
    physics = UsdPhysics.MaterialAPI(material.GetPrim())
    assert physics.GetDynamicFrictionAttr().Get() == pytest.approx(.66)
    assert physics.GetRestitutionAttr().Get() == pytest.approx(.1)


@pytest.mark.parametrize('kwargs', [{'mass_scale': 0}, {'friction_scale': -1}, {'mass_scale': float('nan')}])
def test_perturbations_must_be_positive_finite(tmp_path, kwargs):
    source = resolve_task_scene('pick_place').usd_path
    settings = load_task_config('pick_place')['pick_place']
    with pytest.raises(ValueError, match='finite and positive'):
        write_episode_scene(source, tmp_path / 'invalid.usda', settings, seed=0, **kwargs)
