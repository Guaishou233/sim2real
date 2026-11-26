"""Paired labels use measured geometry and object/finger contacts, not commands."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simulation_rl_infra.tasks.pick_place.replay import PickPlaceReplay, read_replay


SIZE = np.array([.10, .16, .04])  # USD local: height, length, width
UPRIGHT = Rotation.from_euler('y', 90, degrees=True)


def pose(position, rotation=UPRIGHT):
    return [*position, *rotation.as_quat()]


def state(*, center=(0., 0., .05), offset=(.015, .004), yaw=30., fingers=(False, False),
          support=False, pick_support=True, rotation=None, tcp_rotation=None, contacts=()):
    yaw_rotation = Rotation.from_euler('z', yaw, degrees=True)
    box_rotation = yaw_rotation * UPRIGHT if rotation is None else rotation
    tcp_rotation = yaw_rotation if tcp_rotation is None else tcp_rotation
    closing = yaw_rotation.apply([1., 0., 0.])
    along = yaw_rotation.apply([0., 1., 0.])
    tcp = np.asarray(center) + offset[0] * closing + offset[1] * along + [0, 0, .08]
    link_center = tcp + [0, 0, -.01]
    return dict(
        object_pose_xyzw=pose(center, box_rotation), object_velocity=[0.] * 6,
        tcp_pose_xyzw=pose(tcp, tcp_rotation),
        finger_link_poses_xyzw=[pose(link_center - .04 * closing), pose(link_center + .04 * closing)],
        joint_state=[0.] * 6 + [100.], applied_action=[0.] * 7,
        finger_contact=list(fingers), robot_contact=any(fingers), support_contact=support,
        pick_support_contact=pick_support, contact_points_w=list(contacts),
    )


def recorder():
    return PickPlaceReplay(
        seed=7, action_config=dict(action_dim=7, gripper_range=[0, 100]),
        initial_state=state(), goal_xyz=[.2, 0, .05], control_dt=1/60,
        metadata={'object_variant': {'size_local_xyz_m': SIZE.tolist()},
                  'state_schema': {'finger_names': ['link7', 'link8'],
                                   'contact_filters': ['Stand', 'robot/link8', 'robot/base_link', 'robot/link7']}},
        pair=dict(scene_id='scene_000', run_id='A_m+05_r0', group='A', repeat_idx=0,
                  m_cmd=5., off_c=15., off_l=4., s=1, G=40., box_w=40., box_l=160., box_h=100.,
                  mass_scale=1., friction_scale=1., physics_seed=1),
    )


def append(record, phase, observation):
    record.append(phase, np.zeros(7), observation)


def contact(index, position, force=1., normal=(0., 0., 1.)):
    return [index, *position, *normal, force, 0.]


def test_measures_descend_start_in_rotated_box_frame_and_filters_table(tmp_path):
    record = recorder()
    # A strong table contact and a non-finger robot contact occur before any
    # finger/box contact; neither can supply the first-contact label.
    approach = state(contacts=[contact(0, [0, 0, 0], 20.), contact(2, [0, 0, .1])])
    append(record, 'approach', approach)
    box_rotation = Rotation.from_quat(approach['object_pose_xyzw'][3:])
    top = box_rotation.apply([-SIZE[0]/2, 0., 0.]) + np.array([0, 0, .05])
    # PhysX records a signed normal scalar; the object-side finger forces in
    # run_100 are negative, while speculative contact points have zero force.
    append(record, 'descend', state(offset=(.03, .01), contacts=[contact(0, [0, 0, 0]), contact(3, top, -3.)]))
    append(record, 'close', state())
    append(record, 'settle', state(center=(.2, 0, .05), offset=(.05, 0), support=True, pick_support=False))
    path = record.write(tmp_path, path='scene_000/A_m+05_r0.json')
    data = read_replay(path)
    pair = data['pair']
    assert path.parent.name == 'scene_000'
    assert pair['m_meas'] == pytest.approx(5.)
    assert pair['G'] == pytest.approx(40.)
    assert pair['off_c_meas'] == pytest.approx(15.)
    assert pair['off_l_meas'] == pytest.approx(4.)
    assert pair['m_measurement_tick'] == 1
    assert pair['first_contact_tick'] == 2
    assert pair['first_contact_finger'] == 'link7'
    assert pair['first_contact_face'] == 'top'
    assert pair['place_err_box'] == pytest.approx(0.)
    assert pair['place_err_tcp'] == pytest.approx(50.)
    assert pair['box_w'] == pytest.approx(40.)
    assert pair['box_l'] == pytest.approx(160.)
    assert pair['box_h'] == pytest.approx(100.)
    assert pair['grasp_succeeded'] is False
    assert pair['in_hand_rot'] is None
    assert data['metrics']['reason'] == 'grasp_failed'
    assert record.pair == pair
    assert 'm_meas' in data['pair_measurement_definitions']
    with pytest.raises(FileExistsError):
        record.write(tmp_path, path=path)


def test_side_contact_tilt_and_relative_rotation_remove_common_robot_motion():
    record = recorder()
    append(record, 'approach', state())
    box_rotation = Rotation.from_euler('z', 30, degrees=True) * UPRIGHT
    side = box_rotation.apply([0., 0., SIZE[2]/2]) + np.array([0, 0, .05])
    append(record, 'descend', state(contacts=[contact(1, side, normal=box_rotation.apply([0., 0., 1.]))]))
    tilted = Rotation.from_euler('x', 20, degrees=True) * box_rotation
    append(record, 'close', state(rotation=tilted))
    common = Rotation.from_euler('z', 30, degrees=True)
    append(record, 'lift', state(center=(0, 0, .10), fingers=(True, True), pick_support=False,
                                rotation=common * UPRIGHT, tcp_rotation=common))
    # World yaw changes 50 degrees in transfer while the box remains rigidly held.
    common = Rotation.from_euler('z', 80, degrees=True)
    append(record, 'transfer', state(center=(.12, 0, .10), fingers=(True, True), pick_support=False,
                                    rotation=common * UPRIGHT, tcp_rotation=common))
    assert record.pair_result()['in_hand_rot'] == pytest.approx(0., abs=1e-10)
    # Now the box rotates 60 degrees relative to the same gripper.
    append(record, 'transfer', state(center=(.15, 0, .10), fingers=(True, True), pick_support=False,
                                    rotation=common * Rotation.from_euler('z', 60, degrees=True) * UPRIGHT,
                                    tcp_rotation=common))
    pair = record.pair_result()
    assert pair['first_contact_finger'] == 'link8'
    assert pair['first_contact_face'] == 'side'
    assert pair['box_tilt_at_close'] == pytest.approx(0.)  # state before close action
    assert pair['box_tilt_max'] == pytest.approx(20.)
    assert pair['in_hand_rot'] == pytest.approx(60.)
    assert pair['in_hand_rot_start_tick'] == 4
    assert pair['in_hand_rot_end_tick'] == 6
    assert pair['in_hand_rot_end_held'] is True
    assert pair['peak_lift'] == pytest.approx(.05)


def test_contact_filter_order_and_no_contact_nulls_are_explicit():
    record = recorder()
    append(record, 'approach', state())
    append(record, 'descend', state(contacts=[contact(0, [0, 0, 0], 100), contact(1, [0, 0, 0], 0)]))
    pair = record.pair_result()
    assert pair['first_contact_tick'] is None
    assert pair['first_contact_finger'] is None
    assert pair['first_contact_face'] is None
    assert pair['first_contact_fingers'] == []
    bad = deepcopy(record.metadata)
    bad['state_schema']['contact_filters'] = ['Stand', 'robot/link7']
    record.metadata = bad
    with pytest.raises(ValueError, match='exactly the two finger'):
        record.pair_result()


def test_top_rim_contact_uses_solver_plane_not_nearest_box_face():
    record = recorder()
    append(record, 'approach', state())
    rotation = Rotation.from_euler('z', 30, degrees=True) * UPRIGHT
    # PhysX's finite contact offset leaves this point just above the top and
    # exactly on the side plane; distance alone incorrectly calls it a side hit.
    point = rotation.apply([-SIZE[0] / 2 - .001, 0, SIZE[2] / 2]) + [0, 0, .05]
    append(record, 'descend', state(contacts=[contact(3, point, force=-5., normal=(0, 0, 1))]))
    assert record.pair_result()['first_contact_face'] == 'top'
