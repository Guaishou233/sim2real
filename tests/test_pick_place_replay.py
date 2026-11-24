import numpy as np
import pytest

from simulation_rl_infra.tasks.pick_place.replay import PickPlaceReplay, read_replay


def state(x, z, *, fingers=(False, False), support=False, opened=100., speed=0.):
    return dict(object_pose_xyzw=[x, 0., z, 0., 0., 0., 1.], object_velocity=[speed] + [0.] * 5,
                joint_state=[0.] * 6 + [opened], applied_action=[0.] * 7,
                finger_contact=list(fingers), robot_contact=any(fingers), support_contact=support,
                pick_support_contact=False)


def record(fingers=(True, True)):
    recorder = PickPlaceReplay(seed=1, action_config=dict(action_dim=7, gripper_range=[0, 100]),
                               control_dt=1 / 30, initial_state=state(0., 0.1), goal_xyz=[0.2, 0., 0.1],
                               metadata={'offset_xy_m': [0.001, -0.002]})
    for phase, x, z in [('lift', 0., 0.155), ('lift', 0., 0.156), ('transfer', 0.12, 0.16),
                        ('lower', 0.2, 0.11)]:
        recorder.append(phase, np.zeros(7), state(x, z, fingers=fingers, opened=40.))
    return recorder


def settle(recorder, **kwargs):
    for _ in range(12):
        recorder.append('settle', np.ones(7), state(0.2, 0.1, **kwargs))


def test_records_success_and_incomplete_separately(tmp_path):
    recorder = record()
    settle(recorder, support=True)
    path = recorder.write(tmp_path)
    data = read_replay(path)
    assert path.parent.name == 'success'
    assert data['metrics']['success'] and data['steps'][-1]['success']
    assert data['steps'][-1]['action'] == [1.] * 7 and data['steps'][-1]['info']['phase'] == 'settle'
    assert data['initial_state']['object_pose_xyzw'] == state(0., 0.1)['object_pose_xyzw']
    assert data['metadata']['offset_xy_m'] == [0.001, -0.002]
    second = recorder.write(tmp_path, completed=False)
    assert second.parent.name == 'incomplete'
    assert read_replay(second)['metrics']['completed'] is False


def test_grasp_requires_actual_carry_by_both_fingers(tmp_path):
    recorder = record(fingers=(True, False))
    settle(recorder, support=True)
    path = recorder.write(tmp_path)
    assert path.parent.name == 'failed'
    assert read_replay(path)['metrics']['reason'] == 'grasp_failed'


def test_tipping_while_still_on_stand_never_counts_as_a_grasp():
    recorder = record()
    for sample in recorder.episode.steps:
        sample.observation['pick_support_contact'] = True
    settle(recorder, support=True)
    assert recorder.result()['reason'] == 'grasp_failed'


@pytest.mark.parametrize(('kwargs', 'reason'), [
    ({'support': True, 'fingers': (True, True)}, 'release_failed'),
    ({'support': True, 'opened': 50.}, 'release_failed'),
    ({'support': False}, 'placement_failed'),
    ({'support': True, 'speed': 0.12}, 'placement_failed'),
])
def test_placement_requires_open_fingers_and_stable_support(kwargs, reason):
    recorder = record()
    settle(recorder, **kwargs)
    assert recorder.result()['reason'] == reason


def test_object_must_remain_at_goal_through_last_frame():
    recorder = record()
    settle(recorder, support=True)
    recorder.append('settle', np.ones(7), state(0.25, 0.1, support=True))
    assert recorder.result()['reason'] == 'placement_failed'


def test_v1_stream_replays_without_v2_sensor_fields(tmp_path):
    import json

    data = dict(task_name='pick_place', pick_place_version=1, robot_asset_id='piper_uni',
                action_config={'action_dim': 7}, control_dt=1/60,
                steps=[{'action': [0.] * 7, 'info': {'phase': 'approach'}}])
    path = tmp_path / 'legacy.json'
    path.write_text(json.dumps(data))
    assert read_replay(path) == data


def test_video_pts_preserve_partial_final_stride(tmp_path):
    import av
    from simulation_rl_infra.tasks.pick_place.vision import _encode_image, _write_mp4

    frames = [_encode_image('JPEG', np.full((24, 32, 3), value, dtype=np.uint8)) for value in (30, 100, 170)]
    path = tmp_path / 'eye.mp4'
    _write_mp4(path, frames, [0, 3, 5], 1/60, 3)
    with av.open(str(path)) as stream:
        decoded = list(stream.decode(video=0))
    np.testing.assert_allclose([frame.time for frame in decoded], [0, 3/60, 5/60], atol=1e-9)
    assert all((frame.width, frame.height) == (32, 24) for frame in decoded)
