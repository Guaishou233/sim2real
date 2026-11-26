"""Measured paired-grasp labels, computed from the recorded physical trajectory.

Lengths in the public pair record are millimeters, except ``peak_lift`` (m).
A missing event is represented by JSON null, never by a fabricated zero.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


PAIR_MEASUREMENT_DEFINITIONS = {
    'm_meas': ('At the state immediately before the first descend command: half the finger-link '
               'separation projected onto the box closing axis, minus the absolute projected '
               'finger-link midpoint offset, minus half the box projected width; mm.'),
    'G': 'Half the Euclidean distance between the two finger link origins at m_measurement_tick; mm.',
    'first_contact_face': ('Dominant box-local axis of the force-bearing contact normal; '
                           'top/bottom use the box local axis that was upright after settling.'),
    'box_tilt_at_close': 'Angle of the initially upward box axis to world +Z before the first close command; degrees.',
    'in_hand_rot': ('Geodesic change of box orientation relative to TCP, from first supported-by-both-fingers '
                    'lift >= min_lift_m without either support to the final transfer sample; degrees. '
                    'Null if no such grasp/transfer exists. in_hand_rot_end_held records contact at the endpoint.'),
    'place_err_box': 'Final box-center horizontal distance to the fixed goal; mm.',
    'place_err_tcp': 'Final TCP horizontal distance to the same fixed goal; mm.',
}


def _box_axes(initial_state, size):
    rotation = Rotation.from_quat(initial_state['object_pose_xyzw'][3:]).as_matrix()
    up = int(np.argmax(np.abs(rotation[2])))
    short = min((i for i in range(3) if i != up), key=lambda i: size[i])
    up_sign = 1.0 if rotation[2, up] >= 0 else -1.0
    return short, up, up_sign


def _horizontal_frame(state, short):
    rotation = Rotation.from_quat(state['object_pose_xyzw'][3:]).as_matrix()
    closing = rotation[:2, short].copy()
    length = np.linalg.norm(closing)
    if length < 1.e-8:
        raise ValueError('The settled box closing axis must have a horizontal projection')
    closing /= length
    if closing[0] < 0:
        closing *= -1
    return rotation, closing, np.array([-closing[1], closing[0]])


def _before_phase(initial_state, samples, phase):
    previous = initial_state
    for sample in samples:
        if sample.info['phase'] == phase:
            return previous
        previous = sample.observation
    return None


def _contact_face(point_w, normal_w, state, size, up, up_sign):
    pose = np.asarray(state['object_pose_xyzw'], dtype=float)
    inverse = Rotation.from_quat(pose[3:]).inv()
    local = inverse.apply(np.asarray(point_w) - pose[:3])
    normal = inverse.apply(normal_w)
    # At the upper rim the solver contact point can be nearer the side plane
    # even though the contact normal is upward. Use the measured contact plane
    # to preserve those important finger-on-top failures.
    if np.linalg.norm(normal) > 1.e-8:
        axis = int(np.argmax(np.abs(normal)))
    else:
        axis = int(np.argmin(np.abs(np.abs(local) - size / 2)))
    if axis == up:
        return 'top' if local[axis] * up_sign >= 0 else 'bottom'
    return 'side'


def measured_pair(pair, *, initial_state, steps, metadata, goal_xyz, metrics, min_lift_m=0.035):
    """Return command fields plus labels derived solely from observed physics states."""
    result = dict(pair)
    size = np.asarray(metadata['object_variant']['size_local_xyz_m'], dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('Paired measurements require three positive box dimensions')
    short, up, up_sign = _box_axes(initial_state, size)
    schema = metadata['state_schema']
    names = schema['finger_names']
    if len(names) != 2 or len(set(names)) != 2:
        raise ValueError('Paired measurements require two distinct finger names')
    finger_filters = {i: name for i, path in enumerate(schema['contact_filters'])
                      for name in names if path.rsplit('/', 1)[-1] == name}
    if len(finger_filters) != 2:
        raise ValueError('Paired contact filters must identify exactly the two finger links')

    at_descend = _before_phase(initial_state, steps, 'descend')
    result.update(m_meas=None, m_measurement_tick=None, off_c_meas=None, off_l_meas=None,
                  G_projected=None, first_contact_tick=None, first_contact_finger=None,
                  first_contact_face=None, box_tilt_at_close=None, in_hand_rot=None,
                  in_hand_rot_start_tick=None, in_hand_rot_end_tick=None,
                  in_hand_rot_max=None, in_hand_rot_end_held=None)
    if at_descend is not None:
        fingers = np.asarray(at_descend['finger_link_poses_xyzw'], dtype=float)
        if fingers.shape != (2, 7) or not np.isfinite(fingers).all():
            raise ValueError('Paired measurements require two finite finger link poses')
        rotation, closing, along = _horizontal_frame(at_descend, short)
        center = np.asarray(at_descend['object_pose_xyzw'][:3], dtype=float)
        projected = (fingers[:, :2] - center[:2]) @ closing
        projected_g = abs(projected[1] - projected[0]) / 2
        offset = (fingers[:, :2].mean(axis=0) - center[:2])
        width = float(np.abs(closing @ rotation[:2]) @ size)
        result.setdefault('G_cmd', result.get('G'))
        result.update(
            G=float(np.linalg.norm(fingers[1, :3] - fingers[0, :3]) * 500),
            G_projected=float(projected_g * 1000),
            m_meas=float((projected_g - abs(projected.mean()) - width / 2) * 1000),
            m_measurement_tick=int(at_descend.get('tick', 0)),
            off_c_meas=float(offset @ closing * 1000), off_l_meas=float(offset @ along * 1000),
            box_w=width * 1000,
            box_l=float(np.abs(along @ rotation[:2]) @ size * 1000),
            box_h=float(np.abs(rotation[2]) @ size * 1000),
        )

    states = [initial_state, *(sample.observation for sample in steps)]
    def tilt(state):
        vertical = Rotation.from_quat(state['object_pose_xyzw'][3:]).as_matrix()[2, up] * up_sign
        return float(np.degrees(np.arccos(np.clip(vertical, -1.0, 1.0))))

    at_close = _before_phase(initial_state, steps, 'close')
    if at_close is not None:
        result['box_tilt_at_close'] = tilt(at_close)
    result['box_tilt_max'] = max(tilt(state) for state in states)
    for state in states:
        contacts = [row for row in state.get('contact_points_w', [])
                    if int(row[0]) in finger_filters and abs(float(row[7])) > 1.e-4]
        if contacts:
            # Contacts in the same physics step are simultaneous. Resolve the
            # scalar label deterministically, and retain all contacts below.
            contacts.sort(key=lambda row: (int(row[0]), *row[1:4]))
            row = contacts[0]
            result.update(first_contact_tick=int(state.get('tick', 0)),
                          first_contact_finger=finger_filters[int(row[0])],
                          first_contact_face=_contact_face(row[1:4], row[4:7], state, size, up, up_sign),
                          first_contact_fingers=sorted({finger_filters[int(row[0])] for row in contacts}),
                          first_contact_faces=sorted({_contact_face(row[1:4], row[4:7], state, size, up, up_sign)
                                                      for row in contacts}))
            break
    result.setdefault('first_contact_fingers', [])
    result.setdefault('first_contact_faces', [])

    baseline = None
    rotations = []
    start_z = float(initial_state['object_pose_xyzw'][2])
    for sample in steps:
        state = sample.observation
        if sample.info['phase'] not in ('lift', 'transfer'):
            continue
        fingers = state['finger_contact']
        held = (len(fingers) == 2 and all(fingers) and not state['pick_support_contact']
                and not state['support_contact'] and state['object_pose_xyzw'][2] - start_z >= min_lift_m)
        if baseline is None and not held:
            continue
        relative = (Rotation.from_quat(state['tcp_pose_xyzw'][3:]).inv()
                    * Rotation.from_quat(state['object_pose_xyzw'][3:]))
        if baseline is None:
            baseline = relative
            result['in_hand_rot_start_tick'] = int(state['tick'])
        angle = float(np.degrees((baseline.inv() * relative).magnitude()))
        rotations.append(angle)
        if sample.info['phase'] == 'transfer':
            result['in_hand_rot'] = angle
            result['in_hand_rot_end_tick'] = int(state['tick'])
            result['in_hand_rot_end_held'] = bool(held)
    if rotations:
        result['in_hand_rot_max'] = max(rotations)
    final = states[-1]
    goal = np.asarray(goal_xyz, dtype=float)[:2]
    result.update(grasp_succeeded=bool(metrics['grasp_succeeded']), peak_lift=float(metrics['peak_lift_m']),
                  place_err_box=float(np.linalg.norm(np.asarray(final['object_pose_xyzw'][:2]) - goal) * 1000),
                  place_err_tcp=float(np.linalg.norm(np.asarray(final['tcp_pose_xyzw'][:2]) - goal) * 1000))
    return result
