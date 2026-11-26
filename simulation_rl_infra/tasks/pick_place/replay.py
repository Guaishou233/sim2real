"""Measure and replay a single Piper pick-and-place episode in the USD world frame."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from simulation_rl_infra.data import EpisodeRecord, TrajectoryStep


class PickPlaceObserver:
    """Sample the actual articulated robot, dynamic object and filtered PhysX contacts."""

    def __init__(self, runtime, action_adapter, object_suffix, finger_body_names, support_paths, pick_support_paths):
        from pxr import Usd, UsdPhysics
        from simulation_rl_infra.robots import get_robot_asset
        from simulation_rl_infra.tasks.pick_place.policy import PAD_CENTER_Z_M

        if runtime.num_envs != 1 or len(runtime.robots) != 1 or len(finger_body_names) != 2:
            raise ValueError("Pick-place observation requires one environment and one two-finger robot")
        self.adapter = action_adapter
        self.robot = runtime.robot
        self.dt = runtime.sim.get_physics_dt()
        root = runtime.env_roots[0]
        suffix = '/' + object_suffix.removeprefix('/World/').lstrip('/')
        self.object = runtime.bodies.assets[suffix]
        links = list(self.robot.root_view.link_paths[0])
        names = [link.rsplit('/', 1)[-1] for link in links]
        self.fingers = [names.index(name) for name in finger_body_names]
        self.finger_body_indices = [self.robot.body_names.index(name) for name in finger_body_names]
        if self.fingers[0] == self.fingers[1]:
            raise ValueError("Pick-place contact filters must select two different fingers")
        if not support_paths or not pick_support_paths:
            raise ValueError("Pick-place requires separate pickup and landing-surface colliders")
        supports = [root + '/' + path.removeprefix('/World/').lstrip('/')
                    for path in (*support_paths, *pick_support_paths)]
        for path in supports:
            prim = runtime.sim.stage.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError(f"Pick-place landing surface must be a USD collider: {path}")
        self.link_count = len(links)
        self.end_landing = self.link_count + len(support_paths)
        self.end_pick = self.link_count + len(supports)
        excluded = tuple([root + suffix, *runtime.robot_roots])
        others = []
        for prim in Usd.PrimRange(runtime.sim.stage.GetPrimAtPath(root)):
            path = str(prim.GetPath())
            if any(path == prefix or path.startswith(prefix + '/') for prefix in excluded):
                continue
            if path not in supports and prim.HasAPI(UsdPhysics.CollisionAPI):
                others.append(path)
        filters = links + supports + others
        self.contact_view = runtime.physics_sim_view.create_rigid_contact_view(root + suffix, filters, 256)
        asset = get_robot_asset(runtime.robot_spawn.asset_id)
        self.wrist_name = asset.ee_body(asset.active_side)
        self.wrist_idx = self.robot.body_names.index(self.wrist_name)
        self.pad_offset = [0., 0., PAD_CENTER_Z_M]
        self.gripper_ids = action_adapter.indices[0][1]
        self.schema = {
            'world_frame': 'USD world, meters, Z up, pose XYZ + quaternion XYZW',
            'joint_names': list(self.robot.joint_names), 'physics_dt_s': float(self.dt),
            'joint_position_limits': self.robot.root_view.get_dof_limits().numpy()[0].tolist(),
            'joint_effort_limits': self.robot.root_view.get_dof_max_forces().numpy()[0].tolist(),
            'joint_drive_stiffness': self.robot.root_view.get_dof_stiffnesses().numpy()[0].tolist(),
            'joint_drive_damping': self.robot.root_view.get_dof_dampings().numpy()[0].tolist(),
            'joint_acceleration': 'Isaac Lab finite difference of measured joint velocity, rad/s² or m/s²',

            'joint_position_units': ['m' if i in self.gripper_ids else 'rad' for i in range(self.robot.num_joints)],
            'joint_velocity_units': ['m/s' if i in self.gripper_ids else 'rad/s' for i in range(self.robot.num_joints)],
            'joint_effort_units': ['N' if i in self.gripper_ids else 'Nm' for i in range(self.robot.num_joints)],
            'joint_effort_projected': 'PhysX incoming joint wrench projected on each motion axis',
            'body_names': list(self.robot.body_names),
            'incoming_wrench_child': '[Fx,Fy,Fz,Mx,My,Mz], N and Nm in the child joint frame, body_names order',
            'contact_filters': [p.removeprefix(root + '/') for p in filters],
            'contact_forces': 'Object sensor/filter pairs, world XYZ in N. Normal and tangential forces are separate.',
            'contact_point_columns': ['filter_index', 'x_m', 'y_m', 'z_m', 'nx', 'ny', 'nz', 'normal_force_n', 'separation_m'],
            'finger_names': list(finger_body_names),
            'tcp_parent': self.wrist_name, 'tcp_offset_local_m': self.pad_offset,
            'tcp_velocity_w': 'linear (m/s) at pad center then angular (rad/s) in world axes',
            'gripper_travel_m': 'sum of the two measured prismatic joint displacements from mechanical zero',
            'object_velocity': 'COM linear (m/s) then angular (rad/s) in world axes',
            'object_mass_kg': float(self.object.root_view.get_masses().numpy().reshape(-1)[0]),
            'object_inertia_kg_m2': self.object.root_view.get_inertias().numpy()[0].reshape(3, 3).tolist(),
            'object_com_local_pose_xyzw': self.object.root_view.get_coms().numpy()[0].tolist(),
        }
        if self.contact_view.sensor_count != 1 or self.contact_view.filter_count != len(filters):
            raise RuntimeError(f"Incomplete pick-place contact view for {root + suffix}")

    def read(self):
        from scipy.spatial.transform import Rotation
        from simulation_rl_infra.sim_tensors import as_torch

        view = self.contact_view
        # Copy the two aggregate force matrices before reading the next PhysX scratch buffer.
        normal = view.get_normal_contact_force_matrix(self.dt).numpy()[0].copy()
        friction = view.get_friction_contact_force_matrix(self.dt).numpy()[0].copy()
        force_n = np.linalg.norm(normal, axis=-1)
        active = (force_n > 1e-4).tolist()
        strengths, points, normals, separation, counts, offsets = (
            array.numpy() for array in view.get_normal_contact_data(self.dt))
        points_observed = []
        for index in np.flatnonzero(counts[0]):
            start = offsets[0, index]
            for i in range(start, start + counts[0, index]):
                points_observed.append([int(index), *points[i].tolist(), *normals[i].tolist(),
                                        float(strengths[i, 0]), float(separation[i, 0])])
        data = self.robot.data
        body_pose = as_torch(data.body_link_pose_w)[0].detach().cpu().numpy()
        wrist = body_pose[self.wrist_idx]
        body_velocity = as_torch(data.body_link_vel_w)[0].detach().cpu().numpy()
        wrist_vel = body_velocity[self.wrist_idx]
        delta = Rotation.from_quat(wrist[3:]).apply(self.pad_offset)
        joint_positions = as_torch(data.joint_pos)[0].tolist()
        child_wrench = self.robot.root_view.get_link_incoming_joint_force().numpy()[0]
        return {
            'joint_position': joint_positions, 'joint_velocity': as_torch(data.joint_vel)[0].tolist(),
            'joint_acceleration': as_torch(data.joint_acc)[0].tolist(),
            'body_link_poses_xyzw': body_pose.tolist(), 'body_link_velocities_w': body_velocity.tolist(),
            'joint_position_target': as_torch(data.joint_pos_target)[0].tolist(),
            'joint_effort_projected': self.robot.root_view.get_dof_projected_joint_forces().numpy()[0].tolist(),
            'incoming_wrench_child': child_wrench.tolist(),
            'wrist_pose_xyzw': wrist.tolist(),
            'tcp_pose_xyzw': np.r_[wrist[:3] + delta, wrist[3:]].tolist(),
            'tcp_velocity_w': np.r_[wrist_vel[:3] + np.cross(wrist_vel[3:], delta), wrist_vel[3:]].tolist(),
            'gripper_travel_m': sum(abs(joint_positions[i]) for i in self.gripper_ids),
            'contact_normal_force_w_n': normal.tolist(), 'contact_friction_force_w_n': friction.tolist(),
            'contact_points_w': points_observed,
            'object_pose_xyzw': as_torch(self.object.data.root_link_pose_w)[0].tolist(),
            'object_velocity': as_torch(self.object.data.root_com_vel_w)[0].tolist(),
            'joint_state': self.adapter.observe()[0].tolist(),
            'applied_action': self.adapter.commanded()[0].tolist(),
            'finger_contact': [active[index] for index in self.fingers],
            'finger_link_poses_xyzw': body_pose[self.finger_body_indices].tolist(),
            'finger_force_n': [float(force_n[index]) for index in self.fingers],
            'robot_contact': any(active[:self.link_count]),
            'support_contact': any(active[self.link_count:self.end_landing]),
            'pick_support_contact': any(active[self.end_landing:self.end_pick]),
        }


@dataclass(frozen=True)
class PlacementCriteria:
    min_lift_m: float = 0.035
    min_grasp_s: float = 0.05
    xy_tolerance_m: float = 0.035
    height_tolerance_m: float = 0.015
    max_speed_m_s: float = 0.05
    max_angular_speed_rad_s: float = 0.35
    min_open_fraction: float = 0.75
    stable_s: float = 0.2


def _vector(value, size, name):
    arr = np.asarray(value, dtype=float)
    if arr.shape != (size,) or not np.isfinite(arr).all():
        raise ValueError(f'{name} must contain {size} finite numbers')
    return arr


class PickPlaceReplay:
    """Each sample pairs the command with the measured state *after* its physics steps."""

    def __init__(self, *, seed, action_config, initial_state, goal_xyz, metadata, control_dt,
                 env_id='SimRL-Infra-PickPlace-Piper-v0', robot_asset_id='piper_uni', vision=None,
                 instruction='Pick up the object and place it at the marked target.', pair=None):
        self.episode = EpisodeRecord('pick_place', env_id, robot_asset_id, instruction, int(seed), action_config)
        self.control_dt = float(control_dt)
        if not math.isfinite(self.control_dt) or self.control_dt <= 0:
            raise ValueError('control_dt must be positive and finite')
        self.goal = _vector(goal_xyz, 3, 'goal_xyz')
        self.initial_state = initial_state
        self.start = _vector(initial_state['object_pose_xyzw'], 7, 'initial object pose')[:3]
        self.metadata = metadata
        self.pair = dict(pair) if pair is not None else None
        self.criteria = PlacementCriteria()
        self.vision = vision
        self.initial_state['time_s'] = 0.
        self.initial_state['tick'] = 0
        if vision is not None:
            vision.capture(0)

    def append(self, phase, action, state, planned=None):
        action = _vector(action, self.episode.action_config['action_dim'], 'action')
        tick = self.episode.length + 1
        state['tick'], state['time_s'] = tick, tick * self.control_dt
        info = {'phase': phase}
        if planned is not None:
            info['planned'] = planned
        self.episode.append(TrajectoryStep(observation=state, action=action.tolist(), reward=0., done=False, info=info))
        if self.vision is not None and tick % self.vision.stride == 0:
            self.vision.capture(tick)

    def result(self, completed=True):
        c = self.criteria
        closed, opened = self.episode.action_config['gripper_range']
        # The carry must reduce the actual distance to goal while the object is held aloft.
        start_distance = np.linalg.norm(self.start[:2] - self.goal[:2])
        carry_progress = min(0.05, 0.5 * start_distance)
        grasped = carried = reached_goal_held = released = False
        stable_frames = held_frames = 0
        peak_lift = 0.
        final_xy = float(start_distance)
        final_z = abs(float(self.start[2] - self.goal[2]))
        for sample in self.episode.steps:
            phase = sample.info['phase']
            obs = sample.observation
            xyz = _vector(obs['object_pose_xyzw'], 7, 'object pose')[:3]
            velocity = _vector(obs['object_velocity'], 6, 'object velocity')
            final_xy = float(np.linalg.norm(xyz[:2] - self.goal[:2]))
            final_z = abs(float(xyz[2] - self.goal[2]))
            lift = float(xyz[2] - self.start[2])
            peak_lift = max(peak_lift, lift)
            both = len(obs['finger_contact']) == 2 and all(obs['finger_contact'])
            held_aloft = both and lift >= c.min_lift_m and not (obs['support_contact'] or obs['pick_support_contact'])
            if phase in ('lift', 'transfer'):
                held_frames = held_frames + 1 if held_aloft else 0
                grasped |= held_frames * self.control_dt >= c.min_grasp_s
                if grasped and held_aloft and start_distance - final_xy >= carry_progress:
                    carried = True
            if phase in ('lower', 'release') and both and carried and final_xy <= c.xy_tolerance_m:
                reached_goal_held = True
            after_open = phase in ('release', 'retreat', 'settle')
            open_fraction = (obs['joint_state'][-1] - closed) / (opened - closed)
            if reached_goal_held and after_open and not obs['robot_contact'] and open_fraction >= c.min_open_fraction:
                released = True
            stable = (released and after_open and obs['support_contact'] and not obs['robot_contact']
                      and not obs['pick_support_contact']
                      and final_xy <= c.xy_tolerance_m and final_z <= c.height_tolerance_m
                      and np.linalg.norm(velocity[:3]) <= c.max_speed_m_s
                      and np.linalg.norm(velocity[3:]) <= c.max_angular_speed_rad_s)
            stable_frames = stable_frames + 1 if stable else 0

        if not completed or not self.episode.steps or self.episode.steps[-1].info['phase'] != 'settle':
            reason = 'incomplete'
        elif not grasped:
            reason = 'grasp_failed'
        elif not carried or not reached_goal_held:
            reason = 'transfer_failed'
        elif not released:
            reason = 'release_failed'
        elif stable_frames * self.control_dt < c.stable_s:
            reason = 'placement_failed'
        else:
            reason = 'success'
        return dict(success=reason == 'success', reason=reason, completed=reason != 'incomplete',
                    grasp_succeeded=bool(grasped),
                    carried=bool(carried), reached_goal_held=bool(reached_goal_held), released=bool(released),
                    peak_lift_m=peak_lift, final_xy_error_m=final_xy, final_height_error_m=final_z,
                    final_stable_s=stable_frames * self.control_dt, length=self.episode.length)

    def pair_result(self, metrics=None):
        """Derive paired labels without changing the shared success criteria."""
        if self.pair is None:
            return None
        from simulation_rl_infra.tasks.pick_place.pair_metrics import measured_pair

        return measured_pair(self.pair, initial_state=self.initial_state, steps=self.episode.steps,
                             metadata=self.metadata, goal_xyz=self.goal,
                             metrics=self.result() if metrics is None else metrics,
                             min_lift_m=self.criteria.min_lift_m)

    def write(self, root, *, completed=True, path=None):
        episode = self.episode
        metrics = self.result(completed)
        episode.metrics = metrics
        if episode.steps:
            last = episode.steps[-1]
            last.done, last.success = True, metrics['success']
            last.reward = float(last.success)
        # Store replay headers beside the standard EpisodeRecord fields in a single atomic file.
        payload = episode.to_serializable()
        payload.update(pick_place_version=2, initial_state=self.initial_state, control_dt=self.control_dt,
                       goal_xyz=self.goal.tolist(), metadata=self.metadata, criteria=asdict(self.criteria))
        if self.pair is not None:
            from simulation_rl_infra.tasks.pick_place.pair_metrics import PAIR_MEASUREMENT_DEFINITIONS

            self.pair = self.pair_result(metrics)
            payload['pair'] = self.pair
            payload['pair_measurement_definitions'] = PAIR_MEASUREMENT_DEFINITIONS
        if path is None:
            label = ('success' if metrics['success'] else 'failed') if metrics['completed'] else 'incomplete'
            path = Path(root) / label / f'pick_place_{episode.seed}_{uuid4().hex}.json'
        else:
            path = Path(path)
            if not path.is_absolute():
                path = Path(root) / path
            if path.suffix != '.json':
                raise ValueError('Pick-place output path must end with .json')
            if path.exists():
                raise FileExistsError(f'Refusing to replace a recorded pick-place run: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        archive = path.with_suffix('.rgbd.zip')
        try:
            if self.vision is not None:
                self.vision.capture(self.episode.length)
                payload['vision'] = self.vision.write(archive, self.control_dt)
            tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')),
                           encoding='utf-8')
            tmp.replace(path)
        except BaseException:
            if self.vision is not None:
                for media in [archive, *self.vision.media_paths(archive).values()]:
                    media.unlink(missing_ok=True)
            raise
        finally:
            tmp.unlink(missing_ok=True)
        return path


def read_replay(path):
    """Validate the action stream before it enters the simulator."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('task_name') != 'pick_place' or data.get('pick_place_version') not in (1, 2):
        raise ValueError('Expected a version 1 or 2 pick_place replay')
    if data.get('robot_asset_id') != 'piper_uni' or data['action_config']['action_dim'] != 7:
        raise ValueError('Expected a single-arm Piper replay with seven action channels')
    if not math.isfinite(data['control_dt']) or data['control_dt'] <= 0 or not data['steps']:
        raise ValueError('Invalid replay duration or empty action stream')
    for step in data['steps']:
        _vector(step['action'], 7, 'recorded action')
        if not isinstance(step['info']['phase'], str):
            raise ValueError('Missing replay phase')
    return data
