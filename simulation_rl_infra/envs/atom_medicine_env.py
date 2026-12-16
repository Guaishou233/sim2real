"""ATOM tabletop sorting with randomly selected medicine packages."""
from itertools import product
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from simulation_rl_infra.envs.lemo_reach_env import TabletopReachEnv
from simulation_rl_infra.sim_tensors import as_torch
from simulation_rl_infra.tasks.atom_bin import MedicineBin
from simulation_rl_infra.tasks.atom_motion import trajectory
from simulation_rl_infra.tasks.atom_clearance import arm_boxes, checked_gap, static_boxes
from simulation_rl_infra.tasks.atom_transfer import pickup_retreat, plan_handoff_reception, plan_held_staging, plan_transfer
from simulation_rl_infra.tasks.atom_transfer_metrics import (
    CONTACT_N, JOINT_TOLERANCE_DEG, AtomTransferMetrics, arm_pose_errors, digit_contact_forces,
)
from simulation_rl_infra.tasks.atom_medicines import MedicinePool
from simulation_rl_infra.tasks.atom_reach import AtomReachArm
from simulation_rl_infra.tasks.lemo_tabletop import SQUARE_CORNERS, Tabletop, cube_bottom_height


class AtomMedicineEnv(TabletopReachEnv):
    robot_asset_id = "atom_bi"
    arm_type = AtomReachArm
    observation_key = "medicine_poses"
    overlay_root = "/World/AtomReach"
    table_path = "/World/TableV1/Task/Table/Top"
    camera_offset = [1.20, -1.65, 1.25]
    close_seconds = 1.25
    squeeze_seconds = .45
    require_plan_on_reset = True
    max_layout_attempts = 12
    catalog = None

    def _read_tabletop(self, table):
        return Tabletop.from_cube(table)

    def _open(self):
        super()._open()
        # Include the head and tilted torso in the existing PhysX gravity feedforward.
        # Otherwise gravity changes the head camera pitch during the settling steps.
        rt = self.runtime
        spawn = rt.robot_spawn
        if spawn.name in rt.gravity_feedforward_joint_ids:
            names = [name for binding in self.layout.arms for name in binding.joints]
            names += ["crus_pitch_joint", "thigh_pitch_joint", "plevis_pitch_joint", "body_yaw_joint",
                      "head_yaw_joint", "head_pitch_joint"]
            ids, _ = rt.robot.find_joints(names, as_proxy=True)
            rt.gravity_feedforward_joint_ids[spawn.name] = ids.torch
        self.pool = MedicinePool(self.runtime, self.catalog)
        self.bin = MedicineBin(self.runtime)
        # Keep the table last for the shared settling observer. Count the whole
        # hand (including inactive fingers) when verifying independent support.
        table = self.filters.pop()
        paths = self.runtime.robot.root_view.link_paths[0]
        self.hand_indices = []
        self.hand_links = []
        for prefix, side in (("lh_", "left"), ("rh_", "right")):
            indices = []
            for path in paths:
                name = path.rsplit("/", 1)[-1]
                if name.startswith(prefix) or name.startswith(side + "_wirst"):
                    if path not in self.filters:
                        self.filters.append(path)
                    indices.append(self.filters.index(path))
            self.hand_indices.append(indices)
            self.hand_links.append([self.runtime.robot.body_names.index(self.filters[i].rsplit("/", 1)[-1])
                                    for i in indices])
        self.filters.extend([self.bin.floor_path, self.bin.walls_path, table])

    def reset(self, env_ids=None, *, seed=None, options=None):
        self.place_hand = (options or {}).get("place_hand", "left")
        if self.place_hand not in ("left", "right", "random"):
            raise ValueError("place_hand must be left, right or random")
        if self.place_hand == "random":
            if seed is not None:
                self.rng = np.random.default_rng(seed)
                seed = None
            self.place_hand = ("left", "right")[self.rng.integers(2)]
        result = super().reset(env_ids, seed=seed, options=options)
        self._phase_times = []
        return result

    def phase_timing(self):
        """Return executed steps on (start_step, end_step] and elapsed monotonic wall time."""
        return {
            "source": "runtime", "physics_steps": self.tick, "simulation_seconds": self.tick * self.dt,
            "wall_seconds": sum(row["wall_seconds"] for row in self._phase_times),
            "phases": [row.copy() for row in self._phase_times],
        }

    def _print_phase_time(self, row):
        print(f"回合 {self.episode}  阶段 {row['phase']}  {row['physics_steps']} 步  "
              f"仿真 {row['simulation_seconds']:.3f} s  实际 {row['wall_seconds']:.3f} s", flush=True)

    def step(self, action):
        phase = self.phases[self.tick][0]
        if not self._phase_times or phase != self._phase_times[-1]["phase"]:
            now = monotonic()
            if self._phase_times:
                # Charge the last step's inter-step capture/render to its own phase.
                previous = self._phase_times[-1]
                previous["wall_seconds"] = now - self._phase_started_at
                self._print_phase_time(previous)
            self._phase_started_at = now
            self._phase_times.append({
                "phase": phase, "start_step": self.tick, "end_step": self.tick,
                "physics_steps": 0, "simulation_seconds": 0., "wall_seconds": 0.,
            })
        result = super().step(action)
        row = self._phase_times[-1]
        row["wall_seconds"] = monotonic() - self._phase_started_at
        row["end_step"] = self.tick
        row["physics_steps"] = self.tick - row["start_step"]
        row["simulation_seconds"] = row["physics_steps"] * self.dt
        if result[2] or result[3]:
            self._print_phase_time(row)
            times = self.phase_timing()
            print(f"回合 {self.episode}  抓放合计 {self.tick} 步  "
                  f"仿真 {times['simulation_seconds']:.3f} s  实际 {times['wall_seconds']:.3f} s", flush=True)
        return result

    def _select_objects(self):
        self.bin.park()
        selected = self.pool.select(self.rng)
        self.object_paths = [item.suffix for item in selected]
        self.dimensions = np.array([item.size_m for item in selected])
        self.names = [item.name for item in selected]
        print("本轮药品：" + "、".join(self.names), flush=True)

    def _randomize(self):
        """Validate all three oriented packages before moving any body onto the table."""
        corners, masks = self.projection
        initial = self.adapter.observe()[0].cpu().numpy()
        poses, sides, radii = [], [], []
        for size in self.dimensions:
            radius = np.linalg.norm(size[:2]) / 2
            # Each proposal is uniform in area over the union, including overlap cells once.
            for cell in self.rng.integers(len(masks), size=160):
                tile = corners[cell, :, :2]
                xy = self.rng.uniform(tile.min(axis=0), tile.max(axis=0))
                if any(np.linalg.norm(xy - pose[:2]) < radius + other_radius + .05
                       for pose, other_radius in zip(poses, radii, strict=True)):
                    continue
                yaw = self.rng.uniform(-np.pi, np.pi)
                rot = Rotation.from_euler("z", yaw)
                # The work surface is convex. Include 5 mm clearance from the edge.
                if not self._fits_table(xy, rot, size):
                    continue
                pose = np.r_[xy, self.tabletop.height + size[2] / 2, rot.as_quat()]
                candidates = sorted((i for i in range(len(self.arms)) if masks[cell] & (1 << i)),
                                    key=lambda i: np.linalg.norm(xy - self.arms[i].origin[:2]))
                for side in candidates:
                    joints = initial[self.arm_slices[side]][:-1]
                    if self.arms[side].grasp_plan(pose[:3], pose[3:], joints, size) is not None:
                        break
                else:
                    continue
                poses.append(pose)
                sides.append(side)
                radii.append(radius)
                break
            else:
                return False

        bodies = self.runtime.bodies
        for path, pose in zip(self.object_paths, poses, strict=True):
            value = bodies.pose(path).new_tensor(pose[None])
            bodies.assets[path].write_root_link_pose_to_sim_index(root_pose=value)
        self.spawn_poses = np.stack(poses)
        self.spawn_sides = sides
        return True

    def _fits_table(self, xy, rotation, size):
        footprint = xy + (SQUARE_CORNERS * (size[:2] / 2 + .005)) @ rotation.as_matrix()[:2, :2].T
        return self.tabletop.contains(footprint).all()

    def _shared_points(self, index, poses, bin_xy):
        """World carton centers for a supported regrasp and an airborne handoff."""
        tiles, masks = self.projection
        size, pose = self.dimensions[index], poses[index]
        shared = tiles[masks == 3, :, :2].mean(axis=1)
        if not len(shared):
            return [], []
        rotation = Rotation.from_quat(pose[3:]).as_matrix()
        footprint = (SQUARE_CORNERS * (size[:2] / 2 + .005)) @ rotation[:2, :2].T
        supported = self.tabletop.contains(shared[:, None, :] + footprint).all(axis=1)
        radii = (np.linalg.norm(size[:2]) + np.linalg.norm(self.dimensions[:, :2], axis=1)) / 2
        distances = np.linalg.norm(shared[:, None, :] - poses[None, :, :2], axis=-1)
        rest_z = self.tabletop.height + np.abs(rotation[2]) @ size / 2
        if pose[2] > rest_z + .04:
            distances[:, index] = np.inf  # The held target can be lowered into the space below it.
        clear = np.all(distances > radii + .05, axis=1)
        half_xy = np.abs(rotation[:2]) @ size / 2
        clear &= np.any(np.abs(shared - bin_xy) > self.bin.outer_xy / 2 + half_xy + .03, axis=1)
        # Start in the middle of the shared work surface and include alternative
        # positions for boxes whose heading restricts simultaneous access.
        mid = shared.mean(axis=0)
        candidates = shared[supported & clear]
        stage = []
        for xy in candidates[np.argsort(np.linalg.norm(candidates - mid, axis=1))]:
            if all(np.linalg.norm(xy - p[:2]) >= .10 for p in stage):
                stage.append(np.r_[xy, rest_z])
                if len(stage) == 3:
                    break
        air = [p + [0., 0., h] for h in (.14, .20) for p in stage]
        return air, stage

    def _plan_selected(self, obs, *, index=None, bin_candidates=None, direct_only=False, required_route=None):
        if required_route not in (None, "direct", "handoff", "stage"):
            raise ValueError(f"Unknown transfer route {required_route}")
        self.target = None
        self.phases = []
        self.failure_reason = None
        poses = obs[self.observation_key]
        if index is None:
            index = int(self.rng.integers(len(poses)))
        pose, size = poses[index], self.dimensions[index]
        receiver = ("left", "right").index(self.place_hand)
        self.obstacles = [(p.copy(), s.copy()) for i, (p, s) in
                          enumerate(zip(poses, self.dimensions, strict=True)) if i != index]
        proposer = (self.bin.candidates(self.rng, self.tabletop, self.projection, receiver, poses, self.dimensions)
                    if bin_candidates is None else bin_candidates)
        # Prefer a bin on the designated side. Keep overlap cells available when
        # the other two cartons occupy that part of the table.
        shoulders = np.asarray([arm.origin[:2] for arm in self.arms])
        candidates = sorted(proposer, key=lambda xy: np.linalg.norm(xy - shoulders[receiver]) >
                            np.linalg.norm(xy - shoulders[1 - receiver]))
        viable = []
        for xy in candidates:
            height = np.abs(Rotation.from_quat(pose[3:]).as_matrix()[2]) @ size
            destination = np.r_[xy, self.tabletop.height + self.bin.floor_thickness + height / 2]
            if not self.bin.contains(xy, np.r_[destination, pose[3:]], size):
                continue
            joints = self.initial[self.arm_slices[receiver]][:-1]
            arm = self.arms[receiver]
            if arm.grasp_plan(destination, pose[3:], joints, size) is None:
                continue
            viable.append(destination)
            if len(viable) == 5:
                break
        # Try the full direct path first. An expensive search for a second
        # grasp is useful only when none of these reachable bins works directly.
        modes = (True,) if direct_only or required_route == "direct" else (True, False)
        if required_route in ("handoff", "stage"):
            modes = (False,)
        for direct, destination in product(modes, viable):
            xy = destination[:2]
            air, stage = ([], []) if direct else self._shared_points(index, poses, xy)
            if required_route == "handoff":
                stage = []
            if required_route == "stage":
                air = []
            if not direct and not (air or stage):
                continue
            plan = plan_transfer(
                self.arms, self.arm_slices, self.initial, pose, size, destination, receiver,
                handoff_centers=air, stage_centers=stage, allow_direct=direct, **self._placement_constraints(),
            )
            if plan is None:
                continue
            self.bin.place(xy, self.tabletop.height)
            self.target, self.side, self.start_z = index, plan.donor, float(pose[2])
            self.plan = plan
            self.measured_transfer = {}
            self.stage_height = None
            self.start_pose = pose.copy()
            self.pick_reference = pose.copy()
            self.pick_retry = False
            self.place_pose = np.r_[destination, pose[3:]]
            self.bin_xy = np.asarray(xy)
            self.metrics = AtomTransferMetrics(plan.route, plan.donor, receiver, self.dt)
            self.phases = self._trajectory(self.initial, plan.keyframes)
            self.route_metadata = {
                "route": plan.route, "pickup_arm": self.arms[plan.donor].side,
                "placement_arm": self.arms[receiver].side,
                "bin_pose_world": [*map(float, xy), self.tabletop.height, 0., 0., 0., 1.],
            }
            if plan.waypoint is not None:
                key = "handoff_pose_world" if plan.route == "handoff" else "staging_pose_world"
                self.route_metadata[key] = np.r_[plan.waypoint, pose[3:]].tolist()
            if plan.route == "handoff" and plan.clearance_m is not None:
                self.route_metadata["handoff_clearance_m"] = float(plan.clearance_m)
            if plan.route in ("handoff", "stage") and plan.receiver_wait_action is not None:
                self.route_metadata["receiver_wait_action"] = plan.receiver_wait_action.tolist()
            print(f"回合 {self.episode + 1}  {self.names[index]}  {plan.route}  "
                  f"{self.arms[plan.donor].side} → {self.arms[receiver].side}  白盒 {xy.round(3)}", flush=True)
            return

    def _placement_constraints(self):
        return dict(bin_rim_z=self.tabletop.height + self.bin.rim_height, bin_inner_xy=self.bin.inner_xy,
                    obstacles=self.obstacles, tabletop=self.tabletop)

    def _trajectory(self, initial, keyframes):
        return trajectory(initial, keyframes, self.dt)

    def _guard_pickup(self, phase, obs, hand_forces):
        """One recovery before closing, triggered by measured force or carton motion."""
        pose = obs[self.observation_key][self.target]
        shift = np.linalg.norm(pose[:2] - self.pick_reference[:2])
        turn = (Rotation.from_quat(pose[3:]) * Rotation.from_quat(self.pick_reference[3:]).inv()).magnitude()
        early = phase.endswith("approach") and hand_forces[self.plan.donor] > CONTACT_N
        if not early and shift <= .006 and turn <= np.deg2rad(10.):
            return None
        if self.pick_retry:
            return "pickup_disturbed_again"
        self.pick_retry = True
        self.measured_transfer["pickup_retry"] = dict(
            step=self.tick + 1, phase=phase, early_contact=bool(early),
            shift_m=float(shift), turn_deg=float(np.rad2deg(turn)))
        state = obs["joint_state"][0]
        self.obstacles = [(p.copy(), self.dimensions[i]) for i, p in enumerate(obs[self.observation_key])
                          if i != self.target]
        frames = pickup_retreat(
            self.arms, self.arm_slices, state, pose, self.dimensions[self.target], self.place_pose[:3],
            self.plan, self.phases[:self.tick + 1], **self._placement_constraints())
        if frames is None:
            return "pickup_retreat_blocked"
        self.phases[self.tick + 1:] = self._trajectory(state, frames)
        return None

    def _retry_pickup(self, obs):
        poses = obs[self.observation_key]
        pose = poses[self.target]
        size = self.dimensions[self.target]
        velocity = self.runtime.bodies.velocity(self.object_paths[self.target])[0].cpu().numpy()
        bottom = cube_bottom_height(pose[None], size[None])[0]
        if (abs(bottom - self.tabletop.height) > .003 or np.linalg.norm(velocity[:3]) > .01
                or np.linalg.norm(velocity[3:]) > .10 or
                not self._fits_table(pose[:2], Rotation.from_quat(pose[3:]), size)):
            return "pickup_not_stable"
        self.obstacles = [(p.copy(), self.dimensions[i]) for i, p in enumerate(poses) if i != self.target]
        state = obs["joint_state"][0]
        route = self.plan.route
        air, stage = self._shared_points(self.target, poses, self.bin_xy) if route != "direct" else ([], [])
        goal = self.place_pose[:3].copy()
        goal[2] = self.tabletop.height + self.bin.floor_thickness + pose[2] - bottom
        if not self.bin.contains(self.bin_xy, np.r_[goal, pose[3:]], size):
            return "pickup_goal_blocked"
        plan = plan_transfer(self.arms, self.arm_slices, state, pose, size, goal, self.plan.receiver,
                             allow_direct=route == "direct", allow_handoff=route == "handoff",
                             handoff_centers=air, stage_centers=stage if route == "stage" else (),
                             home=self.initial, **self._placement_constraints())
        if plan is None:
            return "pickup_replan_failed"
        self.plan = plan
        self.pick_reference = pose.copy()
        self.place_pose = np.r_[goal, pose[3:]]
        self.measured_transfer["pickup_retry"].update(
            replanned_step=self.tick + 1, pose=pose.tolist(),
            waypoint=None if plan.waypoint is None else plan.waypoint.tolist())
        self.phases[self.tick + 1:] = self._trajectory(state, plan.keyframes)
        return None

    def _stage_regrasp(self, obs):
        # Recheck both arms from their measured local waiting poses. The
        # retreating donor and the receiver pickup share this new trajectory.
        state = obs["joint_state"][0]
        pose = obs[self.observation_key][self.target]
        current_goal = self.place_pose[:3].copy()
        size = self.dimensions[self.target]
        current_goal[2] = (self.tabletop.height + self.bin.floor_thickness +
                           pose[2] - cube_bottom_height(pose[None], size[None])[0])
        receiver = self.plan.receiver
        approach = next(action for phase, action, _ in self.plan.keyframes if phase == "receiver_approach")
        suffix = plan_transfer(self.arms, self.arm_slices, state, pose, size, current_goal, receiver,
                               pickup_seed=approach[self.arm_slices[receiver]][:-1],
                               returning_donor_home=self.initial[self.arm_slices[self.plan.donor]],
                               **self._placement_constraints())
        if suffix is None or suffix.route != "direct":
            return False
        self.place_pose = np.r_[current_goal, pose[3:]]
        self.stage_height = float(pose[2])
        self.measured_transfer.update(measured_staging_pose_world=pose.tolist(),
                                      replanned_goal_world=self.place_pose.tolist())
        self.phases[self.tick + 1:] = self._trajectory(state, suffix.keyframes)
        return True

    def _stage_clearance(self, link_poses, pose, size):
        models = [arm_boxes(arm.side) for arm in self.arms]
        boxes = [model.measured_world_boxes(link_poses, self.runtime.robot.body_names) for model in models]
        carton = static_boxes([(pose[:3], Rotation.from_quat(pose[3:]).as_matrix(), size)], 1)
        return min(checked_gap(*boxes, models[0].hulls, models[1].hulls, threshold=.006),
                   *(checked_gap(b, carton, model.hulls, threshold=.006) for b, model in zip(boxes, models, strict=True)))

    def _evaluate(self, phase, obs):
        index = self.target
        pose, size = obs[self.observation_key][index], self.dimensions[index]
        forces = self.contacts[index].get_normal_contact_force_matrix(self.dt).numpy()[0]
        link_forces = np.linalg.norm(forces, axis=1)
        hand_forces = [float(link_forces[ids].sum()) for ids in self.hand_indices]
        plan = self.plan
        home_errors = (None, None)
        wait_errors = (None, None)
        if plan.donor != plan.receiver:
            donor_slice = self.arm_slices[plan.donor]
            home_errors = arm_pose_errors(obs["joint_state"][0, donor_slice], self.initial[donor_slice])
            receiver_slice = self.arm_slices[plan.receiver]
            if phase in ("handoff_transfer", "stage_transfer", "verify_stage", "stage_donor_return_home") and plan.receiver_wait_action is not None:
                wait_errors = arm_pose_errors(obs["joint_state"][0, receiver_slice], plan.receiver_wait_action)
            elif phase == "stage_receiver_retreat":
                wait_errors = arm_pose_errors(obs["joint_state"][0, receiver_slice], plan.receiver_home)
        stage_error = (float(np.linalg.norm(pose[:2] - plan.waypoint[:2]))
                       if plan.route == "stage" else None)
        donor_clear = True
        stage_clearance = None
        if phase in ("verify_stage", "verify_receiver_hold", "donor_return_home",
                     "stage_donor_return_home", "receiver_lift", "receiver_verify_lift"):
            link_poses = as_torch(self.runtime.robot.data.body_link_pose_w)[0].cpu().numpy()
            positions = link_poses[self.hand_links[plan.donor], :3]
            local = Rotation.from_quat(pose[3:]).inv().apply(positions - pose[:3])
            distances = np.linalg.norm(np.maximum(np.abs(local) - size / 2, 0.), axis=1)
            donor_clear = bool(distances.min() >= .035)
            if phase == "verify_stage":
                stage_clearance = self._stage_clearance(link_poses, pose, size)
        success, info = self.metrics.update(
            phase, digit_forces=digit_contact_forces(forces, self.contact_groups), hand_forces=hand_forces,
            table_force=float(forces[-1, 2]), bin_floor_force=float(forces[-3, 2]),
            bin_wall_force=float(link_forces[-2]), weight=self.weights[index], rise=pose[2] - self.start_z,
            bottom=cube_bottom_height(pose[None], size[None])[0], table_z=self.tabletop.height,
            floor_z=self.tabletop.height + self.bin.floor_thickness,
            place_error=np.linalg.norm(pose[:2] - self.bin_xy), inside_bin=self.bin.contains(self.bin_xy, pose, size),
            stage_error=stage_error, donor_clear=donor_clear,
            donor_home_joint_error_deg=home_errors[0], donor_home_opening_error_pct=home_errors[1],
            receiver_wait_joint_error_deg=wait_errors[0], receiver_wait_opening_error_pct=wait_errors[1],
            stage_arms_clear=None if stage_clearance is None else bool(stage_clearance >= .006),
            relift_rise=None if getattr(self, "stage_height", None) is None else pose[2] - self.stage_height,
            velocity=self.runtime.bodies.velocity(self.object_paths[index])[0].cpu().numpy(),
        )
        reason = None
        if self.metrics.receiver_contact_before_handoff:
            reason = "receiver_contact_before_handoff"
        elif self.metrics.stage_retreat_interrupted:
            reason = "stage_retreat_interrupted"
        elif self.metrics.receiver_contact_before_stage_pickup:
            reason = "receiver_contact_before_stage_pickup"
        elif self.metrics.stage_carry_interrupted:
            reason = "stage_carry_interrupted"
        elif phase in ("approach", "descend", "settle", "donor_approach", "donor_descend", "donor_settle"):
            reason = self._guard_pickup(phase, obs, hand_forces)
        elif self.tick + 1 < len(self.phases) and self.phases[self.tick + 1][0] != phase:
            if phase == "verify_stage" and self.metrics.can_regrasp_stage:
                self.measured_transfer.update(
                    stage_measured_clearance_m=float(stage_clearance),
                    stage_wait_joint_error_deg=wait_errors[0],
                    stage_wait_opening_error_pct=wait_errors[1],
                )
            reason = self._phase_failure(phase, obs)
        if reason:
            self.failure_reason = reason
            del self.phases[self.tick + 1:]
        if not success and self.tick + 1 == len(self.phases):
            if self.failure_reason is None and plan.donor != plan.receiver and self.metrics.carton_settled:
                self.failure_reason = "donor_home_failed"
            info["failure_reason"] = self.failure_reason or "placement_unstable"
        info["route"] = self.metrics.route
        info.update(self.measured_transfer)
        if stage_clearance is not None:
            info["stage_measured_clearance_m"] = float(stage_clearance)
        return success, info

    def _phase_failure(self, phase, obs):
        metrics = self.metrics
        if phase == "pickup_recheck":
            return self._retry_pickup(obs)
        if phase in ("verify_lift", "donor_verify_lift") and not metrics.can_carry_donor:
            return "pickup_failed"
        if phase in ("handoff_carry_alone", "stage_carry_alone"):
            if not (metrics.can_present if phase == "handoff_carry_alone" else metrics.can_stage_wait_donor):
                return "donor_hold_lost"
            giving = self.arm_slices[self.plan.donor]
            error, _ = arm_pose_errors(obs["joint_state"][0, giving], self.phases[self.tick][1][giving])
            if error is None or error > JOINT_TOLERANCE_DEG:
                return "donor_wait_pose_missed"
        if phase == "handoff_transfer":
            if not metrics.can_present:
                return "donor_hold_lost"
            pose = obs[self.observation_key][self.target]
            state = obs["joint_state"][0]
            reception = None
            if metrics.receiver_ready:
                reception = plan_handoff_reception(
                    self.arms, self.arm_slices, state, pose, self.dimensions[self.target],
                    self.place_pose[:3], self.plan, **self._placement_constraints(),
                )
            if reception is None:
                # The donor still holds the carton. Clear the waiting hand
                # from its measured pose before lowering to a shared support.
                _, points = self._shared_points(self.target, obs[self.observation_key], self.bin_xy)
                staged = plan_held_staging(
                    self.arms, self.arm_slices, state, pose, self.dimensions[self.target],
                    self.place_pose[:3], self.plan, stage_centers=points, **self._placement_constraints(),
                )
                if staged is None:
                    return "handoff_and_stage_unreachable"
                self.metrics.switch_to_stage()
                self.plan = staged
                self.phases[self.tick + 1:] = self._trajectory(state, staged.keyframes)
                self.measured_transfer.update(
                    route_change="handoff_to_stage", measured_handoff_pose_world=pose.tolist(),
                    staging_pose_world=np.r_[staged.waypoint, pose[3:]].tolist(),
                    receiver_wait_action=staged.receiver_wait_action.tolist(),
                )
                print("接手空间不足，供手保持夹持，改走桌面中转", flush=True)
                return None
            frames, gap = reception
            self.phases[self.tick + 1:] = self._trajectory(state, frames)
            self.measured_transfer = {"measured_handoff_pose_world": pose.tolist(), "reception_clearance_m": gap}
        if phase == "verify_dual_grasp" and not metrics.can_release_donor:
            return "receiver_grip_unconfirmed"
        if phase == "stage_receiver_retreat" and not metrics.can_start_stage_transfer:
            return "stage_receiver_not_clear"
        if phase == "stage_transfer" and not metrics.stage_receiver_ready:
            return "stage_receiver_not_ready"
        if (phase in ("verify_receiver_hold", "donor_return_home", "receiver_verify_lift")
                and not metrics.can_carry_receiver):
            return "receiver_hold_failed"
        if phase == "stage_touchdown" and not metrics.stage_touchdown:
            return "stage_touchdown_missed"
        if phase == "transfer" and not metrics.over_goal:
            return "bin_approach_missed"
        if (phase in ("donor_return_home", "stage_donor_return_home", "transfer") and self.plan.donor != self.plan.receiver
                and not metrics.donor_at_home):
            return "donor_home_failed"
        if phase == "stage_donor_return_home" and not metrics.can_regrasp_stage:
            return "stage_not_settled"
        if phase == "verify_stage":
            if not metrics.can_regrasp_stage:
                return "stage_not_settled"
            if not self._stage_regrasp(obs):
                return "stage_regrasp_unreachable"
        return None

    def _settle_on_table(self):
        if not super()._settle_on_table():
            return False
        # Discard layouts where a collision during settling moved an item away
        # from the pose whose approach, pinch and lift passed the IK check.
        actual = self._poses()
        shift = np.linalg.norm(actual[:, :3] - self.spawn_poses[:, :3], axis=1)
        turn = (Rotation.from_quat(actual[:, 3:]).inv()
                * Rotation.from_quat(self.spawn_poses[:, 3:])).magnitude()
        return bool(np.all(shift < .001) and np.all(turn < np.deg2rad(1.)))
