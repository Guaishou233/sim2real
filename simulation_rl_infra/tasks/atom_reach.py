"""cuRobo kinematics and opposed thumb-to-finger grasps for the ATOM O6 hands."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from simulation_rl_infra.robots.atom import PINCH_FINGERS


# In O6 palm coordinates +X is palmar and +Z follows the extended fingers.
# The pitched approach puts the opposing thumb and fingers at similar heights.
PITCH = np.deg2rad(30.)
PALM_DOWN = np.array([np.cos(PITCH), 0., np.sin(PITCH)])
PINCH_AXIS = np.array([-np.sin(PITCH), 0., np.cos(PITCH)])
PAD_DEPTH = .112
PALM_CLEARANCE = .134  # Open thumb extends about 129 mm along PALM_DOWN.
MAX_PINCH_WIDTH = .096  # Inner thumb/finger separation at pad depth when open.


def _xyz(values):
    return " ".join(format(float(x), ".12g") for x in values)


def _chain_urdf(stage, joints, root_link):
    """Translate the actual USD joint frames and limits into a cuRobo kinematic chain."""
    from pxr import UsdPhysics

    robot = ET.Element("robot", name="atom_arm")
    ET.SubElement(robot, "link", name=root_link)
    parent = root_link
    for name in joints:
        prim = stage.GetPrimAtPath(stage.GetDefaultPrim().GetPath().AppendPath(f"Physics/{name}"))
        joint = UsdPhysics.Joint(prim)
        if not joint:
            raise ValueError(f"Missing ATOM arm joint {name}")
        parents = joint.GetBody0Rel().GetTargets()
        children = joint.GetBody1Rel().GetTargets()
        if len(parents) != 1 or len(children) != 1 or parents[0].name != parent:
            raise ValueError(f"Broken ATOM arm chain at {name}")
        child = children[0].name
        fixed = prim.IsA(UsdPhysics.FixedJoint)
        q1 = joint.GetLocalRot1Attr().Get()
        if (np.linalg.norm(joint.GetLocalPos1Attr().Get()) > 1e-6
                or np.linalg.norm(q1.GetImaginary()) > 1e-6):
            raise ValueError(f"{name}: child joint frame differs from child link frame")
        q0 = joint.GetLocalRot0Attr().Get()
        rpy = Rotation.from_quat([*q0.GetImaginary(), q0.GetReal()]).as_euler("xyz")
        ET.SubElement(robot, "link", name=child)
        elem = ET.SubElement(robot, "joint", name=name, type="fixed" if fixed else "revolute")
        ET.SubElement(elem, "parent", link=parent)
        ET.SubElement(elem, "child", link=child)
        ET.SubElement(elem, "origin", xyz=_xyz(joint.GetLocalPos0Attr().Get()), rpy=_xyz(rpy))
        if not fixed:
            axis = str(prim.GetAttribute("physics:axis").Get())
            ET.SubElement(elem, "axis", xyz=_xyz(np.eye(3)["XYZ".index(axis)]))
            lower, upper = [np.deg2rad(prim.GetAttribute("physics:" + key).Get())
                            for key in ("lowerLimit", "upperLimit")]
            effort = prim.GetAttribute("drive:angular:physics:maxForce").Get()
            # cuRobo's URDF reader requires a velocity entry even for position-only FK/IK.
            ET.SubElement(elem, "limit", lower=str(lower), upper=str(upper), effort=str(effort), velocity="1")
        parent = child
    return ET.tostring(robot, encoding="unicode")


class AtomReachArm:
    def __init__(self, runtime, asset, side, binding, *, ik_device=None):
        from curobo.types.base import TensorDeviceType
        from curobo.types.robot import RobotConfig
        from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
        from pxr import Usd

        self.side = side
        hand = {"left": "lh", "right": "rh"}[side]
        root_link = "body_yaw_link"
        hand_link = f"{hand}_hand_base_link"
        self.tensor = TensorDeviceType(torch.device(ik_device or runtime.device))
        stage = Usd.Stage.Open(str(asset.urdf_or_usd_path))
        joints = [*binding.joints, f"{hand}_o6_mount_joint", f"{hand}_falan_to_hand_joint"]
        with TemporaryDirectory(prefix="atom-curobo-") as temp:
            path = Path(temp) / "arm.urdf"
            path.write_text(_chain_urdf(stage, joints, root_link))
            model = RobotConfig.from_basic(str(path), root_link, hand_link, self.tensor)
        self.ik = IKSolver(IKSolverConfig.load_from_robot_config(
            model, None, tensor_args=self.tensor, num_seeds=48, position_threshold=.0015,
            rotation_threshold=.025, self_collision_check=False, self_collision_opt=False,
            use_cuda_graph=False,
        ))
        if list(binding.joints) != self.ik.joint_names:
            raise ValueError(f"ATOM {side} cuRobo/action joint order mismatch")
        self.lower, self.upper = model.kinematics.get_joint_limits().position.cpu().numpy()
        self.robot = runtime.robot
        self.base_id = self.robot.body_names.index(root_link)
        self.shoulder_id = self.robot.body_names.index(f"{side}_shoulder_pitch_link")
        self.pad = PAD_DEPTH * PALM_DOWN + .066 * PINCH_AXIS
        # Center the box across the index/middle pair (at |y| ≈ 24 and 6 mm).
        self.pad[1] = -.015 if side == "left" else .015
        self.opposing_fingers = (
            [f"{hand}_thumb_distal", f"{hand}_thumb_metacarpals"],
            [f"{hand}_{digit}_{part}" for digit in PINCH_FINGERS
             for part in ("distal", "proximal")],
        )
        self._update_frame()

    def _update_frame(self):
        from simulation_rl_infra.sim_tensors import as_torch

        poses = as_torch(self.robot.data.body_link_pose_w)[0].cpu().numpy()
        self.origin = poses[self.shoulder_id, :3].copy()
        base = poses[self.base_id]
        self.base_position = base[:3].copy()
        self.rotation = Rotation.from_quat(base[3:])

    def sample_workspace(self):
        self._update_frame()
        unit = torch.quasirandom.SobolEngine(len(self.lower), scramble=True, seed=19).draw_base2(15)
        q = self.tensor.to_device(self.lower + unit.numpy() * (self.upper - self.lower))
        fk = self.ik.kinematics.get_state(q)
        palm = Rotation.from_quat(fk.ee_quaternion.cpu().numpy(), scalar_first=True)
        return self.base_position + self.rotation.apply(fk.ee_position.cpu().numpy() + palm.apply(self.pad))

    def grasp_plan(self, center, orientation, initial, dimensions, *, offset_w=None,
                   pinch_axis=None, heading_sign=None, splay=0., approach_w=(0., 0., .095), lift=True):
        """Solve a hand pose above the carton, at side contact, and after a vertical lift."""
        self._update_frame()
        axes = Rotation.from_quat(orientation).as_matrix()
        vertical = np.argmax(np.abs(axes[2]))
        candidates = sorted((i for i in range(3) if i != vertical), key=lambda i: dimensions[i])
        down = np.array([0., 0., -1.])
        for i in candidates:
            if pinch_axis is not None and i != pinch_axis:
                continue
            if dimensions[i] > MAX_PINCH_WIDTH:
                continue
            direction = axes[:, i].copy()
            direction[2] = 0.
            direction /= np.linalg.norm(direction)
            if np.dot(direction, center - self.origin) < 0:
                direction *= -1
            headings = (direction, -direction) if heading_sign is None else (heading_sign * direction,)
            for heading in headings:
                x = np.cos(PITCH) * down - np.sin(PITCH) * heading
                z = np.sin(PITCH) * down + np.cos(PITCH) * heading
                tool = Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z]))
                if splay:
                    # Roll about the pinch axis around the pad center. The
                    # finger closing direction stays parallel to the carton
                    # faces, while wrist/camera move away from its midpoint.
                    outward = offset_w / np.linalg.norm(offset_w)
                    roll = Rotation.from_rotvec(np.cross(-down, outward) * splay)
                    tool = roll * tool
                target = center.copy()
                if offset_w is not None:
                    target += offset_w
                target[2] += max(0., PALM_CLEARANCE - PAD_DEPTH - dimensions[vertical] / 2)
                centers = [target + approach_w, target]
                if lift:
                    centers.append(target + [0., 0., .105])
                path = self._solve(centers, tool, initial)
                if path is not None:
                    # Calibrated O6 tendon travel. Leaving a width-dependent opening
                    # keeps the opposed pads loaded without rolling the carton out.
                    width_mm = 1000 * dimensions[i]
                    self.grasp_open_percent = float(np.clip(53 + .47 * (width_mm - 62), 0, 100))
                    self.grasp_tool = tool
                    self.grasp_offset = target - center
                    return path
        return None

    def place_plan(self, source, destination, lifted_joints):
        """Move the grasp center horizontally at lift height, lower and retreat vertically."""
        distance = np.linalg.norm(destination[:2] - source[:2])
        count = max(1, int(np.ceil(distance / .065)))
        raised_offset = self.grasp_offset + [0., 0., .105]
        centers = list(np.linspace(source, destination, count + 1)[1:] + raised_offset)
        centers.append(destination + self.grasp_offset)
        path = self._solve(centers, self.grasp_tool, lifted_joints, continuous=True)
        if path is None:
            return None
        # Return along the same vertical joint path after opening the fingers.
        return path[:-1], path[-1], path[-2]

    def _solve(self, centers, tool, initial, *, continuous=False):
        local_tool = (self.rotation.inv() * tool).as_quat(scalar_first=True)
        q = np.asarray(initial)
        path = []
        # The same pickup and carry waypoints are retried for different bin
        # placements. Cache world-independent IK results per arm and start seed.
        if not hasattr(self, "_ik_at"):
            self._ik_at = lru_cache(maxsize=2048)(self._clear_solution)
        for center in centers:
            palm = center - tool.apply(self.pad)
            local = self.rotation.inv().apply(palm - self.base_position)
            solution = self._ik_at(tuple(np.r_[local, local_tool].round(8)), tuple(q.round(6)))
            if solution is None:
                return None
            if continuous and np.max(abs(solution - q)) > 60.:
                return None
            q = solution
            path.append(q)
        return path

    def refine_line(self, seed, pos, rot):
        """Damped local IK for a batch of near-contact pad waypoints."""
        from simulation_rl_infra.tasks.atom_clearance import arm_boxes

        model = arm_boxes(self.side)
        q = np.deg2rad(seed)
        for _ in range(10):
            fk, jac = model.palm_jacobian(q)
            dp = pos - fk[:, :3, 3]
            dr = Rotation.from_matrix(rot @ fk[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
            if np.linalg.norm(dp, axis=1).max() < .0007 and np.linalg.norm(dr, axis=1).max() < .008:
                return np.rad2deg(q)
            err = np.column_stack([dp, dr])
            locked = ((q <= self.lower + 1e-6) | (q >= self.upper - 1e-6))
            jac *= np.where(locked, .05, 1.)[:, None]
            jt = jac.transpose(0, 2, 1)
            dq = jt @ np.linalg.solve(jac @ jt + .00008 * np.eye(6), err[..., None])
            q = np.clip(q + np.clip(dq[..., 0], -.10, .10), self.lower, self.upper)
        return None

    def _local_solutions(self, model, target, previous):
        # The inward solution may hit the torso, even when a small shoulder
        # roll change yields a nearby clear elbow. Resolve the redundancy
        # explicitly before accepting a large switch to another IK branch.
        from scipy.optimize import least_squares

        rotation = Rotation.from_quat(target[3:], scalar_first=True).as_matrix()
        sign = 1 if self.side == "left" else -1
        seed = np.clip(np.deg2rad(previous), self.lower, self.upper)
        def error(q):
            mat = model.palm_jacobian(q[None])[0][0]
            delta = Rotation.from_matrix(mat[:3, :3] @ rotation.T).as_rotvec()
            return np.r_[mat[:3, 3] - target[:3], .18 * delta, .02 * (q[1] - roll)]
        for value in (previous[1], 0., sign * 12., -sign * 4.):
            roll = np.deg2rad(value)
            fit = least_squares(error, seed, bounds=(self.lower, self.upper), max_nfev=35, gtol=1e-9)
            if np.linalg.norm(fit.fun[:3]) < .0012 and np.linalg.norm(fit.fun[3:6]) < .003:
                yield np.rad2deg(fit.x)

    def _clear_solution(self, target, previous):
        from curobo.types.math import Pose
        from simulation_rl_infra.tasks.atom_clearance import arm_boxes

        previous = np.asarray(previous)
        q = self.tensor.to_device(np.deg2rad(previous)).reshape(1, -1)
        goal = Pose.from_list(list(target), self.tensor)
        sign = 1 if self.side == "left" else -1
        outward = np.deg2rad([0., sign * 45., -sign * 20., -49., -sign * 20., 0., 0.])
        other = self.tensor.to_device(np.clip(outward, self.lower, self.upper)).reshape(1, -1)
        result = self.ik.solve_single(goal, retract_config=q, seed_config=torch.stack([q, other], dim=1),
                                      return_seeds=self.ik.num_seeds)
        valid = result.success.reshape(-1).cpu().numpy()
        candidates = np.rad2deg(result.solution.reshape(-1, len(previous)).cpu().numpy()[valid])
        if len(candidates):
            # A pose reached through the torso is unusable even when its tip
            # is exact. Prefer the nearest clear elbow branch for continuity.
            model = arm_boxes(self.side)
            actions = np.column_stack([candidates, np.full(len(candidates), 100.)])
            boxes, _ = model.world_boxes(actions, np.zeros(3), Rotation.identity())
            safe = model.clears_torso(boxes, np.zeros(3), Rotation.identity())
            candidates = candidates[safe]
        if not len(candidates):
            return None
        step = np.abs(candidates - previous)
        if step.max(axis=1).min() > 95.:
            extra = list(self._local_solutions(model, target, previous))
            if extra:
                boxes, _ = model.world_boxes(np.column_stack([extra, np.full(len(extra), 100.)]),
                                             np.zeros(3), Rotation.identity())
                safe = model.clears_torso(boxes, np.zeros(3), Rotation.identity())
                candidates = np.vstack([candidates, np.asarray(extra)[safe]])
                step = np.abs(candidates - previous)
        # Bound the largest rotation and penalize cumulative joint travel.
        return candidates[np.argmin(step.max(axis=1) + .12 * step.sum(axis=1))]
