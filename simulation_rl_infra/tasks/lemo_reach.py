"""cuRobo kinematics of one LEMO arm in its measured mount frame."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

# Centre of the opposing pads, 12.6 mm behind the furthest CAD fingertip.
PAD_CENTER = np.array([0.180, 0., 0.])


class StableHold:
    """Measure uninterrupted bilateral contact and drift from a fixed world pose."""

    def __init__(self, dt):
        self.dt = dt
        self.anchor = None
        self.steps = 0

    def update(self, pose, rise, finger_forces):
        if not (rise >= .06 and np.all(np.isfinite(pose)) and np.all(np.asarray(finger_forces) > .005)):
            self.anchor = None
            self.steps = 0
            return
        if self.anchor is not None:
            # Unit XYZW quaternions q and -q represent the same orientation.
            dot = abs(np.dot(pose[3:], self.anchor[3:]))
            if np.linalg.norm(pose[:3] - self.anchor[:3]) > .004 or dot < math.cos(math.radians(5) / 2):
                self.anchor = None
        if self.anchor is None:
            self.anchor = pose.copy()
            self.steps = 0
        else:
            self.steps += 1

    @property
    def seconds(self):
        return self.steps * self.dt


class ReachArm:
    grasp_open_percent = 0.

    def __init__(self, runtime, asset, side, binding):
        from curobo.types.base import TensorDeviceType
        from curobo.types.robot import RobotConfig
        from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
        from simulation_rl_infra.sim_tensors import as_torch

        prefix = {"left": "L", "right": "R"}[side]
        mount = f"{prefix}_arm_base_link"
        wrist = asset.ee_body(side)
        model_dir = Path(asset.urdf_or_usd_path).parents[1]
        self.tensor = TensorDeviceType(torch.device(runtime.device))
        model = RobotConfig.from_basic(str(model_dir / "urdf/LEMO.urdf"), mount, wrist, self.tensor)
        self.ik = IKSolver(IKSolverConfig.load_from_robot_config(
            model, None, tensor_args=self.tensor, num_seeds=32, position_threshold=.0015,
            rotation_threshold=.02, self_collision_check=False, self_collision_opt=False,
            use_cuda_graph=False,
        ))
        if list(binding.joints) != self.ik.joint_names:
            raise ValueError(f"{side} arm joint order differs between cuRobo and the action adapter")
        poses = as_torch(runtime.robot.data.body_link_pose_w)[0].cpu().numpy()
        pose = poses[runtime.robot.body_names.index(mount)]
        self.origin = pose[:3].copy()
        self.rotation = Rotation.from_quat(pose[3:])
        limits = model.kinematics.get_joint_limits().position.cpu().numpy()
        self.lower, self.upper = limits
        self.side = side
        self.fingers = [f"{prefix}_gripper_finger_{finger}_link" for finger in ("left", "rIght")]
        self.opposing_fingers = [[name] for name in self.fingers]

    def sample_workspace(self):
        # A fixed Sobol set keeps the overlay identical across episode seeds.
        u = torch.quasirandom.SobolEngine(len(self.lower), scramble=True, seed=19).draw_base2(15)
        q = self.tensor.to_device(self.lower + u.numpy() * (self.upper - self.lower))
        fk = self.ik.kinematics.get_state(q)
        wrist = fk.ee_position.cpu().numpy()
        rotation = Rotation.from_quat(fk.ee_quaternion.cpu().numpy(), scalar_first=True)
        return self.origin + self.rotation.apply(wrist + rotation.apply(PAD_CENTER))

    def grasp_plan(self, center, orientation, initial, dimensions=None):
        """Inclined approach, opposing jaws along a settled cube face, then vertical lift."""
        from curobo.types.math import Pose

        toward = center[:2] - self.origin[:2]
        heading = np.arctan2(toward[1], toward[0])
        face = Rotation.from_quat(orientation).as_euler("ZYX")[0]
        yaw = face + np.round((heading - face) / (np.pi / 2)) * (np.pi / 2)
        tool = Rotation.from_euler("ZY", [yaw, np.deg2rad(35.)])
        local_tool = self.rotation.inv() * tool
        grasp = center + [0., 0., .002]
        approach = grasp - tool.apply([.065, 0., 0.]) + [0., 0., .045]
        lift = grasp + [0., 0., .105]
        q = self.tensor.to_device(np.deg2rad(initial)).reshape(1, -1)
        path = []
        for tcp in (approach, grasp, lift):
            wrist = self.rotation.inv().apply(tcp - self.origin) - local_tool.apply(PAD_CENTER)
            goal = Pose.from_list([*wrist, *local_tool.as_quat(scalar_first=True)], self.tensor)
            result = self.ik.solve_single(goal, retract_config=q, seed_config=q.unsqueeze(0))
            if not result.success.item():
                return None
            q = result.solution.reshape(1, -1).clone()
            path.append(np.rad2deg(q[0].cpu().numpy()))
        return path


def draw_workspace(stage, arm, samples, root):
    """Small USD instances share one sphere mesh per arm and have no physics APIs."""
    from pxr import Gf, UsdGeom, Vt

    cloud = UsdGeom.PointInstancer.Define(stage, f"{root}/Volume/{arm.side}")
    sphere = UsdGeom.Sphere.Define(stage, cloud.GetPath().AppendChild("Dot"))
    sphere.CreateRadiusAttr(.003)
    color = (0.03, .56, .96) if arm.side == "left" else (.78, .16, .90)
    sphere.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    cloud.CreatePrototypesRel().SetTargets([sphere.GetPath()])
    _, unique = np.unique(np.floor(samples / .047).astype(int), axis=0, return_index=True)
    visible = np.random.default_rng(19).permutation(unique)[:2200]
    points = np.ascontiguousarray(samples[visible], dtype=np.float32)
    cloud.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(points))
    cloud.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.zeros(len(points), dtype=np.int32)))


def draw_table_projection(stage, projection, root):
    from pxr import UsdGeom, Vt

    corners, masks = projection
    mesh = UsdGeom.Mesh.Define(stage, f"{root}/TableProjection")
    # Gaps reveal the tabletop underneath. Placement uses the full cells.
    centers = corners.mean(axis=1, keepdims=True)
    marks = centers + .68 * (corners - centers)
    vertices = np.ascontiguousarray(marks.reshape(-1, 3), dtype=np.float32)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(masks), 4, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(vertices), dtype=np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    palette = np.array([[.025, .38, .94], [.64, .09, .78], [.02, .52, .35]], dtype=np.float32)
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set(Vt.Vec3fArray.FromNumpy(palette[masks - 1]))


class WorkspaceView:
    """One legend and progress readout in the Kit viewport for the lifetime of the demo."""

    def __init__(self, runtime, arms, samples, projection, *, root="/World/LEMOReach", camera_offset=None):
        import carb.settings
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport_window
        from pxr import UsdGeom

        stage = runtime.sim.stage
        draw_table_projection(stage, projection, root)
        volume = UsdGeom.Xform.Define(stage, f"{root}/Volume")
        volume.MakeInvisible()
        for arm, points in zip(arms, samples, strict=True):
            draw_workspace(stage, arm, points, root)
        self.frame = get_active_viewport_window().get_frame(root.rsplit("/", 1)[-1])
        with self.frame:
            with ui.VStack():
                ui.Spacer()
                with ui.HStack(height=94):
                    ui.Spacer(width=12)
                    with ui.ZStack(width=335):
                        ui.Rectangle(style={"background_color": 0xd8221c19, "border_radius": 4})
                        with ui.VStack(spacing=2, style={"margin": 5}):
                            with ui.HStack(height=22):
                                ui.Label("Left", style={"color": 0xffffca71})
                                ui.Label("Right", style={"color": 0xffff91ed})
                                ui.Label("Both", style={"color": 0xff9eeaa3})
                            with ui.HStack(height=21):
                                ui.Label("Table projection   |   Show 3D samples", width=250)
                                self.volume_toggle = ui.CheckBox(width=20).model
                                self.volume_toggle.add_value_changed_fn(
                                    lambda m: volume.MakeVisible() if m.as_bool else volume.MakeInvisible()
                                )
                            self.status = ui.Label("Preparing objects")
                    ui.Spacer()
                ui.Spacer(height=12)
        self.settings = carb.settings.get_settings()
        self.joints_key = "/persistent/physics/visualizationDisplayJoints"
        self.previous_joints = self.settings.get(self.joints_key)
        base = (arms[0].origin + arms[1].origin) / 2
        center = projection[0].mean(axis=(0, 1))
        focus = base + .55 * (center - base) + [0, 0, .05]
        runtime.sim.set_camera_view(eye=focus + ([.38, 1.48, 1.74] if camera_offset is None else camera_offset),
                                    target=focus)
        self.settings.set_bool(self.joints_key, False)
        print("桌面投影：蓝色左臂、紫色右臂、绿色双臂重叠。勾选 Show 3D samples 可叠加三维点云。", flush=True)

    def close(self):
        self.frame.clear()
        if self.previous_joints is not None:
            self.settings.set_bool(self.joints_key, self.previous_joints)
