"""Play-time evidence and replay of recorded position commands in the scripted task."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .metrics import interp, pose_errors
from .session import ASSET, KIN, JOINTS, OPENINGS, WIDTHS, SIDES, TASK, array, read_csv, write_csv


@contextmanager
def open_rig(device, usd, *, grasp=False):
    from simulation_rl_infra.envs.build import build_scripted_cfg, make_scripted_env
    from simulation_rl_infra.envs.scene.catalog import load_task_config

    cfg = build_scripted_cfg(TASK)
    if cfg.robot_asset_id != ASSET.robot_asset_id or cfg.physics_backend != "physx":
        raise ValueError("需要传送带任务配置选择 lemo_bi 与 PhysX")
    cfg.device, cfg.cameras = device, {}
    if grasp:
        cfg.reward_config = {
            "landing_surface_paths": load_task_config(TASK)["az1_baseline"]["landing_surface_paths"]
        }
    env = make_scripted_env(cfg)
    try:
        spawn = getattr(env.runtime.scene_cfg, cfg.robot_spawn.name).spawn
        if Path(spawn.usd_path).resolve() != Path(ASSET.urdf_or_usd_path).resolve():
            raise ValueError("任务挂载的 USD 与 LEMO 资产不一致")
        spawn.usd_path = str(usd)
        env.reset()
        yield Rig(env, usd)
    finally:
        env.close()


def action_layout(values):
    """File columns are 12 named angles followed by two grippers; adapter uses one block per arm."""
    n = len(ASSET.arm_joints("left"))
    return np.r_[values[:n], values[-2], values[n:-2], values[-1]]


class Rig:
    def __init__(self, env, usd):
        self.env, self.runtime, self.adapter = env, env.runtime, env.action_adapter
        self.robot, self.dt = self.runtime.robot, self.runtime.sim.get_physics_dt()
        self.usd = Path(usd)
        self.view = self.robot.root_view
        if (
            [list(a.joints) for a in self.adapter.spec.arms] != [list(ASSET.arm_joints(s)) for s in SIDES]
            or self.adapter.spec.units != "degrees"
            or self.adapter.spec.mode != "absolute"
        ):
            raise ValueError("传送带动作布局与 LEMO 双臂采集协议不符")
        self.links = [p.rsplit("/", 1)[-1] for p in self.view.link_paths[0]]
        self.fingers = []
        self.pad_zero = []
        self.strokes = []
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.Open(str(self.usd.resolve()))
        cache = UsdGeom.XformCache()
        for side, grip in zip(SIDES, self.adapter.grippers):
            ((active, c, o),) = grip
            base = stage.GetDefaultPrim().GetPath()
            candidates = [
                p
                for p in stage.Traverse()
                if p.IsA(UsdPhysics.PrismaticJoint)
                and any(t.name == active for t in p.GetRelationship("newton:mimicJoint").GetTargets())
            ]
            (follower,) = candidates
            coeff = follower.GetAttribute("newton:mimicCoef1").Get()
            if coeff != -1 or follower.GetAttribute("newton:mimicCoef0").Get() not in (None, 0):
                raise ValueError("LEMO 双指行程应满足从动关节 = -主动关节")
            names = (active, follower.GetName())
            self.fingers.append([self.robot.joint_names.index(j) for j in names])
            self.strokes.append((o - c) * 1000)
            # Project the opposed distal collision pads in the zero-pose wrist frame.
            wrist = base.AppendPath(ASSET.body_prim_paths[ASSET.ee_body(side)])
            inv = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(wrist)).GetInverse()
            limits = []
            for name in names:
                joint = next(
                    p for p in stage.Traverse() if p.GetName() == name and p.IsA(UsdPhysics.PrismaticJoint)
                )
                (finger,) = UsdPhysics.Joint(joint).GetBody1Rel().GetTargets()
                vertices = []
                for mesh in Usd.PrimRange(stage.GetPrimAtPath(finger)):
                    if mesh.IsA(UsdGeom.Mesh) and mesh.HasAPI(UsdPhysics.CollisionAPI):
                        v = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
                        transform = np.asarray(cache.GetLocalToWorldTransform(mesh) * inv)
                        vertices.extend((np.c_[v, np.ones(len(v))] @ transform)[:, :3])
                points = np.asarray(vertices)
                pad = points[points[:, 0] >= points[:, 0].max() - 0.020, 1]
                limits.append([pad.min(), pad.max()])
            self.pad_zero.append(float((limits[0][0] - limits[1][1]) * 1000))
        self.cached_parameters = None

    def parameters(self):
        if self.cached_parameters is not None:
            return self.cached_parameters

        def values(method):
            return getattr(self.view, method)().numpy()[0]

        links = {}
        masses, coms, inertias, disabled = [
            values(m) for m in ("get_masses", "get_coms", "get_inertias", "get_disable_gravities")
        ]
        for i, name in enumerate(self.links):
            links[name] = {
                "mass_kg": float(masses[i]),
                "com_m": coms[i, :3].tolist(),
                "principal_axes_xyzw": coms[i, 3:].tolist(),
                "inertia_kg_m2": inertias[i].reshape(3, 3).T.tolist(),
                "gravity_enabled": not bool(disabled[i]),
            }
        dofs = self.view.shared_metatype.dof_names
        fields = {
            k: values(m)
            for k, m in {
                "limits": "get_dof_limits",
                "stiffness": "get_dof_stiffnesses",
                "damping": "get_dof_dampings",
                "effort": "get_dof_max_forces",
                "velocity": "get_dof_max_velocities",
                "friction": "get_dof_friction_properties",
                "armature": "get_dof_armatures",
            }.items()
        }
        mount_poses = self.view.get_link_transforms().numpy()[0]
        mounts = [mount_poses[self.links.index(f"{prefix}_arm_base_link"), :3] for prefix in ("L", "R")]
        base_pose = mount_poses[self.links.index("base_link")]

        def file_hash(path):
            with Path(path).open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest()

        gravity_joint_ids = self.runtime.gravity_feedforward_joint_ids.get(self.runtime.robot_spawn.name)
        self.cached_parameters = {
            "links": links,
            "joints": {n: {k: a[i].tolist() for k, a in fields.items()} for i, n in enumerate(dofs)},
            "physics_dt_s": self.dt,
            "control_hz": self.env.cfg.control_hz,
            "backend": self.env.cfg.physics_backend,
            "device": self.env.cfg.device,
            "scene": self.env.cfg.usd_path,
            "scene_sha256": file_hash(self.env.cfg.usd_path),
            "robot_usd": str(self.usd),
            "robot_sha256": file_hash(self.usd),
            "action": self.adapter.spec.to_config(),
            "gravity_feedforward_joints": (
                [self.robot.joint_names[i] for i in gravity_joint_ids.tolist()] if gravity_joint_ids is not None else []
            ),
            "robot_prim": self.runtime.robot_prim_path,
            "base_pose_world_xyzw": base_pose.tolist(),
            "mount_spacing_m": float(np.linalg.norm(mounts[0] - mounts[1])),
            "configured_spacing_m": self.env.cfg.robot_spawn.arm_spacing,
            "conveyor_plates": self.runtime.conveyors.status(),
            "parcels": list(self.env.box_paths),
            "pad_zero_mm": dict(zip(SIDES, self.pad_zero)),
            "finger_stroke_mm": dict(zip(SIDES, self.strokes)),
        }
        return self.cached_parameters

    def initialize(self, q, pct):
        import torch

        action = action_layout(np.r_[q, pct])
        if not np.all((np.asarray(pct) >= 0) & (np.asarray(pct) <= 100)):
            raise ValueError(f"复位夹爪开度超出控制行程 {pct}")
        # First resolve zero/sign conventions, gripper stroke and joint limits through the adapter.
        for _ in range(100):
            self.adapter.apply(action)
            if np.max(abs(self.adapter.commanded()[0].tolist() - action)) < 0.001:
                break
        else:
            raise ValueError(f"姿态超出仿真关节行程 {action}")
        pos = self.adapter.targets[self.adapter.spec.arms[0].robot].clone()
        for active, follower in self.fingers:
            pos[:, follower] = -pos[:, active]
        self.robot.write_joint_state_to_sim_index(position=pos, velocity=torch.zeros_like(pos))
        self.runtime.physics_sim_view.update_articulations_kinematic()

    def pose(self, config, side):
        body = self.view.get_link_transforms().numpy()[0]
        tool = config["tools"][side]
        base, wrist = (body[self.links.index(k)] for k in (config["base_frame"], tool["parent"]))
        base_inv, wr = Rotation.from_quat(base[3:]).inv(), Rotation.from_quat(wrist[3:])
        xyz = base_inv.apply(wrist[:3] - base[:3] + wr.apply(tool["offset_m"]))
        return np.r_[xyz, (base_inv * wr * Rotation.from_quat(tool["rotation_xyzw"])).as_quat()]

    def measured(self, unit="mm"):
        from simulation_rl_infra.sim_tensors import as_torch

        observed = self.adapter.observe()[0].tolist()
        raw = as_torch(self.robot.data.joint_pos)[0].tolist()
        width = [max(0.0, z + 1000 * (raw[a] - raw[b])) for z, (a, b) in zip(self.pad_zero, self.fingers)]
        return np.r_[observed[:6], observed[7:13], width if unit == "mm" else [observed[6], observed[13]]]

    def static_pose(self, row, cfg):
        n = len(JOINTS)
        target, real = row[:n], row[n : 2 * n]
        opening, width = row[2 * n : 2 * n + 2], row[2 * n + 2 : 2 * n + 4]
        if (width < 0).any():
            raise ValueError("实测开口为负数")
        self.env.reset()
        self.initialize(real, opening)
        poses = [self.pose(cfg, side) for side in SIDES]
        action = action_layout(np.r_[target, opening])
        for _ in range(round(1 / self.dt)):
            self.adapter.apply(action)
            self.runtime.step()
        measured = self.measured()
        sim_grip_pct = self.measured("pct")[-2:]
        extra = row[len(KIN) :].reshape(-1, 2)
        rows = {}
        for i, side in enumerate(SIDES):
            q = slice(i * 6, (i + 1) * 6)
            ref = row[2 * n + 4 + i * 7 : 2 * n + 11 + i * 7]
            has_tcp = not np.isnan(ref).all()
            pos, angle = pose_errors(ref, poses[i]) if has_tcp else (None, None)
            rows[side] = dict(
                encoder_deg=real[q].tolist(),
                command_deg=target[q].tolist(),
                real_tcp=ref.tolist() if has_tcp else None,
                sim_tcp=poses[i].tolist(),
                sim_held_deg=measured[q].tolist(),
                sim_width_mm=measured[n + i],
                real_width_mm=float(width[i]) if np.isfinite(width[i]) else None,
                opening_pct=opening[i],
                joint_mapping_deg=float(max(abs(real[q] - measured[q]))),
                tcp_mm=pos,
                orientation_deg=angle,
                width_mm=float(abs(width[i] - measured[n + i])) if np.isfinite(width[i]) else None,
            )
            if len(extra):
                pct, angle, close, opened = (float(v) if np.isfinite(v) else None for v in extra[:, i])
                sim_angle = None
                if close is not None and opened is not None:
                    sim_angle = close + (opened - close) * sim_grip_pct[i] / 100
                rows[side].update(
                    real_feedback_pct=pct,
                    real_feedback_rad=angle,
                    sim_feedback_pct=float(sim_grip_pct[i]),
                    close_ref_rad=close,
                    open_rad=opened,
                    sim_equivalent_rad=sim_angle,
                    gripper_angle_error_rad=abs(sim_angle - angle)
                    if sim_angle is not None and angle is not None
                    else None,
                )
        return rows

    def replay(self, trial, root, cfg, out):
        n = len(JOINTS)
        commands = read_csv(root / trial["commands"], ["t_s", *JOINTS, *OPENINGS])
        grasp = trial["kind"] == "grasp"
        unit = trial.get("feedback_gripper_unit", "mm")
        if unit not in ("mm", "pct"):
            raise ValueError("feedback_gripper_unit 需要 mm 或 pct")
        gcols = WIDTHS if unit == "mm" else OPENINGS
        extra = ["grip_force_n", "slip_mm"] if grasp else []
        real = read_csv(root / trial["feedback"], ["t_s", *JOINTS, *gcols, *extra])
        for name, a in (("commands", commands), ("feedback", real)):
            if len(a) < 2 or min(np.diff(a[:, 0])) <= 0:
                raise ValueError(f"{name} 需要至少两个严格递增的时间戳")
        if unit == "pct" and np.any(real[:, n + 1 : n + 3] > 100):
            raise ValueError("夹爪开度反馈必须在 0–100 范围内")
        if np.any((commands[:, -2:] < 0) | (commands[:, -2:] > 100)) or np.any(real[:, n + 1 :] < 0):
            raise ValueError("检查开度指令 0–100，以及反馈的宽度、夹持力与滑移量")
        start = commands[0, 0]
        real[:, 0] -= start
        commands[:, 0] -= start
        end = int(np.searchsorted(commands[:, 0], real[-1, 0] + 1e-8, side="right"))
        trailing = len(commands) - end
        if (
            end < 2
            or real[0, 0] > 1e-8
            or (trailing and not np.allclose(commands[end:, 1:], commands[end - 1, 1:], atol=1e-6, rtol=0))
        ):
            raise ValueError("真机反馈须覆盖从首条到末条指令的时间区间，时间戳应使用同一时钟")
        commands = commands[:end]
        ticks = int(np.floor((real[-1, 0] + 1e-9) / self.dt))
        if ticks < 3:
            raise ValueError("反馈时长不足三个物理步")
        initial = interp(np.array([0.0]), real[:, 0], real[:, 1 : n + 3])[0]
        self.env.reset()
        widths = initial[-2:]
        pct = widths if unit == "pct" else (widths - self.pad_zero) / (2 * np.asarray(self.strokes)) * 100
        self.initialize(initial[:n], pct)
        setup_notes = []
        parcel_setup = None
        if grasp:
            index = int(trial.get("parcel_index", 0))
            if index < 0 or index >= len(self.env.box_suffixes):
                raise ValueError("parcel_index 超出场景箱体范围")
            side = trial["arm"]
            if side not in SIDES:
                raise ValueError("抓取实验 arm 需指定 left 或 right")
            suffix = self.env.box_suffixes[index]
            initial_box = self.runtime.bodies.pose(suffix)[0].cpu().numpy()
            from pxr import UsdGeom
            from simulation_rl_infra.sim_tensors import as_torch

            prim = self.runtime.sim.stage.GetPrimAtPath(self.runtime.env_roots[0] + suffix)
            surface = self.env.contacts.surfaces.get(index)
            box_rotation = Rotation.from_quat(initial_box[3:])
            if surface:
                # The shell body origin can be far outside the box. The measurement
                # refers to the physical box centre and axes of the cardboard mesh.
                mesh = UsdGeom.Mesh(self.runtime.sim.stage.GetPrimAtPath(surface.shell_path))
                xforms = UsdGeom.XformCache()
                world = xforms.GetLocalToWorldTransform(mesh.GetPrim())
                axes = world.RemoveScaleShear().ExtractRotationQuat()
                box_rotation = Rotation.from_quat([*axes.GetImaginary(), axes.GetReal()])
                mesh_points = np.asarray(mesh.GetPointsAttr().Get())
                scale = np.linalg.norm(np.asarray(world)[:3, :3], axis=1)
                rest_offset = mesh.GetPrim().GetAttribute("physxCollision:restOffset").Get() or 0
                size = np.ptp(mesh_points, axis=0) * scale + 2 * rest_offset
                nodes = as_torch(surface.asset.data.nodal_pos_w)[0].cpu().numpy()
                initial_center = surface.node_weights @ nodes
                mass = float(prim.GetAttribute("omniphysics:mass").Get())
                for path in self.runtime.parcel_supports.get(suffix, ()):
                    mass += float(self.runtime.bodies.assets[path].root_view.get_masses().numpy().ravel()[0])
            else:
                # Axis-aligned extent in the rigid parcel's own frame.
                bound = UsdGeom.BBoxCache(0, ["default", "render", "proxy"]).ComputeUntransformedBound(prim)
                bounds = bound.ComputeAlignedRange()
                size = np.asarray(bounds.GetSize())
                center_local = np.asarray(bounds.GetMidpoint())
                initial_center = initial_box[:3] + box_rotation.apply(center_local)
                mass = float(self.runtime.bodies.assets[suffix].root_view.get_masses().numpy().ravel()[0])
            if not np.isclose(trial.get("object_mass_kg", 0), mass, rtol=0.01, atol=1e-4) or not np.allclose(
                trial.get("object_size_xyz_m", [0] * 3), size, rtol=0, atol=0.001
            ):
                setup_notes.append("缺少匹配的纸箱实测质量或局部尺寸")
            base = self.view.get_link_transforms().numpy()[0, self.links.index("base_link")]
            inv = Rotation.from_quat(base[3:]).inv()
            initial_base = np.r_[inv.apply(initial_center - base[:3]), (inv * box_rotation).as_quat()]
            parcel_setup = {"mass_kg": mass, "size_xyz_m": size.tolist(), "pose_base_xyzw": initial_base.tolist()}
            if trial.get("object_pose_base_xyzw") is None:
                setup_notes.append("缺少纸箱初始基座位姿")
            else:
                dp, dr = pose_errors(
                    array(trial["object_pose_base_xyzw"], 7, "object_pose_base_xyzw"), initial_base
                )
                if dp > cfg["thresholds"]["tcp_mm"] or dr > cfg["thresholds"]["orientation_deg"]:
                    setup_notes.append("纸箱初始位姿不同")
            paths = self.view.link_paths[0]
            finger_links = [
                self.robot.joint_names[i].removesuffix("_joint") + "_link" for i in self.fingers[SIDES.index(side)]
            ]
            ids = [self.links.index(f) for f in finger_links]
        sim, applied = [], []
        idx = -1
        skipped = 0
        omitted_changes = 0
        for tick in range(ticks + 1):
            t = tick * self.dt
            point = [t, *self.measured(unit)]
            if grasp:
                flags = self.env.contacts.read()
                if surface:
                    nodes = as_torch(surface.asset.data.nodal_pos_w)[0].cpu().numpy()
                    obj = surface.node_weights @ nodes
                else:
                    pose = self.runtime.bodies.pose(suffix)[0].cpu().numpy()
                    obj = pose[:3] + Rotation.from_quat(pose[3:]).apply(center_local)
                wrist = self.view.get_link_transforms().numpy()[0, self.links.index(ASSET.ee_body(side))]
                relative = Rotation.from_quat(wrist[3:]).inv().apply(obj - wrist[:3])
                supports = bool(flags["belt_contact"][0, index] or flags["worktop_contact"][0, index])
                forces = self.env.contacts.link_normal_forces(index)
                if surface:
                    touch = all(
                        surface.moving.near_link(nodes, surface.faces, surface.shell_margin, paths[i]) for i in ids
                    )
                    force = None
                else:
                    pair = forces[ids].tolist()
                    touch = min(pair) > 1e-4
                    force = sum(pair)
                point.extend(
                    [
                        force if force is not None else np.nan,
                        *relative,
                        float(touch and not supports and obj[2] - initial_center[2] > 0.005),
                    ]
                )
            sim.append(point)
            if tick == ticks:
                break
            new = int(np.searchsorted(commands[:, 0], t + 1e-9, side="right") - 1)
            if new != idx:
                skipped += max(0, new - idx - 1)
                omitted_changes += sum(
                    not np.allclose(c, commands[new, 1:], atol=1e-6, rtol=0) for c in commands[idx + 1 : new, 1:]
                )
                self.adapter.apply(action_layout(commands[new, 1:]))
                idx = new
            applied_q = self.adapter.commanded()[0].tolist()
            applied.append([t, *applied_q[:6], *applied_q[7:13], applied_q[6], applied_q[13]])
            self.runtime.step()
        write_csv(
            out / (trial["id"] + "_sim.csv"),
            [
                "t_s",
                *JOINTS,
                *gcols,
                *(
                    ["grip_force_n", "object_wrist_x_m", "object_wrist_y_m", "object_wrist_z_m", "lifted_clear"]
                    if grasp
                    else []
                ),
            ],
            sim,
        )
        write_csv(out / (trial["id"] + "_applied.csv"), ["t_s", *JOINTS, *OPENINGS], applied)
        times = np.asarray(sim)[:, 0]
        scheduled = commands[np.searchsorted(commands[:, 0], times[:-1] + 1e-9, side="right") - 1, 1:]
        # A target issued at the final observation cannot affect that observation.
        # Commands strictly inside the scored interval still count as missed.
        terminal = np.searchsorted(commands[:, 0], times[-1] - 1e-9)
        omitted_changes += sum(
            not np.allclose(c, commands[idx, 1:], atol=1e-6, rtol=0) for c in commands[idx + 1 : terminal, 1:]
        )
        diagnostics = {
            "trailing_repeated_commands": trailing,
            "omitted_changes": int(omitted_changes),
            "setup_notes": setup_notes,
            "parcel_setup": parcel_setup,
            "skipped_commands": skipped,
            "last_unexecuted_commands": len(commands) - idx - 1,
            "max_joint_target_clipping_deg": float(
                abs(np.asarray(applied)[:, 1 : n + 1] - scheduled[:, :n]).max()
            ),
            "max_feedback_interval_ms": float(np.max(np.diff(real[:, 0])) * 1000),
        }
        return commands, real, np.asarray(sim), diagnostics


def loaded_rig(base, payload, out):
    """Author load inertia in a local USD layer; offset and dimensions use wrist axes."""
    from pxr import Usd, UsdGeom

    # The mount builder exposes the shared parallel-axis calculation for USD mass properties.
    from scripts.prepare_piper_camera_rig import update_link_inertia

    kg = float(payload["mass_kg"])
    size = array(payload["size_m"], 3, "payload.size_m")
    center = array(payload["center_in_wrist_m"], 3, "payload.center_in_wrist_m")
    if not np.isfinite(kg) or kg <= 0 or min(size) <= 0:
        raise ValueError("固连长方体负载的实测质量、尺寸须为正数")
    source = Usd.Stage.Open(str(base))
    name = source.GetDefaultPrim().GetName()
    stage = Usd.Stage.CreateNew(str(out))
    root = UsdGeom.Xform.Define(stage, "/" + name).GetPrim()
    root.GetReferences().AddReference(str(Path(base).resolve()))
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    side = payload["arm"]
    if side not in SIDES:
        raise ValueError("负载 arm 须为 left 或 right")
    link = stage.GetPrimAtPath(root.GetPath().AppendPath(ASSET.body_prim_paths[ASSET.ee_body(side)]))
    update_link_inertia(link, [(kg, center, np.diag(kg / 12 * (size @ size - size**2)))])
    stage.GetRootLayer().Save()
    return out
