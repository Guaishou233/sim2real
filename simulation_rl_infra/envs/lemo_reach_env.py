"""Scripted grasps on the USD tabletop with measured support and hold outcomes."""
from __future__ import annotations

import math
import time

import gymnasium as gym
import torch
import numpy as np
from scipy.spatial.transform import Rotation

from simulation_rl_infra.envs.scene import PhysicsChoice, SceneRuntime, TaskSceneSpec
from simulation_rl_infra.robots import get_robot_asset
from simulation_rl_infra.robots.action_adapter import JointActionSpec, default_joint_config
from simulation_rl_infra.tasks.lemo_reach import ReachArm, StableHold, WorkspaceView
from simulation_rl_infra.tasks.lemo_tabletop import SQUARE_CORNERS, Tabletop, cube_bottom_height


class LayoutError(RuntimeError):
    """No usable layout and plan could be found during reset."""


class TabletopReachEnv:
    """Scripted tabletop grasp with measured support, opposing contacts and lifted pose."""
    robot_asset_id: str
    arm_type: type
    observation_key: str
    overlay_root: str
    table_path = "/World/table_low_327/table_low"
    camera_offset = None
    close_seconds = .45
    squeeze_seconds = .35
    require_plan_on_reset = False
    max_layout_attempts = 4

    def __init__(self, cfg, *, physics_device=None):
        if cfg.num_envs != 1 or cfg.robot_asset_id != self.robot_asset_id or cfg.physics_backend != "physx":
            raise ValueError(f"{cfg.task_name} requires one {self.robot_asset_id} and PhysX")
        self.num_envs = 1
        self.rng = np.random.default_rng(cfg.seed)
        spec = TaskSceneSpec(
            task=cfg.task_name, robot=cfg.robot, usd_path=cfg.usd_path, asset_name=cfg.scene_asset_name,
            physics=PhysicsChoice(cfg.physics_backend, cfg.physics_parser), robot_prim_path=cfg.robot_prim_path,
            robot_spawn=cfg.robot_spawn, robot_spawns=cfg.robot_spawns,
        )
        if not str(cfg.device or "cuda").startswith("cuda"):
            raise ValueError("cuRobo 可达域和抓取逆解需要 CUDA 设备")
        self.runtime = SceneRuntime(spec, device=physics_device or cfg.device)
        self.layout = JointActionSpec(default_joint_config(cfg.robot_spawns), cfg.robot_spawns)
        self.arm_slices = []
        offset = 0
        for binding in self.layout.arms:
            width = len(binding.joints) + 1
            self.arm_slices.append(slice(offset, offset + width))
            offset += width
        self.action_space = gym.spaces.Box(-np.inf, np.inf, shape=(1, self.layout.action_dim), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            "joint_state": self.action_space, self.observation_key: gym.spaces.Box(-np.inf, np.inf, (3, 7), np.float32),
        })
        self.episode = 0
        self.view = None

    def _open(self):
        rt = self.runtime
        rt.open()
        self.dt = rt.sim.get_physics_dt()
        self.render_interval = max(1, round(1 / (30 * self.dt)))
        stage = rt.sim.stage
        self.adapter = self.layout.bind(rt.robots)
        asset = get_robot_asset(rt.robot_spawn.asset_id)
        self.arms = [self.arm_type(rt, asset, side, binding) for side, binding in zip(("left", "right"), self.layout.arms, strict=True)]
        table = stage.GetPrimAtPath(rt.remap(self.table_path))
        self.tabletop = self._read_tabletop(table)
        samples = [arm.sample_workspace() for arm in self.arms]
        self.projection = self.tabletop.project(samples)
        if not len(self.projection[1]):
            raise ValueError("场景桌面与双臂的运动学投影没有交集")
        paths = {p.rsplit("/", 1)[-1]: p for p in rt.robot.root_view.link_paths[0]}
        self.filters = []
        self.contact_groups = []
        for arm in self.arms:
            groups = []
            for fingers in arm.opposing_fingers:
                start = len(self.filters)
                self.filters.extend(paths[name] for name in fingers)
                groups.append(slice(start, len(self.filters)))
            self.contact_groups.append(groups)
        self.filters.append(str(table.GetPath()))
        self.contact_cache = {}
        if rt.sim.has_gui:
            self.view = WorkspaceView(rt, self.arms, samples, self.projection,
                                      root=self.overlay_root, camera_offset=self.camera_offset)

    def _read_tabletop(self, table):
        return Tabletop.from_mesh(table)

    def _bind_selected(self):
        rt = self.runtime
        self.contacts = []
        masses = []
        for path in self.object_paths:
            if path not in self.contact_cache:
                view = rt.physics_sim_view.create_rigid_contact_view(rt.scene_root + path, self.filters, 128)
                if view.sensor_count != 1 or view.filter_count != len(self.filters):
                    raise RuntimeError(f"Could not bind hand and table contacts to {path}")
                self.contact_cache[path] = view
            self.contacts.append(self.contact_cache[path])
            masses.append(rt.bodies.assets[path].root_view.get_masses().numpy().item())
        self.weights = np.asarray(masses) * abs(rt.sim.cfg.gravity[2])

    def _poses(self):
        return torch.cat([self.runtime.bodies.pose(p) for p in self.object_paths]).cpu().numpy()

    def _settle_on_table(self):
        """Require actual table support for every object before starting the grasp."""
        rt = self.runtime
        consecutive = 0
        for _ in range(math.ceil(.75 / self.dt)):
            rt.step(render=False)
            poses = self._poses()
            gaps = cube_bottom_height(poses, self.dimensions) - self.tabletop.height
            support = np.array([v.get_normal_contact_force_matrix(self.dt).numpy()[0, -1, 2]
                                for v in self.contacts])
            velocity = torch.cat([rt.bodies.velocity(p) for p in self.object_paths]).cpu().numpy()
            settled = (np.all(np.abs(gaps) < .0005) and
                       np.all(np.abs(support - self.weights) < .2 * self.weights) and
                       np.all(np.linalg.norm(velocity[:, :3], axis=1) < .01))
            consecutive = consecutive + 1 if settled else 0
            if consecutive >= math.ceil(.1 / self.dt):
                print(f"物体已落稳  底面间隙(mm) {np.round(gaps * 1000, 3)}  "
                      f"桌面支持力(N) {np.round(support, 3)}", flush=True)
                return True
        return False

    def _observation(self):
        return {"joint_state": self.adapter.observe().cpu().numpy(),
                self.observation_key: self._poses()}

    def _grasp_sides(self, index, pose):
        return sorted(range(len(self.arms)), key=lambda i: np.linalg.norm(pose[:2] - self.arms[i].origin[:2]))

    def _target_indices(self):
        return self.rng.permutation(len(self.object_paths))

    def _plan(self, index, side, pose):
        joints = self.initial[self.arm_slices[side]][:-1]
        return self.arms[side].grasp_plan(pose[:3], pose[3:], joints, self.dimensions[index])

    def reset(self, env_ids=None, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.runtime.sim is None:
            self._open()
        for attempt in range(1, self.max_layout_attempts + 1):
            self.runtime.reset()
            self.adapter.reset()
            self._select_objects()
            self._bind_selected()
            if not self._randomize():
                reason = "未找到所有物体均可达且互不重叠的布局"
            elif not self._settle_on_table():
                reason = "物体未在桌面原位稳定受力"
            else:
                obs = self._observation()
                self.initial = obs["joint_state"][0].copy()
                self._plan_selected(obs)
                if self.target is not None or not self.require_plan_on_reset:
                    break
                reason = "选中的物体无完整可达的抓取及放置路径"
            print(f"重新采样布局（{attempt}/{self.max_layout_attempts}）：{reason}", flush=True)
        else:
            raise LayoutError(f"连续 {self.max_layout_attempts} 次未能开始回合。最后一次失败原因：{reason}。")
        self.episode += 1
        self.tick = 0
        self.hold = StableHold(self.dt)
        self.wall_start = time.monotonic()
        return obs, {"planned": self.target is not None, "items": list(self.names)}

    def _plan_selected(self, obs):
        self.target = None
        self.phases = []
        for index in self._target_indices():
            pose = obs[self.observation_key][index]
            for side in self._grasp_sides(index, pose):
                arm = self.arms[side]
                path = self._plan(index, side, pose)
                if path is None:
                    continue
                self.target, self.side, self.start_z = index, side, float(pose[2])
                self.phases = self._program(side, path)
                print(f"回合 {self.episode + 1}  {arm.side} → {self.names[index]}  "
                      f"尺寸 {np.round(self.dimensions[index] * 1000).astype(int)} mm  世界坐标 {pose[:3].round(3)}", flush=True)
                return

    def _program(self, side, path):
        # Smooth joint targets with an explicit settle before closing.
        phases = []
        start = self.initial
        grip = self.arms[side].grasp_open_percent
        for name, q, opening, duration in self._keyframes(path, grip):
            end = start.copy()
            end[self.arm_slices[side]] = [*q, opening]
            steps = math.ceil(duration / self.dt)
            for u in np.arange(1, steps + 1) / steps:
                phases.append((name, start + (end - start) * (u * u * (3 - 2 * u))))
            start = end
        return phases

    def _keyframes(self, path, grip):
        approach, grasp, lift = path
        return [
            ("approach", approach, 100, 1.8), ("descend", grasp, 100, .9),
            ("settle", grasp, 100, .30), ("close", grasp, grip, self.close_seconds),
            ("squeeze", grasp, grip, self.squeeze_seconds), ("lift", lift, grip, 1.25),
            ("hold", lift, grip, 12.),
        ]

    def _evaluate(self, phase, obs):
        rise = 0.
        if phase == "hold":
            pose = obs[self.observation_key][self.target]
            rise = float(pose[2]) - self.start_z
            forces = self.contacts[self.target].get_normal_contact_force_matrix(self.dt).numpy()[0]
            pair = [np.linalg.norm(forces[group], axis=1).sum() for group in self.contact_groups[self.side]]
            self.hold.update(pose, rise, pair)
        return self.hold.seconds >= 5., {"rise_m": rise, "stable_s": self.hold.seconds}

    def next_action(self):
        return self.phases[self.tick][1] if self.phases else self.initial

    def step(self, action):
        self.adapter.apply(action)
        rt = self.runtime
        render = rt.sim.has_gui and self.tick % self.render_interval == 0
        rt.step(render=render)
        if render:
            time.sleep(max(0., self.wall_start + (self.tick + 1) * self.dt - time.monotonic()))
        obs = self._observation()
        phase = self.phases[self.tick][0] if self.phases else "ik_failed"
        success, info = self._evaluate(phase, obs)
        if render and self.target is not None:
            arm = self.arms[self.side].side.title()
            target = self.object_paths[self.target].rsplit("/", 1)[-1]
            status = f"Hold {self.hold.seconds:.1f} / 5.0 s" if phase == "hold" else phase.title()
            self.view.status.text = f"#{self.episode}   {arm}   {target}   |   {status}"
        self.tick += 1
        timeout = self.tick >= len(self.phases) and not success
        if success or timeout:
            print(f"回合 {self.episode}  {'成功' if success else '失败'}  {phase}  "
                  f"抬升 {info['rise_m'] * 100:.1f} cm  连续稳定 {info['stable_s']:.2f} s", flush=True)
        return obs, float(success), success, timeout, {"phase": phase, **info}

    def close(self):
        if self.view is not None:
            self.view.close()
        self.runtime.close()


class LemoReachEnv(TabletopReachEnv):
    robot_asset_id = "lemo_bi"
    arm_type = ReachArm
    observation_key = "cube_poses"
    reach_radii = (.48, .67)
    overlay_root = "/World/LEMOReach"

    def _read_tabletop(self, table):
        from pxr import UsdGeom

        rt = self.runtime
        point = rt.sim.stage.GetPrimAtPath(rt.remap("/World/objectpoint"))
        self.marker = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(point).ExtractTranslation())
        return Tabletop.from_mesh(table, self.marker)

    def _randomize(self):
        """Sample a disk about objectpoint, keeping separated, supported candidates in arm range."""
        rt = self.runtime
        positions = []
        for path, size in zip(self.object_paths, self.dimensions, strict=True):
            footprint_radius = np.linalg.norm(size[:2]) / 2
            for _ in range(2000):
                xy = self.marker[:2] + self.rng.uniform(-.40, .40, 2)
                if np.linalg.norm(xy - self.marker[:2]) > .40:
                    continue
                if any(np.linalg.norm(xy - other) < max(.13, footprint_radius + radius + .035)
                       for other, radius in positions):
                    continue
                arm = min(self.arms, key=lambda a: np.linalg.norm(xy - a.origin[:2]))
                toward = xy - arm.origin[:2]
                # Enclose the package footprint for every possible yaw.
                if (self.reach_radii[0] < np.linalg.norm(toward) < self.reach_radii[1] and
                        self.tabletop.contains(xy + SQUARE_CORNERS * footprint_radius).all()):
                    break
            else:
                return False
            positions.append((xy, footprint_radius))
            yaw = np.arctan2(toward[1], toward[0]) + self.rng.uniform(-.16, .16)
            if size[1] < size[0]:
                yaw += np.pi / 2
            quat = Rotation.from_euler("z", yaw).as_quat()
            pose = rt.bodies.pose(path).new_tensor([[*xy, self.tabletop.height + size[2] / 2, *quat]])
            rt.bodies.assets[path].write_root_link_pose_to_sim_index(root_pose=pose)
        return True

    def _select_objects(self):
        from pxr import UsdGeom

        rt = self.runtime
        stage = rt.sim.stage
        self.object_paths = list(rt.bodies.assets)
        sizes = [UsdGeom.Cube(stage.GetPrimAtPath(rt.scene_root + path)).GetSizeAttr().Get() for path in self.object_paths]
        # Mirrored prismatic fingers each travel 48 mm. Allow for the 1 mm CAD
        # pad protrusion on each side even when a cube presents its diagonal.
        stroke = min(abs(opened - closed) for b in self.layout.arms for _, closed, opened in b.gripper)
        if len(self.object_paths) != 3 or max(sizes) * math.sqrt(2) >= 2 * stroke - .0021:
            raise ValueError("Unexpected cube set or cube exceeds LEMO pad clearance")
        self.dimensions = np.repeat(np.asarray(sizes)[:, None], 3, axis=1)
        self.names = [path.rsplit("/", 1)[-1] for path in self.object_paths]
