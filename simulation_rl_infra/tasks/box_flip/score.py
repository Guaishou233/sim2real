"""传送带快递盒的翻面判定。不启动仿真。

任务物品从 USD 标记的包裹子树或已有的 longbox 子树读取。
翻成侧面或扣过来之后，盒体 +Z 在世界 Z 上的分量会降到 0.5 以下。
"""

from __future__ import annotations

from dataclasses import dataclass


def scene_box_paths(scene_root: str, usd_path: str | None = None) -> tuple[str, ...]:
    """把 USD 里的盒子路径映射到 Isaac Lab 重建后的场景根。

    默认 prim ``/World`` 被引用到 ``{ENV_REGEX_NS}/ConveyorBelt`` 之后，
    ``/World/longbox_a10`` 实际位于 ``<scene_root>/longbox_a10``。
    识别 simrl:taskParcel 标记或 longbox 名称下的动态刚体和形变体。
    ``scene_root=""`` 返回带前导斜杠的相对路径，供多个环境复用同一份名册。
    """
    from pxr import Usd
    from simulation_rl_infra.envs.scene.read import dynamic_body_prims, resolve_scene_usd

    if usd_path is None:
        from simulation_rl_infra.envs.scene.catalog import resolve_task_scene, scene_for_backend

        spec = resolve_task_scene("box_flip")
        usd_path = scene_for_backend(spec, spec.physics.backend).usd_path
    source = str(resolve_scene_usd(usd_path))
    stage = Usd.Stage.Open(source)
    root = stage.GetDefaultPrim()
    if not root:
        raise ValueError(f"快递盒场景缺少 defaultPrim: {source}")
    paths = []
    for prim in dynamic_body_prims(root, include_deformables=True):
        if prim.GetRelationship("simrl:parcelOwner"):
            continue
        owner = prim
        while owner and owner != root:
            name = owner.GetName()
            if owner.GetAttribute("simrl:taskParcel").Get() or name == "longbox" or name.startswith("longbox_"):
                relative = prim.GetPath().MakeRelativePath(root.GetPath())
                paths.append(f"{scene_root.rstrip('/')}/{relative}")
                break
            owner = owner.GetParent()
    if not paths:
        raise ValueError(
            f"场景 {source} 的 {root.GetPath()} 下没有可用的 longbox 快递盒动态刚体或形变体；"
            "请检查盒子命名、刚体或形变体 API 及其启用状态"
        )
    return tuple(sorted(paths))


# 盒体 +Z 的世界 Z 分量低于这个值，算已经离开朝上的那一面。
UPRIGHT_Z = 0.5
# 箱心掉到传送带以下。开局箱心大约在 0.84 m。
FALLEN_Z = 0.45
SUCCESS_BONUS = 1.0
FALL_PENALTY = 1.0


@dataclass(frozen=True)
class BoxPose:
    path: str
    position: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]


@dataclass(frozen=True)
class FlipOutcome:
    reward: float
    up_z: tuple[float, ...]
    flipped: tuple[bool, ...]
    fallen: bool
    success: bool


def body_up_z(quat_wxyz: tuple[float, float, float, float]) -> float:
    """盒体 +Z 轴在世界 Z 方向上的分量。朝上为 1，扣过来为 -1。"""
    w, x, y, z = quat_wxyz
    return (w * w) - (x * x) - (y * y) + (z * z)


def body_up_axis(quat_wxyz: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """盒体 +Z 轴在世界系里的方向。"""
    w, x, y, z = quat_wxyz
    return (
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    )


def pose_from_xyzw(path: str, row) -> BoxPose:
    """PhysX 刚体变换：平移 xyz，四元数 xyzw。"""
    values = [float(item) for item in row]
    if len(values) != 7:
        raise ValueError(f"{path} 的刚体变换应为 7 个数，收到 {len(values)}")
    x, y, z, qx, qy, qz, qw = values
    return BoxPose(path, (x, y, z), (qw, qx, qy, qz))


def score_boxes(previous_up: tuple[float, ...], poses: tuple[BoxPose, ...] | list[BoxPose]) -> FlipOutcome:
    """相对上一帧的朝向变化给奖励。所有箱子都离开朝上面，且没有掉下去，算成功。"""
    if len(previous_up) != len(poses):
        raise ValueError(f"朝向记录有 {len(previous_up)} 只箱子，当前位姿有 {len(poses)} 只")
    up_z = tuple(body_up_z(pose.quat_wxyz) for pose in poses)
    reward = 0.0
    flipped: list[bool] = []
    for previous, current in zip(previous_up, up_z):
        reward += float(previous) - float(current)
        done = current < UPRIGHT_Z
        flipped.append(done)
        if done and previous >= UPRIGHT_Z:
            reward += SUCCESS_BONUS
    fallen = any(pose.position[2] < FALLEN_Z for pose in poses)
    if fallen:
        reward -= FALL_PENALTY
    flags = tuple(flipped)
    return FlipOutcome(
        reward=reward,
        up_z=up_z,
        flipped=flags,
        fallen=fallen,
        success=all(flags) and not fallen,
    )


def observation_vector(poses: tuple[BoxPose, ...] | list[BoxPose]) -> tuple[float, ...]:
    """当前还没翻过去的第一只箱子：位置 3 维、盒体朝上轴 3 维、朝上分量 1 维。"""
    if not poses:
        raise ValueError("没有快递盒位姿")
    ups = [body_up_z(pose.quat_wxyz) for pose in poses]
    index = len(poses) - 1
    for candidate, up in enumerate(ups):
        if up >= UPRIGHT_Z:
            index = candidate
            break
    pose = poses[index]
    axis = body_up_axis(pose.quat_wxyz)
    return (*pose.position, *axis, ups[index])


def upright_z_xyzw(quat):
    x, y, z, w = quat.unbind(-1)
    return w.square() - x.square() - y.square() + z.square()


def box_observations(poses):
    """Select the first upright box, falling back to the last, in each environment."""
    import torch

    up = upright_z_xyzw(poses[..., 3:])
    upright = up >= UPRIGHT_Z
    index = torch.where(upright.any(1), upright.long().argmax(1), poses.shape[1] - 1)
    env = torch.arange(poses.shape[0], device=poses.device)
    chosen = poses[env, index]
    x, y, z, w = chosen[:, 3:].unbind(-1)
    axis = torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x.square() + y.square())), dim=1)
    return torch.cat((chosen[:, :3], axis, up[env, index, None]), dim=1)
