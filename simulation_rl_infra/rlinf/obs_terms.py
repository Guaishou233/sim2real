"""RLinf 观测项。只在 Isaac 进程里调用，导入仿真依赖放在函数内部。"""

from __future__ import annotations


def _body_index(robot, name_substr: str) -> int:
    ids = [i for i, name in enumerate(robot.body_names) if name_substr in name]
    if not ids:
        raise ValueError(f"Body containing {name_substr!r} not found in {robot.body_names}")
    return ids[0]


def camera_rgb(env, sensor_name: str):
    image = env.scene[sensor_name].data.output["rgb"]
    return image[..., :3]


def eef_pos(env, body_name: str):
    from isaaclab.utils.math import subtract_frame_transforms

    robot = env.scene["robot"]
    index = _body_index(robot, body_name)
    from simulation_rl_infra.sim_tensors import as_torch

    pos_b, _ = subtract_frame_transforms(
        as_torch(robot.data.root_pos_w),
        as_torch(robot.data.root_quat_w),
        as_torch(robot.data.body_pos_w)[:, index],
    )
    return pos_b


def eef_quat(env, body_name: str):
    """主臂末端相对机器人根坐标系的四元数，xyzw。"""
    from isaaclab.utils.math import subtract_frame_transforms

    robot = env.scene["robot"]
    index = _body_index(robot, body_name)
    from simulation_rl_infra.sim_tensors import as_torch

    _, quat_b = subtract_frame_transforms(
        as_torch(robot.data.root_pos_w),
        as_torch(robot.data.root_quat_w),
        as_torch(robot.data.body_pos_w)[:, index],
        as_torch(robot.data.body_quat_w)[:, index],
    )
    return quat_b


def gripper_width(env, joint_names: list[str]):
    from simulation_rl_infra.tasks.mdp.joints import match_joint_ids

    robot = env.scene["robot"]
    ids = match_joint_ids(list(robot.joint_names), list(joint_names))
    grip = robot.data.joint_pos[:, ids]
    return grip.mean(dim=-1, keepdim=True)
