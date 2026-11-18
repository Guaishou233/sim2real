"""带资产碰撞过滤和双臂安装元数据的标准 USD spawner 配置。"""

from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass

from .robot_mounts import spawn_mounted_robot


@configclass
class MountedRobotUsdCfg(UsdFileCfg):
    func = spawn_mounted_robot
    self_collision_filtered_pairs: tuple[tuple[str, str], ...] = ()
    filter_pairs_on_bodies: bool = False
    arm_spacing: float | None = None
    arm_mount_joint_paths: tuple[str, ...] = ()
