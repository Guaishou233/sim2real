"""本地 Galaxea LEMO 双臂资产，物理和驱动参数沿用 USD。"""

from __future__ import annotations

from simulation_rl_infra.paths import assets_dir

from .types import RobotAssetConfig


def bimanual_config() -> RobotAssetConfig:
    path = assets_dir() / "robots/galaxea/lemo_description/usd/LEMO.usd"
    joints = {side: [f"{prefix}_arm_joint{i}" for i in range(1, 7)]
              for side, prefix in (("left", "L"), ("right", "R"))}
    grippers = {side: f"{prefix}_gripper_finger_left_joint"
                for side, prefix in (("left", "L"), ("right", "R"))}
    defaults = {}
    paths = {}
    for prefix in ("L", "R"):
        defaults.update({f"{prefix}_arm_joint{i}": value
                         for i, value in enumerate((0.0, 0.55, -0.70, 0.0, 0.45, 0.0), 1)})
        defaults[f"{prefix}_gripper_finger_left_joint"] = 0.03
        # 保留源资产中的 rIght 拼写。被动手指由 USD mimic 约束驱动。
        defaults[f"{prefix}_gripper_finger_rIght_joint"] = -0.03
        body = f"{prefix}_arm_link6"
        paths[body] = "/".join(["Geometry", "base_link", f"{prefix}_arm_base_link"]
                               + [f"{prefix}_arm_link{i}" for i in range(1, 7)])
    paths["base"] = "Geometry/base_link"
    cameras = {
        "head": {
            # 光心为用户提供的 base_link 局部坐标，Y 的浮点残差归零。
            # ROS 光轴朝局部 +X 方向俯视 42°，图像右向为机身 -Y。
            "body": "base", "position": [0.05020383706470044, 0.0, 0.5479948201283344],
            "rotation_xyzw": [-0.64597419, 0.64597419, -0.28760624, 0.28760624], "convention": "ros",
            "projection": "opencv_fisheye", "native_width": 1920, "native_height": 1200,
            "render_width": 640, "render_height": 400,
            # 保留 AnyCalib 估计的主点、畸变和 fx/fy 比例，等比调焦距以获得约 172° 水平视场。
            "fx": 572.4150639576691, "fy": 573.7370497361078,
            "cx": 959.8797607421875, "cy": 601.7362670898438,
            "distortion": [0.053423017263412476, -0.0005953656509518623, 0.0, 0.0],
            "max_fov_deg": 180.0,
        },
        # 腕相机跟随 link6，光轴沿局部 +X（手指方向）。局部 Z=55 mm，距外壳顶面约 21 mm。
        # 资料确认其为鱼眼但没有内参；
        # 这里保留可替换的广角近似，不把头相机的估计内参误当成腕相机标定。
        "left_wrist": {
            "body": "ee", "asset_side": "left", "position": [0.055, 0.0, 0.055],
            "rotation_xyzw": [0.0, 0.70710678, 0.0, 0.70710678], "convention": "ros",
            "projection": "opencv_fisheye", "native_width": 640, "native_height": 400,
            "render_width": 640, "render_height": 400,
            # 无出厂内参时采用等距 180 度鱼眼近似；D=0 表示不冒充已标定畸变系数。
            "fx": 203.718, "fy": 190.986, "cx": 320.0, "cy": 200.0,
            "distortion": [0.0, 0.0, 0.0, 0.0], "max_fov_deg": 180.0,
        },
        "right_wrist": {
            "body": "ee", "asset_side": "right", "position": [0.055, 0.0, 0.055],
            "rotation_xyzw": [0.0, 0.70710678, 0.0, 0.70710678], "convention": "ros",
            "projection": "opencv_fisheye", "native_width": 640, "native_height": 400,
            "render_width": 640, "render_height": 400,
            "fx": 203.718, "fy": 190.986, "cx": 320.0, "cy": 200.0,
            "distortion": [0.0, 0.0, 0.0, 0.0], "max_fov_deg": 180.0,
        },
    }
    return RobotAssetConfig(
        robot_asset_id="lemo_bi", family="lemo", brand="galaxea", modality="bimanual",
        urdf_or_usd_path=str(path),
        arm_joint_expr=["L_arm_joint[1-6]", "R_arm_joint[1-6]"],
        gripper_joint_expr=list(grippers.values()),
        left_arm_joints=joints["left"], right_arm_joints=joints["right"],
        left_gripper_expr=[grippers["left"]], right_gripper_expr=[grippers["right"]],
        gripper_open={name: 0.048 for name in grippers.values()},
        gripper_close={name: 0.0 for name in grippers.values()},
        ee_body_name="L_arm_link6", ee_tcp_name="L_arm_link6",
        left_ee_body_name="L_arm_link6", right_ee_body_name="R_arm_link6",
        default_joint_pose=defaults, body_prim_paths=paths, camera_calibrations=cameras,
        # 这些 CAD 配合件跨过了一个关节，PhysX 的直接父子过滤覆盖不到。
        # GPU 接触检查确认其在正常姿态持续自相交；左右臂之间始终保留碰撞。
        self_collision_filtered_pairs=[
            (f"{prefix}_{first}", f"{prefix}_{second}")
            for prefix in ("L", "R")
            for first, second in (
                ("arm_base_link", "arm_link2"),
                ("arm_link3", "arm_link5"),
                ("arm_link4", "arm_link6"),
                ("gripper_finger_left_link", "gripper_finger_rIght_link"),
            )
        ],
        # 当前多物理 USD 的快速 PhysX 复制会使后续环境关节失稳；逐环境解析已通过对照。
        physx_replication_compatible=False,
        arm_mount_joint_paths={side: f"Physics/{prefix}_arm_mount_joint"
                               for side, prefix in (("left", "L"), ("right", "R"))},
        notes="双臂各 6 个关节；仅给夹爪主动手指下目标，被动手指保留 USD mimic。",
    )


def bimanual_articulation_cfg(*, high_pd: bool = False):
    """执行器增益与限值从 USD 读取，不覆盖质量、碰撞或 mimic 约束。"""
    del high_pd
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    asset = bimanual_config()
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(usd_path=asset.urdf_or_usd_path),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=asset.default_joint_pose),
        actuators={
            "arms": ImplicitActuatorCfg(joint_names_expr=asset.arm_joint_expr, stiffness=None, damping=None),
            "grippers": ImplicitActuatorCfg(joint_names_expr=asset.gripper_joint_expr, stiffness=None, damping=None),
        },
        soft_joint_pos_limit_factor=1.0,
    )
