"""业务物体：物流箱、瓶子、软袋（可变形）、Factory 螺母/螺栓。"""

from __future__ import annotations

from dataclasses import dataclass, replace

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, DeformableObjectCfg, RigidObjectCfg
from isaaclab.sim.schemas.schemas_cfg import MassPropertiesCfg, RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

# 高摩擦，保证侧抓/捏取在物理上可产生静摩擦（避免未接触就靠特权态“吸”走）
_HIGH_FRICTION = sim_utils.RigidBodyMaterialCfg(
    static_friction=1.8,
    dynamic_friction=1.5,
    restitution=0.0,
)
_RIGID = RigidBodyPropertiesCfg(
    solver_position_iteration_count=16,
    solver_velocity_iteration_count=1,
    max_depenetration_velocity=1.0,
    disable_gravity=False,
)
# 纸箱被两侧夹住时，过大的分离速度会把一只手臂弹开，箱子跟着抖。
_BOX_RIGID = RigidBodyPropertiesCfg(
    solver_position_iteration_count=16,
    solver_velocity_iteration_count=4,
    max_depenetration_velocity=0.4,
    disable_gravity=False,
    linear_damping=1.2,
    angular_damping=2.5,
)
# 略增 contact_offset，减轻穿透与接触抖动（对齐 USD/PhysX 调优习惯）
_COLLISION = sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0)

_FACTORY = f"{ISAACLAB_NUCLEUS_DIR}/Factory"
_YCB = f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned_Physics"

# 垫台顶面 ≈0.18m（见 apply_table_workspace）
_STAND_TOP = 0.18
# 004_sugar_box.usd 本地尺寸约 (0.093, 0.176, 0.045)。
# 绕 Y +90° 后：17×5 cm 面贴台（世界 AABB ≈ 0.045×0.176×0.093），竖放。
_SUGAR_STAND_ROT = (0.70710678, 0.0, 0.70710678, 0.0)  # wxyz
_SUGAR_HALF_Z = 0.0465  # 竖放半高
# small_KLT 原点在几何中心，底面约 -0.073（scale z=1）；坐在垫台顶上避免穿模
_KLT_BOTTOM_OFFSET = 0.073
# pick_place：置物篮在远端中线。糖盒按抓取臂分侧，相对桌面中线 y=0 对称。
# +Y 靠左臂，-Y 靠右臂。
PICK_SUGAR_XY_LEFT = (0.32, 0.06)
PICK_SUGAR_XY_RIGHT = (0.32, -0.06)
PICK_BIN_XY = (0.52, 0.0)
PICK_BIN_Z = _STAND_TOP + _KLT_BOTTOM_OFFSET  # ≈0.253，底面贴垫台顶
PICK_PLACE_Z = _STAND_TOP + 0.035 + _SUGAR_HALF_Z  # 箱内竖放中心


@dataclass(frozen=True)
class ObjectSpec:
    """物体几何与任务约束（相对物体中心 / env frame）。"""

    name: str
    size_xyz: tuple[float, float, float]
    mass: float
    init_pos: tuple[float, float, float]
    left_grasp_offset: tuple[float, float, float]
    right_grasp_offset: tuple[float, float, float]
    approach_clearance: float
    lift_height: float
    place_pos: tuple[float, float, float]
    grasp_radius: float


LOGISTICS_BOX_SPEC = ObjectSpec(
    name="logistics_box",
    # juyue/bimanual_box_piper：浅米色块，双侧对捏（抓取点贴侧面中线）
    size_xyz=(0.14, 0.14, 0.12),
    mass=0.22,
    # 垫台中线近端（扩大垫台后仍落在台面上）
    init_pos=(0.32, 0.0, _STAND_TOP + 0.065),
    left_grasp_offset=(0.0, 0.072, 0.0),
    right_grasp_offset=(0.0, -0.072, 0.0),
    approach_clearance=0.055,
    lift_height=0.10,
    place_pos=(0.40, 0.0, _STAND_TOP + 0.065),
    grasp_radius=0.08,
)

# OpenArm 肩高约 0.70 m。12 cm 方箱若仍坐在 0.18 m 垫台上，掌根够不到侧面中线。
# 只抬这个任务的垫台，顶面 0.298 m，箱心 z = 顶面 + 半高 + 2 mm。
OPENARM_BOX_STAND_TOP = 0.298

# 对齐 juyue/bimanual_box_piper 的浅米色方箱，放在垫台中线。
# 垫台中心 x≈0.43（后沿 0.14、前沿 0.72）。腕贴侧面中部，所以箱子中心取 x=0.42。
PIPER_LOGISTICS_BOX_SPEC = ObjectSpec(
    name="logistics_box",
    size_xyz=(0.12, 0.12, 0.12),
    mass=0.22,
    init_pos=(0.42, 0.0, _STAND_TOP + 0.06 + 0.002),
    left_grasp_offset=(0.0, 0.075, 0.0),
    right_grasp_offset=(0.0, -0.075, 0.0),
    approach_clearance=0.06,
    lift_height=0.22,
    place_pos=(0.55, 0.0, _STAND_TOP + 0.06 + 0.002),
    grasp_radius=0.12,
)

# 与 Piper 搬箱同一尺寸的 12 cm 方箱。掌根贴侧面中线，所以箱心取 x=0.32。
OPENARM_LOGISTICS_BOX_SPEC = ObjectSpec(
    name="logistics_box",
    size_xyz=(0.12, 0.12, 0.12),
    mass=0.22,
    init_pos=(0.32, 0.0, OPENARM_BOX_STAND_TOP + 0.06 + 0.002),
    left_grasp_offset=(0.0, 0.080, 0.0),
    right_grasp_offset=(0.0, -0.080, 0.0),
    approach_clearance=0.06,
    lift_height=0.14,
    place_pos=(0.40, 0.0, OPENARM_BOX_STAND_TOP + 0.06 + 0.002),
    grasp_radius=0.12,
)

# juyue pick：黄糖盒顶抓 → 放入放置盒；place ≡ place_bin ≡ termination
SUGAR_BOX_SPEC = ObjectSpec(
    name="ycb_sugar_box",
    # 竖放后世界 AABB：深×宽×高（17×5 面贴台，高约 9.3 cm）
    size_xyz=(0.045, 0.176, 0.093),
    mass=0.15,
    # 几何模板按左臂摆放；右臂用 sugar_box_spec_for_arm("right")
    # 中心 = 垫台顶 + 半高 + 2 mm，底面贴台
    init_pos=(PICK_SUGAR_XY_LEFT[0], PICK_SUGAR_XY_LEFT[1], _STAND_TOP + _SUGAR_HALF_Z + 0.002),
    left_grasp_offset=(0.0, 0.0, 0.035),
    right_grasp_offset=(0.0, 0.0, 0.035),
    approach_clearance=0.08,
    lift_height=0.35,
    # 与 make_place_bin 中心对齐；z 为落入箱内后的糖盒中心
    place_pos=(PICK_BIN_XY[0], PICK_BIN_XY[1], PICK_PLACE_Z),
    grasp_radius=0.09,
)

# Pick：YCB 芥末瓶（可选资产）
BOTTLE_SPEC = ObjectSpec(
    name="mustard_bottle",
    size_xyz=(0.06, 0.06, 0.17),
    mass=0.22,
    init_pos=(0.24, 0.0, _STAND_TOP + 0.10),
    left_grasp_offset=(0.0, 0.09, 0.04),
    right_grasp_offset=(0.0, 0.0, 0.04),
    approach_clearance=0.09,
    lift_height=0.12,
    place_pos=(0.38, 0.12, _STAND_TOP + 0.10),
    grasp_radius=0.08,
)


def sugar_box_spec_for_arm(side: str) -> ObjectSpec:
    """按抓取臂选择糖盒初始位置。左臂 +Y，右臂镜像到 -Y。"""
    if side == "left":
        xy = PICK_SUGAR_XY_LEFT
    elif side == "right":
        xy = PICK_SUGAR_XY_RIGHT
    else:
        raise ValueError(f"pick arm must be 'left' or 'right', got {side!r}")
    z = _STAND_TOP + _SUGAR_HALF_Z + 0.002
    return replace(SUGAR_BOX_SPEC, init_pos=(xy[0], xy[1], z))


PICK_OBJECT_SPEC = SUGAR_BOX_SPEC
SNACK_PACKAGE_SPEC = SUGAR_BOX_SPEC

# 软体：官方 demo 风格可变形盒子（对齐 bin_packing 饼干盒外形，抓取会压扁）
SOFT_BAG_SPEC = ObjectSpec(
    name="deformable_cracker_box",
    size_xyz=(0.07, 0.05, 0.12),
    mass=0.08,
    # 垫台中线近端；OpenArm/Piper scripted 都摆到 x≈0.32
    init_pos=(0.30, 0.0, _STAND_TOP + 0.065),
    # 半宽 2.5 cm：抓点贴外侧面，合爪后可压扁而不是顶一下就弹开。
    left_grasp_offset=(0.0, 0.038, 0.0),
    right_grasp_offset=(0.0, -0.038, 0.0),
    approach_clearance=0.050,
    # 成功阈值 z>0.30；垫台顶约 0.237，抬 0.12 留余量。
    lift_height=0.12,
    place_pos=(0.30, 0.0, _STAND_TOP + 0.16),
    # 指腹贴侧面时到盒心约 4–5 cm。
    grasp_radius=0.08,
)
# 别名
SOFT_BOX_SPEC = SOFT_BAG_SPEC

# 官方 Isaac Factory M16（与 Isaac-Factory-NutThread-Direct-v0 / Franka 同款 USD）
# BoltM16: diameter=0.024, height=0.025, base_height=0.01, thread_pitch=0.002
# NutM16:  diameter=0.024, height=0.01, mass=0.03
_BOLT_SCALE = 1.0
_NUT_SCALE = 1.0
FACTORY_BOLT_USD = f"{_FACTORY}/factory_bolt_m16.usd"
FACTORY_NUT_USD = f"{_FACTORY}/factory_nut_m16.usd"

# OpenArm 右爪自然收敛约 (0.19,-0.05,0.26)；螺栓尖对齐该邻域
BOLT_INIT_POS = (0.20, -0.04, _STAND_TOP + 0.005)
# 这些点是左臂「指尖竖直朝下」那组关节角的正运动学结果。
# 螺母在侧前方，螺栓在它右前方，两处指缝都能落到物体正上方。
NUT_INIT_POS_PIPER = (0.249, 0.078, 0.270)
BOLT_INIT_POS_PIPER = (0.320, 0.139, 0.245)  # 尖端 = root + BOLT_TIP_OFFSET_Z = 0.280
# 立柱只托住螺栓，顶面收到螺栓根部，避免下降时指尖碰到台子
BOLT_PEDESTAL_PIPER = (0.04, 0.04, 0.245 - _STAND_TOP)
# OpenArm 右爪竖直朝下能碰到的两点。与 planning/openarm_nut_arm.py 的 TCP 一致：
# 螺母网格中心 z=0.250（根 = 中心 − NUT_MESH_CENTER_Z），螺栓根使尖端落座高度为 0.285。
NUT_INIT_POS_OPENARM = (0.280, -0.240, 0.2335)
BOLT_INIT_POS_OPENARM = (0.360, -0.160, 0.2285)  # 尖端 = 0.2635
BOLT_PEDESTAL_OPENARM = (0.04, 0.04, 0.2285 - _STAND_TOP)
# factory_nut_m16.usd 的网格不在 articulation 根上：z ∈ [0.010, 0.023]。
# 根在底面下方 10 mm，几何中心在根上方 16.5 mm。按「根即中心、半高 5 mm」摆托台，
# 顶面和真实底面之间会空出 15 mm。
NUT_MESH_Z_MIN = 0.010
NUT_MESH_Z_MAX = 0.023
NUT_MESH_CENTER_Z = 0.5 * (NUT_MESH_Z_MIN + NUT_MESH_Z_MAX)
# 托台顶面贴住螺母底面。边长 20 mm：宽过内孔（半径约 8.1 mm）才能托住环面，
# 又窄于合爪时间距 25 mm，指腹夹对边时碰不到台子。
_NUT_REST_TOP = NUT_INIT_POS_PIPER[2] + NUT_MESH_Z_MIN
NUT_REST_SIZE_PIPER = (0.020, 0.020, _NUT_REST_TOP - _STAND_TOP)
# 顶面贴住螺母底面。宽 18 mm：盖住内孔，又窄于合爪后指腹间距，指尖从两侧过去。
_NUT_REST_TOP_OPENARM = NUT_INIT_POS_OPENARM[2] + NUT_MESH_Z_MIN
NUT_REST_SIZE_OPENARM = (0.018, 0.018, _NUT_REST_TOP_OPENARM - _STAND_TOP)
# 指缝重算在 ±2.5 cm 内仍贴住螺母。抽样落在外侧，见 reset_nut_with_rest。
NUT_RESET_POSE_RANGE = {"x": (-0.025, 0.025), "y": (-0.025, 0.025), "z": (0.0, 0.0)}
BOLT_RADIUS = 0.012 * _BOLT_SCALE
BOLT_HEIGHT = 0.025 * _BOLT_SCALE
BOLT_BASE_HEIGHT = 0.01 * _BOLT_SCALE
BOLT_THREAD_PITCH = 0.002 * _BOLT_SCALE
# 螺栓螺纹顶端（相对 bolt root）= base_height + height
BOLT_TIP_OFFSET_Z = BOLT_BASE_HEIGHT + BOLT_HEIGHT
# Factory 成功：旋入约 1.5 牙（factory_utils.get_target_held_base_pose）
NUT_THREAD_SUCCESS_PITCHES = 1.5
NUT_THREAD_SUCCESS_XY = 0.004  # Factory 成功 XY 阈值约 2.5mm，演示略放宽

NUT_SPEC = ObjectSpec(
    name="factory_nut_m16",
    size_xyz=(0.024 * _NUT_SCALE, 0.024 * _NUT_SCALE, 0.01 * _NUT_SCALE),
    mass=0.03,
    # 初始在螺栓尖上方；脚本按 Factory held_asset 装入右爪
    init_pos=(BOLT_INIT_POS[0], BOLT_INIT_POS[1], BOLT_INIT_POS[2] + BOLT_TIP_OFFSET_Z + 0.02),
    left_grasp_offset=(-0.02, 0.10, 0.04),
    right_grasp_offset=(0.0, 0.0, 0.0),
    approach_clearance=0.05,
    lift_height=0.015,
    place_pos=(
        BOLT_INIT_POS[0],
        BOLT_INIT_POS[1],
        BOLT_INIT_POS[2] + BOLT_TIP_OFFSET_Z - NUT_THREAD_SUCCESS_PITCHES * BOLT_THREAD_PITCH,
    ),
    grasp_radius=0.035,
)


def make_logistics_box(
    prim_path: str = "{ENV_REGEX_NS}/Object",
    spec: ObjectSpec = LOGISTICS_BOX_SPEC,
) -> RigidObjectCfg:
    """juyue 搬箱风格浅米色纸箱（刚体，侧抓）。"""
    sx, sy, sz = spec.size_xyz
    return RigidObjectCfg(
        prim_path=prim_path,
        init_state=RigidObjectCfg.InitialStateCfg(pos=list(spec.init_pos), rot=[1, 0, 0, 0]),
        spawn=sim_utils.CuboidCfg(
            size=(sx, sy, sz),
            rigid_props=_BOX_RIGID,
            mass_props=MassPropertiesCfg(mass=spec.mass),
            collision_props=_COLLISION,
            physics_material=_HIGH_FRICTION,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.93, 0.88, 0.70), roughness=0.50),
        ),
    )


def make_sugar_box(
    prim_path: str = "{ENV_REGEX_NS}/Object",
    spec: ObjectSpec | None = None,
    *,
    side: str | None = None,
) -> RigidObjectCfg:
    """YCB 官方方糖盒：17×5 cm 面贴垫台竖放（与 bin_packing OBJECT_A 同源）。

    side 为抓取臂 ``left`` / ``right`` 时，按该侧配置摆放糖盒。
    """
    if side is not None:
        spec = sugar_box_spec_for_arm(side)
    elif spec is None:
        spec = SUGAR_BOX_SPEC
    return RigidObjectCfg(
        prim_path=prim_path,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=list(spec.init_pos),
            rot=list(_SUGAR_STAND_ROT),
        ),
        spawn=UsdFileCfg(
            usd_path=f"{_YCB}/004_sugar_box.usd",
            scale=(1.0, 1.0, 1.0),
            rigid_props=_RIGID,
            mass_props=MassPropertiesCfg(mass=spec.mass),
            collision_props=_COLLISION,
        ),
    )


def make_place_bin(
    prim_path: str = "{ENV_REGEX_NS}/PlaceBin",
    *,
    pos: tuple[float, float, float] | None = None,
) -> RigidObjectCfg:
    """放置目标：官方小料箱（KLT），底面坐在垫台顶上（不穿模）。"""
    # KLT 原点在中心，底≈-0.073；半宽约 0.12，整箱落在垫台中线远端。
    bin_pos = pos if pos is not None else (PICK_BIN_XY[0], PICK_BIN_XY[1], PICK_BIN_Z)
    return RigidObjectCfg(
        prim_path=prim_path,
        init_state=RigidObjectCfg.InitialStateCfg(pos=list(bin_pos), rot=[1, 0, 0, 0]),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/KLT_Bin/small_KLT.usd",
            scale=(1.2, 1.2, 1.0),
            rigid_props=RigidBodyPropertiesCfg(
                disable_gravity=True,
                kinematic_enabled=True,
                max_depenetration_velocity=1.0,
            ),
            mass_props=MassPropertiesCfg(mass=0.4),
            collision_props=_COLLISION,
        ),
    )


def make_bottle(
    prim_path: str = "{ENV_REGEX_NS}/Object",
    spec: ObjectSpec = BOTTLE_SPEC,
) -> RigidObjectCfg:
    """YCB 芥末瓶（官方瓶子资产，带碰撞）。"""
    return RigidObjectCfg(
        prim_path=prim_path,
        init_state=RigidObjectCfg.InitialStateCfg(pos=list(spec.init_pos), rot=[1, 0, 0, 0]),
        spawn=UsdFileCfg(
            usd_path=f"{_YCB}/006_mustard_bottle.usd",
            scale=(0.9, 0.9, 0.9),
            rigid_props=_RIGID,
            mass_props=MassPropertiesCfg(mass=spec.mass),
            collision_props=_COLLISION,
        ),
    )


make_snack_package = make_sugar_box
make_pick_object = make_sugar_box


def make_soft_bag(
    prim_path: str = "{ENV_REGEX_NS}/Object",
    spec: ObjectSpec = SOFT_BAG_SPEC,
) -> DeformableObjectCfg:
    """可变形盒子：外形对齐 bin_packing 饼干盒。

    仅软袋可变形；与指爪/桌面的接触按刚体摩擦+接触求解。模量与 contact
    取折中：可见压扁，但避免指腹整段埋进网格。
    """
    sx, sy, sz = spec.size_xyz
    return DeformableObjectCfg(
        prim_path=prim_path,
        init_state=DeformableObjectCfg.InitialStateCfg(pos=spec.init_pos, rot=(1, 0, 0, 0)),
        spawn=sim_utils.MeshCuboidCfg(
            size=(sx, sy, sz),
            deformable_props=sim_utils.DeformableBodyPropertiesCfg(
                rest_offset=0.0,
                # 略增接触缓冲，指腹压入时更柔顺，减少「顶一下就弹开」。
                contact_offset=0.005,
                simulation_hexahedral_resolution=14,
                solver_position_iteration_count=20,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.35, 0.12), roughness=0.45),
            physics_material=sim_utils.DeformableBodyMaterialCfg(
                # 介于过软穿模与过硬弹开之间：可见压扁并保持贴合。
                youngs_modulus=9.0e3,
                poissons_ratio=0.42,
                dynamic_friction=2.6,
                elasticity_damping=0.025,
            ),
        ),
    )


make_soft_box = make_soft_bag
make_soft_bag_rigid = make_soft_bag


def make_nut_rest(
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    prim_path: str = "{ENV_REGEX_NS}/NutRest",
) -> RigidObjectCfg:
    """托螺母的小台。做成运动学刚体，复位时才能和螺母一起平移。"""
    return RigidObjectCfg(
        prim_path=prim_path,
        init_state=RigidObjectCfg.InitialStateCfg(pos=list(pos), rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=size,
            rigid_props=RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
                max_depenetration_velocity=0.2,
            ),
            mass_props=MassPropertiesCfg(mass=0.2),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.88, 0.88, 0.86), roughness=0.5),
        ),
    )


def make_nut_target(
    prim_path: str = "{ENV_REGEX_NS}/Object",
    spec: ObjectSpec = NUT_SPEC,
) -> ArticulationCfg:
    """官方 Factory M16 螺母 Articulation（与 Franka held_asset 同配置）。"""
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=UsdFileCfg(
            usd_path=FACTORY_NUT_USD,
            activate_contact_sensors=True,
            rigid_props=RigidBodyPropertiesCfg(
                disable_gravity=True,
                # 分离速度 5 m/s 时，指腹和螺纹的穿模会在一帧里把螺母弹出指缝。
                max_depenetration_velocity=0.05,
                linear_damping=5.0,
                angular_damping=5.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=3666.0,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=1,
                max_contact_impulse=1e32,
            ),
            mass_props=MassPropertiesCfg(mass=spec.mass),
            # 接触偏移太大时，指腹还没碰到对边就会被当成穿透。
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.0005, rest_offset=0.0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=list(spec.init_pos),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={},
            joint_vel={},
        ),
        actuators={},
    )


def make_bolt_fixture(
    prim_path: str = "{ENV_REGEX_NS}/Bolt",
) -> ArticulationCfg:
    """官方 Factory M16 螺栓 Articulation（与 Franka fixed_asset 同配置）。"""
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=UsdFileCfg(
            usd_path=FACTORY_BOLT_USD,
            activate_contact_sensors=True,
            rigid_props=RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=0.2,
                linear_damping=1.0,
                angular_damping=1.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=3666.0,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=1,
                max_contact_impulse=1e32,
            ),
            mass_props=MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=list(BOLT_INIT_POS),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={},
            joint_vel={},
        ),
        actuators={},
    )


def make_bolt_head(
    prim_path: str = "{ENV_REGEX_NS}/BoltHead",
) -> None:
    """官方 Factory 螺栓已含六角头，不再单独生成 bolt_head。"""
    return None


make_logistics_box_cuboid_fallback = make_logistics_box
make_snack_bag_rigid_fallback = make_sugar_box
LOGISTICS_BOX_CFG = make_logistics_box()
SNACK_BAG_CFG = make_sugar_box()
NUT_TARGET_CFG = make_nut_target()
