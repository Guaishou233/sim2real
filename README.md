# simulation_rl_infra

基于 Isaac Lab / Isaac Sim 和 RLinf 的机器人仿真与强化学习工程。支持 **传送带翻快递盒（`box_flip`）** 的遥操、脚本播放与 Online PPO，以及 **单臂 Piper 桌面抓放（`pick_place`）** 的随机盒子开环抓放、双视角数据采集和动作回放。桌面可达域演示默认使用 **ATOM 三指抓放药盒与四视角采集**，也支持 LEMO 方块任务。各任务读取各自的 USD 场景，共用关节目标接口。

本 README 是项目介绍与使用说明的统一入口。内容按当前源码整理；接口接通、仿真执行和策略学会翻箱是不同的验证目标。

## 传送带翻箱的当前实现

| 项目 | 当前行为 |
| --- | --- |
| 场景 | 冻结 AZ1 模型评测默认用 [VideoLabAZ1.usda](assets/Sences/VideoLabAZ1.usda)。遥操、常规策略脚本和 RL 沿用 [ConveyorBelt.usd](assets/Sences/ConveyorBelt.usd) 系列场景。机器人在运行时挂载 |
| 默认机器人 | `lemo_bi`，一个双臂实例，左右臂座中心距当前配置为 `0.5 m` |
| 机器人生成点 | 机器人继承 USD 中 `/World/robopoint` 的位姿。仓库偏航为 130°，VideoLab 直接继承手摆的 `/World/robotpoint` 的位置和朝向 |
| 任务物体 | 每份环境在 USD 的 `/World/Object_point` 放一件物品。可选三种尺寸的纸箱、白色或绿色软袋，默认是 18 × 10 × 12 cm 的 50 g 纸箱 |
| 动作 | 默认 14 维绝对关节目标，关节单位为度、夹爪开度为 0–100 |
| 遥操 | 默认键盘控制仿真；显式启用真机模式后按机型选择主臂工作站，也支持本地 ROS 2 反馈 |
| 强化学习 | RLinf Online PPO：MLP 箱体状态策略、Speed-RLT 视觉修正策略 |
| 多环境 | 整份 USD 克隆与按环境复位；MLP 启动脚本目前仍强制单环境 |
| 数据 | JSON 动作轨迹与回合元数据；完整视觉训练数据采集尚未接通 |

Gym ID 保留为 `SimRL-Infra-BoxFlip-Piper-v0`。配置文件和 Gym ID 中的 `Piper` 是兼容名称，实际机型由 `robot.asset_id` 决定。

## 安装与运行环境

以下命令在仓库根目录执行。安装脚本默认准备 Python 3.12 环境 `~/.venvs/lab3`、Isaac Lab `v3.0.0`、Isaac Sim 6.2 及 RLinf 等依赖，首次安装需要网络和足够的磁盘空间。

```bash
./scripts/setup_lab3.sh

source ~/.venvs/lab3/bin/activate
source scripts/env_paths.sh
export OMNI_KIT_ACCEPT_EULA=yes
```

已有 Isaac Lab 源码时可指定 `ISAACLAB_PATH=/path/to/IsaacLab`。已有完整运行环境、只需安装本项目时使用 `./scripts/install.sh`。

| 环境变量 | 用途 |
| --- | --- |
| `SIMRL_ROOT` | 仓库根目录，由环境脚本自动设置 |
| `ISAACLAB_PATH` | Isaac Lab 源码目录；未设置时探测本仓 `third_party/IsaacLab` 和相邻目录 |
| `LAB3_VENV` | 安装环境目录，默认 `~/.venvs/lab3` |
| `SIMRL_PYTHON` | 交互与检查脚本使用的 Python；优先显式指定或已激活的虚拟环境 |
| `ISAACLAB_PYTHON` | 显式选择 RL 训练解释器 |
| `RLINF_DIR` | RLinf 源码位置；可使用 `third_party/RLinf` 或相邻检出 |

默认后端为 PhysX GPU，也可按任务配置选择 Newton/Kamino。可视化需要可访问的图形桌面和正确的 `DISPLAY`。真实遥操还需要匹配的 ROS 2 Python 环境，以及所选工作站的 SSH / ROS / CAN 接入条件。

直接运行仿真 Python 脚本时使用 Isaac Lab 3 的完整参数名。用 `--device cuda:0` 指定启动设备，用 `--viz kit` 打开 Kit 视口，用 `--viz none` 显式关闭视口。相机由入口按任务需要启用。未知参数和已弃用的参数值会在启动仿真前报错。

### cuRobo 运动规划库

在已有的 Python 3.12 / PyTorch CUDA 13.0 环境中安装：

```bash
./scripts/setup_curobo.sh
source scripts/lab3_env.sh
"$SIMRL_PYTHON" scripts/check_curobo.py

# 同时启动无窗口 Isaac Sim，并验证 Isaac Lab 的 CuroboPlanner 导入
OMNI_KIT_ACCEPT_EULA=yes "$SIMRL_PYTHON" scripts/check_curobo.py --isaacsim
```

安装采用本机 Isaac Lab `v3.0.0` 的 `docker/Dockerfile.curobo` 所锁定的提交 `ebb71702f3f70e767f40fd8e050674af0288abe8`（cuRobo v1 API），源码位于 `third_party/curobo`。当前 Isaac Lab Mimic 使用 `curobo.wrap.reacher.motion_gen.MotionGen`；cuRobo 最新主分支的 v2 API 不能直接替换这一接口。安装脚本保留环境中已有包的版本，在该虚拟环境内补充 CUDA 13.0 编译工具，按当前 GPU 编译扩展，并把一处 `wp.torch.device_from_torch` 调用更新为 Warp 1.17 支持的 `wp.device_from_torch`。因此版本字符串带有 `+dirty`。不需要切换系统 CUDA 或修改 `.bashrc`。

自检使用 cuRobo 自带 Franka 模型，检查五个 CUDA 扩展、网格碰撞、逆运动学，以及启用 CUDA Graph 的末端位姿和关节空间规划；`--output PATH` 可保存 JSON 结果。这是库与环境兼容性验证。桌面演示分别从 ATOM 的 USD 关节链和 LEMO 的 URDF 建立 cuRobo 模型，用正运动学生成可达域，用逆运动学求抓取姿态，通过 `robots/action_adapter.py` 下发关节目标。

### ATOM 随机药盒抓放与数据采集

ATOM 使用 [V1 不锈钢桌](assets/Sences/TableV1.usd)。单独打开模型时，地面为 Z=0，桌面长 1.30 m、宽 0.40 m、厚 0.02 m，顶高 0.897474 m。迁移时请一并保留同目录下的 `materials/table_v1/`，桌面材质使用 Isaac Sim 自带的 `OmniPBR_ClearCoat.mdl`。

[ATOM 场景](assets/Sences/AtomMedicineTable.usda) 禁用继承的旧桌，沿世界 X 轴摆放新桌，桌面中心为 (−0.073, 0.510, 0.127974) m。桌面投影、采样和支持力检测共用隐藏碰撞体 `/World/TableV1/Task/Table/Top`，`PhotoTop` 只负责显示。[任务配置](simulation_rl_infra/rlinf/configs/env/atom_medicine.yaml) 沿用地面上的底盘安装点。机器人从 [initial_pose.json](assets/robots/atom/initial_pose.json) 的 `joints_rad` 逐名加载 44 个 URDF 关节的初值，包含躯干、头部、双臂、双手及从动关节。手指增益已合入给定角度，无需二次缩放。保留无名指和小指 1.6 rad 的折叠位。头部俯仰外壳和躯干的凸包在该姿态下重叠约 10.2 mm，过滤这一对颈部内部碰撞，保留外部接触和其余自碰撞检查。躯干和头部与双臂共用重力补偿。首帧记录落稳后的实测值和目标值。

[ATOM 桌面模型](assets/robots/atom/atom_tabletop.usda) 默认叠加 [SDG V1 外观层](assets/robots/atom/atom_appearance.usdc)。机身为石墨灰，面罩为黑色，银色手部带深色橡胶指垫，轮缘为橙色。该层只绑定可见网格的材质并划分面片，保留原始几何、碰撞体、关节和相机。复制模型时请一同保留这两个文件和 `atom_robot.usd`。渲染和采集无需访问参考工程。

仅更新外观时，令 `SDG_ROOT` 指向参考工程内的 `med_box_pick_place_sdg` 目录，在项目 Python 环境中运行以下命令。生成脚本调用该工程的 `scene/robot_appearance.py`，读取 `local_preview/configs/robot_appearance.json`，并对照参考报告检查各连杆的材质和面数。

```bash
python scripts/prepare_atom_appearance.py "$SDG_ROOT" \
  --report "$SDG_ROOT/local_preview/results/attempts/verify_000003/robot_appearance_report.json"
```

手的复位姿态与抓取宽药盒时所需的最大开度不同。动作仍为每臂 7 个关节角和 1 个手开度。ATOM 的开度曲线在 68% 以下沿用原来的线性夹持段，从 68% 至 100% 经过给定的复位手型再到张开位。动作接口和碰撞检查使用相同插值，`episode.json` 的 `action_layout.arms` 保存每只手的 `gripper_via`、`gripper_via_start` 和两端关节角。复位开度为四个电机关节归一化开度的均值。

每回合从 32 款包装中抽取 3 款，在双臂桌面投影内随机取位和朝向，按整盒尺寸检查桌沿、盒间净距和抓取逆解。三盒落稳后抽取目标药盒。白色收纳盒从最终放置手的可达网格中选位，整个箱底落在桌面内，并与三只药盒留有间隙。内口约 22.8 × 22.8 cm，箱沿高出箱底 2.4 cm。只有持盒搬运、入箱、松手和撤手路径通过检查才采用这个位置。布局无解时重新采样，最多尝试 12 次。[药品索引](assets/objects/medicines/index.csv) · [场景 USD](assets/Sences/AtomMedicineTable.usda)

默认由左手完成入箱。脚本按以下顺序检查可行路线，指定右手时两手角色互换。[动作规划](simulation_rl_infra/tasks/atom_transfer.py)

| 路线 | 选择与执行条件 |
| --- | --- |
| 直接入箱 `direct` | 放置手能从原位抓稳药盒，并持盒越过箱沿。 |
| 空中交接 `handoff` | 供手抓药盒一端并抬稳后，将药盒移向交接点。接手同时张开三指，从另一端靠近，在药盒侧上方等候。供手独立持稳、接手到位后，按药盒实测位姿修正最后一段接近轨迹，接手再闭指。双手同时抓稳后供手松手退开。确认接手独立持稳后，空手归位，持盒手同时向白盒搬运。 |
| 桌面中转 `stage` | 供手将药盒送往两臂都能到达的中转点，空接手同时张开并靠近，在侧方等候。供手放盒、松开并退让。桌面承重、药盒静稳且两手留出抓取空间后，接手按实测落姿抓盒入箱，空供手同时回到初始姿态。中转点会避开其他药盒和白盒；空中交接临时不可行时，也会从双手的实测位置重新规划中转。 |

交接前后都沿双臂轨迹检查臂间净距和空手与移动药盒之间的净距。接手到达等候姿态时，七个实测关节角与目标的偏差须分别在 2° 以内，手开度偏差在 5 个百分点以内，同时供手独立持盒至少 0.10 秒。预先靠近或校正位置时，若接手提前碰到药盒，回合会记录失败。桌面中转要求两段动作均可同步，直线靠近会挡住供手时，可尝试在接手一侧等候；没有可行路线就换候选点。供手松开并退让后，接手须等到桌面承重、盒子低速稳定、双手脱离且留有净距连续满足 0.25 秒，才开始按实测落姿取盒。空中交接的同步路径若不通过检查，也可让供手先到交接点，或在接手夹稳后让空手先归位。

#### ATOM 连续运动与接触纠偏

[运动生成](simulation_rl_infra/tasks/atom_motion.py) 使用关节空间三次样条和带余弦加减速的整段时间曲线。同一动作内的中间路点连续通过，阶段边界和显式等待保留停稳。下探和抬升时按手指捏合中心的空间直线和姿态插值加密逆解，长行程每约 10 mm 一点，微小关节调整直接插值。参考轨迹以 120 Hz 执行，按单关节速度、加速度和加加速度的离散差分自动延长过快的动作，默认上限分别为 100 °/s、360 °/s² 和 5000 °/s³。若自然三次样条会越过 USD 关节限位，越界的关节改用单调五次 Hermite 插值并复查整条轨迹。这些限制适用于规划指令，实际运动由 PhysX 积分，接触和在线切换时请查看实测状态。

- [逆解选择](simulation_rl_infra/tasks/atom_reach.py) 同时考虑最大关节变化和累计关节行程。遇到大幅换姿时额外搜索邻近肩部构型。规划器按直接入箱、空中交接、桌面中转的顺序寻找路线，直接入箱与空中交接在同类可行候选中最多比较两条完整轨迹，计入手掌路程、转角、关节行程和双臂间隙。直接入箱的候选若未通过整条路径检查，会再从不同的肘部构型求解，执行仍从实测关节角开始。交接校正超过 45° 或下探关节跨度超过 60° 时，尝试更换接手方向、调整过渡点，仍无解则尝试桌面中转。
- 接近前按 USD 碰撞体检查整只张开的手和目标盒，留出 6 mm。直达会提前碰盒时，逐步提高中间点。规划器对插值后的轨迹复查关节限位、躯干、双臂、台面、其他药盒与箱壁，接近及下探阶段逐物理步采样。接触阶段允许手指接触目标。
- [首次抓取保护](simulation_rl_infra/envs/atom_medicine_env.py) 在接近时检测目标药盒接触，在闭指前监测药盒水平位移和姿态变化。提前接触、偏移超过 6 mm 或转动超过 10° 时，沿已执行的开手路径回撤，等待药盒稳定后按实测位置重规划一次。重试沿用原目标、放置手、路线类型和白盒位置。无法安全回撤、不能稳定重规划或再次偏移均记录失败。触发信息记入 `outcome.pickup_retry`。交接和中转继续按独立的实测持稳条件判定。

每臂动作是 7 个绝对关节角（度）和 1 个 O6 手开度（0–100），双臂共 16 维。每次确认抓起都要求药盒离台至少 6 cm，拇指、食指和中指对该盒各自的接触力均超过 0.005 N，持续至少 0.1 秒。空中交接单独检查双手同时夹持和接手独立夹持。

空手归位以本回合复位后实测的姿态为准。供手须脱离药盒，7 个关节与各自初始角度的偏差均不超过 2°，手开度偏差不超过 5 个百分点。双手协作时，持盒手可以在空手归位途中搬运，但要等空手到位才开始向箱内下降。入箱成功要求放置手持盒到达白盒上方，松手后整只药盒的水平投影在箱内，箱底承重、双手脱离且药盒低速稳定至少 0.25 秒。双手协作时，空手须在这段时间保持归位。[评分规则](simulation_rl_infra/tasks/atom_transfer_metrics.py) · [任务配置](simulation_rl_infra/rlinf/configs/env/atom_medicine.yaml)

```bash
# 无窗口采集 6 回合，首回合种子 42，后续逐回合加一
./scripts/atom_medicine.sh --viz none --episodes 6 --seed 42

# 查看种子 50 的布局；脚本根据两臂的可达性和净距选择路线
./scripts/atom_medicine.sh --no-record --episodes 1 --seed 50

# 观察镜像任务，由右手完成入箱。random 表示按种子选择放置手
./scripts/atom_medicine.sh --no-record --place-hand right
```

默认启动命令 `./scripts/atom_medicine.sh` 打开视口并持续采集。每次启动在 `outputs/atom_medicine/pick_place_*/` 下新建一个批次，`--output-dir` 可指定批次的父目录。一个 `episode_000000/` 目录对应一次完成的尝试，`episode.json` 的 `success` 和 `outcome` 记录物理判定和放置误差，实际执行的路线写入 `outcome.route`，空中改走桌面中转时同时记录中转点。`outcome.event_physics_steps` 记录各动作首次达到条件的物理步，例如空中交接的接手预先到位（`receiver_prepositioned`）、双手夹稳（`dual_grasp`）及供手归位（`donor_returned_home`）。`outcome.donor_at_home` 表示回合结束时供手是否仍在原位。中断的回合不发布。

[相机配置](simulation_rl_infra/data/atom_cameras.py) 复用机器人自身的 `head_camera`、`left_wrist_camera` 和 `right_wrist_camera`，另有固定顶视 `MedicineTop`。三台随动相机按 SDG V1 [有效标定文件](assets/robots/atom/effective_cameras.json) 核对父连杆和 `T_parent_cv`。USD 相机坐标由 OpenCV 光学坐标右乘 `diag(1,-1,-1,1)` 转换。按原生 640 × 480 内参设置焦距 20、水平和垂直光圈、主点、OpenCV 针孔畸变五系数和 0.05 至 100 m 裁剪范围。外参为该参考工程拟合值。标定和相机顺序写入 `episode.json`，旧版三路样本仍按各自的 `camera_order` 读取。

| 回合文件 | 内容 |
| --- | --- |
| `images/top/`、`images/head/`、`images/left_wrist/`、`images/right_wrist/` | 固定顶视与 ATOM 自带的头部、双腕相机，同步的 640 × 480 RGB JPEG，按仿真时间 30 Hz 采样，另存终止帧 |
| `episode.mp4` | 每回合一段 H.264 视频，按顶视、头部、左腕、右腕从左到右同步拼接，分辨率为 2560 × 480。视频帧与 `frames.npz` 中的 `sim_time_s` 一一对应，保留终止帧的实际时刻 |
| `videos/top.mp4`、`videos/head.mp4`、`videos/left_wrist.mp4`、`videos/right_wrist.mp4` | 每个相机独立的 640 × 480 RGB 视频。四段视频和拼接视频共用同一组帧号和时间戳 |
| `masks/visible/<相机>/<帧号>.png` | 该相机实际能看到的目标药盒像素，手指或其他物体遮住的部分为背景 |
| `masks/amodal/<相机>/<帧号>.png` | 同一帧、同一相机下目标药盒单独投影的完整轮廓，包含被挡住的部分，裁剪到相机画幅内 |
| `phase_timings.json` | 各动作阶段的起止物理步、步数、仿真秒数和实际经过秒数；连续搬运路点合计为一次 `transfer`。终端在每个阶段结束时输出同一组用时 |
| `target_mask.png`、`first_frame_mask.jpg` | 顶视第 0 帧目标药盒的可见像素（PNG 的背景为 0，前景为 255），以及绿色叠图；RGB 和实例 ID 来自同一渲染视角 |
| `target.json` | 药盒 ID、名称、场景路径、随机种子、初始规划路线、抓取手与放置手、白盒及目标位姿、交接或中转点、掩码内点与可见像素数 |
| `frames.jsonl`、`frames.npz` | 逐帧物理步和时间、实际下发动作（`action`）、限幅前请求（`requested_action`）、实测关节、参考格式的 26 维关节和 30／20 维末端表示、三盒世界位姿和终止标记。`camera_poses_world_xyzw` 按相机顺序保存逐帧世界位置（米）和 OpenCV 光学坐标系旋转，四元数按 XYZW 排列 |

掩码是单通道无损 PNG，背景值 0、目标值 255。文件名从 `000000.png` 起，与对应相机的 RGB 帧逐帧配对，含终止帧。完全被遮挡时，可见掩码全零；完全在画面外时，两张掩码均全零，仍保留文件。例如左腕视频第 18 帧（从 0 计数）对应 `masks/visible/left_wrist/000018.png` 和 `masks/amodal/left_wrist/000018.png`。

可见掩码从该相机渲染的目标实例 ID 读取。完整掩码使用同一物理步的药盒位姿、相机位姿和目标 USD 的包装表面、印刷层网格。顶视按针孔模型投影，头部和两只腕相机分别使用自己标定的主点、焦距和畸变参数。轮廓边缘保留渲染器实际看见的目标像素。`frames.jsonl` 的 `metadata.camera_health` 逐帧记录每个视角两种掩码的前景像素数。[相机采集](simulation_rl_infra/data/atom_cameras.py) · [药盒投影](simulation_rl_infra/data/atom_masks.py)

阶段计时从接近动作的第一步开始，到回合最后一个物理步结束。实际用时包含动作执行期间的在线采集开销，复位时的逆解规划和回合结束后的视频编码在计时区间外，交接或中转时按实测位姿重新规划的耗时计入相应阶段。旧样本从控制程序和实测终止步恢复仿真用时，实际用时字段为 `null`。

用 `--no-record` 查看桌面可达投影，蓝色为左臂、紫色为右臂、绿色为重叠区。每臂用 32,768 个关节姿态投影到台面网格；勾选 **Show 3D samples** 可显示三维采样。首次加载桌面中的 NVIDIA Simple_Room 部件需能访问相应资产。

#### ATOM V3 母数据与四类扩展

[批量入口](scripts/atom_v3_dataset.py) 为每批随机采样一个 V1 桌面中心，固定桌高。8 个子集各用一种随机抽取的 PBR 材质和纹理，同组内锁定桌面与两只干扰药盒。每组依次采集母数据、仅移动目标药盒、仅移动收纳盒、换药盒并移动药盒、换收纳盒并移动收纳盒。抓取点变化时保持目标初始偏航角。第二种收纳盒为蓝色，外尺寸 258 × 246 mm，白盒为 240 × 240 mm。

在 Lab3 环境中准备 CUDA、cuRobo、Isaac Sim RTX、ffmpeg、PyAV 及本地 SDG 工程。SDG 的 `src/med_box_sdg` 提供桌面材质生成和掩码归档。用新的输出目录启动，原参数重跑可续采。

```bash
source scripts/lab3_env.sh
SDG="$HOME/Desktop/med_box_pick_place_sdg_code_V1./med_box_pick_place_sdg"
OUT="$PWD/outputs/atom_v3_batch"
"$SIMRL_PYTHON" scripts/atom_v3_dataset.py --sdg-root "$SDG" --output "$OUT" \
    --v3 ../V3 --robot-dir ../atom_assets/robot --reference "$HOME/Downloads/P03_R04" --seed 20261216
"$SIMRL_PYTHON" scripts/atom_v3_dataset.py --sdg-root "$SDG" --output "$OUT" --validate-only
```

- `V3/index.json` 和 `primary.json` 共同确定药盒身份、中文名、贴图和 SHA-256。V3 缺少实物尺寸，先按同名药品、再按图案长宽比选用仓库药盒的尺寸模板。缺少的印刷面使用纸盒底色，可用的条形图贴到侧面。具体来源见每条记录的 `recovery/input_config.json`。
- 物理采集使用 ATOM 左臂直接抓放，CUDA 求逆解，CPU PhysX 以 120 Hz 执行关节目标。各条独立执行，要求三指抓取、抬升、搬运、松开、盒底支撑和稳定落盒至少 0.25 s。失败时重新采样，`cpu/` 留存成功轨迹及工作文件。需要复用已选定的精确布局时，在新输出目录用 `--layouts 旧批次/ATOM_V3/layouts.json` 替代 `--seed`，逐条重做物理验证。若物理验证失败，固定布局模式会报错。
- 交付目录 `ATOM_V3/T01/S01…S08/R00…R04/` 中，`R00` 为母数据。各条按 `P03_R04` 的 `dataset/` 和 `recovery/` 结构保存。根目录 `index.html` 可离线查看，`index.json` 和每组 `subset.json` 提供相对路径、变化类型及落盒误差。复制时保留 `shared/` 中的 URDF、机器人物理 USD 和任务场景模板。
- `dataset/` 的 32 关节顺序、相机标定、NPZ 字段与参考样本对齐。120 Hz 控制中 `position_targets_rad` 为实发驱动目标，两手的六通道 `raw_command` 由任务开度按参考编码换算。第 i 帧从 0 计数，取物理步 4(i+1) 后的实测状态和控制索引 4i+3。头部、左腕、右腕以 640 × 480、30 fps 回放渲染，每帧在 `frame_masks/` 归档目标可见及完整掩码。
- `recovery/` 采用该任务的规划与物理元数据，世界坐标以米为单位，Z 向上。打开 `replay_with_cameras.usda` 从时间码 1 播放实测轨迹。验收检查组内变量、抓放结果、回放位姿、三路视频、掩码及文件摘要，结果写入 `validation.json`。

### LEMO 方块演示

原桌面启动命令 `./scripts/lemo_reach.sh` 也会进入 ATOM 药盒场景。要运行 LEMO 双臂与 32、40、48 mm 动态方块，显式选择原任务。它沿用桌面投影、落稳检查和 5 秒持稳判定，通过两个夹指的实际接触识别抓取。[原始桌面](assets/Sences/table.usd) · [LEMO 任务层](assets/Sences/LemoReachTable.usda) · [LEMO 配置](simulation_rl_infra/rlinf/configs/env/lemo_reach.yaml)

```bash
./scripts/lemo_reach.sh --task lemo_reach
```

### 查看碰撞体

遥操、脚本回放、策略评测和强化学习共用 Kit 视口顶栏的 **Colliders** 按钮。单击查看场景碰撞体，再次单击隐藏。可以在动作执行中切换，回合重置会保留显示状态。用键盘遥操查看 LEMO 时，可运行 `./scripts/teleop.sh lemo --teleop-mode keyboard`，把视角拉近到待检查的关节再切换。

- **PhysX** 使用 Kit 原生碰撞显示。只想检查一根连杆时，在 Stage 树选中对应的碰撞 prim，再在视口眼睛菜单选择 **Show By Type → Physics → Colliders → Selected**。
- **Newton/Kamino** 打开 Kit 内的 **Newton Colliders** 面板。首次打开需要构建显示几何，之后切换会复用面板。面板从相同视角显示 Newton 解析后的刚体碰撞形状。移动主视口镜头或机械臂时，两边同步更新。如果使用独立的 Newton GL 视窗，可在 **Visualization Markers → Show Collision** 中切换。

按钮只控制调试显示。机器人自身碰撞由任务 YAML 的 `robot.self_collisions` 控制，即使该项为 `false`，仍可以查看各连杆的碰撞体。PhysX 显示轮廓期间，策略相机与视口分开渲染，头部和腕部 RGB 采集时隐藏调试线框。

键盘遥操时，`--show-deformable-collision` 可在主视口的袋体上叠加 PhysX 碰撞表面的三角形边线，夹爪和袋子的外观仍然可见。线框按当前碰撞节点的世界坐标刷新，可跟随袋子在传送带上的移动和夹持时的变形。该选项默认关闭。下面的命令使用 LEMO 和绿袋。

```bash
source scripts/lab3_env.sh
mailer_dir=$(mktemp -d)
"$SIMRL_PYTHON" scripts/spawn_conveyor_item.py --item mailer_green --out "$mailer_dir/green.usda"
./scripts/teleop.sh lemo --teleop-mode keyboard --scene_usd "$mailer_dir/green.usda" --show-deformable-collision
```

将 `mailer_green` 换成 `mailer_white` 可查看白袋。要直接练习从上方捏起袋面，下面的场景将绿袋平放在接驳台上，面单朝上。点击视口后按一次 Tab 切到右臂，Z 合爪、X 张爪。线框显示当前袋体的 6008 个碰撞表面三角形。

```bash
./scripts/teleop.sh lemo --teleop-mode keyboard --scene_usd assets/Sences/experiments/MailerTopPinch.usda --show-deformable-collision
```

用相同的初始姿态观察滑脱时，可将场景文件名换成 `MailerTopPinchLowFriction.usda`。这个对照场景把袋材动摩擦系数设为 0.5，使用原装 3 N 夹爪。可在同一夹点对比收爪后两侧压痕的间距、褶皱横截面的宽度，以及抬腕时袋底是否离台。

要看两层袋膜从同一侧被捏进指间，可以打开独立的工作台实验场景。绿色外膜重 15 g，动摩擦系数为 0.75，内装一件 35 g 的自由软体。两者分别参与碰撞。面单朝上时，在袋面中心沿短边偏约 25 mm，右爪垂直向下，两指沿袋子长边收拢。台架上从约 72 mm 张口下压 32 mm，收爪的后半程回抬约 3 mm，观察两层原上袋膜是否同时进入指间，再缓慢上提。

```bash
./scripts/teleop.sh lemo --teleop-mode keyboard --scene_usd assets/Sences/experiments/MailerFilmFold.usda --show-deformable-collision
```

在 120 Hz 的同点对照中，把下压行程从 18 增到 32 mm，合爪保持后，中央截面上袋膜峰顶与两侧压痕的平均高度差从约 29 增到 35 mm。深压时实际夹距约 5 mm，沿指宽取 5 个截面，均能看到两层原上袋膜进入指间。按夹指内侧距袋面 1 mm 以内且无穿入估算，两指各自的贴近面积从浅压的 39、285 mm² 变为深压的 36、143 mm²。这个量只能描述几何贴近程度，实际受力面积需要接触力数据。

另一次深压试验中，保持全闭目标再抬腕，约 1.15 秒后，5 个截面中的双层膜均已滑出。35 g 内件的底部一直距台面约 0.2–0.3 mm，整袋仍由台面支撑。折叠过程中膜局部穿入夹指约 3 mm，改变物理步长也会改变实际夹距。遥操时可同时观察袋膜和内件的最低点来判断整袋是否离台。

## LEMO 双臂传送带仿真与真机校准

已有真机记录可直接用于回放。脚本在 `box_flip` 的 `ConveyorBelt.usd` 中加载 `lemo_bi`，从记录的初始反馈开始，按原时间轴向仿真下发左右臂和夹爪目标，再把 PhysX 反馈与真机反馈比较。任务 YAML 中的机器人安装位、臂距、纸箱和传送带物理继续生效。回放不连接真机。[启动脚本](scripts/calibrate_lemo.sh) · [验证方案](https://chatgpt.com/s/t_6b07cbba8bb881919cdfc47f45c1697f)

在仓库根目录执行下面的命令。示例使用本机已有的 AZ1/LEMO 分拣记录，取 episode 0 的前 24 秒。去掉 `--duration 24` 即回放整个 episode。读取 Parquet 需要在 lab3 环境安装 `pyarrow`，例如 `uv pip install --python ~/.venvs/lab3/bin/python pyarrow`。

```bash
export OMNI_KIT_ACCEPT_EULA=yes
./scripts/calibrate_lemo.sh --recording outputs/az1_real_replay_hGZcBg/source --episode 0 --duration 24
```

`--recording` 接受含 `session.json`、`meta/info.json` 和 `data/**/*.parquet` 的 AZ1/LEMO LeRobot 归档，以通道名分别解析 `action` 和 `observation.state`。两侧各有 6 个关节（度）和一个 G1Z 开度（0–100）。关节 RMSE 采用同一时间区间内的仿真与真机反馈，不平移轨迹以消除延迟。归档按相机帧记录时，以保存的帧率为准。本机这段记录为 30 Hz，每帧约 33.3 ms，足以比较轨迹和夹爪开度百分点，不能鉴定 20 ms 的响应延迟。没有独立 TCP 位姿、开口毫米值或包裹测量时，相应项显示待测。报告中的带面速度来自仿真，验证真机带速或箱体输送误差需对应的真机观测。

脚本在终端打印报告位置。默认输出 `outputs/robot_validation/<时间戳>/`，也可用 `--out 新目录` 指定。用浏览器打开 `report.html` 查看判定、逐关节误差与对照曲线，`report.json` 保存阈值、输入摘要、数据范围、资产和 Play 后实际参数。每条可回放的轨迹还输出仿真反馈和实际下发目标 CSV。已测超限记为失败，缺少的项目记为待测；`--strict` 对通过、未通过、待测分别返回 0、2、3。无参数运行可单独检查资产与场景装配。

### 导入其他日志与补充测量

```bash
./scripts/calibrate_lemo.sh --prepare outputs/robot_validation/session_01
./scripts/calibrate_lemo.sh --session outputs/robot_validation/session_01/session.json
```

`--prepare` 创建空测量表和离线参考命令。其他控制器日志可转成带表头的 CSV，在 `session.json` 的 `trials` 中登记。以真实下发的目标和独立反馈填写，时间须来自同一时钟并严格递增，反馈覆盖首条至最后有效指令。相机视频或仅有目标的轨迹不能直接给出关节跟踪误差。

```json
{"id":"conveyor_run_1","kind":"multi_joint","split":"validation","commands":"commands.csv","feedback":"feedback.csv","feedback_gripper_unit":"pct"}
```

| 输入 | 字段与单位 |
| --- | --- |
| 动态指令、反馈 | `t_s`，`L_arm_joint1…6`、`R_arm_joint1…6`（度），`left_opening_pct,right_opening_pct`。若反馈为实测指间距，使用 `left_width_mm,right_width_mm` 并设 `feedback_gripper_unit` 为 `mm`。两个夹爪分别计分 |
| 静态姿态 `poses.csv` | 12 个带 `cmd_` 前缀的关节目标、12 个编码器角、两个开度目标、可选的两个实测开口宽度及左右 TCP 的 `x_m,y_m,z_m,qx,qy,qz,qw`（分别带 `left_`、`right_` 前缀） |
| TCP 和安装 | 在 `base_link` 中测量。配置 `tools.left/right` 的腕部到 TCP 的平移（米）与旋转（XYZW）。默认取对应腕部 `L_arm_link6`、`R_arm_link6` 的原点。SDK 正解在 `pose_source` 中标为 `sdk_fk`，物理精度验收需外部测量 |

静态验收每臂覆盖 20–50 个不同姿态。关节保持误差限 0.5°，TCP 位置限 5 mm、姿态限 1°，夹爪开口限 1 mm。资产层核对 URDF、USD 及启动后 PhysX 的参数，并读取臂距、带板和有效驱动。

传送带任务默认启用 `robot.arm_gravity_feedforward.lemo_bi: true`。仿真遥操、策略脚本、RL 和校准回放在每个物理步按各环境当前姿态计算重力补偿力矩，与左右臂 12 个旋转关节的位置驱动一起施加。夹爪按开度控制，场景重力和物体接触由物理求解器处理。校准报告的资产检查显示前馈是否启用，JSON 的 `asset.runtime.gravity_feedforward_joints` 列出实际绑定的关节。将该配置改为 `false` 并重新启动仿真可复现无补偿对照。

| 动态实验 `kind` | 对照与判定 |
| --- | --- |
| `multi_joint` | 多关节联动，逐关节 RMSE，默认最差关节 ≤1°。独立验证轨迹标 `split: validation` |
| `step`、`sine`、`constant_speed` | 12 个关节分别做单阶跃，报告 10% 响应延迟差（限 20 ms）、上升时间、稳定时间与超调。往复实验覆盖至少两种频率或速度 |
| `payload` | 与空载回放使用相同指令，指定 `payload` 的 `arm`（`left/right`）、`mass_kg`、`size_m`、`center_in_wrist_m`。临时 USD 层按实测质量和尺寸合并固连长方体负载惯量 |
| `grasp` | 指定 `arm`、`parcel_index`（默认 0）、实物 `object_mass_kg`、`object_size_xyz_m`、箱体物理中心及箱轴在基座系的初始位姿 `object_pose_base_xyzw`、持物区间 `hold_s` 和真机持物离台结果 `held_clear`。反馈另含 `grip_force_n,slip_mm`，阈值由实验在 `thresholds` 给出。形变箱壁未提供逐指接触力读数，报告保留该项待测 |

**现场采集静态姿态**　在仿真电脑的仓库根目录执行以下命令。先用工作站原有的遥操程序让 LEMO 真机进入遥操，再另开终端启动采集器。

```bash
/usr/bin/python3 scripts/record_lemo_calibration.py --poses
```

同一份 `poses.csv` 同时由一个采集器写入。重复启动时，终端会提示文件占用情况，并在可用时显示原采集进程的 PID 和终端号。回到原终端即可继续采样。需要换窗口时，在原采集终端按 Ctrl+C，再到新窗口启动，后续姿态会追加到同一份 CSV。

采集器通过任务配置中的 SSH 别名 `lemo` 订阅机器人本机的 ROS 2 域。双臂和夹爪目标来自 `/motion_target/target_joint_state_arm_{left,right}` 和 `/motion_target/target_position_gripper_{left,right}`，反馈来自 `/hdas/feedback_arm_{left,right}` 和 `/hdas/feedback_gripper_{left,right}`。每次摆稳后直接按 Enter，并保持到终端显示「已记录」。脚本自动保存真机夹爪反馈。如果同时用卡尺测了指间距，可输入两项实测毫米数后按 Enter；直接回车时这两栏留空。采集器将一行追加到本机 `outputs/robot_validation/lemo_field_session/poses.csv`，Ctrl+C 结束。缺少新鲜指令时会列出等待的话题，可在真机遥操开始持续发目标后重试。

G1Z 电机角使用 rad。现场 HDAS 反馈话题发布 0–100 的开度，记录器同时保留原值和按所选 G1Z 配置折算的等效电机角，公式为 `close_ref_rad + (open_rad - close_ref_rad) * feedback_pct / 100`。当前两侧的闭、开参考角分别为 +2.87、−2.87 rad。CSV 中的 `*_feedback_pct`、`*_feedback_rad`、`*_close_ref_rad` 和 `*_open_rad` 记录反馈与换算依据。仿真使用移动手指的归一化开度映射到同一角度参考，角差仅作诊断。若接入直接发布弧度的独立 ROS 话题，可在静态模式显式传入两路 `--feedback-gripper-topics` 和 `--feedback-gripper-unit rad`。毫米误差只比较独立的指间距测量。

当前现场没有对外发布独立测得的 TCP，默认记录关节与开口宽度。CSV 的 TCP 字段留空，报告标为待测。有外部测量时，可用 `--pose-topics` 接入在 `base_link` 中发布的左右 `PoseStamped`。同一会话可以包含带 TCP 和未测 TCP 的行，TCP 验收按有读数的不同姿态计数。可用 `--session` 另选会话，`--local-ros` 在当前 ROS 域订阅。原有显式传入目标话题的调用仍在当前域运行。动态采集可以运行 `python3 scripts/record_lemo_calibration.py --help` 查看参数。

## 遥操

[teleop.sh](scripts/teleop.sh) 选择仿真机器人，**默认使用键盘遥操，不启动真机反馈连接**。终端中不传机型时会提示选择；明确传入机型可直接启动：

```bash
# 默认键盘控制仿真机器人
./scripts/teleop.sh lemo
./scripts/teleop.sh piper

# 也可显式指定键盘输入
./scripts/teleop.sh lemo --teleop-mode keyboard

# 每两秒输出目标值与仿真实测关节值
./scripts/teleop.sh lemo --log-joints
```

任务 YAML 的 `teleop.mode` 及该字段缺失时的回退值均为 `keyboard`。真机模式需显式传入 `--teleop-mode real_robot`，或主动将配置改为 `real_robot`。以下命令会访问主臂工作站，仅在现场允许使用真机后执行：

```bash
./scripts/teleop.sh lemo --teleop-mode real_robot

# 真实主臂短时检查：连续收到新鲜输入并步进 20 次后退出
./scripts/teleop.sh lemo --teleop-mode real_robot --check
```

真实主臂配置位于任务 YAML 的 `teleop.stations`：

| 工作站 | 机型 | 读取链路 |
| --- | --- | --- |
| `lemo_leaders` | `lemo_bi` | SSH 到工作站，订阅左右主臂编码器，按工作站标定转换为关节角和夹爪开度 |
| `piperx_leaders` | `piper_bi` | SSH 到工作站，按 USB 序列号定位两路 SocketCAN，读取关节与夹爪反馈 |

工作站反馈经 `station_feedback_ros.py` 发布到本次会话独立的本地 ROS 2 话题，再由 `ros2_teleop_input.py` 和 `Ros2JointInput` 交给仿真。SSH 主机、远端环境、设备标识和 ROS 域均在 YAML 中配置。读入链路只采集主臂反馈，不向真实机械臂发送运动指令。

已有本地 `sensor_msgs/JointState` 发布源时，使用 `local` 跳过工作站桥接：

```bash
./scripts/teleop.sh lemo --teleop-mode real_robot --teleop-station local
```

本地模式读取 `teleop.real_robot` 配置。默认四路话题是 `/hdas/feedback_arm_left`、`/hdas/feedback_gripper_left`、`/hdas/feedback_arm_right`、`/hdas/feedback_gripper_right`。臂反馈默认使用弧度，夹爪为 0–100；可配置关节名称、单位和开度范围。默认等待超时 10 秒，反馈超过 0.5 秒未更新则暂停跟随并保持当前姿态，等待和过期期间不记录演示步。

键盘模式先点击视口。当前臂默认是动作布局中的第一条臂：

| 按键 | 操作 |
| --- | --- |
| `Q/A`、`W/S`、`E/D`、`R/F`、`T/G`、`Y/H` | 分别增加 / 减少关节 1–6 的目标角度 |
| `Z/X` | 关闭 / 打开当前臂夹爪 |
| `Tab` | 切换控制臂 |
| 空格 | 保持当前实测姿态 |
| `P` | 保存轨迹并退出 |

多于六个关节时还有 `U/J`、`I/K`、`O/L`；启动时会打印实际映射。遥操使用 `UsdTeleopEnv`，返回关节和配置的相机观测，奖励为零，不判断翻箱成功。正常退出后保存 JSON；`--check` 成功时直接退出，不保存演示。

## 场景播放与短 rollout

```bash
# 保持实测关节姿态，推进场景并记录任务奖励
"$SIMRL_PYTHON" scripts/teleop_demo.py --policy scripted --steps 240

# DummyPolicy 在当前关节状态上加少量噪声；同时运行两份场景
"$SIMRL_PYTHON" scripts/run_rollout.py --task box_flip \
  --num_envs 2 --steps 120 --out outputs/trajectories
```

翻箱的 `scripted` 当前没有自动接近、抓取、翻转和放置的状态机；`run_rollout.py` 也没有加载训练权重。它们用于检查场景、动作、奖励和记录链路。翻箱脚本播放在任务未成功时返回非零退出码，多环境 rollout 当前只记录第一个环境的轨迹。

### Piper 单臂随机盒子抓放与双视角录制

`pick_place` 复用旧版 `simplatform/simulation_rl_infra` 的桌面抓放 USD（旧版提交 `0dc7bcab`，路径 `assets/scenes/pick_place_piper.usda`）。新回合使用带两台实体相机的单臂 Piper，基座支架相机覆盖抓取区和料箱，腕部相机跟随末端观察夹爪。相机的外壳、镜头和支架有碰撞，安装件的估计质量和惯量并入各自连杆。安装尺寸、镜头参数和质量是仿真假设。[场景 USD](assets/Sences/PickPlace.usda) · [带相机的机器人 USD](assets/robots/piper/piper_camera_rig.usda) · [任务配置](simulation_rl_infra/rlinf/configs/env/pick_place_piper.yaml)

普通采集每回合复位时独立均匀采样盒子的宽、长、高、桌面 XY 和绕世界 Z 的偏航；下方的成对采集按场景固定这些参数。盒子初始直立，底面留有原场景的落台间隙，中心高度随盒高变化。新尺寸同时用于渲染、碰撞、按原盒密度计算的质量和长方体惯量，运行时在 PhysX 解析前生成本回合的 USD 层。目标保持在料箱底圆点上方，目标盒心高度随盒高调整。默认范围如下。

| 采样量 | 默认范围 |
| --- | --- |
| 短边宽、长边长、高 | 39–51 mm、150–180 mm、84–98 mm |
| 初始盒心世界 X、Y | X 为 0.280–0.335 m，Y 为 0.115–0.169 m |
| 偏航 | −35° 至 +35° |
| 下降对齐点 | 默认在盒心上方半径 60 mm 的圆盘内按面积均匀采样。半径 0 表示居中 |

糖盒在平台上自然落稳后，策略读取一次实际位姿和尺寸，沿盒子水平短边确定夹爪方向，算出下降深度和搬运高度。接近、下降、闭爪、抬升、横移、放下、松爪、撤回和静置的关节目标随后整段执行。共有 519 个 60 Hz 控制步，历时 8.65 秒。动作仍是六个绝对关节角（度）加一个夹爪开度（0–100）。同一盒子种子可搭配不同对齐半径做比较，执行期间的观测用于记录和评分。[随机场景](simulation_rl_infra/tasks/pick_place/randomization.py) · [开环策略](simulation_rl_infra/tasks/pick_place/policy.py)

```bash
source scripts/lab3_env.sh
export OMNI_KIT_ACCEPT_EULA=yes

# 默认同时录制两路相机。每个种子对应一组盒子尺寸、初始位姿和抓取偏移
"$SIMRL_PYTHON" scripts/teleop_demo.py --task pick_place --policy scripted \
  --episodes 8 --seed 0 --alignment-radius-m 0.06 --device cuda:0 --viz none \
  --out_dir outputs/pick_place/run1

# 用同一组盒子做居中抓取，并逐个物理步保存两路图像
"$SIMRL_PYTHON" scripts/teleop_demo.py --task pick_place --policy scripted \
  --episodes 8 --seed 0 --alignment-radius-m 0 --camera-stride 1 --viz none \
  --out_dir outputs/pick_place/run1_centered

# 从一条已完成记录重建当时的盒子，重发原始动作，在 Kit 中查看并重新录制
REPLAY=$(find outputs/pick_place/run1 -type f \( -path '*/success/*.json' -o -path '*/failed/*.json' \) -print -quit)
"$SIMRL_PYTHON" scripts/teleop_demo.py --task pick_place --policy scripted \
  --replay "$REPLAY" --rgbd --device cuda:0 --viz kit --out_dir outputs/pick_place/replayed
```

`--fixed-box` 选用原 USD 的糖盒尺寸和摆位，对齐点仍按半径采样。`--no-rgbd` 只记录数值轨迹，实体相机仍参与新回合的物理计算。回放默认只重发动作，可显式用 `--rgbd` 重新导出画面。旧版固定盒子记录继续使用原机器人动力学，补录时只挂载相同位置的光学相机。回放核对场景、机器人 USD 摘要、目标、动作标定和时间步。

**输出数据。** 每次运行生成 `episodes_*.jsonl` 索引。每回合的文件共用同一文件名前缀，完整回合按结果保存在 `success/` 或 `failed/`，用 `--steps` 截短的回合保存在 `incomplete/`。

| 文件 | 数据 |
| --- | --- |
| `*.json` | 初始状态、尺寸、姿态、质量和惯量、目标、随机偏移、标定与判定条件。每个物理步记录阶段和时间、原始与限幅后动作、计划及实测 TCP、关节位置/速度和受力、双指与盒子运动、成对接触力及接触点 |
| `*.overview_rgb.mp4`、`*.wrist_rgb.mp4` | 基座与腕部两个同步 H.264 视频。默认 480×360，每 3 个物理步采一帧（20 Hz），包含初态和末态 |
| `*.rgbd.zip` | 两路逐帧 RGB、毫米单位的 16 位轴向深度（0 代表无效）、实例分割图和盒子可见区域的二值掩码。包内 `index.json` 提供物理步号、仿真时间、像素内参、安装变换、逐帧世界光心位姿、实例 ID 映射和盒子可见像素数及边界框 |

相机外壳、碰撞体和光心由同一份[相机资产生成脚本](scripts/prepare_piper_camera_rig.py)维护。可在装有 USD Python 绑定的项目环境运行 `"$SIMRL_PYTHON" scripts/prepare_piper_camera_rig.py` 重新生成实体相机和兼容回放的光学资产。

评分使用 PhysX 实测接触。盒子须在双指夹持下离开平台并抬升至少 3.5 cm、持续至少 0.05 秒，随后持物到达目标。释放后要求盒子由料箱底支撑、与机器人分离，最终连续 0.2 秒满足水平误差 ≤3.5 cm、高度误差 ≤1.5 cm、线速度 ≤0.05 m/s、角速度 ≤0.35 rad/s。`metrics.reason` 区分 `grasp_failed`、`transfer_failed`、`release_failed` 和 `placement_failed`。[数值采集和评分](simulation_rl_infra/tasks/pick_place/replay.py) · [相机采集](simulation_rl_infra/tasks/pick_place/vision.py)

#### Piper 成对抓取样本

`--pairs` 按《成对抓取样本生成指南》运行。每个 `scene_NNN/scene.json` 只采样一次箱子尺寸、质量、初始位姿及长轴偏移，保存场景、机器人和配置摘要；该场景的所有 run 从这个文件重建。场景范围沿用上表，质量继续随体积和原密度变化，光照、纹理及相机保持原资产。首次创建场景额外执行 5 次原策略的 99 步接近动作：居中、闭合轴 ±25 mm、长轴 ±40 mm。从完全张开的 `link7/link8` 实测半间距 G，并拟合指根中点对目标位置的二维线性响应及偏差；这些标定不计入样本。

配对模式按该标定模型对每个接近终点做确定性前馈补偿，模型和原始测量保存在 `scene.json`，每条实际补偿保存在 `pair.approach_compensation_cl_mm`。下降时平滑回到原抓取点，闭爪、抬升和搬运继续使用原目标。此项是为满足下降开始时的 0.5 mm 余量精度而加入的关节目标调整；不改变阶段时长，也不向对准点加入随机噪声。B 组直接重放对应 A 样本保存的全部动作，避免沉降微差造成重复样本的命令变化。

沉降后按箱体水平短边和长边建立坐标系，以 `off_c = s × (G − w/2 − m)` 计算抓点，再转到世界坐标。偶数场景 `s=+1`，奇数场景 `s=−1`；A/B 的 `off_l` 在每个场景内固定为 [−10,+10] mm 的一个值。配对模式的搬运和放置目标补偿同一抓取偏移，使预期箱心对准料箱目标；评分继续使用实际箱心误差。旧记录仍可原动作回放。

| 模式 | 默认样本 |
| --- | --- |
| `pilot` | A：前 5 场景各扫 m=−6…+6 mm，附 −15、+12 mm 对照，共 75 条；B：这 5 场景各取 m=−3…+2 mm，每个命令再重复 3 次，共 90 条 |
| `production` | A：场景 5–39，共 525 条，需已通过的试点验收报告 |
| `rotation` | 可选 C：10 场景，m=+10 mm，off_l=0/20/30/40/45/50/55/60/65 mm，共 90 条，需已通过的试点验收报告 |

```bash
source scripts/lab3_env.sh
export OMNI_KIT_ACCEPT_EULA=yes

# 先生成试点165条；不自动启动量产或C组
"$SIMRL_PYTHON" scripts/teleop_demo.py --task pick_place --policy scripted \
  --pairs pilot --seed 0 --device cuda:0 --viz none \
  --out_dir outputs/pick_place/run_pairs_v1

# 只验证若干条完整519步数据：加 --pair-max-runs 3；去掉此参数可断点继续

# 试点通过后生成剩余35场景
"$SIMRL_PYTHON" scripts/teleop_demo.py --task pick_place --policy scripted \
  --pairs production --seed 0 --device cuda:0 --viz none \
  --pair-report outputs/pick_place/run_pairs_v1/pilot_report.json \
  --out_dir outputs/pick_place/run_pairs_v1
```

每条样本保持 519 步、60 Hz、原阶段时长、480×360 双相机和每 3 步采集一次；抓取失败仍完整执行。配对入口禁止 `--steps`、圆盘偏移、关闭 RGB-D 或改变相机采样步长。可用 `--pair-scene-start` / `--pair-scene-count` 指定范围；不足 5 场景 A+B 的数据不能通过完整试点验收。若边界不在密集扫描范围内，可在新输出目录用 `--pair-margin-center-mm` 将 A/B 扫描中心平移 −5 至 +5 mm 的整数；远处对照仍为 −15/+12 mm，平移值写入场景与验收报告，量产需使用相同值。B 不加扰动；若 B 的重复轨迹逐帧完全相同，量产 A 自动对盒子摩擦和质量各乘 U(0.9,1.1)，也可显式指定 `--pair-physics-jitter`。扰动写入本次临时 USD 的盒子质量、惯量和私有物理材质，保存尺度和独立物理种子，不给对准点加噪声。

输出按场景组织：`scene_000/A_m-06_r0.json`、同前缀的 `.rgbd.zip` 和两路 `.mp4`；B 用 `B_m-03_r1`，C 用 `C_l+45_r0`。JSON 保留原逐步观测、标定和媒体，顶层新增 `pair`。其中包含命令/实测余量、偏移和尺寸（mm）、首次手指触箱事件、闭爪时/最大倾斜、抓取结果和最大抬升、箱体相对夹爪旋转、箱心/TCP 落点误差及物理扰动。接触事件按 `filter_index` 只选两根手指；无接触或未抬起时相应事件字段为 `null`，不会用桌面接触补齐。旋转另记搬运结束时是否仍夹持，便于区分掉落。所有角度用度，最大抬升用米。

下降开始前的第 99 步用手指 link 原点重算 `m_meas`；`G_cmd` 保存标定半间距，`G` 保存该帧实测值。指标定义写入每条 JSON 的 `pair_measurement_definitions`。`index.jsonl` 每条记录包括 pair、metrics 和相对文件路径，`SHA256SUMS` 覆盖输出文件。试点 `pilot_report.json` 检查扫描是否跨过成败边界、单调性、余量误差 <0.5 mm、下降前箱体位姿差 <0.1 mm、B 轨迹与成败一致性以及字段完整性；部分数据和未达标数据不会标成通过。开环指令与实测位置之间的偏差由报告如实呈现，生成完数据不等于通过验收。[采样及验收](simulation_rl_infra/tasks/pick_place/pairs.py) · [配对指标](simulation_rl_infra/tasks/pick_place/pair_metrics.py)

当前补偿已通过 5 场景 × 5 个余量点的第 99 步物理验证，最大误差 0.088 mm；另完成 8 条完整双视角回合（5 条 A、同命令的 3 条 B），最大误差 0.051 mm，B 的动作与逐步数值状态和对应 A 完全一致。相关测试 60 项通过。这些是工程验证，完整 165 条试点和量产尚未完成。

## 强化学习

训练入口为 [train_rlinf.sh](scripts/train_rlinf.sh)。它选择 Hydra 配置，通过 `launch_rlinf_train.py` 注册项目环境和模型，再启动 RLinf 的环境、采样和 Actor worker。

| 项目 | MLP | Speed-RLT |
| --- | --- | --- |
| 模板 | `simrl_ppo_mlp.yaml` | `simrl_ppo_speed_rlt.yaml` |
| 输入 | 选中盒子的 7 维位置与朝向特征 | 三路 RGB、14 维实测关节状态、已有修正偏移 |
| 输出 | 默认每次 1 个控制步的关节目标 | 每次 30 个控制步的关节目标块 |
| 控制频率 | 任务配置默认 60 Hz，PhysX 主场景每个动作保持两个物理步 | 30 Hz |
| 可训练部分 | RLinf 内置 MLP 策略与价值头 | 原修正 Actor、高斯标准差和新增价值网络 |
| 冻结部分 | 无视觉编码器 | DINOv2、RL-token、基础动作策略 |
| 环境数 | 启动脚本强制为 1 | 可通过 `NUM_ENVS` 设置 |

MLP 输入为 `[x, y, z, up_axis_x, up_axis_y, up_axis_z, up_z]`，来自当前尚未越过朝向阈值的第一只盒子；它不是机器人本体状态。

```bash
# 只做配置检查与一次 PPO loss 反传，不启动 Ray / Isaac
./scripts/train_rlinf.sh mlp box_flip lemo --dry-run
./scripts/train_rlinf.sh speed_rlt box_flip lemo --dry-run

# 新建独立输出目录，运行 MLP PPO
mkdir -p outputs/rlinf
SIMRL_RUN_DIR=$(mktemp -d "$PWD/outputs/rlinf/mlp.XXXXXX")
MAX_EPOCHS=10 ./scripts/train_rlinf.sh mlp box_flip lemo \
  runner.logger.log_path="$SIMRL_RUN_DIR"
```

增加 `--viz` 会为这次新训练打开 Kit 视口，不会附着到已有训练进程。视口主要在环境步进时刷新，顶栏的 **Colliders** 可在训练期间切换碰撞体显示。

`MAX_STEPS` 控制回合与 rollout 步数，启动脚本默认设为 240；它必须能被动作块长度整除。MLP 模板单独读取时的步数是 8，经过启动脚本后会被覆盖。默认训练关闭周期评估、每轮保存 checkpoint。MLP 环境内部的奖励 tracker 仍使用默认 240 步，修改外层步数时需同时核对内部超时配置。

### 使用 Newton/Kamino

在 [box_flip_piper.yaml](simulation_rl_infra/rlinf/configs/env/box_flip_piper.yaml) 中将 `physics.backend` 和 `physics.parser` 都设为 `newton`，即可对遥操、脚本和 RL 使用 Newton。只切换一次运行时，可使用以下命令。

```bash
source scripts/lab3_env.sh
"$SIMRL_PYTHON" scripts/check_speed_rlt_sim.py --physics-backend newton --num-envs 2 --steps 8 --viz none

# 在独立目录跑一个 240 步 rollout，并执行一次 PPO 更新
mkdir -p outputs
SIMRL_RUN_DIR=$(mktemp -d "$PWD/outputs/newton_XXXXXX")
MAX_EPOCHS=1 MAX_STEPS=240 ./scripts/train_rlinf.sh mlp box_flip lemo \
  physics_backend=newton physics_parser=newton runner.logger.log_path="$SIMRL_RUN_DIR"
```

Newton 在场景克隆期间构建物理模型，因此在克隆前为每段传送带生成运动学盒形碰撞体。Kamino 使用带面的给定速度求解它与货物的摩擦接触。碰撞板取 5 mm 接触余量，使轻放的箱子由运动带面支撑，减少下方固定面板同时承重。机器人使用资产中声明的碰撞过滤对。Newton 将过滤对写在刚体上，以覆盖网格分解后的全部凸体。Kamino 为每环境预留 2048 个接触点，已用默认 LEMO 完成单环境 240 步 PPO 采样与双环境状态读写检查。

### 六面箱壁刚体对照场景

[刚体对照场景](assets/Sences/ConveyorBeltRigid.usda) 在物品生成点引用六面箱壁资产，沿用 60 Hz 物理步频。它用于复现六面箱壁对照试验。Newton/Kamino 默认通过任务 YAML 选择与冻结评估相同的单碰撞体纸箱。顶盖、底板和四块侧板在 `RigidBody` 变体中组成一个刚体，六块板只在边缘相接。外尺寸按长 × 宽 × 高为 **17 × 10 × 12 cm**，沿箱体局部 X、Y、Z 分别为 0.10、0.17、0.12 m。按 3 mm 壁厚，内腔长 × 宽 × 高为 16.4 × 9.4 × 11.4 cm。空箱质量沿用 **0.10 kg** 的估算值，原估算参考一款外尺寸 25.6 × 15.6 × 16.0 cm 的单层瓦楞纸箱。质量均匀分配在六面箱壁上，质心位于箱体中心。PhysX 和 Newton 共用局部 X、Y、Z 三轴惯量，分别为 0.00053746、0.00033643、0.00048836 kg·m²。箱壁生成脚本按目标尺寸调整 CAD 箱皮和贴花，重建六面碰撞体，并按任务 USD 的 `physics:mass` 重算惯量。[参考纸箱规格](https://www.enviropack.de/faltkarton-250-x-150-x-150-mm-1-wellig.html) · [箱壁生成脚本](scripts/prepare_longbox_shell.py) · [纸板材质](materials/physics/physics_cardboard.usda)

PhysX 中六面箱壁共用这只纸箱局部的柔顺接触材质。法向弹簧刚度取 160,000 N/m，阻尼取 85 N·s/m，用来减小手指将空箱压在台面时的高频振动。这两个数来自旧尺寸箱体的仿真压箱对照，实际纸板的抗压曲线仍待测量。六面箱壁保持刚性，折痕和永久压溃超出本模型范围。上述压箱对照在默认 PhysX GPU 后端完成。[PhysX 材质参数定义](https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_physx_material_a_p_i.html)

进料皮带面比接驳台面高约 3.7 cm。左臂将纸箱压在原 CAD 薄板上时，PhysX 可对紧邻的板面报告厘米级穿透，在单个物理步将箱子向上推出。任务场景按原 CAD 的上表面、弧形缺口和下缘高度重建一个封闭的台面碰撞网格，台面静、动摩擦系数均为 0.15。台面接触评分仍读取 `TransferTable/Worktop/Part_250/Collision`。[台面碰撞网格生成脚本](scripts/prepare_transfer_worktop_collision.py)

### 在传送带生成一件物品

[仓库](assets/Sences/ConveyorBelt.usd) 的生成点是 `/World/Object_point`。[VideoLab](assets/Sences/VideoLab.usd) 的生成点是 `/World/objectpoint`，评测层引用该点作为 `/World/Object_point`。调整源场景点位并保存后，下次加载时物品会随点位移动或旋转。两个场景共用 [物品变体层](assets/Sences/ConveyorParcel.usda)。可在 [仓库物品场景](assets/Sences/ConveyorBeltParcels.usda) 或 [VideoLab 评测层](assets/Sences/VideoLabAZ1.usda) 的 `/World/Object_point/Parcel` 上切换 `item`。

| 物品变体 | 长 × 宽 × 高 | 质量 |
| --- | --- | --- |
| `box_18`（默认） | 18 × 10 × 12 cm | 50 g |
| `box_21` | 21 × 11 × 14 cm | 60 g |
| `box_25_5` | 25.5 × 15 × 18.5 cm | 100 g |
| `mailer_white`、`mailer_green` | 平放时约 22.5 × 17.9 × 8.0 cm | 各 50 g |

纸箱的渲染网格和长方体碰撞使用同一外尺寸，沿用纸板纹理和面单。质心在箱体中心，转动惯量按 3 mm 均匀箱壁及表中质量计算。两色软袋共用 PhysX GPU 体积形变网格和物理材质，杨氏模量为 15 kPa。USD 中袋材的静、动摩擦参数均为 0.7，该值来自仿真对照，实物指垫与袋膜间的摩擦仍待标定。袋子初始平放，宽面带有条码面单。白袋配套的 MuJoCo 刚体模型也使用 50 g。[白袋 USD](assets/objects/opaque_white_poly_mailer/isaac_opaque_white_poly_mailer.usd) · [绿袋 USD](assets/objects/opaque_white_poly_mailer/green_poly_mailer.usda)

**随机物品、随机位姿的单回合模型测试**。在仓库根目录的桌面终端运行下面的命令。

```bash
./scripts/eval_random_parcel.sh
```

每次启动都从表中五种物品等概率抽一件，用 1117Li 策略执行一轮，并打开 Isaac Sim 实时视口。加 `--video` 会保留成功、掉落和超时回合的录像。物品中心沿生成点的局部 X、Y 轴各偏移 −5 至 +5 cm，释放高度沿用生成点，绕竖轴的朝向从 −180° 至 +180° 均匀采样。纸箱随机选择六个面之一朝上，软袋随机选择一个宽面朝上。相邻两次可能抽到同款。策略种子固定为 0。

本次抽样的物品和位姿保存在结果目录的 `trial.usda`。要重测同一初态，给 `scripts/eval_az1_dit.py` 传入 `--scene_usd /path/to/trial.usda --episodes 1 --viz kit`。下面的示例先按指定种子生成场景，再运行评测。

```bash
source scripts/lab3_env.sh
trial_dir=$(mktemp -d)
"$SIMRL_PYTHON" scripts/spawn_conveyor_item.py --item random --seed 42 \
  --scene assets/Sences/VideoLabAZ1.usda --out "$trial_dir/trial.usda"
OMNI_KIT_ACCEPT_EULA=yes "$SIMRL_PYTHON" scripts/eval_az1_dit.py \
  --scene_usd "$trial_dir/trial.usda" --seeds 42 --device cuda:0 --viz none
```

将 `random` 换成表中的变体名可指定物品。生成脚本加 `--random-pose` 后，`--seed` 同时控制物品和位姿抽样。每个生成的 USD 文件固定一件物品及其释放位姿，复位时复用本次抽样。省略 `--scene` 时使用带有输送带播放脚本的物品场景层，可直接在 Isaac Sim 中打开。[生成脚本](scripts/spawn_conveyor_item.py)

白袋和绿袋共用一个标称质量为 50 g 的实心可变形体。内部由 360 个四面体求解，每个约 8.98 cm³。两个宽面的视觉网格和碰撞网格都有分布式浅褶，最深约 6 mm。碰撞外表面细分为 6008 个三角形，中位边长约 5.9 mm，其中 160 个三角形用于跟踪面单。弹性模量为 15 kPa，泊松比为 0.45。共享 USD 将袋材动、静摩擦参数设为 0.7，PhysX 可变形体使用动摩擦参数求解。0.7 是用于对照滑移的仿真取值，实物指垫与袋膜的摩擦仍待测量。袋体启用推测式连续碰撞检测并请求 40 次位置迭代。

在原动摩擦系数 1.6 下，用完整平板、遥操场景的 120 Hz PhysX 设置和原装 3 N 右爪做了袋面夹取对照。下压阶段，两指间的中央材料点下降约 13 mm，两处压区分别下降约 19 和 31 mm。此前报告的 12 mm 表示三处平均位移的相对变化。以两处压谷的连线为基线直接测量中央碰撞截面，合爪稳定、尚未抬腕时，鼓包高 15.2 mm，半高处全宽 29.1 mm。张开和合爪时的实际内侧间距分别约 66.6 和 48.3 mm。峰顶到袋底有约 60.7 mm 的连续材料。此工况夹持的是实心袋体的一处宽鼓包。窄褶抓取需同时核对合爪前的实际张口、合爪后的峰高和半高全宽、峰下的材料截面，以及持续悬提时的袋底离台高度。

在上述夹点和动作下，袋材动摩擦参数设为 1.6 时，三次均悬停 2 秒，袋底离台约 9 cm。只将袋材动摩擦分别设为 1.0、0.7、0.5 和 0.3，各做三次，均未持续悬提。另一项对照先在 1.6 下提起整袋，待袋底离台约 9 cm 才将动摩擦降至 0.5，袋子随即滑落。在单独的称重试验中，全部 126 个求解节点共同向弹簧秤传力时读数为 51.7 g，50 g 刚性砝码读数为 50.8 g。袋面直接压盘时读数为 66.8 g，局部接触传力会影响称重结果。真实包裹质量及指垫与袋膜之间的摩擦系数尚需实物标定。

以距袋面 1 mm 以内的实际指面面积估计几何贴合程度。相同动作收爪后，袋材动摩擦系数从 1.6 降至 0.5，两指的近接触面积分别从约 11、47 mm² 增至 38、69 mm²，后者仍会脱手。该指标包含尚有微小间隙的指面。进一步限制为法向相向、无穿入且距袋面 1 mm 以内的指腹内侧，在旧版 1.6 悬停工况末，两指分别只有约 8.9 和 1.3 mm² 满足条件。局部承压面积与压力分布需要额外测量。

固定同一夹点、68 mm 张口指令、原装 3 N 夹爪和袋材动摩擦系数 0.7，仅改变下压深度，每档重复两次。实际下压 26.1、34.0、41.9 mm 时，合爪末中央截面的鼓包高度依次为 11–12、21–22、27–28 mm，半高宽均在 24–26 mm。两指相对内侧的近接触面积之和依次为 44–47、35–46、4–14 mm²。最深一档的两处袋面分别下陷约 30 和 45 mm，指尖离台仍有约 26 mm。六次试验在抬腕后的 2 秒悬停中，袋底始终距台面不足 2 mm。

另以 0.85 动摩擦、同一夹点和 8° 腕部倾角跨袋短轴试验。张口指令 86 mm，收爪时沿台面推拢 9 mm。指尖相对两压区初始平均面高下降约 32 和 52 mm 时，浅压未离台，深压在一次 2 秒悬停中袋底离台至少 60 mm。深压组收爪末两指内侧距袋表面 1 mm 以内、法向相向且排除穿入的面积约 56 和 33 mm²，浅压约 6 和 16 mm²。同样深压且始终张爪的对照也能带起整袋，2 秒悬停时袋底最低离台约 64 mm。深压合爪组鼓包下方有约 61 mm 连续材料，悬停时一指承托原袋底，另一指局部进入袋体约 5 mm。目前该工况只能证明抓到了包体厚部，局部双层袋膜的稳定悬提仍待验证。

在动摩擦系数 0.7 的台架上，将主动夹指驱动力上限从 3 N 提到 7 N，合爪末间距从约 41 mm 缩到 28 mm，鼓包峰下仍有 55 mm 连续材料。另一组保留 3 N 上限，将指垫改为 24 × 20 mm 的圆角平面，两指总近接触面积从 110 增至 148 mm²，其中朝向对指的内侧面积约为 39 mm²，原指约为 42 mm²。内侧按指面法向与闭合方向的夹角不超过 45° 计算。两种调整均未在该动作下实现稳定悬提。标准 LEMO 的 3 N 上限来自 URDF，较高上限和加宽指垫仅用于台架对照。

在原动摩擦系数 1.6 下，夹点与场景的求解设置均会影响结果。冻结策略的 AZ1 场景将位置迭代上限设为 8，同一顶面动作曾短暂将袋底提离台面约 6 cm 后脱手。使用新袋和原装左爪回放历史白袋第 35 轮、绿袋第 72 轮的关节指令，均未获得稳定悬提。另用开槽平板复测上下两面夹持，目标夹距 20 和 26 mm 时，袋底在 2 秒悬停内分别至少离台 9.7 和 10.4 cm。

### 可选的 PhysX GPU 可变形纸箱

[薄壳场景](assets/Sences/ConveyorBeltSurface.usda) 和[薄壳实验入口](assets/Sences/experiments/ConveyorBeltDeformable.usda) 在物品点引用带内限位的薄壳资产。重新创建场景后生效。物理求解使用 120 Hz。通常每个 60 Hz 动作保持两个物理步，冻结 AZ1 的每个 30 Hz 动作保持四步。

纸箱外形为长 17、宽 10、高 12 cm，壁厚 3 mm，总质量按封口空箱估算为 100 g。六面共用棱边，346 个节点、688 个三角面同时用于碰撞和贴图。两指施力时，接触处可以局部凹陷，松手后有弹性恢复。88 个棱边节点连接到随箱自由运动的内限位，用于减小尖锐夹指穿墙的程度。薄壳承担 40 g，内限位承担 60 g，两者的合成质心与惯量按原箱设计。限位表面位于纸板中面向内 3.7 mm 处，计入静止接触距离后，距名义外表面的行程约 2 mm。各向同性等效杨氏模量为 30 MPa、泊松比 0.25。这些是仿真假设。瓦楞方向、封箱胶带的剥离、永久压溃与箱内货物尚未建模。[形变与材质生成器](scripts/prepare_longbox_deformable.py) · [内限位生成器](scripts/prepare_longbox_backing.py) · [PhysX 薄壳材质](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/deformables/deformable_bodies.html)

**当前尺寸的压箱测试。** 15 mm 半径球头对顶面近角处加载，分别做 2、8、20、40 N 四个独立工况，每个工况运行 540 个物理步。按内限位坐标扣除整箱平移和旋转，持载末局部凹陷分别为 **0.76、2.14、2.20、2.12 mm**。高载荷下内限位开始分担压力，撤载两秒后四组全箱最大残差均小于 0.004 mm。32 × 32 mm 平压头在 20 N 下测得 2.60 mm。用实物校准时，需要同一尺寸纸箱的重量、压头形状、加载位置与力—位移记录。

另以一组冻结 AZ1 的 430 拍关节目标回放 1720 个物理步，按 0.75 mm 间距采样实际机器人碰撞表面。左指最深越过箱壁中面 1.24 mm，采样点均未越过名义内壁。最大局部内凹 1.11 mm，这次回放未翻面。

先运行 `scripts/prepare_longbox_shell.py` 可以重建刚体壁板及总箱惯量，再运行 `scripts/prepare_longbox_deformable.py` 重建薄壳及内限位。压箱诊断默认读取薄壳场景。

```bash
source scripts/lab3_env.sh
"$SIMRL_PYTHON" scripts/diagnose_longbox_surface.py --force-n 20 --output /tmp/longbox-press-20N.json
```

#### 接驳台右缘与右侧输送带

右边可见的灰色 V 形板是固定过渡托板 `SplitBeltConveyor/Panels/Part_296`。实测紫色台面高 753.1 mm、过渡板高 750.1 mm、旁边的黑色运动带 `Part_171` 高 730.1 mm。黑带入口在画面上与钢板重叠，运力取决于纸箱实际在哪个面上承重。在与 11 月 23 日 1:20 录屏下缘相近的位置轻放纸箱，旧刚体在 2 秒内仅沿带移动 0.017 mm，稳定时刻紫台与托板平均法向力分别为 0.860 N、0.122 N，运动带及机械臂读数均为零。可变形纸箱在该位置 2 秒内沿带回移 0.43 mm。录屏显示右指随盒移动，当次连续运行仅记录累计进度，缺少逐拍接触力。

以下对照在同一仓库固定机械臂，分别在 V 形板唇边和完全露出的运动带上各轻放一次，取 2 秒。刚体竖直速度来自质心，薄壳用节点平均速度。上下起伏取露出带面工况最后 1.5 秒内箱底参考点高度的峰峰差。

| 纸箱与物理步频 | 钢板唇边最大向上速度 | 裸带上两秒沿带位移 | 裸带上箱底上下起伏 |
|---|---:|---:|---:|
| 原刚体，60 Hz | 1.438 m/s | 229.3 mm | 12.616 mm |
| 同一刚体，120 Hz | 0.031 m/s | 266.4 mm | 0.001 mm |
| 可变形纸箱，120 Hz | 0.058 m/s | 297.9 mm | 0.008 mm |

60 Hz 刚体在第八个物理步同时受到钢板和带面约 145 N、138 N 的法向力，当步机械臂接触力为零。将刚体步频提高到 120 Hz 就已消除这次大幅弹跳。相同步频下，可变形纸箱的输送行程更接近 15 cm/s 带速对应的 300 mm。三组使用相同的台面、过渡板和带速。

使用录屏对应的冻结 1117Li 权重、30 Hz、种子 0/1/2，每轮最多 1042 拍（34.73 秒），让两种纸箱各自进行视觉闭环。60 Hz 刚体和 120 Hz 可变形箱均为 0/3 翻面、0/3 掉落，全部超时。刚体三轮最高倾角为 90.8°、90.0°、4.0°，薄壳为 90.3°、16.4°、7.6°。评测要求翻面后脱手、由紫色接驳台稳定支撑。右带输送更平稳，尚未观察到翻面成功率提高。

#### 历史大尺寸箱体试验

在独立台面试验中，球头沿竖直导轨下压自由纸箱的顶角，载荷在 1 秒内升至目标并保持 0.5 秒。脚本从任务 USD 读取本次的箱体与物理步频，逐物理步测量压头到变形三角面的距离，并在扣除整箱平移和旋转后报告箱壁凹陷。每次命令新建一套初始状态。可用 `--tool pad` 换成 32 × 32 mm 平压头。[压角试验脚本](scripts/diagnose_longbox_surface.py)

下表的压角试验、后面的 LEMO 回放和 AZ1 闭环检查均使用旧尺寸（长 × 宽 × 高约 25.80 × 15.68 × 15.40 cm）。压角试验每个工况独立运行一次。六次空载静置后，相对初始箱形的 704 个节点最大偏差都在 0.15 mm 以内。撤载 2 秒后，相对各自静置基准的全箱最大残差均小于 0.002 mm。表中下陷取受压角 9 个顶面节点的最大值，间隙取整个加载期间压头表面至箱壁中面的最小值。

| 压头 | 载荷（N） | 加载峰值下陷（mm） | 持载末下陷（mm） | 最小间隙（mm） |
|---|---:|---:|---:|---:|
| 半径 15 mm 球头 | 2 | 0.408 | 0.302 | 1.482 |
| 半径 15 mm 球头 | 8 | 0.410 | 0.183 | 1.476 |
| 半径 15 mm 球头 | 20 | 0.452 | 0.449 | 1.476 |
| 半径 15 mm 球头 | 40 | 0.415 | 0.414 | 1.469 |
| 32 × 32 mm 平头 | 40 | 0.593 | 0.570 | 1.428 |
| 半径 9 mm 球头 | 40 | 0.441 | 0.412 | 1.470 |

在 0.11 m/s 带速下，用同一组 145 拍 LEMO 关节目标回放。原薄壳在第 55 拍（1.83 秒）被左夹指穿入 57.71 mm。修正版逐一检查 580 个物理步，将机器人实际碰撞体的表面与当步变形三角网格双向比对，空间采样间距 0.75 mm。最接近时夹指仍在箱壁中面外 0.66 mm，相当于进入名义外表层 0.84 mm。扣除整箱运动后，六个箱面的最大局部内凹为 2.57 mm，其中顶面最大为 1.70 mm。箱体最高倾角为 121.2°，最终侧立在 90.1°，未完成翻面。

另外用同一冻结 AZ1 策略和种子 0 做了两次闭环检查，每次 480 拍、1920 个物理步。两次夹指均未穿过箱壁中面。一次在第 620 个物理步出现左腕相机外壳越过中面 0.37 mm，仍在名义 3 mm 壁厚内，另一次未检出相交。两次最大倾角分别为 101.3° 和 98.6°，均在 16 秒时达到时间上限，未完成翻面。

任务用壳节点拟合整箱位姿。按环境复位或补箱会同步恢复相应壳节点和内限位的位姿与速度。薄壳接触按几何估计，内限位接触使用 PhysX 接触力。AZ1 逐拍日志的 `box_link_normal_force_N` 为 `null`，因为求解器不能报告整箱的逐连杆法向力。`backing_link_normal_force_N` 只记录内限位承担的部分。

### Speed-RLT 模型与权重

模型核心已放在 [speed_rlt_native](simulation_rl_infra/rlinf/models/speed_rlt_native) 和 [dit_yuqi_native](simulation_rl_infra/rlinf/models/dit_yuqi_native)，来源记录保存在各自 `SOURCE.json`。运行时使用本仓模型代码。

```text
三路 RGB → DINOv2 / RL-token → z_rl
RGB + 实测关节 → 冻结基础策略 → 参考动作块
z_rl + 状态 + 参考动作块 + 已有偏移
  → 修正 Actor → 12 个臂关节的偏移 → 最终 14 维动作块
```

原修正 Actor 使用 3 个偏移节点插值成 30 步，默认总偏移限制 ±3°、节点相对已有偏移最多变化 ±1°；夹爪沿用基础策略。PPO 按动作块计算概率和奖励，并按环境、回合及实际执行步数维护偏移历史。

本机已下载 1114g 和 1117Li 的原始 SFT 发布包，以及公开的 DINOv2。PPO 入口使用以下资源：

```text
assets/data/model/speed_rlt/
├── actor_config.json           # 已有：修正 Actor 配置
├── dit_yuqi_random_test.json    # 已有：完整模型随机初始化测试配置
├── rl_token/best.pt            # 待提供：token 权重与归一化统计
├── dinov2-base/                # 本机已校验：HF 配置与权重 d73036b5…
├── base/reference_scripted.pt  # 待提供：真实基础策略的 TorchScript 导出
└── actor.pt                    # 可选：已训练的原修正 Actor
```

基础策略导出接口为 `reference(images, states) → (B,H,14)`，`H >= 30`；图像键为 `head_cam/left_cam/right_cam`，图像为 NCHW、float32、范围 `[0,1]`，状态和输出必须使用配置的绝对关节单位。原始 Duo 训练 checkpoint 不能直接当作该 TorchScript 文件加载。

补齐资源后可使用 `./scripts/train_rlinf.sh speed_rlt box_flip lemo`。`actor.model.actor_checkpoint` 可初始化原修正 Actor；`MODEL_PATH` 可加载兼容的模型权重；完整训练恢复使用 `runner.resume_dir`。恢复训练会重新复位仿真并重建偏移历史。

### 原始 AZ1 checkpoint 的单环境基线

[eval_az1_box_flip.py](scripts/eval_az1_box_flip.py) 通过原版 `dit_yuqi.serve_lemo.LemoPolicy` 加载 `assets/data/model/AZ1_1114g_scratch_gc14_onconv_nostill_1113jrecipe_big768x12/step_017000.pt` 和同目录的 `az1_variant.json`。从 OSS 下载的 5 个清单项均通过 SHA-256 校验。模型进程按 checkpoint 加载网络和归一化统计，执行双臂第五关节反向映射和夹爪 0–100 ↔ 0–70 映射。Isaac 进程使用任务 YAML、三路 640×400 RGB、14 维绝对关节目标和原版 SimBoard。两进程仅通过本机套接字通信。

两个冻结评测入口默认读取 [VideoLabAZ1.usda](assets/Sences/VideoLabAZ1.usda)，从 `/World/objectpoint` 释放 18 × 10 × 12 cm、50 g 的纸箱。随机物品、连续模式和重复测试均从 `az1_sim_control.scene_usd` 读取默认场景。物理步频为 120 Hz，每个 30 Hz 关节目标保持四个物理步，位置求解迭代上限为 8。评测读取场景根的 `simrl:fallenZ`，VideoLab 使用 −0.106201 m，旧仓库沿用 0.45 m。试验层通过 USD 组合继承这个阈值。

复现下文仓库进料实验时，显式传入 `--scene_usd assets/Sences/ConveyorBeltAZ1.usda`。旧仓库的可变形纸箱使用 `--scene_usd assets/Sences/ConveyorBeltSurface.usda`。独立微调脚本 `train_az1_dit_rl.py` 及其配对测试继续使用 `az1_sim_control.training_scene_usd`。

在原先的 60 Hz 冻结评估中，进料带下方的固定面板承担了停住纸箱约 93% 的重量，种子 0 运行 30 秒全程没有台面接触。恢复主场景步频后，1117Li 冻结模型的种子 0 和 1 均在第 125 拍（4.17 秒）从进料带接触紫色接驳台，4.73 秒时已完全离带落稳。两轮带窗口评估各运行 900 拍，实际耗时分别为 30.011 秒和 30.008 秒，均未达到翻面成功条件。此前直接用 Isaac Sim 时间线播放原始运动学带面的对照中，纸箱首次接触台面约为 3.42 秒。

两个冻结 AZ1 入口按 30 Hz 执行板端发布的关节目标。任务配置 [box_flip_piper.yaml](simulation_rl_infra/rlinf/configs/env/box_flip_piper.yaml) 默认将 `az1_sim_control.arm_target_speed_deg_s` 设为 `null`，沿用双臂动作布局原有的 0.15 rad/拍（约 8.59°/拍）。关节位置范围取自机器人资产，夹爪按模型开度执行。运行汇总的 `arm_target_speed_limit_deg_s` 记录仿真适配器的有效上限，默认约 257.8°/s。复现下述历史对照实验时，可显式配置 30°/s 并重启评估。

此前用 17 × 10 × 12 cm、0.10 kg 的刚性对照箱复验 1117Li。种子 0 下，箱子先从台面上方 8.47 cm 自由落下。原设置在 6.80 秒时将箱体质心横向扫出接驳台，随后输送带接住箱子。固定相同的 430 拍板端目标，只调整目标限速，箱体水平峰速从 2.32 降至 0.47 m/s。分别用各自相机观测闭环执行 430 拍，水平峰速从 2.32 降至 0.39 m/s，箱臂接触期间各连杆法向力幅值之和的峰值从 147.5 降至 54.2 N，限速后的箱体质心全程留在台面范围内。另一种子（1）的两次闭环均留在台面，限速前后水平峰速为 0.19 和 0.16 m/s，法向力峰值为 70.3 和 38.9 N。四次闭环均未完成翻面。在当前尺寸的可变形薄壳上回放种子 0 原版的 430 拍目标，各运行 1720 个物理步，壳与内限位组合质心的水平峰速从 1.02 降至 0.48 m/s。该上限约束仿真中的关节目标。关节的实测速度和箱壁接触力取决于驱动、姿态和碰撞。

本机已将相邻 DIT_Yuqi 仓库的 `az1` 分支单独检出至 `third_party/DIT_Yuqi_az1`（`6f12995`），Speed-RLtoken 使用 `b325f81`。在其他机器上需准备这两份源码和模型解释器；本机模型进程使用 Transformers 4.51.3。以下命令每次创建独立结果目录。

```bash
source scripts/lab3_env.sh
export OMNI_KIT_ACCEPT_EULA=yes
export PYTHONPATH="$PWD/third_party/DIT_Yuqi_az1/src:$PWD/../Speed-RLtoken/src:$PYTHONPATH"
"$SIMRL_PYTHON" scripts/eval_az1_box_flip.py --device cuda:0 --viz none \
  --policy-python "$HOME/miniconda3/envs/py311/bin/python" --seeds 0 1 2 --steps 240 --video
```

每次推理生成 50 拍参考动作；30 Hz 队列余量降到 20 拍时再次请求，速度为 1，RTC 窗口为 20 拍，平滑窗口为 7。为便于同种子比较，板端与服务端均按 65 ms 推理耗时外加 40 ms 网络耗时推进仿真时钟。每个回合重置场景、队列与服务端 RTC 历史；种子控制 Duo 采样，箱子初始位置来自同一 USD。

可用 `--checkpoint` 指定其他原始 AZ1 权重，入口自动读取同目录的 `az1_variant.json`。对于使用历史头部图像的模型，`board.requests.json` 的 `lag_ms` 记录所用图像距本次请求的仿真毫秒数，`lag_fallback` 表示该请求是否因没有匹配的历史帧而使用当前帧。

本次将交接台台面选作有效落点，配置在任务 YAML 的 `az1_baseline`。箱子需触台、脱离机器人、局部 +Z 在世界 Z 的分量小于 −0.8，并满足速度限制连续 3 拍。每箱首次完成奖励 1，全部完成奖励 3，掉落惩罚 3。初始时间成本为每仿真秒 0.01。每拍结束时读取 PhysX 的箱体与机器人、带板、台面的成对法向力。LEMO 使用资产中定义的头部和双腕鱼眼相机，安装位姿和相机节点名称见下文机器人配置。

`summary.json` 记录各回合成功、掉落或超时、腕部至箱体原点距离、接触拍数、关节目标限幅比例和冻结参数摘要。`steps.jsonl` 记录每个控制步。`replay.npz` 按单回合保存决策时刻和 reset 前最终观测对应的参考块、实测双臂状态、零修正偏移、区间内实际下发的目标、奖励和终止原因。按 `tick[i]:tick[i+1]` 取可变长动作区间，回报逐拍折扣，终止的 bootstrap 系数为 0，超时保留 `gamma ** steps`。三路 JPEG 与决策时刻一一对应。`--video` 另存 30 Hz 的头部、左腕、右腕同步视频。

同一 USD 初态下，两个冻结 SFT 都以策略种子 0、1、2 各运行 24 秒。1114g 三次均超时，均未检测到机器人触箱。1117Li 使用 `AZ1_1117Li_ft1114g_lag31_d1116/step_008000.pt`，种子 1 有 55 拍触箱，触箱期间箱子始终受台面支撑，最大倾角 3.9°。其余两个种子未触箱。1117Li 同样三次均超时。每回合 24 次控制请求中，第一次使用当前头部帧，其余 23 次取到 1.000 或 1.133 秒前的头部帧。两轮结果分别保存在 `outputs/az1_baseline/1114g_24s_replay` 和 `outputs/az1_baseline/1117Li_24s_replay`。1114g 独立的 8 秒补测中有一个回合触箱 6 拍，未形成翻转。

提供训练好的 `--rl-token /path/to/best.pt` 后，入口按 token 内嵌摘要核对本地 DINOv2，并把冻结编码器输出写入回放的 `z_rl`。这两个 OSS 发布包仅含基础策略。正例测试分别验证了机器人触箱信号和落台成功信号。当前原始 AZ1 入口用于冻结评测和回放采集；在线 TD3 的持久 Learner、Actor 权重同步及速度 Critic 训练仍待接入。

### LEMO 冻结 SFT 策略翻包成功率（1117Li）

[eval_az1_dit.py](scripts/eval_az1_dit.py) 从 DIT_Yuqi 的 `az1` 分支加载 `LemoPolicy` 和 `BoardMirror`，默认权重为原始发布包 `AZ1_1117Li_ft1114g_lag31_d1116/step_008000.pt`。本机检出目录为 `third_party/DIT_Yuqi_az1_1117`，提交为 `8a8d8d0`。可用 `--dit-repo` 选择其他兼容检出。入口直接向 Isaac 关节适配器发送板端拼接、限幅后的 14 维绝对目标。在执行前后计算冻结参数摘要，同时检查已加载模块，核验整个测试未导入 `speed_rltoken` 或 `dit_yuqi.rlt`。

```bash
source scripts/lab3_env.sh
OMNI_KIT_ACCEPT_EULA=yes OMP_NUM_THREADS=4 "$SIMRL_PYTHON" scripts/eval_az1_dit.py \
  --device cuda:0 --viz none --episodes 100
```

1201cm 使用 DIT_Yuqi 的 `az1-mem` 推理代码。策略从此前的推理请求中选取最接近 31、62 个控制拍前的头部画面和关节状态（30 Hz，时间容差 0.25 秒）。每回合首个请求使用当前头部画面和零关节差分。当查询时刻早于回合起点，使用首个请求的头部画面，关节差分取当前状态减去首个状态。例如第 34 拍请求时，62 拍历史取第 0 拍，31 拍历史的目标是第 3 拍，当前请求节奏下最近的样本也是第 0 拍。回合内若丢失历史且超过容差，该档使用当前画面和零差分。每次复位同时清空两种历史与起始时间。

基于提交 `44fe1ae` 新建检出时，在本仓库根目录依次应用下面两个补丁。已应用重置补丁的检出只需第二条。评测通过 `--dit-repo third_party/DIT_Yuqi_az1_mem` 选择该代码。[回合重置补丁](patches/dit_yuqi_az1_mem_reset.patch) · [开局历史取样补丁与回归测试](patches/dit_yuqi_az1_mem_warmup.patch)

```bash
git -C third_party/DIT_Yuqi_az1_mem apply "$PWD/patches/dit_yuqi_az1_mem_reset.patch"
git -C third_party/DIT_Yuqi_az1_mem apply "$PWD/patches/dit_yuqi_az1_mem_warmup.patch"
```

**1128cm 与 1201cm_az3p50 的原图对照评测**使用同一份 `az1-mem` 源码。1128cm 对应发布目录 `AZ1_1128A_Mg_d1128_cmdlabel`，1201cm_az3p50 对应 `AZ1_1201cm_az3p50_Mg_d1128az3`，两者都取第 2000 步。下载整个发布目录，核验发布清单，并给推理进程显式设置 `AZ1_HEADMASK=off`。下面的命令对两个模型使用相同的默认场景和三个策略种子。

```bash
source scripts/lab3_env.sh
(
  set -e
  export AZ1_HEADMASK=off OMNI_KIT_ACCEPT_EULA=yes OMP_NUM_THREADS=4
  for model in AZ1_1128A_Mg_d1128_cmdlabel AZ1_1201cm_az3p50_Mg_d1128az3; do
    dir="$PWD/assets/data/model/$model"
    mkdir -p "$dir"
    ossutil cp -ru "oss://quic-pre-train/yangyuqi6618/checkpoints/az1/$model/" "$dir/"
    (cd "$dir" && sha256sum -c SHA256SUMS)
    "$SIMRL_PYTHON" scripts/eval_az1_dit.py --checkpoint "$dir/step_002000.pt" \
      --variant "$dir/az1_variant.json" --dit-repo third_party/DIT_Yuqi_az1_mem \
      --wall-clock --no-video --seeds 0 1 2 --device cuda:0 --viz none
  done
)
```

`--wall-clock` 在每次采集观测后用真实单调时钟给推理请求打时间戳，并将模型返回的延迟写入每轮的 `inference.jsonl`。原有评测默认使用控制拍数除以 30 的仿真时间。`--no-video` 省去逐拍录像渲染，保留决策用三路 RGB。检查各轮 `realtime_factor` 是否接近 1，再按请求核对 `lag_fallback`、`lag_ms_all` 和 `state_lag_ms`。回合积累足够历史后，第一项应为 `false`，后两项各有两档，目标分别是 1033、2067 ms。源码匹配容差为每档 ±250 ms，某档为 `null` 表示没有匹配样本。`lag_fallback` 仅反映第一档。首个请求和开局不足 62 拍的历史应单独统计。

本仓直接调用的 `44fe1ae` 版本没有解析 `AZ1_HEADMASK` 的分支。两份发布的 variant 均使用无掩膜的头图缩放。需要做 `AZ1_HEADMASK=az3` 加测时，须使用实际实现 AZ3 掩膜的服务，并核验进入编码器的头图。

每轮最多 **30 秒仿真时间**（30 Hz，共 900 拍）。成功要求在同一个控制拍测得**白色面单朝上，且右侧出料带实际承托物品**。面单在箱体局部 +X 面，朝上容差为 30°。右侧出料带是接驳台旁 `SplitBeltConveyor` 的两条平行黑带 `Part_171` 和 `Part_045`，源带面路径配置在任务 YAML 的 `az1_sim_control.label_trial_target_belts`。箱心须在两条带面的整体水平轮廓内且高于带面。刚体纸箱按实测位姿计算旋转后的最低点，箱底到带面的间隙最多为 2 mm，且两条带对箱体的合计向上法向力至少达到箱重的一半（50 g 纸箱约 0.245 N）。对可选薄壳模型，用贴合目标带面的节点围住箱体及内限位质心投影来估计承托。纸箱可随带移动，第 900 拍仍可成功。达标前掉落记为失败，到时仍未达标记为超时。每轮结束后自动复位场景、双臂、动作队列和策略历史。

**沿进料带横向测试中箱**。给冻结评测入口传 `--box-line-trials trials.json` 可按指定位置和面向测试 21 × 11 × 14 cm、60 g 的 `box_21`。以下计划会以同一个策略种子测试两个点位。此模式在 VideoLab 使用独立的进料带基准点 `/World/LineInfeed`，在仓库使用 `/World/Object_point`。横向偏移相对该点，单位为米，正值表示面向输送方向时的左侧。`heading_sign: 1` 令箱体局部长轴 +Y 顺着带速，`-1` 令其反向。`top_face` 指向上的箱体局部面，可取 `+X`、`-X`、`+Z` 或 `-Z`。面单在 +X 面。

```json
[
  {"offset_m": 0.0, "top_face": "+Z", "heading_sign": 1, "seed": 0},
  {"offset_m": 0.175, "top_face": "+Z", "heading_sign": 1, "seed": 0}
]
```

```bash
source scripts/lab3_env.sh
OMNI_KIT_ACCEPT_EULA=yes OMP_NUM_THREADS=4 "$SIMRL_PYTHON" scripts/eval_az1_dit.py \
  --box-line-trials trials.json --device cuda:0 --viz none
```

每批支持 1 至 8 轮，按输入顺序写入 `trial_000/` 等目录。每轮保存三相机视频、实测释放与终止位姿、逐拍轨迹及操作台向上法向力 `worktop_up_force_N`。失败回合另存同一终止拍的头部、左腕、右腕原始 PNG。

五种物品都从生成点的位姿释放。纸箱的白色面单在局部 +X 面，软袋面单在局部 +Y 宽面，评测用该区域 160 个碰撞三角面的面积加权法线估计弯曲后的朝向。软袋承托由碰撞表面的接触区域和体积质心投影估计。物品抽样用生成脚本的种子，策略采样用评测入口的种子。

`--episodes 100` 使用种子 0 至 99，默认运行 3 轮。也可用 `--seeds 3 7 11` 复现对应的初态，或用 `--steps` 覆盖每轮步数。终端打印成功轮数、总轮数与成功率。默认结果目录为 `outputs/az1_baseline/dit_eval_*/`，`summary.json` 中的 `success_rate` 为成功轮数除以总轮数（0–1），`falls` 和 `timeouts` 分别统计掉落和超时。每轮的 `seed_*/result.json` 记录实测起始箱心位姿 `placement.center_pose_xyz_xyzw`、物品变体与生成点、终止原因和仿真秒数。`steps.jsonl` 逐拍记录面单法线的竖直分量 `label_up_z`、箱心是否在目标带上方 `target_belt_center_over`、承托判定 `target_belt_support`，以及刚体箱底到带面的间隙 `target_belt_bottom_gap_m` 和实测向上法向力 `target_belt_up_force_N`。

无窗口批量评测（`--viz none`）每个仿真进程最多运行 8 轮。每批校验模型参数摘要，进程异常退出时用相同种子重试该批一次。汇总前核对各批的模型、判据及参数一致，并按种子各计一次。已完成批次的回合保存在指定结果目录中。

批量评测默认自动保存每个成功回合的 `seed_*/cameras.mp4`。视频由 FFmpeg 以 30 fps 编码，从左到右依次是头部、左腕、右腕视角。每个控制步结束后采一帧，最后一帧对应终止判定。超时和掉落回合的临时录像会自动清除。加 `--video` 可保留所有回合。每轮 `result.json` 和汇总 `summary.json` 的回合记录都包含 `video_path`，路径相对于本次运行的输出目录，未保留录像时为 `null`。

模型使用 `speed=1.0`、连续夹爪、平滑窗口 7、RTC 20 和 30 Hz。推理和网络的模拟时延分别为 65 ms 和 40 ms。每个种子单独保存逐拍关节目标与实测状态、箱体倾角和接触标记。运行汇总还包含模型和源码路径、SHA-256 及板端参数。

要在 Isaac Sim 里观察 1117Li 持续尝试，可在仓库根目录运行

```bash
source scripts/lab3_env.sh
OMNI_KIT_ACCEPT_EULA=yes OMP_NUM_THREADS=4 "$SIMRL_PYTHON" scripts/eval_az1_dit.py \
  --device cuda:0 --viz kit --continuous
```

`--continuous` 启动时复位一次。此后，双臂以 30 Hz 执行队列中的关节目标，队列余量降到预取阈值时，模型使用最新的三路相机观测、关节状态及所需的历史头部图像生成下一段动作。只要当前箱子还在场内且未达到翻面成功条件，策略就一直尝试。成功或掉落时，仿真将该箱体放回 USD 定义的来料位作为下一件包裹，并重新计分。双臂保留当时的关节状态，动作队列和模型历史跨包裹延续。

在视口里可暂停或继续播放，在启动终端按 `Ctrl+C` 结束。每次运行使用独立的 `outputs/az1_baseline/dit_continuous_*` 目录，`seed_0/progress.jsonl` 每 10 秒仿真时间及每次补料时记录推理请求数和箱子结果。种子默认为 0，可用 `--seeds 1` 等指定单个种子。需要保存整段三相机录像时加 `--video`。

实时窗口以 1 倍速为目标。推理期间控制板继续消费已有动作，决策时采集三路 640 × 400 图像。控制与物理按固定步长执行，视口刷新频率根据每拍剩余时间调整。使用 `--continuous --steps 900` 可运行 30 秒仿真后自动退出。进度日志和回合结果中的 `wall_seconds` 是控制循环实际耗时，`realtime_factor` 等于仿真秒数除以实际秒数。批量评测和开启 `--video` 的连续播放每拍都渲染三路相机，实际运行倍速受显卡负载影响。

### 无权重工程测试

只验证无权重完整链路时使用：

```bash
./scripts/test_speed_rlt.sh
```

该脚本执行专项测试、完整模型 GPU 推理和反传，以及两环境、两轮、每轮 120 控制步的仿真 PPO。Duo、DINOv2、token 均随机初始化，使用测试归一化统计；不加载或下载模型权重，也不保存训练 checkpoint。日志写入独立的 `/tmp/simrl-dit-test.*`。此测试用于验证工程链路，不能代表任务成功率。

## 架构与每步执行

[![项目框架。遥操、脚本播放与 RLinf PPO 经两种环境接口共用关节适配器和仿真场景。](docs/box-flip-architecture.svg)](docs/box-flip-architecture.svg)

[下载高清 PNG](docs/box-flip-architecture.png)

| 模块 | 职责 |
| --- | --- |
| [envs/build.py](simulation_rl_infra/envs/build.py) | 构造遥操、脚本、RL 各自的环境配置与实例 |
| [envs/scene/catalog.py](simulation_rl_infra/envs/scene/catalog.py) | 解析场景、机型和生成点，形成 `TaskSceneSpec` |
| [envs/scene/runtime.py](simulation_rl_infra/envs/scene/runtime.py) | `SimulationContext + InteractiveScene` 的初始化、步进与复位 |
| [robots](simulation_rl_infra/robots) | 机器人资产注册、关节与夹爪映射、安装结构、相机参数 |
| [robots/action_adapter.py](simulation_rl_infra/robots/action_adapter.py) | 动作校验、单位与零偏映射、限幅和关节位置目标 |
| [envs/box_flip_env.py](simulation_rl_infra/envs/box_flip_env.py) | 读取任务物体，返回观测、奖励和终止标志 |
| [rlinf/tasks](simulation_rl_infra/rlinf/tasks) | 转换 RLinf 观测、记录指标、处理外层超时与复位 |
| [rlinf/models](simulation_rl_infra/rlinf/models) | 视觉策略、Speed-RLT PPO 及冻结特征接入 |
| [data/trajectory.py](simulation_rl_infra/data/trajectory.py) | JSON 回合与轨迹写入 |
| [tests](tests) | 动作、场景、传送带、模型、遥操等检查 |

任务环境每步执行：`校验动作 → 转换关节目标 → 写入关节目标与带面状态 → 物理步进（含摩擦接触）→ 更新场景状态 → 读取盒子位姿 → 计算奖励 → 返回关节/图像观测`。RLinf 在收集 rollout 后计算 GAE 和 returns、运行 PPO 更新，再将新权重同步给采样策略。

`SceneRuntime` 引用整份 USD，场景级重力、时间步和求解器参数由 `physics_cfg.py` 对齐。机器人和货物的质量、惯量和碰撞来自 USD。机器人根位姿按生成点的父级局部坐标挂载，复位时使用各环境的世界位姿。

场景按 USD 中已有的 prim 分别注册刚体和形变体，按环境编号批量读写。刚体箱直接提供位姿，薄壳箱用节点拟合整箱位姿。局部复位和补箱同时恢复相应的壳节点及内限位。机器人关节读写走 `Articulation`。读取资产字段时，`as_torch` 直接使用 Tensor，遇到 Isaac Lab 的 `ProxyArray` 就取其共享的 `.torch` 视图。盒子观测、奖励和关节目标在仿真设备上计算，跨步保存的位姿和可修改的控制目标使用独立存储。实现见 [rigid_bodies.py](simulation_rl_infra/envs/scene/rigid_bodies.py) 和 [sim_tensors.py](simulation_rl_infra/sim_tensors.py)。

传送带的六段水平带面各有一块不可见的平整碰撞板（`ConveyorProxy_*`）。构建场景时，从 USD 中原带面的碰撞网格和带速求出板的高度、长宽和朝向，在内存中替换原带面碰撞。每个物理步开始时，运行时将板放回安装位，给板设置该段 USD 指定的切向速度。PhysX GPU 使用禁用重力的 100 kg 动态板，将所有环境中带板的位姿和速度各批量写入一次。Newton/Kamino 使用受控的运动学板。碰撞板与相邻固定机架之间的接触被过滤，板和货物、机器人之间保留接触。

进料宽带 `WideConveyor/Belts/Part_281` 在 USD 中通过 `simrl:dischargeRoller` 指向出口钢辊 `Rollers/Part_233/Collision`。加载时保留原钢辊外观，关闭其埋在皮带里的碰撞面，将平板的下游端缩短约 4 cm 至辊轴正上方。这里用横向胶囊形刚体模拟包胶端辊，中央是圆柱面，两侧为圆头。外半径由带顶到原辊轴的高度差求得，约 4 cm。每个物理步固定辊心和轴向，给端辊施加理想恒定角速度，大小为带速除以外半径。当前带速为 0.15 m/s，对应 3.75 rad/s，辊顶与平带同速，向下游转过圆弧后表面速度带有向下分量。台面和外露机架继续与纸箱碰撞。

箱子的位移、转动和箱壁形变由求解器积分。带面和端辊靠接触摩擦输送箱子，箱子可以打滑、倾斜，也可以同时接触端辊与接驳台。离带时箱子保有当时的速度。`runtime.conveyors.status()` 返回每块板的路径、带面名和目标速度，配有端辊的带段同时报告辊路径和世界坐标系下的目标角速度（rad/s）。实现见 [conveyor.py](simulation_rl_infra/envs/scene/conveyor.py)。

多环境位于 `/World/envs/env_i/ConveyorBelt`，当前场景自动间距约 26 m；`reset(env_ids=...)` 仅复位指定环境。LEMO 关闭 PhysX 快速物理复制、逐环境解析，保留场景克隆与 GPU 批量控制。

## 配置、动作与相机

场景与机器人入口为 [box_flip_piper.yaml](simulation_rl_infra/rlinf/configs/env/box_flip_piper.yaml)：

```yaml
scene:
  usd: assets/Sences/ConveyorBelt.usd
robot:
  mode: single
  asset_id: lemo_bi
  spawn_point: /World/robopoint
  arm_spacing: 0.5
  control: joint
  self_collisions: false
teleop:
  mode: keyboard
```

当前 `robot.self_collisions: false` 关闭同一机器人内连杆及左右臂之间的碰撞。机器人与箱子、台面等外部物体继续计算接触。遥操、脚本和 RL 在下次创建场景时读取该设置。

[LEMO.usd](assets/robots/galaxea/lemo_description/usd/LEMO.usd) 默认选择 `appearance = az1_photo`。这套材质参照 AZ1 头部和腕部实拍图，为双臂配置银灰外壳、石墨色臂段、深色关节罩、银色指座和哑光黑夹指。颜色、金属度与粗糙度取自照片观感的估计值。遥操、策略脚本、RL 和两种 AZ1 冻结评测都从同一机器人资产读取材质，重新创建场景后生效。Kit 视口与 RGB 相机使用相同的外观。

需要对照 [源 URDF](assets/robots/galaxea/lemo_description/urdf/LEMO.urdf) 时，在 Kit 中选中机器人根节点，将 `appearance` 变体切换为 `urdf`，即可查看原始灰色配色。两套外观共用网格和物理参数。重新运行 `convert_galaxea_usd.py --models LEMO` 会一并生成这两个变体，照片材质参数见 [lemo_appearance.py](scripts/lemo_appearance.py)。

标准 `LEMO.usd` 的 21 个碰撞网格全部使用有符号距离场（SDF），包括底座、两侧臂座、12 个臂段、4 个夹指和两个腕部相机外壳。源 CAD 中相交的零件按外表面合并，头部相机外壳随底座参与碰撞。PhysX GPU 从碰撞网格生成稀疏 SDF，最长轴分辨率为 256，子网格边长为 6。Newton 使用同一碰撞几何生成原生 SDF，最大分辨率为 256。渲染继续使用源 CAD 的视觉网格。[碰撞网格生成脚本](scripts/prepare_lemo_collision_usd.py) · [标准资产验证报告](assets/robots/galaxea/lemo_description/usd/LEMO.validation.json)

遥操、冻结策略和 RL 在下次加载 `lemo_bi` 时使用该资产。对于 PhysX 形变纸箱，释放与接触评分会将箱壁三角面与当前连杆的 SDF 比较，以区分伸入凹槽和实际接近碰撞表面。自碰撞开关仍由任务 YAML 的 `robot.self_collisions` 控制。

`arm_spacing` 是左右臂座中心距，单位米；`null` 保留源资产间距。目前 LEMO / Piper 双臂有安装关节元数据，OpenArm 未提供该间距适配，切换时需要将该项设为 `null`。调整只作用于内存 stage，完整运动链、关节锚点与腕相机一起移动。

VideoLabAZ1 的 LEMO 使用 `robot.arm_spacing_by_scene.lemo_bi` 中的 **0.552 m**。该值来自 20261116 真机回放中两块安装板内侧接缝的图像拟合，相对 0.500 m 的中心距，左右安装点沿机身横向各向外移动 26 mm。匹配采用 USD 图层实际路径，派生场景按本层到子层的顺序继承首个匹配值。未匹配的场景和其他机型继续使用 `robot.arm_spacing`。修改中心距不改变机身位姿或头相机外参。

动作按受控臂逐一拼接 `[关节目标..., 夹爪开度]`。当前 LEMO / Piper 双臂为 14 维，OpenArm 双臂为 16 维；单臂布局也可配置。适配器执行方向、零偏和夹爪行程映射，并限制关节目标每步变化，默认上限 `0.15 rad`。策略接口返回 `(H,D)`，环境每步接收 `(B,D)`，单环境可传 `(D,)`；维度不符或非有限值会报错。

动作配置按布局命名：[dual_joint.yaml](simulation_rl_infra/rlinf/configs/action/dual_joint.yaml) 默认控制左右臂、共 14 维；[single_joint.yaml](simulation_rl_infra/rlinf/configs/action/single_joint.yaml) 默认仅控制左臂、共 7 维。关节名称与夹爪行程由所选机器人资产解析，`gripper_range: [0, 100]` 表示配置行程的开度百分比。MLP 可通过 `action@joint_action=single_joint` 切换单臂；Speed-RLT 固定要求双臂 14 维。切换到不同关节数的机型时，仍需调整声明的动作维度并核对模型兼容性。

配置在三条线路中的使用方式仍有差异：

| 配置 | 当前消费方式 |
| --- | --- |
| 场景 / 机器人 | 三条线路都通过任务配置解析 |
| 动作 | 遥操与脚本从资产推导；PPO 显式引用 [action](simulation_rl_infra/rlinf/configs/action) 配置 |
| 相机 | LEMO 遥操、脚本和 Speed 直接读取机器人 USD 的内置相机，观测映射见 [speed_three_rgb.yaml](simulation_rl_infra/rlinf/configs/cameras/speed_three_rgb.yaml)；MLP 关闭 |
| 奖励 | MLP / 脚本使用 `FlipRewardCfg` 默认值；Speed 加载独立奖励 YAML |
| 物理后端 | 三条线路默认读取任务 YAML 的 `physics.backend` 和 `physics.parser`。RLinf 的 [physics.yaml](simulation_rl_infra/rlinf/configs/physics.yaml) 引用这两个值，并接受 Hydra 命令行覆盖 |

LEMO 遥操、脚本播放、AZ1 评测和 Speed-RLT 都从机器人 USD 的三个相机节点取图。相机外参来自 [LEMO.urdf](assets/robots/galaxea/lemo_description/urdf/LEMO.urdf) 中的固定安装关节与光学坐标系，转换器将描述包的内参和畸变标定写入 USD。运行时直接绑定这些节点。旧版按录像手工拟合外参、对比相机 gap 和测量光心间隙的诊断流程已移除。节点名称表示安装位置，策略通过下表的观测键取图。

| 安装位置 | Isaac Sim 相机节点 | 策略观测键 |
| --- | --- | --- |
| 头部 | `head_camera` | `head_rgb` |
| 左腕 | `left_wrist_camera` | `left_wrist_rgb` |
| 右腕 | `right_wrist_camera` | `right_wrist_rgb` |

任务按 640×400 渲染原始宽高比的鱼眼图像。默认策略输入将整帧缩放至 224×224，输出形状为 `(B,224,224,3)`、类型为 `uint8`。AZ1 评测入口请求 640×400 图像。每个克隆环境读取本环境机器人上的相机。腕部视角随末端运动，重新创建场景即可加载更新后的资产。

LEMO 标准 USD 可在 Isaac Sim 中通过 **File → Open** 单独打开，默认 prim 为 `/LEMO`。双臂保留源模型的 0.75 m 臂座中心距。两侧腕部外壳使用源包的 `camera_link.STL` 生成视觉和碰撞网格，随各自的 `arm_link6` 刚体运动。头部外壳已包含在底座 STL 中。六个相机安装及光学坐标系作为固定 Xform 随连杆运动，19 个动力学刚体的质量和惯量取自 URDF。两侧主动指的驱动力上限均来自 URDF，当前为 3 N。右主动指的刚度为 6000 N/m、阻尼为 28 N·s/m，取自项目先前的录像拟合。

相机节点分别位于对应的 `head_camera_optical_frame`、`L_camera_optical_frame` 和 `R_camera_optical_frame` 下，在 Isaac Sim 视口可按表中的节点名选择。三台相机使用描述包的 1920×1200 OpenCV 鱼眼标定。头部光轴相对底座下倾 59°，双腕光轴相对对应的 `arm_link6` 下倾 28°。头部相机的近裁剪面设为 30 mm，以避开底座网格中的不透明镜片。网格、材质和相机参数均内嵌在该 USD 中。[源标定](assets/robots/galaxea/lemo_description/config/camera_metadata.yaml) · [资产验证结果](assets/robots/galaxea/lemo_description/usd/LEMO.validation.json)

## 奖励与任务结束

运行时使用 [TensorFlipRewardTracker](simulation_rl_infra/tasks/box_flip/reward.py)，根据实际发现的所有任务盒子计算奖励。

| 条件 | MLP / 脚本默认 | Speed-RLT |
| --- | --- | --- |
| 翻面阈值 | `up_z < 0.5` | `up_z < -0.8` |
| 最大线速度 | `0.05 m/s` | `0.35 m/s`，允许随传送带平移 |
| 最大角速度 | `0.25 rad/s` | `0.25 rad/s` |
| 连续稳定步数 | 3 | 3 |
| 掉落高度 | 箱心 `z < 0.45 m` | 箱心 `z < 0.45 m` |

朝向进度奖励为 `sum(previous_up_z - current_up_z)`；每箱首次稳定翻面 `+1`，所有盒子同时满足稳定条件后额外 `+3` 并返回 `terminated`。任一盒子掉落时本步奖励为 `-3` 并返回 `terminated`；超时返回 `truncated`。回合结束后不重复发奖。

常规 PPO 的成功规则未检查机器人接触或指定落点。原始 AZ1 单环境基线额外检查台面支撑与脱手，遥操使用独立的零奖励链路。

## 数据、评测与当前边界

翻箱遥操及翻箱脚本正常退出写入 `EpisodeRecord` JSON：包含任务、机型、种子、动作布局与标定，以及逐步动作、奖励、done 和 success。默认目录是 `outputs/demos/full`，失败的脚本回合写到 `outputs/demos/failed`。

上述翻箱入口的 `observation` 只写入步号，尚未保存 RGB、完整本体观测、视频或完整状态转移。遥操的 success 保持为假，不能按该字段判断演示质量。项目 JSON 轨迹与 RLinf 的训练张量、日志和 checkpoint 是不同的输出链路。

```bash
# 不启动仿真：检查关节动作、资产适配、任务奖励和 RLinf 接线
"$SIMRL_PYTHON" -m pytest -q tests/test_joint_actions.py \
  tests/test_robot_asset_adapter.py tests/test_box_flip.py
```

实际策略评测使用上文的 AZ1 入口，抓放结果由逐步轨迹和实测接触评分。[物理门禁接口](simulation_rl_infra/eval/physics_gate.py)仍保留；当前演示入口未自动采集它需要的全部物理指标，接口检查不能代替任务成功验证。

VA / VAL 保留了自定义视觉策略与权重接口，但 `train_rlinf.sh` 的公开模型选项只有 `mlp` 和 `speed_rlt`。Offline / Hybrid RL 仍主要是模板和配置接口，演示数据到离线训练的闭环尚未接通。Newton 原生解析器和 Kamino 已通过翻箱场景验证。Newton 的 MuJoCo Warp 组合在本任务尚未实测。

## 资产与开发入口

| 路径 | 用途 |
| --- | --- |
| [assets/Sences](assets/Sences) | 任务场景与流水线资产 |
| [assets/robots/atom](assets/robots/atom) | Atom [整机](assets/robots/atom/atom_robot.usd)含轮式底盘、双臂和双手。[左手](assets/robots/atom/hands/left.usd)和[右手](assets/robots/atom/hands/right.usd)也可独立加载。 |
| [assets/robots/galaxea](assets/robots/galaxea) | LEMO 等本地机器人 URDF、网格和生成 USD |
| [assets/robots/piper](assets/robots/piper) | Piper 单臂与双臂资产，使用 DAE 自带的外壳、关节和夹爪分区材质 |
| [assets/objects](assets/objects) | 场景物体与引用资源 |
| [assets/data/model/speed_rlt](assets/data/model/speed_rlt) | Speed 配置、DINOv2 与 RL Token 权重位置 |
| [scripts](scripts) | 环境安装、交互、训练和 USD 转换工具 |
| [AGENTS.md](AGENTS.md) | 开发约束与修改约定 |

OpenArm 通过 Isaac Lab 资产配置解析远程资源；已有 Factory / YCB / KLT 等资源工具不代表这些任务已注册。新机型通过 `register_robot_asset()` 注册资产规格与 Articulation 工厂，再核对控制和模型接口。

Piper 的源文件 [piper_gripper.urdf](assets/robots/piper/piper_gripper.urdf) 通过相对路径引用 DAE，颜色来自网格内的材质分区。Isaac Sim 使用 USD 中的 OmniPBR 材质，通用 USD 查看器可读取对应的 `UsdPreviewSurface`。在 `visual` 上添加整条连杆的颜色会覆盖分区配色。

Piper 源资产修改后重跑 `prepare_piper_dual_urdf.py` 与 `convert_piper_usd.py`。核对新导入的外观时，可给转换脚本传 `--usd-dir /tmp/piper-preview`，在独立目录生成 Lab 3 分层 USD。当前仓库使用的 [双臂资产](assets/robots/piper/piper_dual.usd) 保留任务所用的固定安装关节路径。

单臂 Piper 的 `J8.dae` 带有两枚独立装饰三角面，其中一枚比正常指面多伸出约 21 cm。抓放使用指身和指腹的 1836 个源三角面生成 `link8` 接触凸包，视觉继续使用完整 CAD。运行 `"$SIMRL_PYTHON" scripts/prepare_piper_finger_collision.py` 可重建当前单臂 USD 物理层中的这处碰撞几何。[生成脚本](scripts/prepare_piper_finger_collision.py)

单独重建 LEMO 时，在仓库根目录运行以下命令。转换器读取 `lemo_description` 下的 URDF、STL 和相机标定，制作 SDF 碰撞外壳并输出 `usd/LEMO.usd` 及同目录验证报告。制作网格需要在 lab3 解释器中安装 `trimesh`、`scipy`、`vtk`、`open3d` 和 `pymeshfix==0.18.1`。直接加载已生成的 USD 只需要仿真环境。

```bash
source scripts/lab3_env.sh
OMNI_KIT_ACCEPT_EULA=yes "$SIMRL_PYTHON" scripts/convert_galaxea_usd.py --models LEMO --viz none
```

流水线的转换、拆分和带速配置工具分别为 `convert_assembly_line_usd.py`、`split_assembly_line_usd.py`、`configure_pipeline_conveyors.py`，它们属于资产制作流程，不在每步仿真循环中。

[workspace.usd](assets/Sences/workspace.usd) 是流水线现场的高斯点云，可在 Isaac Sim 中直接打开或引用。场景采用 Z 朝上、米制坐标，点云已绕原 X 轴翻正并等比缩放至 0.14 倍。宽输送带两侧黄色护栏的中心距约 1.047 m，对应 [pipline.usd](assets/Sences/pipline.usd) 中的 1.050 m。默认视角对准输送带，完整扫描范围还包含周围工位和远处散点。

[VideoLab.usd](assets/Sences/VideoLab.usd) 是按现场视频 `video_20261214_103613.mp4` 搭建的房间。在项目的 Isaac Sim 环境中用 **File → Open** 打开它，按 **Play** 启动传送带。可将动态刚体放在带面上观察输送，任务纸箱由评测层加载。场景沿用 [conveyor_playback.py](assets/Sences/conveyor_playback.py)，依赖本仓库的 Python 包和 Isaac Sim 的 `omni.behavior.scripting.core` 扩展。只在确认本地脚本可信后允许执行。脚本在会话层创建六块不可见碰撞板和出口滚轮，每个物理步只控制带板与滚轮。带速目标为 0.15 m/s，纸箱靠接触摩擦移动，黑色带面纹理保持静止。

[评测层](assets/Sences/VideoLabAZ1.usda) 直接叠加在这个房间上。它关闭时间线脚本，沿用 Isaac Lab 自身的传送带驱动，启用与仓库相同的接驳台封闭碰撞网格，只生成一件任务物品。评测层的 `/World/robopoint` 和 `/World/Object_point` 分别引用源场景中手摆的 `/World/robotpoint` 和 `/World/objectpoint`，直接继承完整位姿。调整纸箱释放位置时只需移动 `objectpoint`，机械臂的生成位置和朝向始终由 `robotpoint` 决定。

在仓库根目录运行下面的命令即可录制一轮三相机评测。显存紧张时可给 `eval_az1_dit.py` 加 `--policy-device cpu`，物理和相机仍使用 GPU。CPU 推理较慢，数值和采样结果可能与 CUDA 不同。

```bash
source scripts/lab3_env.sh
OMNI_KIT_ACCEPT_EULA=yes OMP_NUM_THREADS=4 "$SIMRL_PYTHON" scripts/eval_az1_dit.py \
  --device cuda:0 --viz none --seeds 0 --video
```

`/World/pipline` 按 1:1 引用 [pipline.usd](assets/Sences/pipline.usd)，保留原文件的米制坐标、Z 轴朝向和原点，没有附加平移、旋转或缩放。流水线沿 X、Y、Z 的外廓尺寸为 4.807157 × 4.162400 × 1.227820 m。地面与流水线最低点齐平，世界 Z = −0.613910 m。宽带表面世界 Z = 0.234014 m，接驳台面世界 Z = 0.196910 m。放置物体时可直接使用原流水线的世界坐标。

房间以流水线 CAD 和现场点云估算布局，墙体、顶棚及相邻办公区未做实测标定。点云无需随场景加载。迁移播放场景时保留同目录的 `pipline.usd`、`conveyor_playback.py`、`materials/assembly_line/` 和 `materials/video_lab/`。地面、墙体和桌面等有静态碰撞，部分小件仅供显示。评测还需项目中的物品、机器人资产和策略权重。
