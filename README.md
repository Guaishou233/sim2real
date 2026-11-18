# 强化学习及后训练仿真基建（`simulation_rl_infra`）

对应方案文档：

- [`docs/一期方案_V1.0.md`](docs/一期方案_V1.0.md)（一期工程落地，除 VA/VLA 真实接入与真机交互外）
- [`docs/三期建设计划与目标_V0.5.md`](docs/三期建设计划与目标_V0.5.md)

视觉与松灵 Piper 资产对齐 juyue 参考（已 vendoring 至 `assets/reference/juyue/`）：浅木色桌面、白垫台、Piper-X DAE 网格、1440×840@30fps 录制。

本目录可作为 **相对完整的独立仓库** 使用：本地资产、方案文档、演示视频与 Agent Skills 均已纳入；运行时仍需本机 Isaac Lab / Isaac Sim + Nucleus（见 [`docs/STANDALONE.md`](docs/STANDALONE.md)、[`docs/ASSET_MANIFEST.md`](docs/ASSET_MANIFEST.md)）。

## 已打通能力

| 模块 | 状态 | 说明 |
| --- | --- | --- |
| Pick & Place | ✅ 双臂 OpenArm + Piper | juyue 风格黄糖盒 → 白放置盒 |
| 双臂搬重箱 | ✅ 双臂 OpenArm + Piper | 物流小箱双手抬运 |
| 软体抬升 | ✅ 双臂 OpenArm + Piper | 可变形胶囊软袋抬升 |
| 拧螺丝对准 | ✅ 双臂 OpenArm + Piper | Factory M16 + 夹爪持拧（对齐 Franka Factory） |
| Robot Asset Adapter | ✅ | OpenArm Bi / Piper-X Bi（本地 `assets/robots/piper`） |
| 脚本演示策略 | ✅ | `ScriptedBimanualDemo` 可完成四任务 |
| 统一 Obs / Action | ✅ | 可配置关节目标；单/双臂维度由动作配置决定 |
| Policy Adapter | ✅ | VA / VAL 可加载权重；RLinf 里按 PPO 训练 |
| Online RL | ✅ | RLinf 适配/配置 |
| 评测 / 轨迹 / 视频 | ✅ | 4 任务 × 2 机型；成品见 `assets/demos/videos/` |

## 安装

克隆仓库后，在仓库根执行一键脚本。它会安装 [uv](https://docs.astral.sh/uv/)（若本机还没有）、准备 Isaac Lab `v3.0.0` 源码、创建 Python 3.12 的 uv 环境 `~/.venvs/lab3`，并一次装上本仓库要用的依赖：Isaac Sim 6.2、录像（moviepy）、Robomimic、RLinf、软体四面体网格（pytetwild）和 pytest。本仓库以可编辑方式装进去。RLinf 源码会复用仓库旁边已有的 `RLinf`，否则克隆到 `third_party/RLinf`，再以不改写 torch / hydra 的方式装进同一环境。

```bash
./scripts/setup_lab3.sh
```

已有 Isaac Lab 源码时直接复用，也可显式指定：

```bash
ISAACLAB_PATH=/path/to/IsaacLab ./scripts/setup_lab3.sh
```

找不到 Isaac Lab 源码时，脚本会把 `https://github.com/isaac-sim/IsaacLab.git` 的 `v3.0.0` 克隆到 `third_party/IsaacLab`（该目录已加入 `.gitignore`）。环境里已经能导入 Isaac Sim、Robomimic、Ray 和 pytetwild 时，再次运行只补本仓库、RLinf 和还缺的录像包；要按 `uv.lock` 重装依赖加 `--force`。

首次运行需要网络。Isaac Sim 轮子体积大，请预留几十 GB 磁盘。系统要求：Ubuntu 22.04+（glibc ≥ 2.35）、NVIDIA 驱动 `580.65.06` 或更新。建议先安装编译依赖：

```bash
sudo apt install git git-lfs build-essential cmake
```

日常进入环境：

```bash
source ~/.venvs/lab3/bin/activate
source scripts/env_paths.sh
# SIMRL_ROOT、ISAACLAB_PATH、SIMRL_PYTHON、PYTHONPATH
# 无界面第一次启动 Isaac Sim：
export OMNI_KIT_ACCEPT_EULA=yes
```

`ISAACLAB_PATH` 按以下顺序探测：`third_party/IsaacLab`、仓库上一级的 `platform/IsaacLab`、仓库上一级的 `IsaacLab`、以及本仓库就放在 Isaac Lab 根目录里的情况。解释器优先用已经激活的虚拟环境，否则用 `~/.venvs/lab3`（`LAB3_VENV` 可改这个路径）。

环境已经建好、只想把本仓库装进当前解释器时：

```bash
./scripts/install.sh
```

OpenArm、Factory、YCB、KLT 仍从 Nucleus 解析，见 [`docs/STANDALONE.md`](docs/STANDALONE.md)、[`docs/ASSET_MANIFEST.md`](docs/ASSET_MANIFEST.md)。

## 快速验证

```bash
source ~/.venvs/lab3/bin/activate
source scripts/env_paths.sh
"$SIMRL_PYTHON" scripts/smoke_check.py
python scripts/eval_task.py --task box_flip --episodes 10
python scripts/eval_task.py --task box_flip --mode physics
```

## 传送带翻快递盒

场景是 `assets/Sences/ConveyorBelt.usd`。遥操、策略脚本和强化学习都先读 `simulation_rl_infra/rlinf/configs/env/box_flip_piper.yaml`，从同一份配置拿到场景 USD、物理选择和机器人资产，再用 Isaac Lab 标准链路（`SimulationContext` + `InteractiveScene`）重建。USD 里没有机械臂，配置在唯一生成点 `/World/robopoint` 下挂载 `robot.asset_id` 指定的资产，位置和朝向直接继承该 USD 点位。子节点名默认取实际机型名，例如 Piper 为 `/World/robopoint/piper`，Lemo 为 `/World/robopoint/lemo`。

场景级物理由 `simulation_rl_infra/envs/scene/physics_cfg.py` 按 USD 的 `PhysicsScene` 对齐；刚体质量和碰撞只来自 USD（三只 `longbox` 的质量由 PhysX auto compute）。遥操是 `UsdTeleopEnv`，脚本和 RL 是 `UsdTaskEnv`，统一由 `simulation_rl_infra/robots/action_adapter.py` 接收关节目标。当前双臂 Lemo 的默认动作是 14 维 `[左臂6关节, 左夹爪, 右臂6关节, 右夹爪]`，关节为绝对角度（度），夹爪为 0–100 开度。关节顺序、单位、方向、零偏和夹爪映射均由动作配置决定。

`robot.control: joint` 使用关节动作，`none` 的机器人不会被自动加入动作布局。切机型时更新 Robot Asset Adapter 和动作配置，并让模型输出维度、单位及顺序与之匹配。环境不再自动裁剪、补齐或复制单臂动作到双臂。

传送带在 USD 里是「运动学 Mesh + `physics:velocity`」。这条在 Isaac Sim GUI 里正常，但走 `SimulationContext` 后的 PhysX GPU 下，运动学 Mesh 既不产生接触也不带动箱子。因此 `simulation_rl_infra/envs/scene/conveyor.py` 会在加载后把带速传送带换成静态碰撞代理（`ConveyorProxy_*`，只改内存 stage，不写回 USD），并在每步给带面上的刚体注入切向速度，复现 GUI 里盒子停在 z≈0.808、以约 0.25 m/s 沿 +Y 输送的行为。代理只做碰撞，视口中不可见；带面上的箱子姿态和横向位置被钉住（`lock_rotation` / `lock_lateral`），只沿 +Y 平移。锁定只在整块箱子都压在带面上时生效（用 USD 包围盒半尺寸判定），重心越过带边后立即交还物理，箱子自然倾翻下落，不会出现姿态瞬间跳变。

两条带之间是机械臂的工位：盒子离开上游带后完全交给物理，机械臂搬起来、在空中翻转的这一段模型一步都不写。等机械臂把盒子放到下游带面上、盒子落稳（底面贴着带面、竖直速度与角速度都很小，连续两步）才由带面**接管**，并以**落稳那一刻的位姿**为参考——翻过来的朝向和放置的横向位置都会保留，不会被「回正」。盒子被重新拿起（底面离带面超过 5 cm）、在带面上被转动超过 10°、或离开带面范围，都会立刻交还物理。判定参数在 `conveyor.py` 顶部（`HANDOFF_*`），调试可用 `runtime.conveyors.status()` 看每个盒子当前是否被接管、被哪条带接管。

```bash
source ~/.venvs/lab3/bin/activate
source scripts/env_paths.sh

# 遥操路线，在终端提示时输入 piper 或 lemo
./scripts/teleop.sh

# 也可直接选机型
./scripts/teleop.sh piper
./scripts/teleop.sh lemo

# 工作站在用时，只读主臂并验证 20 个仿真步，然后自动断开
./scripts/teleop.sh lemo --check

# 切换为键盘遥操（也兼容旧 --policy keyboard）
"$SIMRL_PYTHON" "$SIMRL_ROOT/scripts/teleop_demo.py" --robot lemo --teleop-mode keyboard

# 策略脚本：按步播放，并记录快递盒是否翻面
"$SIMRL_PYTHON" "$SIMRL_ROOT/scripts/teleop_demo.py" --policy scripted --steps 240
```

遥操方式在同一份 `box_flip_piper.yaml` 的 `teleop.mode` 配置，默认 `real_robot`，可改为
`keyboard`；命令行 `--teleop-mode` 优先于配置。两种方式都打开 Kit 视口、使用
`UsdTeleopEnv` 和已有的关节动作适配器；按 `P` 或关闭窗口保存轨迹。

LEMO 的遥操和策略脚本自动加载视觉 RL 使用的 [三路 RGB 配置](simulation_rl_infra/rlinf/configs/cameras/speed_three_rgb.yaml)。
位姿和镜头参数来自同一份机器人资产标定。`reset()` 和 `step()` 返回的 `obs["policy"]`
包含 `head_rgb`、`left_wrist_rgb` 和 `right_wrist_rgb`，每路为 `(N, 224, 224, 3)` 的 `uint8`。

真实遥操按任务 YAML 的 `teleop.stations` 将机型、仿真资产和主臂工作站绑定。现有 Python 入口的 `--robot` 也使用相同配置。

| 机型 | 仿真资产 | 输入来源 |
| --- | --- | --- |
| `piper`、`piper-x` | `piper_bi` | `rk3588s-ubuntu` 上的两只 Piper-X 主臂，按左右 USB-CAN 转接器序列号读取 |
| `lemo` | `lemo_bi` | `lemo@192.168.11.246` 的 `/left_leader_data` 和 `/right_leader_data`，每侧包含六个关节编码器和一个夹爪编码器 |

LEMO 输入在板上用现有的 ROS 2 Humble、Fast DDS 发现配置和 `g4_spi/msg/ServoStates` 订阅主臂，按标定的方向、零偏和夹爪开闭刻度转成绝对关节目标。两种机型都用 SSH 返回反馈，在仿真机本次会话的本地 ROS 2 话题中发布四路 `sensor_msgs/JointState`。仿真机需有 ROS 2 Jazzy，并能以 SSH 别名 `lemo` 和 `rk3588s-ubuntu` 登录相应工作站。板端只读，会话关闭时会断开 SSH。

正常遥操可加 `--log-joints` 对照主臂目标和仿真实测值。短测 `--check` 在无窗口模式下验证真实输入，结束后不保存演示。键盘模式不连接工作站。旧命令 `teleop_rk3588s.sh` 仍可启动 Piper-X。

如果已有单独的 ROS 发布器，可显式使用 `--teleop-station local`。它在当前 ROS 环境订阅 `teleop.real_robot.arms` 指定的话题，可用 `joint_names` 和 `gripper_names` 从同一个话题按名称取值。两种主臂工作站使用各自的本地 ROS 域和会话话题前缀。输入超过 `max_state_age_s`（默认 0.5 秒）时仿真暂停跟随，收到新鲜反馈后恢复。

键盘模式先点击仿真视口，默认控制动作布局中的第一条臂（当前为左臂），按住运动键、
松开保持目标。每对键的前者增加、后者减小关节角，速度由 `teleop.keyboard` 配置：

| 按键 | 操作 |
| --- | --- |
| `Q/A`、`W/S`、`E/D` | 当前臂的关节 1、2、3 |
| `R/F`、`T/G`、`Y/H` | 当前臂的关节 4、5、6 |
| `Z/X` | 当前臂夹爪关闭 / 打开 |
| `Tab` | 切换控制臂，终端显示当前臂及关节名 |
| 空格 | 停止并保持当前实测姿态 |
| `P` | 保存并退出 |

机型关节数多于 6 时，额外的 `U/J`、`I/K`、`O/L` 控制关节 7、8、9；启动时打印实际映射。

机型在 `simulation_rl_infra/rlinf/configs/env/box_flip_piper.yaml` 的 `robot.asset_id` 中选择；文件名保留兼容旧入口，不限制加载 Piper。当前值为 `lemo_bi`（也接受 `lemo`），遥操、脚本和 RL 默认都会加载本地 `assets/robots/galaxea/lemo_description/usd/LEMO.usd`。生成点不变，无需复制场景配置。临时选择机型也可以使用：

```bash
"$SIMRL_PYTHON" scripts/teleop_demo.py --policy keyboard --robot lemo
./scripts/train_rlinf.sh mlp box_flip lemo --dry-run
```

双臂间距由同一份 YAML 的 `robot.arm_spacing` 设置，单位米，表示两侧臂座中心距；`null` 保留资产原值（LEMO 0.75 m、Piper 0.32 m），如填 `0.90` 则对称调整到 90 cm。当前支持 LEMO / Piper 双臂，修改后重启仿真，遥操、脚本和 RL 一起生效。公共基座和生成位置不变，完整连杆、关节锚点及腕相机随各臂移动。

新增机型通过 `robots.register_robot_asset` 注册资产规格和 Articulation 工厂。训练模型的动作维度、单位与相机标定须匹配受控臂配置。

任务矩阵见 `docs/TASK_MATRIX.md`。文档索引见 `docs/INDEX.md`。

机器人碰撞统一由上述任务 YAML 的 `robot.self_collisions: true` 开启，遥操、策略脚本、
强化学习都在共享场景加载时覆盖资产原有的自碰撞开关，包含同一机器人内部的左右臂碰撞。
PhysX 与 Newton 的自碰撞字段保持一致；质量、碰撞几何及关节驱动仍沿用资产。
PhysX 按标准规则过滤直接相连的父子连杆。已有仿真进程需重新启动后才会加载此设置。
LEMO 的完整 CAD 碰撞体还包含互相穿插的内部配合件，资产适配器列出 8 组过滤对：
每侧的臂座/第二连杆、第三/第五连杆、第四/第六连杆，以及同一夹爪的两片手指。
共享 spawner 只过滤这些刚体自身的碰撞几何，保留左右臂、其他连杆及物体接触。
过滤关系在物理启动前写入每份环境的内存 stage，原始 USD 保持只读。
当前 LEMO 多物理 USD 在 PhysX 快速物理复制下，后续环境会出现关节失稳；
资产适配器因此选择每份环境单独解析物理。整份场景克隆、GPU 仿真与批量控制继续使用，
代价是多环境初始化变慢。其他机型仍按各自资产元数据选择，Newton 不应用此 PhysX 设置。

## RLinf 接入

Speed-RLtoken 的仿真 Online PPO 使用 `./scripts/train_rlinf.sh speed_rlt box_flip lemo`。当前默认资产是 `lemo_bi`，省略机型也会使用 Lemo；USD 生成点绕 Z 轴 130°，机器人完整继承该点朝向，位置不变。
原 Actor、RL-token 与 DINOv2 特征代码已移入本项目 `rlinf/models/speed_rlt_native`，PPO 只增加概率分布和 V(s) 适配。该原 Actor 固定双臂14维，通用动作适配器的单臂能力不表示原模型也支持7维。
模型配置与未来权重统一放在 `assets/data/model/speed_rlt`。新增的 DIT_Yuqi 原始 Duo 模型已移入 `rlinf/models/dit_yuqi_native`；运行 `./scripts/test_speed_rlt.sh` 可在不加载权重的情况下测试完整模型推理和仿真 PPO 链路。测试使用随机初始化及合成归一化统计，不能代表训练效果。详见 [Speed-RLT PPO](docs/SPEED_RLT_PPO.md)。

```bash
./scripts/setup_rlinf.sh
export RLINF_EXT_MODULE=simulation_rl_infra.rlinf.extension
python -c "from simulation_rl_infra.rlinf import register; print(register())"
```

PPO 走同一套业务环境。训练解释器自动选用已经安装当前 `ISAACLAB_PATH` 和 isaacsim 的环境，需要指定时设置 `ISAACLAB_PYTHON`。命令行支持 `mlp` 和 `speed_rlt`：MLP 读取 7 维箱体特征、不启相机，Speed 模型读取三路 RGB 和关节状态；两者都输出动作配置指定的关节目标，当前默认 14 维。`simrl_ppo_va.yaml` / `simrl_ppo_val.yaml` 另保留为自定义视觉策略模板，VAL 加入任务指令，已统一到关节目标语义，不再默认载入 GR00T 末端动作模型。日志在 `outputs/rlinf/`。

```bash
# 不启动 Isaac，只检查配置并做一次 PPO 反传
./scripts/train_rlinf.sh mlp box_flip piper --dry-run

# 传送带翻快递盒。场景是 assets/Sences/ConveyorBelt.usd，环境数由 NUM_ENVS 决定。
./scripts/train_rlinf.sh mlp box_flip piper
```

`num_envs > 1` 时每份环境都是 `/World/envs/env_i` 下对**整份 USD**（默认 prim `/World`）的克隆：仓库墙体、两条传送带、`Cube`、`robopoint`、三只盒子全部每环境一份（实测每环境 1782 个 prim / 681 个 mesh）。环境间距默认按场景包围盒自动给（22×22 m 的仓库 → 26 m），可用 `--env_spacing` 覆盖；多环境时视口会自动拉远框住整个网格。传送带代理按环境各自生成（局部坐标，避免环境偏移叠两次），盒子位姿、奖励、`terminated` 都按环境返回 `(num_envs, ...)`，`reset(env_ids=[...])` 只复位指定环境。实测 64 环境约 224 env-steps/s（192 个盒子、128 个带面）。

## Agent Skills

已复制到 `.agents/skills/` 与 `skills/`，说明见 [`docs/SKILLS.md`](docs/SKILLS.md)、[`AGENTS.md`](AGENTS.md)。

## 机型资产

OpenArm Bi 与松灵 Piper-X Bi 的资产适配仍在 `simulation_rl_infra/robots/`。Piper USD 在 `assets/robots/piper`。当前翻箱场景不把机械臂写进 `ConveyorBelt.usd`，而是由任务配置在唯一的 `/World/robopoint` 下加载选中的资产。当前已注册 `piper_uni` / `piper_bi`、`openarm_uni` / `openarm_bi` 和 `lemo_bi`。每条受控臂贡献“关节数 + 1 个夹爪开度”，当前默认共 14 维；只选左臂时为 7 维关节动作。

上云多卡时改这份 yaml 的 `component_placement`，并加大 `NUM_ENVS`。

## 命名迁移

| 旧 | 新 |
| --- | --- |
| `l_rl_infra/` | `simulation_rl_infra/` |
| `isaaclab_l_infra` | `simulation_rl_infra` |
| `L-Infra-*-v0` | `SimRL-Infra-*-v0` |
