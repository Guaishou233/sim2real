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
| 统一 Obs / Action | ✅ | 7D Action Chunk；VLA 主接口冻结 |
| Policy Adapter | ✅ | VA / VAL 可加载权重；RLinf 里按 PPO 训练 |
| Online RL | ✅ | RSL-RL + RLinf 适配/配置 |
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
python scripts/eval_task.py --task pick_place --episodes 10
python scripts/eval_task.py --task pick_place --mode physics
```

## 仿真 Rollout / 完成态视频

```bash
source ~/.venvs/lab3/bin/activate
source scripts/env_paths.sh

# 单条：脚本策略完成任务并录制（默认 1440×840 @ 30fps，物理门禁硬失败）
# Lab 3 不传 --viz 就是无界面；录像脚本自己打开相机渲染。
"$SIMRL_PYTHON" "$SIMRL_ROOT/scripts/record_one_video.py" \
  --task pick_place --robot piper --policy scripted \
  --require_physics --save_trajectory

# 核对 _WS_* 裁剪盒，并显示物体/目标/末端坐标轴；不传 --workspace_guide 则两者都不画
"$SIMRL_PYTHON" "$SIMRL_ROOT/scripts/record_one_video.py" \
  --task pick_place --robot piper --policy scripted \
  --workspace_guide --steps 80
# 只要裁剪盒、不要坐标轴：再加 --no_pose_guide
# 仅线框（无填充）：再加 --no-workspace_guide_fill

# 八路全部
bash scripts/record_all_videos.sh
```

可选 `--task`：`pick_place` / `bimanual_box` / `soft_lift` / `nut_thread`  
可选 `--robot`：`openarm` / `piper`（**均为双臂**）  
可选 `--workspace_guide` / `--no-workspace_guide`：可视化 `_WS_*` 裁剪盒、橙色脚本路点，以及物体/目标/末端坐标轴（默认关；`--no_pose_guide` 只关坐标轴）

成品演示（已纳入仓库）：`assets/demos/videos/*_{openarm,piper}.mp4`  
对照参考：`assets/reference/juyue/`、`assets/demos/videos/nut_thread_franka_factory.mp4`

## 采集 → 训练

键盘遥操、策略脚本演示和 RL 各自构建环境。遥操打开 `assets/Sences/ConveyorBeltdemo.usd` 并播放，物理与在 Isaac Sim 里打开该文件后点 Play 一致。脚本演示是 `ManagerBasedScriptedEnv`，训练、BC 评测和 RLinf 用 Gym 注册的 `ManagerBasedRLEnv`。键盘遥操和脚本演示没有奖励，也不会因成功或超时复位。键盘遥操默认打开 Kit 视口，没有步数上限；先点击仿真窗口，按 P 或关闭窗口后落盘。

```bash
"$SIMRL_PYTHON" "$SIMRL_ROOT/scripts/teleop_demo.py" --policy keyboard
```

### Scripted → Robomimic BC → RSL（本仓主串通，暂不依赖 RLinf Offline）

观测用 RSL 同源 `policy` 向量；动作为关节位置（OpenArm **16D** / Piper **14D**），**不是** Lab 官方 Franka IK-Rel 7D。详见 [`docs/BC_RSL_PIPELINE.md`](docs/BC_RSL_PIPELINE.md)（含 smoke/full、`wire_ok`≠`policy_ok`、异常表 A1–A16）。

```bash
# full 八组合（锚点 20/100/100，其余 10/50/50；含 soft_lift 冒烟）
PIPELINE_MODE=full bash scripts/run_all_bc_rsl_pipelines.sh

# smoke 接线（3/15/20，不做策略门禁）
PIPELINE_MODE=smoke bash scripts/run_all_bc_rsl_pipelines.sh

# 单组合 full 锚点
PIPELINE_MODE=full NUM_DEMOS=20 EPOCHS=100 MAX_ITERS=100 \
  ./scripts/run_bc_rsl_pipeline.sh pick_place openarm

# 回放必须走本仓包装（默认 SIMRL_PLAY_STEPS=300，避免官方 play 挂死）
SIMRL_PLAY_STEPS=300 ./scripts/play_rsl_rl.sh pick_place openarm \
  --checkpoint logs/rsl_rl/l_infra_pick_place/<run>/model_*.pt
```

RLinf Offline 模板仍保留：`simulation_rl_infra/rlinf/configs/train/offline_template.yaml`；Piper 变体：`rlinf/configs/env/*_piper.yaml`。

任务矩阵见 `docs/TASK_MATRIX.md`。物理审计见 `docs/PHYSICS_GEOMETRY_AUDIT.md`。文档索引见 `docs/INDEX.md`。

## Online RL（RSL-RL）

四个任务、两台机器人都可以直接开训。观测是关节、末端、夹爪和物体状态；奖励对齐各自的成功条件。日志写在 `logs/rsl_rl/<experiment>/<时间>_<robot>/`。

```bash
# task: pick_place | bimanual_box | soft_lift | nut_thread
# robot: openarm | piper
./scripts/train_rsl_rl.sh pick_place openarm
./scripts/train_rsl_rl.sh bimanual_box piper
./scripts/train_rsl_rl.sh soft_lift openarm
./scripts/train_rsl_rl.sh nut_thread piper

# 软体默认 8/16 个环境。其它任务可加大并行数、缩短试跑：
NUM_ENVS=64 MAX_ITERS=20 ./scripts/train_rsl_rl.sh pick_place openarm

# BC actor 热启动（export_bc_to_rsl.py 产出）：
BC_INIT=logs/rsl_rl/bc_init/pick_place_openarm/model_bc_init.pt \
  NUM_ENVS=16 MAX_ITERS=100 ./scripts/train_rsl_rl.sh pick_place openarm --run_name bc_ft_openarm

# 回放。HEADLESS=0 打开查看器。
./scripts/play_rsl_rl.sh pick_place openarm --checkpoint logs/rsl_rl/l_infra_pick_place/<run>_openarm/model_1500.pt
```

迭代次数默认：抓放 1500，搬箱和软体 2000，拧螺丝 3000。PPO 配置在 `simulation_rl_infra/tasks/agents/rsl_rl_ppo_cfg.py`。

## RLinf 接入

```bash
./scripts/setup_rlinf.sh
export RLINF_EXT_MODULE=simulation_rl_infra.rlinf.extension
python -c "from simulation_rl_infra.rlinf import register; print(register())"
```

PPO 走同一套业务环境。训练解释器自动选用已经安装当前 `ISAACLAB_PATH` 和 isaacsim 的环境，不使用缺少仿真器的 RLinf `.venv`。需要指定时设置 `ISAACLAB_PYTHON`。在线训练有三份模板：`simrl_ppo_mlp.yaml`（7 维本体状态，RLinf 自带 `mlp_policy`，不启相机）、`simrl_ppo_va.yaml`（主相机、腕相机、本体状态）和 `simrl_ppo_val.yaml`（再加任务指令）。VA / VAL 的骨干写在模板的 `actor.model` 里。VAL 当前是 GR00T，换模型时改这份 yaml。`vla` 与 `val` 是同一个入口。日志在 `outputs/rlinf/`。

```bash
# 不启动 Isaac，只检查配置并做一次 PPO 反传
./scripts/train_rlinf.sh mlp pick_place piper --dry-run

# 单环境短跑。NUM_ENVS、MAX_EPOCHS、MAX_STEPS 可加大。
./scripts/train_rlinf.sh mlp pick_place piper
./scripts/train_rlinf.sh va pick_place piper
MODEL_PATH=/path/to/gr00t-checkpoint ./scripts/train_rlinf.sh val pick_place openarm
```

## Agent Skills

已复制到 `.agents/skills/` 与 `skills/`，说明见 [`docs/SKILLS.md`](docs/SKILLS.md)、[`AGENTS.md`](AGENTS.md)。

## 机型与物体策略

- **机型**：OpenArm Bi（Nucleus）、松灵 Piper-X Bi（本地 `assets/robots/piper`）
- **场景**：浅木色桌 + 白垫台 + 柔和顶光（对齐 juyue）
- **参考资产**：`assets/reference/juyue/`（视频 + `piper_x_description`）
- **拧螺丝**：Factory M16；夹爪指缝持螺母 + 腕关节旋拧（对齐 Franka Factory）
- **控制**：特权物体位姿 → 路点 → DLS IK → `JointPositionAction`；指尖几何门控闩锁
- 切换机型只改 Asset Adapter / Gym ID，不改 Policy 主接口

## GR00T 强化学习

GR00T 写在 VAL 模板 `simulation_rl_infra/rlinf/configs/train/simrl_ppo_val.yaml` 里，没有单独的训练配置。单卡 PPO 使用已有 checkpoint。未设置 `MODEL_PATH` 时直接报错。视觉和语言骨干保持冻结，精度 bf16，只训练 action head，actor 与 rollout 在空闲时卸到 CPU。

```bash
MODEL_PATH=/path/to/gr00t-checkpoint ./scripts/train_rlinf.sh val pick_place openarm
```

上云多卡时改这份 yaml 的 `component_placement`，并加大 `NUM_ENVS`。

## 命名迁移

| 旧 | 新 |
| --- | --- |
| `l_rl_infra/` | `simulation_rl_infra/` |
| `isaaclab_l_infra` | `simulation_rl_infra` |
| `L-Infra-*-v0` | `SimRL-Infra-*-v0` |
