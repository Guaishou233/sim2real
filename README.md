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

```bash
# 在仓库根执行
./scripts/install.sh
# 或
pip install -e .
```

设置 Isaac Lab 根路径（独立检出时必填）：

```bash
export SIMRL_ROOT=$PWD
export ISAACLAB_PATH=/path/to/IsaacLab   # 若嵌在 IsaacLab/simulation_rl_infra 可省略
```

## 快速验证

```bash
python scripts/smoke_check.py
python scripts/eval_task.py --task pick_place --episodes 10
python scripts/eval_task.py --task pick_place --mode physics
```

## 仿真 Rollout / 完成态视频

```bash
conda activate env_isaaclab
export PYTHONPATH=$SIMRL_ROOT:$ISAACLAB_PATH/source/isaaclab:$ISAACLAB_PATH/source/isaaclab_tasks:$ISAACLAB_PATH/source/isaaclab_assets:$ISAACLAB_PATH/source/isaaclab_rl:$PYTHONPATH

# 单条：脚本策略完成任务并录制（默认 1440×840 @ 30fps，物理门禁硬失败）
"$ISAACLAB_PATH/isaaclab.sh" -p "$SIMRL_ROOT/scripts/record_one_video.py" \
  --task pick_place --robot piper --policy scripted \
  --headless --enable_cameras --require_physics --save_trajectory

# 核对 _WS_* 裁剪盒，并显示物体/目标/末端坐标轴；不传 --workspace_guide 则两者都不画
"$ISAACLAB_PATH/isaaclab.sh" -p "$SIMRL_ROOT/scripts/record_one_video.py" \
  --task pick_place --robot piper --policy scripted \
  --headless --enable_cameras --workspace_guide --steps 80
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

```bash
"$ISAACLAB_PATH/isaaclab.sh" -p "$SIMRL_ROOT/scripts/teleop_demo.py" \
  --task pick_place --robot openarm --steps 400
```

### Scripted → Robomimic BC → RSL（本仓主串通，暂不依赖 RLinf Offline）

观测用 RSL 同源 `policy` 向量；动作为关节位置（OpenArm **16D** / Piper **14D**），**不是** Lab 官方 Franka IK-Rel 7D。详见 [`docs/BC_RSL_PIPELINE.md`](docs/BC_RSL_PIPELINE.md)。

```bash
# 单组合端到端（满轨采数 → HDF5 → BC → actor 热启动 → 短 PPO）
NUM_DEMOS=5 EPOCHS=50 MAX_ITERS=100 NUM_ENVS=16 \
  ./scripts/run_bc_rsl_pipeline.sh pick_place openarm

# 或分步
NUM_DEMOS=20 bash scripts/generate_scripted_demos.sh
python scripts/demos_to_robomimic_hdf5.py --task pick_place --robot openarm
EPOCHS=50 ./scripts/train_bc.sh pick_place openarm
python scripts/export_bc_to_rsl.py \
  --dataset outputs/robomimic/pick_place_openarm/dataset.hdf5 \
  --out logs/rsl_rl/bc_init/pick_place_openarm/model_bc_init.pt \
  --task pick_place --robot openarm
BC_INIT=logs/rsl_rl/bc_init/pick_place_openarm/model_bc_init.pt \
  ./scripts/train_rsl_rl.sh pick_place openarm --run_name bc_ft_openarm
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

PPO 走同一套业务环境。训练解释器自动选用已经安装当前 `ISAACLAB_PATH` 和 isaacsim 的环境，不使用缺少仿真器的 RLinf `.venv`。需要指定时设置 `ISAACLAB_PYTHON`。在线训练只有两份模板：`simrl_ppo_va.yaml`（主相机、腕相机、本体状态）和 `simrl_ppo_val.yaml`（再加任务指令）。骨干写在模板的 `actor.model` 里。VAL 当前是 GR00T，换模型时改这份 yaml。`vla` 与 `val` 是同一个入口。日志在 `outputs/rlinf/`。

```bash
# 不启动 Isaac，只检查配置并做一次 PPO 反传
./scripts/train_rlinf.sh va pick_place piper --dry-run

# 单环境短跑。NUM_ENVS、MAX_EPOCHS、MAX_STEPS 可加大。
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
