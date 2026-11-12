# 任务矩阵（`simulation_rl_infra`）

| 任务 | OpenArm Gym ID | Piper Gym ID | 交互物体 | 流程 | 成功条件 |
| --- | --- | --- | --- | --- | --- |
| Pick & Place | `SimRL-Infra-PickPlace-OpenArm-v0` | `SimRL-Infra-PickPlace-Piper-v0` | YCB 方糖盒 + KLT 箱 | 指尖夹取→抬→放入 | `object_placed_absolute` |
| 双臂搬箱 | `SimRL-Infra-BimanualBox-OpenArm-v0` | `SimRL-Infra-BimanualBox-Piper-v0` | 浅米色纸箱（juyue） | 双手侧抓→抬升→放置；竖直闩锁 | `bimanual_box_success` |
| 软体抬升 | `SimRL-Infra-SoftLift-OpenArm-v0` | `SimRL-Infra-SoftLift-Piper-v0` | 可变形橙红盒（饼干盒风格） | 双手捏取抬升（可见变形） | `object_lifted` |
| 精密拧螺丝 | `SimRL-Infra-NutThread-OpenArm-v0` | `SimRL-Infra-NutThread-Piper-v0` | Factory M16 螺母+螺栓（与 Franka 同款 USD） | 对齐 `Isaac-Factory-NutThread-Direct-v0`：持螺母→对准→下压旋入约 1.5 牙（OA 右爪；Piper 左爪+立柱）；参考 `nut_thread_franka_factory.mp4` | `nut_align_success` |

## 录制

默认分辨率 **1440×840**、帧率 **30fps**（对齐 `assets/reference/juyue/pick and place.mp4`）。默认开启物理门禁。

```bash
bash simulation_rl_infra/scripts/record_all_videos.sh
# 仅录制不断言：REQUIRE_PHYSICS=0 bash simulation_rl_infra/scripts/record_all_videos.sh
```

输出目录：`simulation_rl_infra/outputs/videos/`。成功轨 JSON：`simulation_rl_infra/outputs/demos/`。

## 环境构建

| 线路 | 环境类 | 入口 |
| --- | --- | --- |
| 遥操 | 直接打开 `assets/Sences/ConveyorBeltdemo.usd` 后播放 | `teleop_demo.py --policy keyboard` |
| 策略脚本演示 | `ManagerBasedScriptedEnv` | `teleop_demo.py --policy scripted`、`record_one_video.py --policy scripted` |
| RL | `ManagerBasedRLEnv` | `train_rsl_rl.sh`、`play_bc.py`、RLinf |

脚本演示和 RL 按各自配置安装场景。遥操打开 `assets/Sences/ConveyorBeltdemo.usd` 后播放，物理与在 Isaac Sim 里打开该文件并点 Play 一致。遥操和脚本演示没有奖励管理器，也不会因成功或超时自动复位。

## 采集 → 训练

| 阶段 | 入口 | 产出 |
| --- | --- | --- |
| 完成态视频 | `record_one_video.py --policy scripted --require_physics` | mp4 + 摘要 JSON（指标用，**非** BC 满轨） |
| 满轨采数 | `teleop_demo.py --policy scripted` / `generate_scripted_demos.sh` | `outputs/demos/full/`（`policy` obs + 16/14D 关节动作） |
| Offline BC | `demos_to_robomimic_hdf5.py` → `train_bc.sh` / `play_bc.py` | `outputs/robomimic/{task}_{robot}/dataset.hdf5` + BC ckpt |
| BC→RSL | `export_bc_to_rsl.py` + `BC_INIT=... ./scripts/train_rsl_rl.sh` | `logs/rsl_rl/bc_init/.../model_bc_init.pt` → PPO |
| Online RL | `./scripts/train_rsl_rl.sh <task> <robot>` | `logs/rsl_rl/` |
| 键盘遥操 | `scripts/teleop_demo.py --policy keyboard` | 打开 `assets/Sences/ConveyorBeltdemo.usd`，Kit 视口，无步数上限；按 P 后写轨迹 |
| Action 桥 | `ActionChunkBridge`（7D ↔ 14D；协议旁路，**非** OpenArm RSL 标签） | smoke / 单测 |
| RLinf Offline（可选） | `rlinf/configs/train/offline_template.yaml` | 另路；主串通见 `docs/BC_RSL_PIPELINE.md` |

端到端：`PIPELINE_MODE=full|smoke ./scripts/run_bc_rsl_pipeline.sh <task> <robot>`；八路：`run_all_bc_rsl_pipelines.sh` → `outputs/pipeline_report.json`（`wire_status`/`policy_status`）+ `outputs/pipeline_anomalies.md`。详见 `docs/BC_RSL_PIPELINE.md`。

遥操 / Mimic / train-rl 的阶段划分借鉴 i4h-workflow skills，任务与资产仍用本仓 OpenArm/Piper。

## 机型资产

- OpenArm：Isaac Lab 官方 Bi HIGH_PD
- Piper：`assets/reference/juyue/robots/piper_x_description` DAE 网格导入为 `assets/robots/piper/*.usd`（`config.yaml`：相对路径 + instanceable + convex_hull）
- 完成态视频：`assets/demos/videos/`；Factory 参考：`assets/demos/videos/nut_thread_franka_factory.mp4`

物理门禁与几何对照见 `docs/PHYSICS_GEOMETRY_AUDIT.md`。
