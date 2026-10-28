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

## 采集 → 训练

| 阶段 | 入口 | 产出 |
| --- | --- | --- |
| 脚本演示 | `record_one_video.py --policy scripted --save_trajectory` | mp4 + `scripted_{task}_{robot}.json` |
| 键盘遥操 | `scripts/teleop_demo.py --task pick_place --robot openarm` | 完整 joint / gripper / 7D chunk 轨迹 |
| Action 桥 | `ActionChunkBridge`（7D ↔ 14D 双臂关节动作） | smoke / 单测覆盖往返 |
| Offline RL | `rlinf/configs/train/offline_template.yaml` | `dataset_path: simulation_rl_infra/outputs/demos` |
| Online RL | `./scripts/train_rsl_rl.sh <task> <robot>`，四任务均有 RSL-RL PPO 入口与 Play 环境 | `logs/rsl_rl/` |

遥操 / Mimic / train-rl 的阶段划分借鉴 i4h-workflow skills，任务与资产仍用本仓 OpenArm/Piper。

## 机型资产

- OpenArm：Isaac Lab 官方 Bi HIGH_PD
- Piper：`assets/reference/juyue/robots/piper_x_description` DAE 网格导入为 `assets/robots/piper/*.usd`（`config.yaml`：相对路径 + instanceable + convex_hull）
- 完成态视频：`assets/demos/videos/`；Factory 参考：`assets/demos/videos/nut_thread_franka_factory.mp4`

物理门禁与几何对照见 `docs/PHYSICS_GEOMETRY_AUDIT.md`。
