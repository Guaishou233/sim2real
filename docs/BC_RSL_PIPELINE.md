# Scripted → Robomimic BC → RSL Online

本仓四任务 × 双机型的策略串通链路（**暂不依赖 RLinf Offline**）。

```text
ScriptedDemo → FullTrajJSON → RobomimicHDF5 → RobomimicBC → export RSL actor init → PPO Online
```

## 数据契约（与官方 Franka IK-Rel 刻意区分）

| 项 | 本仓约定 | 非本仓主路径 |
| --- | --- | --- |
| 观测 | `obs["policy"]` 浮点向量（与 RSL 同源；约 OpenArm 60–67 / Piper 54–61） | Franka `eef_pos` / `eef_quat` / `gripper_pos` |
| 动作 | **关节位置**：OpenArm **16D**（7+7+2）、Piper **14D**（6+6+2） | Lab 官方 IK-Rel **7D** delta-EE |
| 7D chunk | JSON 可附带 `action_chunk_7d`；`ActionChunkBridge` 仅协议旁路 | **不可**用 bridge 的 14D 冒充 OpenArm 16D env action |

过滤：转换与训练只收 `metrics.success && physics_ok` 的满轨；失败轨在 `outputs/demos/failed/`。

## 目录约定

| 产物 | 路径 |
| --- | --- |
| 满轨 JSON | `outputs/demos/full/scripted_{task}_{robot}_{seed}_*.json` |
| Robomimic HDF5 | `outputs/robomimic/{task}_{robot}/dataset.hdf5` |
| BC ckpt | `logs/robomimic/...`（Gym 实验名） |
| BC 评测 | `outputs/eval_bc_{task}_{robot}.json` |
| RSL actor 热启动 | `logs/rsl_rl/bc_init/{task}_{robot}/model_bc_init.pt` |
| 串通汇总 | `outputs/pipeline_report.json` |

## 命令

```bash
# soft_lift 批量前冒烟（非专项修复）
"$ISAACLAB_PATH/isaaclab.sh" -p "$SIMRL_ROOT/scripts/record_one_video.py" \
  --task soft_lift --robot openarm --policy scripted --headless --enable_cameras --require_physics
"$ISAACLAB_PATH/isaaclab.sh" -p "$SIMRL_ROOT/scripts/record_one_video.py" \
  --task soft_lift --robot piper --policy scripted --headless --enable_cameras --require_physics

# 单组合端到端（采数→HDF5→BC→export→短 PPO）
NUM_DEMOS=5 EPOCHS=50 MAX_ITERS=100 NUM_ENVS=16 \
  ./scripts/run_bc_rsl_pipeline.sh pick_place openarm

# 八组合短跑汇总
NUM_DEMOS=3 EPOCHS=15 MAX_ITERS=20 \
  bash scripts/run_all_bc_rsl_pipelines.sh

# 分步
NUM_DEMOS=20 bash scripts/generate_scripted_demos.sh
python scripts/demos_to_robomimic_hdf5.py --task pick_place --robot openarm
EPOCHS=50 ./scripts/train_bc.sh pick_place openarm
"$ISAACLAB_PATH/isaaclab.sh" -p "$SIMRL_ROOT/scripts/play_bc.py" \
  --task SimRL-Infra-PickPlace-OpenArm-v0 --checkpoint <bc.pth> --num_rollouts 5 --headless \
  --out outputs/eval_bc_pick_place_openarm.json
python scripts/export_bc_to_rsl.py \
  --dataset outputs/robomimic/pick_place_openarm/dataset.hdf5 \
  --out logs/rsl_rl/bc_init/pick_place_openarm/model_bc_init.pt \
  --task pick_place --robot openarm
BC_INIT=logs/rsl_rl/bc_init/pick_place_openarm/model_bc_init.pt \
  NUM_ENVS=16 MAX_ITERS=100 ./scripts/train_rsl_rl.sh pick_place openarm --run_name bc_ft_openarm
```

`export_bc_to_rsl.py` 默认对 HDF5 做监督克隆写入 `actor.mlp`（与 PPO `[256,128,64]` 对齐）；设 `SIMRL_BC_PREFER_ROBOMIMIC_MAP=1` 才优先尝试映射 Robomimic Linear。`train_rsl_rl.sh` 经 `SIMRL_BC_INIT` / `BC_INIT` 做 **actor-only** 热启动（不 resume 优化器）。

## 验收清单

- [ ] 至少 `pick_place × openarm`：`len(action)==16` 且 `len(policy)==D`
- [ ] 成功组合具备：`dataset.hdf5` + BC ckpt + `model_bc_init.pt` + RSL 短训 log
- [ ] soft_lift 批量前 `record_one_video --require_physics` 冒烟通过
- [ ] `outputs/pipeline_report.json` 与脚本入口一致；**无 RLinf 训练步骤**
