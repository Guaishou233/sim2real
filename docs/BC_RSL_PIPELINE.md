# Scripted → Robomimic BC → RSL Online

本仓四任务 × 双机型的策略串通链路（**暂不依赖 RLinf Offline**）。

```text
ScriptedDemo → FullTrajJSON → RobomimicHDF5 → RobomimicBC → export RSL actor init → PPO Online → finite play_rsl
```

## smoke vs full

| 模式 | 预算（默认） | 门禁 |
| --- | --- | --- |
| **smoke** | `NUM_DEMOS=3 EPOCHS=15 MAX_ITERS=20` | 只要求维数 / HDF5 / bc_init / 短 PPO 能跑；`STRICT_BC=0` |
| **full** | 锚点 `pick_place×openarm`：`20/100/100`；其余：`10/50/50` | 拆分 `wire_ok` / `policy_ok`；锚点 `STRICT_BC=1`；`play_rsl` 有限步 |

```bash
# smoke
PIPELINE_MODE=smoke bash scripts/run_all_bc_rsl_pipelines.sh

# full（含 soft_lift record 冒烟前置）
PIPELINE_MODE=full bash scripts/run_all_bc_rsl_pipelines.sh

# 单组合
PIPELINE_MODE=full NUM_DEMOS=20 EPOCHS=100 MAX_ITERS=100 \
  ./scripts/run_bc_rsl_pipeline.sh pick_place openarm
```

`wire_ok` ≠ `policy_ok`：前者是产物与维数串通；后者要求 BC `success_rate>0` **或** `export_mse<0.05`。

## 数据契约（与官方 Franka IK-Rel 刻意区分）

| 项 | 本仓约定 | 非本仓主路径 |
| --- | --- | --- |
| 观测 | `obs["policy"]` 浮点向量（与 RSL 同源；约 OpenArm 60–67 / Piper 54–61） | Franka `eef_pos` / `eef_quat` / `gripper_pos` |
| 动作 | **关节位置**：OpenArm **16D**、Piper **14D** | Lab 官方 IK-Rel **7D** delta-EE |
| 7D chunk | JSON 可附带 `action_chunk_7d`；`ActionChunkBridge` 仅协议旁路 | **不可**用 bridge 的 14D 冒充 OpenArm 16D |

过滤：只收 `metrics.success && physics_ok`；失败轨在 `outputs/demos/failed/`。批采 `MIN_KEPT` / `MIN_TRAIN_DEMOS` 不足则非零退出。

## 目录约定

| 产物 | 路径 |
| --- | --- |
| 满轨 JSON | `outputs/demos/full/scripted_{task}_{robot}_{seed}_*.json` |
| Robomimic HDF5 | `outputs/robomimic/{task}_{robot}/dataset.hdf5` |
| convert 合并报告 | `outputs/robomimic/convert_report.json`（按组合 merge） |
| BC 评测 | `outputs/eval_bc_{task}_{robot}.json`（含 `horizon`） |
| RSL 有限步 play | `outputs/eval_rsl_{task}_{robot}.json`；`SIMRL_PLAY_STEPS`（默认 300） |
| RSL actor 热启动 | `logs/rsl_rl/bc_init/{task}_{robot}/model_bc_init.pt` + `.meta.json`（`source`/`export_mse`） |
| 串通汇总 | `outputs/pipeline_report.json`、`outputs/pipeline_anomalies.md` |

## 导出与热启动

- full 默认 `SIMRL_BC_PREFER_ROBOMIMIC_MAP=1`：先试 Robomimic→MLP 映射；MSE 超门（默认 0.05）则 **显式** fallback HDF5 克隆并记 `export_fallback_clone`。
- RSL 使用 `noise_std_type=log` + BC 注入时 std 钳制，避免历史 `std<0` crash。
- `obs_groups` 含 `actor: ["policy"]`。

## play_bc / play_rsl

| 任务 | 默认 horizon |
| --- | --- |
| pick_place | 700 |
| nut_thread | 500 |
| bimanual_box | 450 |
| soft_lift | 400 |

`play_rsl` **必须**经本仓包装（`SIMRL_PLAY_STEPS`）；裸调 Isaac Lab `play.py` 无 `--video` 会无限循环。

## 异常登记（A1–A16）

| ID | 严重度 | 现象 | 状态 |
| --- | --- | --- | --- |
| A1 | P0 | `play_bc` horizon=200 ≪ 演示步数 | **已修**：任务步数表 |
| A2 | P0 | `play_bc \|\| true` 假阳性 | **已修**：去掉；锚点 `STRICT_BC` |
| A3 | P0 | `play_rsl` 无限循环 | **已修**：`SIMRL_PLAY_STEPS` |
| A4 | P1 | report 笼统 `ok` | **已修**：`wire_status`/`policy_status` |
| A5 | P1 | 短跑 demos 不足 | full 分层预算 + `MIN_TRAIN_DEMOS` |
| A6 | P1 | RSL 默认非 Robomimic 权重；mapped 曾打爆 std | full 优先 map+MSE 门；log-std/钳制保留 |
| A7 | P2 | success_term 静默 | **已修**：打 traceback；`--strict_success_term` |
| A8 | P2 | `obs_groups` 缺 actor | **已修** |
| A9 | P2 | 文档 smoke/full 混淆 | **本页** |
| A10 | P1 | ckpt 字典序 | **已修**：按 epoch 数值 |
| A11 | P2 | convert_report 覆盖 | **已修**：merge |
| A12 | P2 | Kit / Piper USD / OpenArm actuator `18!=22` | 非阻断噪声，不改资产 |
| A13 | P1 | `kept=False` 仍 pass（isaaclab.sh 吞退出码） | **已修**：批采以日志 `kept=True` 计分 + `MIN_KEPT` |
| A14 | P2 | report 字段漂移 | **已修**：统一 schema + 每组合 log |
| A15 | P2 | soft_lift 冒烟未进 batch | **已修**：`run_all` full 前置 |
| A16 | P2 | soft_lift teleop 步数短于 record | **已修**：openarm 480 对齐 |
| A17 | P0 | Robomimic `overwrite?(y/n)` 非交互 EOF → 训训失败仍继续用旧 ckpt | **已修**：`launch_robomimic_train` 自动 y；`train_bc` 校验新 `.pth` |
| A18 | P1 | `find *bc_ft_${ROBOT}*` 跨任务误取 soft_lift ckpt | **已修**：限定 `l_infra_*` experiment 目录 |

## 验收清单（2026-11-03 full 实测）

- [x] 工具链：horizon / 有限步 play / 诚实 report / ckpt 选取 / convert merge / actor obs_groups / BC overwrite 自动确认
- [x] full：`pick_place×openarm` 达 `policy_ok`（BC `success_rate=0.2`，`model_epoch_100.pth`，`rsl_play_ok`）
- [x] full：`outputs/pipeline_report.json` 拆分 `wire_status`/`policy_status`；summary **8/8 `wire_ok` + `policy_ok`**（soft_lift×piper 初跑因 `physics_ok` 稀缺 `wire_fail`，`NUM_DEMOS=25` 重采后通过）
- [x] `play_rsl` 在 `SIMRL_PLAY_STEPS=300` 内自行退出（8/8 `rsl_play_ok`）
- [x] 文档与脚本入口一致；**无 RLinf 训练步骤**

快照：`outputs/pipeline_anomalies.md`。Robomimic→RSL 映射普遍 `mapped_mse_above_gate`，热启动实际为 `hdf5_bc_clone`（已显式记 anomaly）。