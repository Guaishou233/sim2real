---
name: simulation-rl-infra
description: >-
  Use for simulation_rl_infra（强化学习及后训练仿真基建）任务：四任务×双机型脚本演示、
  视频录制、遥操采集、物理门禁评测、RSL-RL/RLinf、Piper USD、对照 juyue/Franka Factory。
  触发词：simulation_rl_infra、SimRL-Infra、拧螺钉 nut_thread、pick_place、bimanual_box、
  soft_lift、OpenArm、Piper、一期方案、三期计划。
---

# simulation_rl_infra

## 何时使用

用户在本仓库内改任务、录视频、采轨迹、训 RL，或询问一期/三期方案与资产布局时使用本 skill。

## 必读

1. 仓库根 `README.md`、`AGENTS.md`
2. `docs/INDEX.md` → 一期方案 / 三期计划 / STANDALONE / ASSET_MANIFEST / SKILLS
3. 任务矩阵 `docs/TASK_MATRIX.md`；物理门禁 `docs/PHYSICS_GEOMETRY_AUDIT.md`

## 委派

| 需求 | 仓库内 skill |
| --- | --- |
| 改场景/物体/相机 | `i4h-workflow-scene-edit` |
| 遥操采集 | `i4h-workflow-dataset-teleop` |
| 演示增强 | `i4h-workflow-dataset-mimic` |
| Online RL | `i4h-workflow-train-rl` |
| 成功校验 / rollout | `i4h-workflow-validate` |
| USD 性能 | `omniverse-usd-performance-tuning` |

## 硬约束

- 演示禁止未接触远距吸物体；默认物理门禁硬失败
- Piper 资产路径走 `simulation_rl_infra.paths.piper_asset_dir()`，禁止写死本机绝对路径
- OpenArm / Factory / YCB / KLT 仍依赖 Isaac Nucleus，见 `docs/ASSET_MANIFEST.md`
- 独立运行先 `./scripts/setup_lab3.sh`（uv 环境默认 `~/.venvs/lab3`，一次装上 Isaac Lab `v3.0.0`、Isaac Sim、Robomimic、RLinf、软体网格和 pytest）。然后 `source ~/.venvs/lab3/bin/activate`，再 `source scripts/env_paths.sh`（`SIMRL_ROOT` / `ISAACLAB_PATH` / `SIMRL_PYTHON`）
