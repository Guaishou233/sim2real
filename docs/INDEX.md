# 索引：`simulation_rl_infra`

| 路径 | 说明 |
| --- | --- |
| [`../README.md`](../README.md) | 安装、录制、RL / RLinf 入口 |
| [`../scripts/setup_lab3.sh`](../scripts/setup_lab3.sh) | 一键创建 Isaac Lab 3 的 uv 环境 `~/.venvs/lab3` |
| [`一期方案_V1.0.md`](一期方案_V1.0.md) | 《强化学习及后训练仿真基建一期方案 V1.0》全文 |
| [`三期建设计划与目标_V0.5.md`](三期建设计划与目标_V0.5.md) | 《强化学习及后训练仿真基建 — 三期建设计划与目标 V0.5》全文 |
| [`STANDALONE.md`](STANDALONE.md) | 独立仓库目录约定与环境变量 |
| [`ASSET_MANIFEST.md`](ASSET_MANIFEST.md) | 本地资产 / Nucleus 远程资产清单 |
| [`SKILLS.md`](SKILLS.md) | 已纳入仓库的 Agent Skills |
| [`TASK_MATRIX.md`](TASK_MATRIX.md) | 四任务 × 双机型 Gym ID |
| [`BC_RSL_PIPELINE.md`](BC_RSL_PIPELINE.md) | Scripted → BC → RSL：smoke/full、wire≠policy、异常 A1–A16 |
| [`PHYSICS_GEOMETRY_AUDIT.md`](PHYSICS_GEOMETRY_AUDIT.md) | 物体几何 / 物理门禁 / 视觉对照 |
| [`../AGENTS.md`](../AGENTS.md) | Agent 工作约定 |
| `../assets/robots/piper/` | Piper-X 双臂 URDF/USD（本地） |
| `../assets/reference/juyue/` | juyue 参考视频与 `piper_x_description` |
| `../assets/demos/videos/` | 八路完成态 + Factory 参考 mp4 |
| `../skills/` / `../.agents/skills/` | Skills 副本 |
| `../scripts/record_one_video.py` | 单任务录制（物理门禁 + 轨迹落盘） |
| `../scripts/record_all_videos.sh` | 八路批量录制（支持 `ISAACLAB_PATH`） |
| `../scripts/teleop_demo.py` | 键盘遥操（`ManagerBasedTeleEnv`）/ scripted 满轨（`ManagerBasedScriptedEnv`） |
| `../scripts/generate_scripted_demos.sh` | 八组合 scripted 满轨批量 |
| `../scripts/demos_to_robomimic_hdf5.py` | 满轨 JSON → Robomimic HDF5 |
| `../scripts/train_bc.sh` / `play_bc.py` | Robomimic BC 训练与关节空间评测 |
| `../scripts/export_bc_to_rsl.py` | BC / HDF5 → RSL `model_bc_init.pt` |
| `../scripts/run_bc_rsl_pipeline.sh` | 单组合 BC→RSL 串通 |
| `../scripts/run_all_bc_rsl_pipelines.sh` | 八组合短跑 + `pipeline_report.json` |
| `../scripts/train_rsl_rl.sh` | 四任务 RSL-RL PPO 训练（支持 `BC_INIT`） |
| `../scripts/play_rsl_rl.sh` | RSL-RL checkpoint 回放 |
| `../scripts/convert_piper_usd.py` | Piper dual URDF→USD 重导 |

参考视觉：`assets/reference/juyue/pick and place.mp4`、`assets/reference/juyue/bimanual_box_piper.mp4`、`assets/demos/videos/nut_thread_franka_factory.mp4`。
