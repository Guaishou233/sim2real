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
| [`TASK_MATRIX.md`](TASK_MATRIX.md) | 传送带翻快递盒：场景、Gym ID、三条线路 |
| [`PHYSICS_GEOMETRY_AUDIT.md`](PHYSICS_GEOMETRY_AUDIT.md) | 物体几何 / 物理门禁 / 视觉对照 |
| [`../AGENTS.md`](../AGENTS.md) | Agent 工作约定 |
| `../assets/robots/piper/` | Piper-X 双臂 URDF/USD（本地） |
| `../assets/reference/juyue/` | juyue 参考视频与 `piper_x_description` |
| `../assets/demos/videos/` | 八路完成态 + Factory 参考 mp4 |
| `../skills/` / `../.agents/skills/` | Skills 副本 |
| `../scripts/teleop_demo.py` | 翻箱遥操 / 策略脚本（都先读取 `ConveyorBelt.usd`） |
| `../scripts/train_rlinf.sh` | 翻箱 RLinf MLP 训练 |
| `../scripts/convert_piper_usd.py` | Piper dual URDF→USD 重导 |

参考视觉：`assets/reference/juyue/pick and place.mp4`、`assets/reference/juyue/bimanual_box_piper.mp4`、`assets/demos/videos/nut_thread_franka_factory.mp4`。
