# Agent 指引（simulation_rl_infra）

本仓库是「强化学习及后训练仿真基建」一期工程落地，可在 Isaac Lab 运行时上独立交互。

## 必读文档

1. `README.md` — 安装、录制、RL 入口
2. `docs/一期方案_V1.0.md` — 一期方案全文
3. `docs/三期建设计划与目标_V0.5.md` — 三期计划全文
4. `docs/STANDALONE.md` — 独立仓库用法
5. `docs/ASSET_MANIFEST.md` — 本地 / Nucleus 资产边界
6. `docs/SKILLS.md` — 已 vendoring 的 skills

## Skills 搜索路径

优先使用仓库内：

- `.agents/skills/`
- `skills/`

相关 skill 名称见 `docs/SKILLS.md`。

## 改动约定

- 机型切换只动 Robot Asset Adapter / Gym ID，不改 Policy 主接口（7D Action Chunk）
- 遥操、策略脚本演示、RL 各自构建环境。遥操直接打开场景 USD（`UsdTeleopEnv`），脚本演示是 `ManagerBasedScriptedEnv`，RL 是 `ManagerBasedRLEnv`。不要把 RL 配置改一改拿去给遥操或脚本演示用，也不要在遥操里按配置重搭场景
- 演示策略物理门禁默认开启；禁止未接触远距吸物体
- Piper 资产改动后须重跑 `prepare_piper_dual_urdf.py` + `convert_piper_usd.py`
- Nucleus 资产（OpenArm / Factory / YCB / KLT）不要硬编码本机绝对路径

## 四任务 × 双机型

见 `docs/TASK_MATRIX.md`。完成态视频在 `assets/demos/videos/`；juyue 对照在 `assets/reference/juyue/`。
