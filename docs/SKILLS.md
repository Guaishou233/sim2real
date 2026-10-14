# 本仓库引用的 Agent Skills

以下 skills 已完整复制到：

- `.agents/skills/<name>/`（Cursor / agents 约定）
- `skills/<name>/`（仓库内显式目录，便于审阅与分发）

| Skill | 用途 |
| --- | --- |
| `i4h-workflow-scene-edit` | 编辑既有 workflow Scene / 任务契约（资产、布局、相机、成功规则） |
| `i4h-workflow-dataset-teleop` | 遥操采集演示到 workflow HDF5 |
| `i4h-workflow-dataset-mimic` | 对演示做动作抖动等合成扩展 |
| `i4h-workflow-train-rl` | Online RSL-RL / RLinf 训练、评测、导出 |
| `i4h-workflow-validate` | 根级 runtime 策略 / 规则 rollout 与仿真成功校验 |
| `omniverse-usd-performance-tuning` | USD 加载慢、内存高、FPS 低等场景性能诊断 |
| `simulation-rl-infra` | 本仓库总路由：四任务演示 / 录制 / 方案文档 / 资产边界 |

## 与本基建的对应关系

| 本仓库能力 | 优先 skill |
| --- | --- |
| 改场景 / 物体 / 相机 | `i4h-workflow-scene-edit` |
| `teleop_demo.py` 采集 | `i4h-workflow-dataset-teleop` |
| 轨迹增强 | `i4h-workflow-dataset-mimic` |
| `train_rsl_rl.sh` / RLinf | `i4h-workflow-train-rl` |
| `eval_task.py` / 物理门禁 | `i4h-workflow-validate` |
| Piper USD / 场景卡顿 | `omniverse-usd-performance-tuning` |

## 安装到本机 agents 目录（可选）

```bash
# 从本仓库同步到用户级 skills（覆盖同名）
rsync -a "$SIMRL_ROOT/.agents/skills/" ~/.agents/skills/
```

入口索引：`AGENTS.md`。
