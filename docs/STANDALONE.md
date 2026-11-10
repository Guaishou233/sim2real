# 独立仓库用法

`simulation_rl_infra` 可从 IsaacLab  monorepo 中抽出，作为相对完整的独立工程使用。

## 目录约定

```
simulation_rl_infra/          # 仓库根
├── assets/                   # 本地资产（Piper / juyue 参考 / 演示视频）
├── docs/                     # 方案、任务矩阵、资产清单
├── skills/                   # Agent Skills 副本（通用发现）
├── .agents/skills/           # Agent Skills 副本（Cursor / agents 约定）
├── scripts/                  # 安装、录制、训练入口
├── simulation_rl_infra/      # Python 包
├── outputs/                  # 运行产物（默认 gitignore）
└── tests/
```

## 运行时依赖（不可去掉）

1. **Isaac Sim + Isaac Lab**（含 `isaaclab` / `isaaclab_tasks` / `isaaclab_assets` / `isaaclab_rl`）
2. **Nucleus 资产**：OpenArm、Factory M16、YCB、KLT（见 `ASSET_MANIFEST.md`）
3. **RLinf / RSL-RL**（Online RL；`./scripts/setup_lab3.sh` 会一并装上）

本仓库自带 Piper 网格、脚本演示策略、任务配置、评测与视频产物；**不**内嵌完整 Isaac Sim。

## 环境变量

| 变量 | 含义 | 默认 |
| --- | --- | --- |
| `SIMRL_ROOT` | 本仓库根目录 | 自动按脚本位置推断 |
| `ISAACLAB_PATH` | Isaac Lab 3 源码根（含 `source/isaaclab`） | `third_party/IsaacLab`，或仓库旁的 `platform/IsaacLab`、`IsaacLab` |
| `SIMRL_PYTHON` | 已安装 Isaac Lab 3 的解释器 | `~/.venvs/lab3/bin/python`（`LAB3_VENV` 可改） |
| `LAB3_VENV` | setup 脚本创建的 uv 环境目录 | `~/.venvs/lab3` |

## 快速启动

```bash
cd /path/to/simulation_rl_infra
./scripts/setup_lab3.sh
source ~/.venvs/lab3/bin/activate
source scripts/env_paths.sh
export OMNI_KIT_ACCEPT_EULA=yes

"$SIMRL_PYTHON" "$SIMRL_ROOT/scripts/record_one_video.py" \
  --task pick_place --robot openarm
```

批量录制：`bash scripts/record_all_videos.sh`（脚本会探测 `ISAACLAB_PATH`）。

## Agent Skills

仓库内 skills 见 `docs/SKILLS.md`。Cursor / Claude 可将 `.agents/skills` 加入技能搜索路径，或软链到用户级 `~/.agents/skills`。
