# 资产与资源清单（独立仓库）

本清单说明 `simulation_rl_infra` 内已落地的本地资产，以及仍需 Isaac Sim / Nucleus 在线解析的远程资产。

## 本地已 vendoring（可离线引用）

| 路径 | 来源 | 用途 |
| --- | --- | --- |
| `assets/robots/piper/` | juyue Piper-X DAE + URDF→USD | 双臂 Piper 运行时网格 / URDF / USD |
| `assets/reference/juyue/` | `IsaacLab/juyue` 全量拷贝 | 视觉对照视频 + `piper_x_description` 源描述 |
| `assets/demos/videos/` | `outputs/videos` + Franka Factory 参考 | 八路完成态演示 + Factory 拧螺钉参考片 |
| `docs/一期方案_V1.0.md` | 仓库根方案稿 | 一期建设方案 |
| `docs/三期建设计划与目标_V0.5.md` | 仓库根计划稿 | 三期建设计划 |
| `.agents/skills/` / `skills/` | 本机 agent skills | 场景编辑 / 遥操采集 / RL 训练 / USD 调优等 |

## 运行时仍依赖 Nucleus / Isaac Lab（不适合整包拷贝）

下列 USD 通过 `ISAAC_NUCLEUS_DIR` / `ISAACLAB_NUCLEUS_DIR` 解析，需已安装 Isaac Sim 并具备 Nucleus 访问：

| 资源 | 解析路径（逻辑） | 代码入口 |
| --- | --- | --- |
| OpenArm Bi | `isaaclab_assets.robots.openarm` → Nucleus OpenArm USD | `tasks/*/openarm_env_cfg.py` |
| Factory M16 螺母/螺栓 | `{ISAACLAB_NUCLEUS}/Factory/factory_{nut,bolt}_m16.usd` | `assets/objects.py` |
| YCB 糖盒 / 芥末瓶 | `{ISAAC_NUCLEUS}/Props/YCB/...` | `assets/objects.py` |
| KLT 放置箱 | `{ISAAC_NUCLEUS}/Props/KLT_Bin/small_KLT.usd` | `assets/objects.py` |

安装 Isaac Lab 后，上述路径由官方 Nucleus 客户端自动缓存到本机，无需手工复制进本仓库。

## Piper 资产重建

```bash
python scripts/prepare_piper_dual_urdf.py
# 在 Isaac Lab 运行时：
./isaaclab.sh -p /path/to/simulation_rl_infra/scripts/convert_piper_usd.py --headless
```

`assets/robots/piper/config.yaml` 已改为相对路径，可随仓库移动。
