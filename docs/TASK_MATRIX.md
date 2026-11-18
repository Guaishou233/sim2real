# 任务矩阵（`simulation_rl_infra`）

| 任务 | Gym ID | 场景 | 机器人 | 流程 | 成功条件 |
| --- | --- | --- | --- | --- | --- |
| 传送带翻快递盒 | `SimRL-Infra-BoxFlip-Piper-v0` | `assets/Sences/ConveyorBelt.usd` 里的三只 `longbox` | 由 `robot.asset_id` 选择 Piper / Lemo / OpenArm，挂在唯一的 `/World/robopoint/<机型>` 下 | 遥操、脚本、RL 统一使用可配置关节目标；默认 14 维，按左关节、左夹爪、右关节、右夹爪排列 | 三只箱子的朝上分量都低于 0.5，且没有掉下传送带 |

OpenArm 与 Piper 的机型资产仍留在 `simulation_rl_infra/robots/` 和 `assets/robots/piper/`。`ConveyorBelt.usd` 本身不含机械臂，机器人由任务配置挂载。

## 任务配置

场景 USD、物理和机器人只在 `simulation_rl_infra/rlinf/configs/env/<task>_<robot>.yaml` 配置一次：

```yaml
scene:
  usd: assets/Sences/ConveyorBelt.usd
  prim: /World
physics:
  backend: physx
  parser: physx
robot:
  mode: single
  asset_id: lemo_bi
  spawn_point: /World/robopoint
  arm_spacing: null  # 米；null 保留资产间距，例如 0.90 表示 90 cm
  base_offset: [0.0, 0.0, 0.0]
  control: joint
  self_collisions: true
```

`simulation_rl_infra/envs/scene/catalog.py` 读取这份配置；`mode: single` 表示一个机器人实例，机型由 `robot.asset_id` 决定：`piper_bi` 为双臂 Piper，`lemo_bi`（或 `lemo`）为双臂 Lemo。子节点名自动取机型名，位置和完整朝向继承 USD 的 `/World/robopoint`。旧配置文件名 `box_flip_piper.yaml` 保留兼容；切换机型无需复制场景或物理配置。零偏移时局部位姿为单位变换；多环境复位使用各环境中合成后的世界位姿。RL 的 `PiperBoxFlipEnvCfg`、策略脚本、遥操都从同一个 `TaskSceneSpec` 进入场景。

当前默认使用 Lemo。USD 生成点的四元数约为 `(w,x,y,z)=(0.42261826,0,0,0.90630779)`，即绕 Z 轴 130°。朝向只在生成点设置，机器人子节点不再追加旋转；启动与 reset 保持一致。

`robot.arm_spacing` 是左右臂座中心之间的总距离，单位米，沿资产原有左右方向围绕原中点对称调节。默认 `null` 保留原值（LEMO 为 0.75 m，Piper 为 0.32 m）；例如设为 `0.90`，LEMO 每侧向外移动 0.075 m。当前支持 `lemo_bi` 和 `piper_bi`，其他机型需要在 Asset Adapter 注册 `arm_mount_joint_paths`；未适配时填数值会明确报错，留空仍可正常加载。

调整在共享 spawner 克隆前完成，平移整个臂的刚体链并同步臂座固定关节锚点，不缩放连杆、碰撞体或公共底座，也不改源机器人 USD。腕相机随对应连杆移动，头相机保持在公共基座上；动作关节顺序与单位不变。遥操、脚本和 RL 共用，修改后重启仿真生效。

## 环境构建

| 线路 | 环境类 | 入口 |
| --- | --- | --- |
| 遥操 | 真机 ROS 2 反馈或键盘关节目标（`UsdTeleopEnv`） | `./scripts/teleop.sh piper` 或 `./scripts/teleop.sh lemo` 加载对应资产、连接同机型主臂；`--teleop-mode keyboard` 切换键盘 |
| 策略脚本 | 读取同一份配置后播放（`UsdTaskEnv`） | `teleop_demo.py --policy scripted` |
| RL | 读取同一份配置后播放（`UsdTaskEnv` / `BoxFlipEnv`） | `./scripts/train_rlinf.sh mlp box_flip piper` |

三条线路都先查同一份任务配置，再用 `SimulationContext` + `InteractiveScene` 重建同一份 USD，并从 Asset Adapter 挂同一台机器人。场景级物理由 `physics_cfg` 按 USD 的 `PhysicsScene` 对齐。

`robot.self_collisions` 默认开启，加载机器人时统一写入 PhysX / Newton 的 articulation
自碰撞字段，覆盖导入资产中可能关闭的默认值。左右臂及非相邻连杆参与碰撞；PhysX
仍过滤直接相连的父子连杆。该设置在克隆前应用，所有环境一致，reset 后继续有效。
LEMO 另由资产元数据 `self_collision_filtered_pairs` 精确过滤 8 组内部 CAD 配合件：
每侧 `arm_base_link/arm_link2`、`arm_link3/arm_link5`、`arm_link4/arm_link6` 和
两片夹爪手指。这些碰撞体在正常姿态相互穿插，直接全部开启会产生持续冲击并阻碍关节跟随。
过滤写在 CollisionAPI 几何层，避免 USD 嵌套刚体子树被整体屏蔽；左右臂之间仍参与碰撞。
当前 LEMO 资产标记 `physx_replication_compatible=False`：多环境 PhysX 逐环境解析
物理，避免快速复制导致后续环境关节失稳。该选择只影响 PhysX 的初始化复制优化，
不改变环境数量、完整 USD 场景克隆、GPU 求解或批量动作。

```bash
./scripts/train_rlinf.sh mlp box_flip piper
"$SIMRL_PYTHON" "$SIMRL_ROOT/scripts/teleop_demo.py" --robot lemo
"$SIMRL_PYTHON" "$SIMRL_ROOT/scripts/teleop_demo.py" --robot lemo --teleop-mode keyboard
"$SIMRL_PYTHON" "$SIMRL_ROOT/scripts/teleop_demo.py" --policy scripted --steps 240
```

输入方式统一配置在上述任务 YAML 的 `teleop.mode`，默认 `real_robot`。真机话题、
ROS Python 环境和反馈超时位于 `teleop.real_robot`；键盘速度位于 `teleop.keyboard`。
两种输入均输出动作配置要求的关节目标，不改变场景或机器人生成点。键位和 ROS 接入见 README。
