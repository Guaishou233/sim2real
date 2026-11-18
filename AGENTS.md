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

- 策略、脚本、遥操和 RL 统一使用 `robots/action_adapter.py` 的关节目标接口；按配置逐臂拼接 `[关节目标..., 夹爪开度]`，维度由资产关节数和受控臂数决定。机型切换修改 Robot Asset Adapter、场景及动作配置，并核对模型维度、单位和标定；不再使用末端增量协议或镜像展开。
- 遥操、策略脚本、RL 进入任务场景都先用 `envs/scene` 读取该任务的 USD，再用 `SimulationContext` + `InteractiveScene` 重建。场景级物理由 `physics_cfg` 按 USD 的 `PhysicsScene` 对齐；刚体级物理（含 auto compute 质量）只来自 USD，不要在 spawn 配置里写死。遥操是 `UsdTeleopEnv`，脚本和 RL 运行时是 `UsdTaskEnv`。不要把一条线路的配置交给另一条，也不要在配置里另摆物体
- Isaac Lab 3 + PhysX GPU 下，USD 里带 `physics:velocity` 的运动学 Mesh 传送带既不产生接触也不带动箱子。`envs/scene/conveyor.py` 在加载后把带速传送带换成静态碰撞代理（`ConveyorProxy_*`，只改内存 stage），每步给带面上的刚体注入切向速度；盒子停在 z≈0.808、以约 0.25 m/s 沿 +Y 移动。代理在视口里是 invisible 的纯碰撞体；带面上的箱子钉住姿态与 X，只沿 +Y 平移（`lock_rotation` / `lock_lateral`）。锁定只在整块箱子压在带面上时生效，重心一过带边就交还物理，避免末端「回正」跳变。改传送带时不要退回「运动学 + velocity」的做法
- 传送带是**交接**语义，不是「只要落在带面附近就驱动」：`ConveyorModel` 对每个刚体维护接管状态，开局压在带面上的直接接管；其余在机械臂搬运、空中飞行、离开带面时**一步都不写**。盒子落稳到带面上（底面贴带面 ±3 cm、竖直速度 ≤0.05 m/s、角速度 ≤0.25 rad/s，连续 2 步）才接管，参考位姿取**落稳那一刻**，所以机械臂翻过来放下的盒子不会被回正。底面离带面 >5 cm（被拿起）、朝向偏离参考 >10°（被在带上翻动）、或离开带面范围就立刻交还物理。参数在 `conveyor.py` 顶部的 `HANDOFF_*`；`runtime.conveyors.status()` 可查每个盒子的接管状态
- 演示策略物理门禁默认开启；禁止未接触远距吸物体
- `num_envs > 1` 时每份环境都是 `/World/envs/env_i` 下**整份 USD**（默认 prim `/World`）的克隆，仓库墙体等全部每环境一份。环境间距默认按场景包围盒自动算（`default_env_spacing`：22×22 m 仓库 → 26 m），不要退回固定 2 m，否则多个环境的墙体会互相穿插。传送带代理按环境根生成，写在**父级局部坐标**（环境原点已由 cloner 施加，写世界坐标会叠两次）；`reset(env_ids=...)` 只复位指定环境，`ConveyorModel` 的驱动/锁定按世界坐标判定，天然分环境生效
- Piper 资产改动后须重跑 `prepare_piper_dual_urdf.py` + `convert_piper_usd.py`
- Nucleus 资产（OpenArm / Factory / YCB / KLT）不要硬编码本机绝对路径

## 当前任务

只保留传送带翻快递盒。场景是 `assets/Sences/ConveyorBelt.usd`。场景 USD、物理和机器人只在 `simulation_rl_infra/rlinf/configs/env/box_flip_piper.yaml` 配一次，遥操、策略脚本、强化学习都读这份配置；USD 里不含机械臂，`robot.asset_id` 选择注册资产，`mode: single` 在唯一生成点 `/World/robopoint` 下生成一个机器人实例；子节点名默认取机型名，位置和朝向继承该点。默认 `lemo_bi`（别名 `lemo`），也支持 Piper 及 OpenArm；生成点绕 Z 轴 130°，机器人完整继承该点朝向。`robot.arm_spacing` 以米设置双臂臂座中心距，`null` 保留资产原值；通过资产安装关节元数据在克隆前对称移动完整运动链并更新锚点，只改内存 stage。不要在场景加载器或入口中按 Piper 写死资产、关节或腕部连杆。见 `docs/TASK_MATRIX.md`。
