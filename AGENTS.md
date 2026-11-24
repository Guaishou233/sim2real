# Agent 指引（simulation_rl_infra）

本仓库提供传送带翻快递盒和单臂 Piper 桌面抓放，使用 Isaac Lab / Isaac Sim 与 RLinf 提供遥操、场景播放和 Online PPO 接入。

## 必读文档

`README.md` 是项目介绍、安装、功能链路、配置和当前实现边界的统一说明。修改功能时同步更新对应内容，不恢复旧版方案或重复维护另一份项目介绍。

## Skills 搜索路径

仓库内存在相关 skill 时，优先搜索：

- `.agents/skills/`
- `skills/`

以实际存在的 `SKILL.md` 为准，不假定仓库已经安装这些 skills。

## 改动约定

- 策略、脚本、遥操和 RL 统一使用 `robots/action_adapter.py` 的关节目标接口；按配置逐臂拼接 `[关节目标..., 夹爪开度]`，维度由资产关节数和受控臂数决定。机型切换修改 Robot Asset Adapter、场景及动作配置，并核对模型维度、单位和标定；不再使用末端增量协议或镜像展开。
- 遥操、策略脚本、RL 进入任务场景都先用 `envs/scene` 读取该任务的 USD，再用 `SimulationContext` + `InteractiveScene` 重建。场景级物理由 `physics_cfg` 按 USD 的 `PhysicsScene` 对齐；刚体级物理（含 auto compute 质量）只来自 USD，不要在 spawn 配置里写死。遥操是 `UsdTeleopEnv`，脚本和 RL 运行时是 `UsdTaskEnv`。不要把一条线路的配置交给另一条，也不要在配置里另摆物体
- 传送带在克隆前用不可见的盒形碰撞板（`ConveyorProxy_*`）替代原运动学 Mesh 的碰撞，保留 USD 外观。按原碰撞几何和带速拟合各段水平带面，特别要保持斜带的朝向和宽度。PhysX GPU 使用禁用重力的动态板，Newton/Kamino 使用受控运动学板。固定机架对带板的碰撞过滤只影响对应的物体对。
- 每个物理步开始时只把带板放回安装位并设置其切向速度，箱子依靠求解器的接触摩擦输送。箱子的位置、速度和朝向由仿真积分，离带或被拿起后自然脱离接触。不要给箱子写带速或锁姿态。`runtime.conveyors.status()` 提供各板路径、带面名和目标速度。
- 演示策略须遵守物理门禁要求，禁止未接触远距吸物体。翻箱脚本播放保持实测关节姿态，门禁检查器未自动接入该入口，不要把接口检查当作任务成功验证。
- `num_envs > 1` 时每份环境都是 `/World/envs/env_i` 下**整份 USD**（默认 prim `/World`）的克隆，仓库墙体等全部每环境一份。环境间距默认按场景包围盒自动算（`default_env_spacing`：22×22 m 仓库 → 26 m），不要退回固定 2 m，否则多个环境的墙体会互相穿插。传送带代理按环境根生成，写在**父级局部坐标**（环境原点已由 cloner 施加，写世界坐标会叠两次）；`reset(env_ids=...)` 只复位指定环境，每段带板按环境注册，安装位和带速按环境批量写入
- Piper 资产改动后须重跑 `prepare_piper_dual_urdf.py` + `convert_piper_usd.py`
- Nucleus 资产（OpenArm / Factory / YCB / KLT）不要硬编码本机绝对路径

## 当前任务

传送带翻快递盒的场景是 `assets/Sences/ConveyorBelt.usd`。场景 USD、物理和机器人应收敛到 `simulation_rl_infra/rlinf/configs/env/box_flip_piper.yaml`，遥操、策略脚本、强化学习共用任务配置；现有动作、奖励和物理后端的配置传递差异见 README，修改时沿实际入口核对。USD 里不含机械臂，`robot.asset_id` 选择注册资产，`mode: single` 在唯一生成点 `/World/robopoint` 下生成一个机器人实例；子节点名默认取机型名，位置和朝向继承该点。默认 `lemo_bi`（别名 `lemo`），也注册了 Piper 及 OpenArm；切换时核对间距适配、动作维度和相机参数。生成点绕 Z 轴 130°，机器人完整继承该点朝向。`robot.arm_spacing` 以米设置双臂臂座中心距，`null` 保留资产原值；通过资产安装关节元数据在克隆前对称移动完整运动链并更新锚点，只改内存 stage。不要在场景加载器或入口中按 Piper 写死资产、关节或腕部连杆。

单臂桌面抓放 `pick_place` 使用 `assets/Sences/PickPlace.usda` 和 `pick_place_piper.yaml`，当前接入策略脚本线路。每回合在复位时预计算动作；成功、失败与提前中止按实测轨迹分别记录。
