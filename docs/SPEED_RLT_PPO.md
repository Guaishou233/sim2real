# Speed-RLtoken 原模型的仿真 Online PPO 适配

入口：`./scripts/train_rlinf.sh speed_rlt box_flip lemo`。默认机型为 `lemo_bi`。场景、物理、机器人仍只读取 `simulation_rl_infra/rlinf/configs/env/box_flip_piper.yaml`，该历史文件名不限制机型。下文模型代码路径相对于 `simulation_rl_infra/rlinf/`。

## 使用的原模型

原模型核心移植自本机 Speed-RLtoken，来源提交 `b325f8126df26b9a1017a8d16d973418ddb21b70`，位于 `models/speed_rlt_native/`：

| 文件 | 处理 |
| --- | --- |
| `actor.py` | 原样复制 Actor、ActorCfg、Critic、归一化、偏移节点插值和 checkpoint 读写 |
| `token.py` | 原样复制 RLTokenModel Transformer 编码器/解码器 |
| `dino_tokens.py` | 原样复制三路 DINOv2 特征、池化及权重校验 |
| `common.py` | 原样复制原模型常量 |
| `token_encoder.py` | 从原 `spool.py` 原样提取 TokenEncoder 类，避免引入人工标记、数据录制和服务端依赖 |

`SOURCE.json` 记录来源及 SHA256。运行时不 import 外部 `speed_rltoken` 包，不需要相邻仓库，不启动原 WebSocket 服务。此前自行定义的两层 Tanh 残差骨干已移除。

用户新增的 DIT_Yuqi 源码已移植到 `models/dit_yuqi_native/`，来源提交 `c0d9881240630d05d950480e5d6bf41c698011c8`。Duo、DiT、公共层、presence flag 处理和 Normalizer 均原样复制，来源与 SHA256 见该目录 `SOURCE.json`。运行时也不依赖外部 DIT_Yuqi 路径。

这份源码包含完整 DuoDiTPolicy，但没有 Speed-RLtoken 原服务使用的 `serve_lemo`。当前直接调用模型推理函数，完成的是该源码版本的无权重测试；原 AZ1 checkpoint 的兼容性和任务效果未验证。

## 无权重测试

```bash
./scripts/test_speed_rlt.sh
```

脚本依次运行8项专项测试、全尺寸模型的 GPU 推理与 PPO 反传、真实 Isaac Lab 双环境两轮 PPO。所有模型在内存中随机初始化，不下载或加载 checkpoint，不保存训练权重。输出写入独立的 `/tmp/simrl-dit-test.*`，包含 `unit.log`、`models.json`、`models.log` 和 `simulation.log`。

测试配置为仓库根 `assets/data/model/speed_rlt/dit_yuqi_random_test.json`：Duo 每臂8层、512宽度、10步流匹配采样；DINOv2 12层、768宽度、224px。Duo 共278,479,382个参数，输出 `(B,50,14)`；原修正 Actor 使用前30步，token 输出 `(B,256)`。专项 CPU 测试使用缩小配置；GPU 与仿真测试使用上述完整尺寸。

`models/duo_reference.py` 使用原 `predict_chunk`、`Normalizer` 和 `apply_tricks`：14维实测状态先归一化，再追加两个有效性标志形成16维 Duo 输入；按 `chunk_delta` 将关节预测加回当前状态，夹爪维保持绝对开度。三路相机分别映射到 head、left wrist、right wrist。

归一化范围使用明确的测试统计，token/z 使用单位统计，不代表正式数据标定。原始 Duo 输出、原 token 编码都实际参与每次采样，不使用“参考动作等于当前关节”的占位模块。DINOv2、Duo、token 冻结并排除在 PPO 参数中，只更新原修正 Actor、标准差及 value。

无权重单元测试和完整模型检查对 `torch.load`、`torch.jit.load`、`from_pretrained` 和 `torch.hub.load` 设置失败断言。Duo 通过原有 `encoder_config` 构造随机 DINOv2；仅设置 `pretrained_backbone=False` 不足以避免原实现加载预训练权重。

### Lemo 可视化测试

在有 `DISPLAY` 的本机图形桌面终端运行，启动一次新的无权重 PPO 测试：

```bash
SIMRL_VIZ_LOG=$(mktemp -d /tmp/simrl-lemo-viz.XXXXXX)
NUM_ENVS=1 MAX_EPOCHS=5 MAX_STEPS=120 MODEL_PATH="" \
./scripts/train_rlinf.sh speed_rlt box_flip lemo --viz \
  actor.model.features.factory=simulation_rl_infra.rlinf.models.duo_reference:build_random_features \
  actor.model.features.allow_test_features=true \
  actor.model.model_path=null actor.model.actor_checkpoint=null \
  runner.save_interval=-1 runner.resume_dir=null runner.ckpt_path=null \
  runner.logger.log_path="$SIMRL_VIZ_LOG" \
  runner.logger.experiment_name=lemo_visual_test
```

机器人挂在 `/World/robopoint/lemo` 下。生成点在 USD 中绕 Z 轴 130°；机器人没有额外局部旋转。`robot.arm_spacing` 可按米设置双臂臂座中心距，`null` 保留原始间距。双臂关节顺序仍为左臂、左夹爪、右臂、右夹爪，夹爪映射读取 Lemo Asset Adapter。采样时刷新 Kit 视口，PPO 更新时画面可能暂时停住。模型为随机初始化，此命令验证流程，不代表翻箱效果。

`--viz` 在 PhysX 后端自动加载 `omni.physx.ui`。查看碰撞近似：视口左上角眼睛菜单 → **Show By Type → Physics → Colliders → All**；只查看选中对象时用 **Selected**。物理调试面板位于 **Window → Physics → Debug**。仅加载调试工具，碰撞轮廓由用户在菜单里开启；无窗口训练和其他物理后端不会加载该扩展。旧的训练进程需要重新启动，才能应用此修复。

## PPO 改了什么

原修正 Actor 的训练算法是 TD3+BC，不能直接提供 PPO 的随机策略概率和 V(s)。`models/speed_ppo.py` 只负责算法适配：

- 策略均值使用原 `Actor.net`，结构仍是两层 `Linear → LayerNorm → GELU` 后接输出层，参数键和 shape 与原 checkpoint 一致。
- 输入沿用原 `state_x` 和 `rel`：token、本体状态（关节 /90、夹爪 /100）、参考关节相对当前状态 /20、已有偏移 /3。
- 原默认配置为 30 个控制步、3 个偏移节点、12 个机械臂关节；30 Hz 下每次决策覆盖 1 秒。总偏移限制 ±3°，节点相对已有偏移最多变化 ±1°，用原 `profile` 插值。夹爪完全沿用基础策略。
- 在原网络的节点输出上增加可训练高斯标准差，采样潜变量 u 后沿用原 tanh、限幅与插值。评估使用均值；相同输入/权重/已有偏移时，输出与原 Actor 完全一致。
- 以原 `_mlp` 构造独立 V(s)。原 TD3 的 Q(s,a) ensemble 保留在移植文件中，但不拿来冒充 PPO 的 V(s)，其权重不参与 PPO。
- PPO 缓存当时的 token、参考块、本体状态、已有偏移和 u。每个节点的 log-prob 只计一次，按整个动作块计算 PPO ratio；不对裁剪后的关节角倒算概率。
- `models/speed_context.py` 按环境、回合和实际控制步跟踪已有偏移。重复的 bootstrap 推理不推进动作时间；单环境 reset 只清除对应回合的偏移。元数据通过项目内的 RLinf 观测扩展传输，机械臂接口仍只接收关节目标。

DINOv2、RL-token 编码器、基础策略均冻结，只在 rollout 侧推理，不放入 PPO/FSDP 的可训练参数和权重同步。这里不执行 token 预训练、模仿学习、TD3 或离线 replay-buffer 更新。

## 配置与机型边界

`assets/data/model/speed_rlt/actor_config.json` 保存原 ActorCfg 默认值。`configs/train/simrl_ppo_speed_rlt.yaml` 引用它，并配置 PPO、30 步动作块、三路相机和仿真奖励。使用已训练的修正 Actor 时，配置必须与 checkpoint 的 `cfg` 完全一致，不会静默改网络层或补齐维度。

`configs/action/piper_dual_joint.yaml` 定义 `[左臂6关节,左夹爪,右臂6关节,右夹爪]`，单位为绝对角度（度）和夹爪开度 0–100。该模板保留历史文件名，只选择资产的左右臂，关节名称和夹爪行程由当前 Asset Adapter 提供，也适用于 Lemo。动作适配器负责关节顺序、方向、零偏和手指位移映射。

通用动作适配器仍支持单臂、双臂及其他关节数；**原 Speed Actor 固定为双臂14维**。它不能直接加载单臂7维或 OpenArm 双臂16维配置，入口会报错。`piper_single_joint.yaml` 继续用于 MLP 等支持该布局的策略。Piper、Lemo 等14维布局也必须核对原模型的关节语义、零位和相机视角；相同维度不等于权重可直接泛化。

## 模型文件放置与缺失项

目前该目录仅有配置和文件清单，未放入任何伪造的“预训练权重”。需要的正式文件为：

```text
assets/data/model/speed_rlt/
  actor_config.json              # 已有，原 ActorCfg
  dit_yuqi_random_test.json      # 已有，全尺寸原模型的无权重测试配置
  rl_token/best.pt                # 缺少：原 RL-token checkpoint
  dinov2-base/config.json         # 缺少：与 token 匹配的本地 HF DINOv2
  dinov2-base/model.safetensors   # 缺少：启动时校验原 checkpoint 的 SHA256
  base/step_001000.pt             # 缺少：原 Duo 训练 checkpoint
  base/az1_variant.json           # 缺少：原 Duo 配置
  base/reference_scripted.pt     # 可选接入路径：真实 Duo 导出，非随机替代模型
  actor.pt                       # 可选：已训练的原修正 Actor
```

原库 README 表明修正 Actor 尚无已训练权重，因此可从原 Actor 的零初始化输出开始 PPO；已训练的基础策略和 RL-token 仍不可缺少。

带权重的正式入口目前仍使用**显式 TorchScript 导出**：`reference(images, states) -> (B,H,14)`，H 至少为30。`images` 使用原相机名 `head_cam/left_cam/right_cam`，每路为 NCHW float32 RGB、范围[0,1]；`states` 为14维实测状态。导出 wrapper 须保留原模型的预处理/反归一化并输出绝对关节目标。正式统计、相机变换和权重版本仍需在文件到位后核对。

原始 `step_001000.pt` 不会被当成 TorchScript 文件加载。DIT_Yuqi 的模型构建与 checkpoint loader 已随原代码移植，但本次按用户要求不加载权重，尚未把原始 checkpoint 加载路径接入正式训练入口或验证其兼容性。

配置中路径均指向本项目 `assets/data/model/speed_rlt`。正式启动前检查文件、原 Actor 维度和动作单位；缺失时在 Ray/Kit 启动前报错。测试特征工厂必须同时显式启用 `allow_test_features=true`，不能作为正式模型的默认回退。

```bash
# 原 Actor + PPO 的配置与一次 loss 反传，使用合成特征，不加载正式权重。
./scripts/train_rlinf.sh speed_rlt box_flip lemo --dry-run

# 正式训练：先补齐本地 token/DINOv2 和真实基础策略导出。
NUM_ENVS=1 MAX_EPOCHS=100 ./scripts/train_rlinf.sh speed_rlt box_flip lemo \
  runner.logger.experiment_name=native_speed_ppo_run

# 如有原修正 Actor checkpoint，在同一配置后添加：
# actor.model.actor_checkpoint=/absolute/path/to/assets/data/model/speed_rlt/actor.pt
```

`MODEL_PATH` 可加载原格式 `{cfg, actor, critic, meta}` 的 Actor，或本适配版本的 PPO state_dict；原 Actor 只初始化策略网络，value 和标准差新建。完整训练恢复使用 `runner.resume_dir`。此前自定义 Tanh 网络的 checkpoint 会被拒绝。训练恢复会重新 reset 仿真，重建偏移历史。

## 动作接口迁移

只保留 `JointActionSpec` / `JointActionAdapter`。旧 `protocol/action.py`、`policy/action_bridge.py`、`rlinf/action_interface.py` 和 `robots/control.py` 已删除。

`PolicyAdapter.predict()` 返回 `(H,D)` 的 NumPy 关节目标；环境每步接收 `(B,D)`，单环境也可传 `(D,)`。维度不匹配或非有限值直接报错。脚本与遥操从资产推导布局，PPO 显式引用动作配置。轨迹只保存 `TrajectoryStep.action` 和回合 `action_config`；已删除 `action_chunk_7d`。旧末端/关节增量数据不能直接当绝对关节目标使用。

## 仿真奖励

奖励继续只来自真实仿真结果，未引入原库的人工成功/失败标记、接管或时间成本。

Speed PPO 的 `configs/task_reward/box_flip_sim.yaml` 要求箱体 `up_z < -0.8`、线速度 ≤0.35 m/s、角速度 ≤0.25 rad/s，稳定连续3个控制步。进度奖励为 `sum(previous_up_z-current_up_z)`；每箱首次稳定翻面 +1，全部成功 +3 并 terminated；任一箱体中心低于0.45m 时奖励 -3 并 terminated；超时只 truncated，用于 PPO bootstrap。回合结束后不重复发奖。

## 验证边界

模型等价测试检查原始文件校验、原 Actor checkpoint 加载及确定性输出逐元素一致、三节点概率仅计一次、原 Actor/value/标准差有梯度、偏移跨决策连续及部分复位。冻结编码器检查使用临时生成的小尺寸 DINOv2/token 权重验证真实加载、归一化、SHA256 和冻结行为；它们不是正式预训练权重。

2026-11-16 接入 DIT_Yuqi 后，113项项目测试通过。全尺寸原始模型推理检查及 PPO 梯度更新通过；真实 Isaac Lab/PhysX GPU 完成2个环境、2轮、每轮120控制步的在线 PPO，累计480个环境控制步。记录在 `/tmp/simrl-dit-test.CrPBRY`，新测试流程未加载或下载模型权重，未保存 checkpoint。

测试验证三路图像、真实模型前向、关节转换、动作执行、仿真奖励、PPO 更新与冻结参数边界。随机初始化不具备已学习的抓取/翻箱能力；正式模型的任务成功率仍未验证。
