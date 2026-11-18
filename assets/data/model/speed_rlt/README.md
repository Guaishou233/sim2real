# Speed-RLtoken 本地模型文件

本目录已有原 ActorCfg 配置；当前未发现正式权重，也未创建替代模型权重。
模型核心在 `simulation_rl_infra/rlinf/models/speed_rlt_native/`，
来源提交和逐文件 SHA256 见该目录 `SOURCE.json`。

Duo 原始模型也已移植到 `simulation_rl_infra/rlinf/models/dit_yuqi_native/`。
`dit_yuqi_random_test.json` 是**不加载权重**的全尺寸测试配置：Duo 每臂8层、512宽度，
DINOv2 12层、768宽度、224px，输出50步；原修正 Actor 使用前30步。
测试统计为合成值，Duo 关节输出按 chunk_delta 加回实测关节，夹爪保持绝对开度。
运行 `./scripts/test_speed_rlt.sh`，结果写入独立的 `/tmp/simrl-dit-test.*`，不保存模型权重。

需补齐：

- `rl_token/best.pt`：原 RL-token 模型、token/z 归一化统计。
- `dinov2-base/`：原模型匹配的 HF config.json、model.safetensors，按 token checkpoint 校验。
- `base/step_001000.pt`、`base/az1_variant.json`：原 Duo 基础策略及配置；源码已移植，正式 checkpoint 的版本匹配与加载需权重到位后验证。
- `base/reference_scripted.pt`：可使用真实 Duo 的 TorchScript 导出。当前实现明确只加载该导出，不把上面的原始训练 .pt 当成导出文件。
- `actor.pt`：可选的原修正 Actor 权重。没有时使用原模型的零输出初始化进行 PPO。

原仓库文档中的来源：token 位于 bp1 的 `~/workspace/yyq/az1_rl/rl_token/best.pt`，
DINOv2 位于 `~/workspace/screw_recap/dit/inputs/dinov2-base/`，
基础策略位于 `~/checkpoint/Yuqi/az1/AZ1_1112a_1111acont_d1111x3_h03_rtc25/`。
这些是原文档记载的远端位置，未连接或验证，不代表本机已有文件。

训练设置与验证边界见 [Speed PPO 文档](../../../../docs/SPEED_RLT_PPO.md)。
