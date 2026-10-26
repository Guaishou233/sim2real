# 物体 / 交互逻辑对照审计（相对一期方案 V1.0 + juyue / 官方示例）

## 方案要求 vs 当前实现

| 任务 | 参考 | 当前实现 |
| --- | --- | --- |
| Pick & Place | juyue pick&place + bin_packing | YCB 方糖盒 + KLT 放置箱；坐标轴仅 `--workspace_guide` |
| 双臂搬箱 | juyue/bimanual_box_piper | 浅米色纸箱；竖直姿态闩锁；坐标轴仅 `--workspace_guide` |
| 软体 | 官方 bin_packing 饼干盒 + deformable | MeshCuboid 可变形橙红盒，抓取可见压扁 |
| 拧螺丝 | `Isaac-Factory-NutThread-Direct-v0`（Franka） | 官方 Factory M16 USD；OA 右爪 / Piper 左爪持螺母→对准→下压+单向旋拧；参考 `nut_thread_franka_factory.mp4`；Piper 短臂用抬高立柱保证尖端可达 |

## 几何约束（ObjectSpec）

| 物体 | 外形 / 资产 | 质量 | 初始中心（相对 env） | 抓取 |
| --- | --- | --- | --- | --- |
| 物流小箱 | 0.16×0.12×0.10 米色 | 0.25 kg | (0.20, 0, ~0.235) | 左右侧面 |
| YCB 方糖盒 | `004_sugar_box.usd` | 0.15 kg | (0.20, 0.05, ~0.27) | 左臂指尖 |
| 可变形盒 | MeshCuboid 0.07×0.05×0.12 | 0.08 kg | (0.20, 0, ~0.245) | 左右捏取 |
| Factory 螺母 | Mimic M16 ×2 | 0.03 kg | (0.20, 0.05, ~0.21) | 右对准 |
| Factory 螺栓 | kinematic 夹具 | — | (0.20, 0, ~0.20) | 左护持 |

垫台顶面 `_STAND_TOP=0.18`，垫台中心 x≈0.26（`apply_table_workspace`）；Piper 双臂 base `pos=(0.08,0,0)` 前移以贴近工作区。

## 物理门禁（硬失败）

录制脚本默认 `--require_physics`。指标来自 `ScriptedBimanualDemo`：

| 指标 | 阈值 | 含义 |
| --- | --- | --- |
| `precontact_moves` | ≤ 8 | 接触/闩锁前物体大位移帧数 |
| `airborne_frames` | = 0 | 未闩锁却悬空的帧数 |
| `max_obj_step` | ≤ 0.055 m | 单帧物体位移上限 |

无仿真校验：

```bash
python simulation_rl_infra/scripts/smoke_check.py
python simulation_rl_infra/scripts/eval_task.py --task pick_place --mode physics
```

仿真录制：

```bash
python simulation_rl_infra/scripts/record_one_video.py \
  --task pick_place --robot openarm --policy scripted \
  --headless --enable_cameras --require_physics
```

## 对照 juyue 参考视频的流程（逐帧）

| 参考 | 流程事实 | 本仓对齐 |
| --- | --- | --- |
| `assets/reference/juyue/pick and place.mp4` | 高位俯视；**右臂**顶抓黄糖盒；左臂停靠；合爪后盒在**指缝内**抬起；放入白托盘 | OpenArm 右臂顶抓；指尖/EE 双判闩锁；待命臂抬高侧停；KLT 放置盒 |
| `assets/reference/juyue/bimanual_box_piper.mp4` | 垫台近距；**左右侧对捏**；接触后抬；抬升中可微倾 | 双侧 EE/指尖近才合爪闩锁；侧向缓收；接触前静摩擦回正；抬升 upright quat |

### 相对参考的关键修复（本轮）

1. 禁止 `tensor or tensor`（`_object_pos() or cur`）导致录制崩溃。
2. 接触前扫箱：approach/descend 未真正靠近时回正物位；路点锚定 `_frozen_obj`。
3. 侧夹勿加 `-X` 接近（否则把箱子推向基座、超出工作空间）。
4. OpenArm：`pick_place` / `bimanual_box` 可 `latched + success + physics_ok`。
5. Piper：中央基座形态相对 juyue 对置基座，短臂仍常够不着；诚实不 latch，且不得扫落桌面。

## 物理 / 视觉策略

1. **接触门控闩锁**：合爪 + EE/指尖进入 `contact_margin` 后才粘性跟随；物体锚在指缝（禁止腕前悬空假抓）；XY/指尖距离过大立刻断闩；禁止远距吸物。
2. Piper 可达：基座前移、`_WS_PIPER`、reset 前拉；`pick_place` 用左臂。
3. 碰撞：刚体 `contact_offset=0.002`；软体 `contact_offset=0.008`；高摩擦。
4. Piper USD：instanceable + convex_hull。
5. 默认录制不画坐标轴（仅 `--workspace_guide` 打开 PoseGuide）；相机高位俯视（对齐 juyue）；1440×840@30fps。

## 验收快照（P0）

| 项 | 标准 |
| --- | --- |
| OpenArm | pick / bimanual / nut 可 success + `physics_ok`；soft 以 latch+物理干净为准 |
| Piper | 接触门控诚实失败时 `physics_ok` 仍可 True（够不着则不 latch）；扫落桌面则门禁红灯 |
| 八路视频 | `outputs/videos/{task}_{robot}.mp4` |
| 门禁脚本 | `smoke_check` / `eval --mode physics` 故意违规红灯；录制 `os._exit(1)` |

Piper 短臂物体初始位姿直接落在可达盒（场景 cfg / `PICK_*_PIPER`），**不**用远距吸物或 reset 特权拉近换假成功。
