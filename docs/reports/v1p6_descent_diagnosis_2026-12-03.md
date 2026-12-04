# v1.6 下楼梯问题诊断（2026-12-03）

> 观察：上楼效果不错，偶尔在楼梯前停一下、随后恢复；下楼场景少，且已有的下楼路径是
> **从平台边缘斜着下去**，策略跟随该路径，轮足在台阶边缘失稳跌落。
> 本文只做诊断与方案，未改规划器/训练代码。

## 1. 下楼场景确实很少（评测证据）

在 `model_5999` 上跑了 48 env × 400 局、90 s 的 Play 协议评测，并在
`eval_policy.py` 的 per-episode 记录里新增了计划路径的净爬升
`dz_net_m = path[-1].z - path[0].z`（`docs/evals/b2w_pathfix_v1p6_sigfix_6000_descent_400ep_48env_90s.json`）：

| 计划路径净爬升 | n | 占比 | SR | 其中 stairs tile |
|---|---:|---:|---:|---:|
| `dz_net >= 0.2`（上坡） | 49 | 12.2% | 0.755 | 49 |
| `-0.2 < dz_net < 0.2`（平） | 346 | 86.3% | 0.910 | 20 |
| `dz_net <= -0.2`（下坡） | **6** | **1.5%** | 0.833（5/6） | 6 |

下楼只有 6/401 局，而且全部是 stairs tile。**当前的 6 个下楼局在仿真里是能成功的**，
说明策略本身不是"不会下楼"；问题是训练/评测分布里几乎没有下楼，且路径一旦斜着下就会跌。

## 2. 为什么下楼场景少

`RobotNavigationGoalCommand` 的分布是围绕"爬楼梯"设计的：

- `focus_goal_prob=0.2`：goal 从 focus（楼梯平台）抽，spawn 从
  `spawn_mask & ~focus_mask` 抽（`goal_commands.py:708-730`）——这只会产生**上坡**；
- goal 位置表对 platform 做了 `platform_repeat_count=10` 的重复
  （`goal_commands.py:172`），非 focus 的 goal 也偏向上层平台；
- spawn 位置表没有平台重复，平台在全部 spawn 格里的占比很小；
- 没有任何 "descent focus"：要产生下楼，需要 spawn 恰好落在平台、goal 恰好落在平台外，
  这是一个低概率组合。实测 1.5% 与此一致。

## 3. 为什么规划出的下楼路径是斜的

根因在 PRM 的可行性判据是**各向同性**的：

- 楼梯单级高 0.2 m = 40 个高度单位（`terrain_constants.py`，`VERTICAL_SCALE=0.005`）；
- `PrmConfig.max_height_diff = 50`（0.25 m）；`is_traversable` / `segment_passable`
  只检查沿线**相邻高度差** ≤ 50，不检查方向（`prm.py:274-292`, `:367-395`）；
- 因此轴向、45° 斜穿、侧向穿出楼梯格，三种线段的相邻高差都是 40 → **全部判为可通行**。
  用 `StairGenerator` 的 5×0.2 m 模板做了离线验证：三种方向 max|Δh| 都是 40，全 pass；
- `smooth_path_los_with_indices` 用 `segment_passable` 做 LOS 捷径
  （`path_generator.py:806-830`）；`repair_corner_chords` 只在 chord **不可通行**时
  才有 50% 概率恢复原始 A* 拐点（`:835-870`）。斜穿楼梯的 chord 是"可通行"的，
  所以被保留；
- 规划出的 15 点全局路径的 z 直接线性插值，2 m 局部路径和 near query 看到的也是
  "斜着下"的坡度；策略跟随参考轨迹，轮足从台阶边缘滑落。

高度过渡 padding 也帮不上忙：`HEIGHT_TRANSITION_THRESHOLD=100`（0.5 m），
楼梯的 0.2 m 级差不会被 padding 标成不可通行。

## 4. 修改方案（2026-12-03 修正：以策略判断为主）

> **修正**：上一版把 riser 方向检查做成规划器硬约束。这个思路不完整——规划器本来就允许错
> （`infeasible` 10% + blocking event 就是故意的训练压力），硬约束会让规划器永远不产生斜穿，
> 策略也就没有机会学习"拒绝错误路径"。正确的落点是：**路径照常规划，把斜穿段标成不可信，
> 复用现有的 invalid/relax/gate 机制，让策略在训练中学会不跟**。下面的 4.1 保留为部署安全网，
> 训练侧以 4.0 为主。

### 4.0 策略侧：把 riser 检查当"风险标签"，而不是规划约束

现有的"路径可能错"机制已经在用：`infeasible`/blocking event 的路径会画进墙里，但策略仍能
学会不跟——靠的是 `compute_segment_masks` 把段标成 `seg_passable=False`，`relax_mask` 豁免
偏离惩罚（允许离开），`seg_gate` 给 1.6 m 的宽通道（允许绕行并继续拿 progress）。
下楼梯的斜穿段应该走**同一条路**，只是换一个判据：

- `Prm.riser_direction_ok(p1,p2)`：沿线找 |Δh| ≥ 0.1 m 的跨级对，用局部高度梯度与线段方向
  的夹角判断，|cos| < cos(30°) 视为斜穿；
- 在 `GlobalPath.compute_segment_masks` 里，对 `segment_passable=True` 但 `riser_direction_ok=False`
  的段设置 `seg_passable=False`（或新增一个等价的 `seg_risky` 并入 `relax_mask`）；
  **不改 `smooth_path_los` / `is_traversable`**，所以路径本身仍然是斜的，规划器照常"犯错"；
- 结果：策略看到斜向路径（几何 + depth），但偏离它不被罚、在 1.6 m 宽通道里仍能拿到 progress；
  真正跟斜线走的后果是跌落终止。策略有空间/有动机去对齐楼梯轴，而不是被路径硬拽下去；
- 这就是"策略判断"：不是规划器告诉它不行，而是训练中"跟错路径 → 跌落/无收益"的经验。

配套：

- **下楼课程**（4.2）：没有下楼局，策略没有样本学判断；`descent_goal_prob=0.2` 把下楼占比
  从 1.5% 提到 15–20%。
- **即时后果**（4.4）：`base_contact` 可能在落到下一级后才触发；加一个"base 高度比路径局部 z
  低 >0.4 m"的跌落终止（或垂直速度阈值），缩短信用分配，让"跟斜线"立刻变差。
- **可选的观察信任位**：如果 1–2k 轮微调后策略仍然跟斜线，再把 per-waypoint 的 risk flag
  加进观测（path tensor 第 5 通道或独立 term，obs/path_length/网络同步改）。这是"告诉它"，
  优先级低于让它从后果中学。

**关键**：标签的作用是"**许可 + 加速器**"，不是策略判断的唯一来源。它让策略可以偏离斜线
而不被 deviation penalty 罚（这是它能施展判断的前提），并用跌落终止给出后果。为了逼策略
真正从 depth + 局部路径学会"楼梯边缘不能斜下"，建议**一部分斜穿段不打标签**（或训练期给
风险位、推理时去掉），否则策略只是在复制规划器的判断——规划器一错（比如别的不可通行几何），
它又会跟着错，正是现在这个问题。判断能力的最终来源必须是策略自己的深度/近场观测 + 跌倒后果，
规划器标签只负责把学习信号放大。

**实施顺序（建议）**：

- **A（先做）**：只加 20% 下楼数据 + 跌落终止，**不打 riser 标签**。1.5 m 的 deviation 死区
  已经允许策略偏离斜线而不被罚（payment gate 0.8 m 会暂时停付，但远小于跌落代价），
  所以这能直接测试：策略能否从 depth + 近场观测 + 跌倒后果自己学会对齐楼梯轴。
- **B（A 不够时）**：再加 riser 标签/relax 作为训练期许可和加速器，并保留一部分无标签斜穿段，
  防止策略变成"只认标签、不认环境"。若仍不够，再加训练期 risk 位（推理时去掉）。


### 4.1 规划器硬约束（可选，仅作部署安全网）

把 riser 检查接进 `is_traversable`/`segment_passable`（而不是只做标签）可以从源头消除斜穿，
但它会削弱"策略判断错误路径"的训练信号；建议只在部署层或明确要求"规划必须安全"时启用。
实现与风险见下面的原始条目。

在 `Prm` 增加一个 riser 方向检查，并在建图与 LOS 平滑里都使用：

- 沿线找 `|Δh| >= riser_height_diff`（建议 20 单位 = 0.1 m）的相邻格对；
- 在跨越点用中心差分得到局部高度梯度（楼梯轴方向），与线段水平方向的夹角必须
  `|cos| >= cos(30°)`；否则该线段不可通行；
- 接在 `is_traversable`（PRM 边）和 `segment_passable`（LOS、噪声、segment mask）里。

离线原型（合成楼梯模板）：轴向 pass；45° 斜穿 / 侧向穿出 reject；平地上的转弯不受影响。
建议新增配置 `riser_height_diff`、`riser_max_angle_deg`，默认关闭，先在 B2W 打开。

**风险/回滚**：楼梯附近的 PRM 连通性可能变差，`a_star_failed_frac` 会上升。
缓解：30° 阈值可调、先只对 B2W 启用、看 48-env eval 的 A* 失败率和下楼路径；
必要时增加楼梯节点密度或加显式 stair portal。回滚只需把开关关掉。

### 4.2 训练分布：加 20% 下楼 focus

在 `RobotNavigationGoalCommandCfg` 加 `descent_goal_prob`（建议 0.2）：

- spawn 从 `focus_mask & spawn_mask`（楼梯平台，满足 spawn clearance）抽；
- goal 从 `valid_mask & ~focus_mask`（平台外）抽；
- 与现有 `focus_goal_prob` 互斥（同一局不同时做上/下楼）。

`path_aware.py` 设 `DESCENT_GOAL_PROB=0.2`。预期下楼占比从 1.5% 提到 ~15–20%。
现有 checkpoint 没有下楼经验，规划器修好后建议从 `model_5999` 续训/微调
（LR 已在 1e-4、σ 0.25，微调的 LR/σ 需要单独设计，不能直接套最后一轮的末端排程）。

### 4.3 评测

- `dz_net_m` 已加到 `eval_policy.py`，`scripts/analyze_eval_buckets.py` 已加
  ascent/flat/descent 分档；
- 下一步在 eval 记录里加"下楼段是否被标 risky"和"策略相对该段的偏离"：
  如果策略学会了判断，它会在 risky 斜穿段上偏离路径、对齐楼梯轴，而不是跟着斜线；
- 48 env × 400 局复测：下楼占比、risky 下楼占比、descent SR、drop 终止数、
  `a_star_failed_frac`、整体/上楼不回退。

### 4.4 即时后果：跌落终止

`base_contact` 要等落到下一级/地面才触发，而斜穿段在跌落前仍可能拿到 progress。
加一个终止项（新 termination，需同步架构文档 §10）：

- base 高度比计划路径的局部 z 低 > 0.4 m（大于一级 0.2 m 台阶，避免误伤正常下楼）；
- 或用短窗口的垂直速度/高度骤降判据。

风险：正常下楼时 base 会随台阶下降，阈值要大于单级台阶；用 0.4 m 或 2 级台阶起步，
在 48-env eval 里检查正常下楼 SR 不被误杀。这个终止让"跟斜线"的后果立刻出现，
是策略判断的关键信用分配。

## 5. 判据

| # | 判据 | 目标 |
|---|---|---|
| D1 | 标签单测：轴向不 risky、45° risky、平地转弯不 risky | 通过 |
| D2 | 下楼 episodes 占比（dz_net ≤ −0.2） | ~15–20% |
| D3 | 下楼路径中被标 risky 的比例 | 与规划器产生斜穿的比例一致（当前 LOS 捷径下应 >30%） |
| D4 | risky 下楼段的策略行为 | 偏离斜线、对齐楼梯轴；SR 接近 safe 下楼段 |
| D5 | 跌落终止误杀 | 正常下楼 SR 不降 >5 点 |
| D6 | 整体/上楼 SR | 对 6000 基线不回退 >5 点 |
| D7 | 若 1–2k 轮微调后仍跟斜线 | 再加 observation 的 risk flag（path 第 5 通道） |
