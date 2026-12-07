# v1.6 方案：近场 query + 路径 dropout + 头组分工（v3，2026-12-01）

> 状态：**已按本方案落地（2026-12-01，工作区改动，未提交）。**
> 实现记录见 §6；训练代码、配置、观测均已修改；`docs/specs/architecture.md` §5/§7/§11/§14 已同步，
> 单测 53 条通过。
> 来源：v2（`near_query` 单点替换）+ `agent_do_qwen.md`（三机制合并）。本版把两者合并为一份可实施
> 方案，并修正 qwen 稿里 5 处会直接影响结果的问题（§2）。
>
> 一句话：**方向正确——near-query 修"注意力不看近场"，路径 dropout 补"没有压力"，头组分工避免
> 远/近 query 在同一个 softmax 里竞争；但必须先修槽位错位和 resume/排程契约，否则跑出来的
> 不是这个设计。**

---

## 0. 结论摘要

1. 三机制合并是合理的，且比 v2 的单点替换更完整：far 头保留旧目标 query，near 头用 5 个近点
   token 专门看 0.4–2.0 m；dropout 让"没有路径"的回合必须靠视觉；SRU/头部形状不变，旧记忆可复用。
2. qwen 稿有 5 处必须修正（详见 §2）：
   - **near token 的 proprio 槽位错位（最严重）**：`d_path` 是 proprio[12]，goal 是 [13:17]；
     qwen 代码把 `info[16]` 当 `d_path`、把 `[12:16]` 当 goal，dropout 会误删目标距离；
   - **"resume 逐位一致"不成立**：参数手术是精确的，但 query 内容与局部观测都变了，行为必然不同；
   - **warm start 与 `log_std` 排程冲突**：`--warm_start` 会把 LR/entropy/`log_std` 墙一起归零；
   - **`get_path_local` 的 reward/eval 契约**：`heading_progress_to_path` 与 `eval_policy
     --query_lookahead` 都调用它并取最后一个点，改签名必须保住"最后一点 = horizon"；
   - **2657 维契约的连带**：legacy 评测、导出器、部署 ONNX 都要同步，否则旧 checkpoint 会静默切错块。
3. 修正后的目标结构：obs 2657 = 17 + 60 + 20 + 2560；`path_length` 80；局部路径 2 m / 5 点
   （0.4–2.0 m，不含起点，raw `log(1+d)`）；far = 旧 heads 0,1，near = 旧 heads 2,3；
   near token 槽位 = `[proprio 0:12, d_path(12), wp_dir(13:15), wp_logdist(16)]`；
   `near_pool` mean 初始化；路径 dropout p=0.2、episode 级、actor-only、两套 DML 共享。
4. 执行顺序建议：**A（全案）先跑**；`C`（§10 单点、旧 obs、零新参数）作为诊断/回退臂，
   而不是和 A 并列的"主对照"——A 与 C 之间同时变了观测布局、头拆分和 dropout，不能归因。
5. 窄门：1.0–1.2 m 仍不可规划（`v1p5_obstacle_plan.md` §0.5）；≥1.4 m 可能从近场 query 受益，
   但没有同规格 trace，需单独评测。

---

## 1. 合并后的设计

### 1.1 观测（sim 侧）

```
obs_actor  (2657) = [proprio 17 | global path 60 | local path 20 | depth 2560]
obs_critic (5794) = [proprio 17 | global path 60 | local path 20 | time 1 | height 3136 | depth 2560]
path_length = 80, num_waypoints = 20
```

- `MultiPath.get_path_local(horizon_m=2.0, num_points=5, include_start=False, raw_log_distance=True)`：
  `s_i = (i+1)·horizon/N` → 0.4 / 0.8 / 1.2 / 1.6 / 2.0 m；方向 = `(p(s_i)-root)/||·||`；
  第 4 维 = **raw** `log(1+d_i)`（与 `goal_commands.py:814` 的 goal 距离同尺度；
  旧的 `/max_log` 归一化会让 query 槽位 16 的语义与 `info_proj` 训练时不一致）。
- `config/path_aware.py`：`LOCAL_PATH_HORIZON_M=2.0`、`LOCAL_PATH_NUM_POINTS=5`；
  `local_path_term()` 传 `horizon_m/num_points/include_start/raw_log_distance`；
  噪声降到 `translation=0.15, rotation=0.05`（0.4 m 点上 0.5 m 平移是 125% 扰动）。
- `observations.generated_path_local_reshaped` 与 `goal_commands.get_path_local` 包装层同步加参数，
  默认值保持"旧调用仍返回含起点的 15 点"会与 qwen 方案冲突——统一改成新默认，
  并同步 `rewards.heading_progress_to_path` 的 docstring 与测试（见 §2-4）。
- **不新增观测项**；`insert_obs_terms` 的位置契约不变（`distance_to_path` 在前、`target_path_local`
  紧跟 `target_path`）。

### 1.2 网络（actor 侧）

```
depth tokens (40×64) ── self-attn + FFN（不变）──► x
far  : info_proj(proprio17) ──► heads 0,1 (2×16) ── out_proj_far(32→64) ─► far_out
near : info_proj(near_token_i) ×5 ──► heads 2,3 ──► near_pool(160→32) ── out_proj_near(32→64) ─► near_out
image_feat = far_out + near_out (64)   ← 加性合并，SRU 输入仍是 81
```

**near token 的 17 维布局（修正 qwen 稿）**：

| 槽位 | 旧 query（goal） | 新 near token |
|---|---|---|
| 0–11 | 速度/重力/上次动作 | 同左 |
| 12 | `distance_to_path`（d_path） | **同左**（路径缺失时置 0） |
| 13–15 | 目标方向 xyz | **局部路径点方向 xyz** |
| 16 | `log(1+目标距离)` | **`log(1+该点距离)`**（raw） |

即 `info_near = cat([info[:, :12], info[:, 12:13], wp], -1)`，`wp` 为 `(B,5,4)` 的
`[dir3, raw_logdist]`。qwen 稿的 `cat([info[:, :12], wp, info[:, 16:17]])` 把方向放进槽位 12–14、
把 log 距离放进 15、把目标距离留在 16，**与旧 query 槽位不对齐**，`info_proj` 的已学语义会错位。

**头组拆分**（`HeadGroupCrossAttention`）：每个子注意力 2 头 × 16 维；
`q/k/v` 取旧 `in_proj_weight` 的对应 32 行；`out_proj_far` 取旧 `out_proj` 列 0:32、
bias 取旧 `b_out`；`out_proj_near` 取列 32:64、bias=0。
于是 `far_out + near_out` 在 "5 个 near query 都等于 goal 且 pool=mean" 时与旧 4 头**逐位相等**；
softmax 缩放同为 `1/sqrt(16)`，注意力 dropout 默认 0，和 `nn.MultiheadAttention` 等价。

**重要表述修正**：这只是**参数手术精确**，不是"resume 时计算逐位一致"。
实际 near query ≠ goal、局部观测也换成了 2 m/raw，所以第 0 步行为必然变。
可以做的精确检查是一个单测：强制 5 个 near query 都等于 goal、pool=mean 时，
新模块输出与旧 4 头模块逐位相等（验证手术本身）；但实际 A 臂的初始行为**没有**一个
预设数字，只能靠 near 头是否激活和行为是否偏离基线来判断接线。**C 臂**（单点替换）
才对照 §8 的 0.5 m 零样本（整体 0.3–0.5）。

**`near_pool`**：`Linear(5*32, 32)`，权重初始化为 `(1/5)·tile(I32,1×5)`、bias=0 → mean pool；
concat 保序让训练后能区分 0.4/2.0 m 的读出。新增参数仅 ~5.2 k。

**critic 不动结构**：`attn_critic_image_net` / `attn_height_net` 仍是旧 4 头单 query；
只有 `path_length` 与两个 PathEncoder 的 `max_len` 随观测变化。

**PathEncoder**：`max_len 30→20`，正弦 PE 前缀一致，buffer 取 `pe[:20]`；
其余权重原样；actor/critic 两份都要手术。

### 1.3 路径 dropout（压力机制）

- **范围**：actor-only；全局 60 + 局部 20 置零；`d_path`（proprio[**12**]）置零；
  **goal（proprio[13:17]）保留**；near 5 点替换为前向虚拟锚点
  `dir=(1,0,0), log1p(0.4..2.0)`；critic 不 mask。
- **粒度**：episode 级、p=0.2，在 `dones` 处重采样；MDPO 两套 DML actor **共享同一 mask**，
  否则蒸馏项在比较两个不同观测下的分布。
- **管线（实现版，比原稿更简单）**：`PPO`/`MDPO` 在 `act()` 里先把 policy 观测 mask 掉，
  再把 mask 后的观测存进 rollout；update 重算 log-prob 时直接用存储的观测，**不需要改
  `RolloutStorage`、generator 或任何 mask 切片**。mask 由算法持有，`process_env_step(dones)`
  在回合边界重采样；MDPO 在 split 之前对完整观测 mask 一次，两套 DML actor 天然共享。
  `act_inference` 不经过算法，不 mask。
- **为什么保留 goal**：goal 不是路径；"无路径 episode"应该是"目标 + 近场视觉"，
  正是 Go2W 式压力；把 goal 也删掉会退化成纯本体 query（之前的死路）。
- **代价**：20% 回合里策略看不到路线，reward 仍按真实路径付钱 → advantage 方差变大、
  整体 SR 可能短期下降；若 `Loss/explained_variance` 长期 <0.3，把 p 降到 0.1。

### 1.4 checkpoint 手术（可选，仅续训用）

`scripts/surgery_v1p6.py`（对 `model_4000.pt`）：

- `attn_image_net.cross_attn.in_proj_weight`（192×64）→ q/k/v 各 64×64，再按行 0:32 / 32:64
  切给 far/near；`out_proj`（64×64）按列切；`out_proj.bias`：far=旧 bias，near=0；
- `info_proj / self_attn / ffn / norm1 / norm2 / pos_encoding` 同名拷贝；
- `near_pool` 按 mean 初始化；
- actor/critic 的 `PathEncoder`：PE buffer 取旧 `pe[:20]`，其余拷贝；
- `memory_a / memory_c / linear_dropout_* / actor / critic / time_layer / log_std` 原样；
- 优化器：改动/重命名的键丢弃 Adam state，其余保留；
- **normalizer 不用重映射**：B2W 的 `empirical_normalization = False`（`rsl_rl_cfg.py:28`），
  qwen 稿 §4 的 mean/var 重映射在本任务不生效；
- 两个 DML actor 载入同一份 state dict（`on_policy_runner.load`），手术一次即可。

---

## 2. 与 `agent_do_qwen.md` 的修正清单

| # | 严重度 | 问题 | 修正 |
|---|---|---|---|
| 1 | **高** | near token 槽位错位：`cat([info[:12], wp, info[16]])` 把 wp 放到 12–15、goal logdist 留在 16；dropout 又把 `info[16]` 当 `d_path` 置零、把 `[12:16]` 当 goal 保留 | 按 §1.2 的槽位：`cat([info[:12], info[12:13], wp])`；dropout 置零 `info[12]`，保留 `13:17` |
| 2 | 中 | "resume 时网络计算与 model_4000 逐位一致" | 参数手术精确，但 query 内容与局部观测变了，行为必变；第 0 步验收对照 §8 的 0.5 m 水平 |
| 3 | 中 | "WARM_START 重启 cosine，但 `log_std` 不重置" | `--warm_start` 会把 iteration 归零，LR/entropy/`log_std` 墙一起重启（`train.py:205-215`）。要么 plain resume（§10 原案），要么新增一个"只重启 LR"的 offset 参数；二选一写清 |
| 4 | 中 | `get_path_local` 改签名会牵连 reward/eval | `rewards.py:341` 取 `local[:,-1,:2]`；`eval_policy.py:747` 取 `local[:,-1,:3]`。新默认必须保证**最后一点 = horizon**（`include_start=False` 时成立）；补测试与 docstring，并同步 goal command 包装层 |
| 5 | 中 | 2657 维契约的连带没有列全 | `eval_policy --legacy_env` 会 pop 局部项并设 `path_length=60`，新模块会切错块；legacy 模式必须走旧模块/禁用 near query。`convert_checkpoint.py`、4 个导出器、部署 ONNX 同步改 |
| 6 | 低 | qwen 稿 §4 的 normalizer 重映射 | B2W `empirical_normalization=False`，本任务不需要 |
| 7 | 低 | 训练命令 `--seed 42` | 基线是 seed 60；A/C/B 各臂用同一 seed，减少方差 |
| 8 | 低 | 断言"近场头主导速度输出" | 结构只保证 far/near 分工，不保证主导；主导性靠探针测 |

---

## 3. 训练协议与判据

### 3.1 臂与顺序

| 臂 | 内容 | 用途 |
|---|---|---|
| **A** | 全案：2657 观测、far/near 头组、5 近点、dropout 0.2 | 主臂 |
| B | A 去掉 dropout | 若 A 平地回退 >5 点，判断是不是 dropout 的锅 |
| C | §10 原案：旧 obs 120、单 token 0.43 m、固定 log(1.5)、无 dropout/头拆分 | 便宜的诊断/回退臂（8 h、零新参数） |
| D | A 去掉 near query（只剩 far + dropout） | 仅在 A 失败且怀疑 dropout 是唯一有效项时 |

**注意**：A 与 C 之间同时变了观测布局、头拆分、dropout，A vs C **不是**干净归因；
若 A 有效，用 B 判断 dropout 是否必要；若 A 无效，C 只能回答"单点近 query 是否有用"，
不能回答"多 token/头拆分是否救了它"。

### 3.2 训练设置

| 项 | 值 |
|---|---|
| 起点 | **从头训练**（2026-12-01 决定）。手术脚本保留为可选工具，只用于续训旧 checkpoint，本轮不使用 |
| 排程 | 从 iteration 0 开始：LR 1e-3→1e-4、entropy 400/2600、`log_std` 墙 **−0.4 保持到 300 → −0.6 @2200 → −1.0 @3600**（v1.6 sigma 修正）；4000→6000 续训尾段再降到 **−1.386（σ 0.25）@5500**，全部按新架构重新走 |
| 预算 | 本次按 **6000 轮**跑（约 24 h）；方案原建议先到 4000（约 16 h）看分档，再决定是否延长 |
| seed | 60（与基线一致） |
| 中途评测 | 2000 / 3000 / 4000 的 200 局评测由 launcher 在训练结束后执行；若要提前做确定性评测，需在对应轮次停训练 |

> 为什么从头训练：归因报告的核心怀疑是**旧策略把楼梯深度特征读成"危险"**；resume 会把这套已经退化的
> 表征和注意力一起带进新架构，2000 轮未必洗得掉。从头训练让 near/far 注意力与深度分支一起学，
> 归因也干净（没有手术/旧策略残留）。代价是训练时间翻倍，且没有"同一 run 内的旧基线"可直接对照；
> 基线用已记录的 model_4000 400 局结果（0.833）。

**第一次从零训练的 sigma 塌缩（2026-12-01）**：success 0.436 @295 → 0.15 @650，同期 σ 0.60 → 0.93；
与 B12 warm-start 事故**同机制**（`log_std` 初始上界 +0.1 让熵奖励把 σ 推高，移动墙 600 才开始、
余弦起步太慢），不是代码 bug（EV 0.32→0.90、KL 稳定、invalid/A* 与基线相当）。重启配置：
`log_std_max_initial` +0.1 → **−0.4**（σ 0.67），`log_std_anneal_start` 600 → **300**；架构、
路径 dropout 保持不变，单变量验证 sigma。Go2W path-aware 覆盖回旧值。

**续训尾段（2026-12-02）**：4000 轮评测后按计划续训到 6000；新增 `log_std_tail_start/end/max`，
主日程保持 −1.0 到 4000，再余弦降到 `ln(0.25) = −1.386`（σ 0.25）@5500 并保持。
Go2W PathAwareV2 把 tail 置 0（关闭）。

### 3.3 判据

| # | 类型 | 判据 | 不满足 |
|---|---|---|---|
| G0 | 接线 | 单测通过：obs 2657、near token 槽位、batch/inference/导出；训练初期 near 头权重与注意力输出非零（从头训练不需要手术恒等） | 槽位/形状错了 |
| G1 | 机制 | near 头单独扫 **wp 方位**：\|ΔW\| 明显 >0.06；wp 弧长 0.4→2.0 m 时行均值向近场单调移动 | 图像分支仍是固定池化 |
| G2 | 机制 | 冻结 trace：near 头行均值 ≥3（近场），far 头保持中部 | near 头未被使用 |
| G3 | 行为 | `dir_z_max ≥ 0.35` 的 SR 从 0/13 提升（目标 >0.3） | 主目标未达成 |
| G4 | 回归 | 整体 ≥0.78（回退 ≤5 点）；平地楼梯 ≥0.83 | 过度退化 |
| G5 | 回归 | maze / non_maze / pits 各不降 >5 点 | 局部路径 2 m 砍短了跟踪能力 |
| G6 | 诊断 | dropout 关掉（B）后 G1/G3 是否消失 | 判断 dropout 的必要性 |

### 3.4 止损

- 4500 轮：`dir_z≥0.35` 仍 0 成功且 near 头 |ΔW|<0.1 → 停 A，转 C 或辅助损失/成功经验主线；
- 5000 轮：整体 SR <0.75 且无回升趋势 → 停，不当"再给 500 轮"的赌注。

---

## 4. 主要风险

| 风险 | 说明 | 处理 |
|---|---|---|
| 局部路径 6 m → 2 m | PathEncoder 失去 2–6 m 的转弯预判；maze/pits 可能退化 | G5 单独看；退化则把 near 2 m 作为**独立观测项**（obs +20、path_length 140），不砍 6 m 局部项 |
| 5 token 塌缩 | 0.4–2.0 m 都在图像下半区，5 个读出可能趋同 | 探针看 5 个读出相关；>0.95 退化为 3 token（0.4/1.0/2.0） |
| slot 16 的数值尺度变了 | 槽位对齐了语义（log 距离），但 `info_proj` 训练时见的是目标距离 2.3–3.7，近点是 0.34–1.10；第一层对 slot 16 的响应会变小 | 训练会适应；若 G1 无反应，试固定 `log(1.5)`（也在低端）或给 slot 16 加独立的 LayerNorm |
| dropout 惩罚"看不见路径"的回合 | 20% 回合目标可达但路线不可见，advantage 方差上升 | EV <0.3 → p 0.1；B 臂判断必要性 |
| 头拆分后 near 容量只有 2 头 | 近场可能需要更多容量 | 首版 2/2；若 G1 有反应但 G3 不动，试 3/1 |
| 导出/部署 2657 契约 | 4 个 wrapper、`convert_checkpoint.py`、部署仓库 | 训练后先做单环境推理对照 |
| resume 排程 | `--warm_start` 会重置 `log_std` 墙（B12 历史问题） | 用 plain resume；或新增 offset 参数 |
| 冻结样本少 | 7 个样本、单次地形抽取 | 行为判据用 400 局，不用 vx 单点 |

---

## 5. 不在本轮

- 1.0–1.2 m 窄门：规划器分辨率问题，先改 PRM（门洞局部加密/专用边）。
- critic 的 near-query：先让 actor 证明有效。
- gating（Haro §VI-C）：dropout 已给压力，首版不做，避免混淆归因。
- 成功爬升经验回放/地形课程：若 v1.6 的 G3 仍为 0，这是下一轮主线，不是本轮的兜底。

---

## 6. 实现记录（2026-12-01）

| 文件 | 改动 |
|---|---|
| `sru-navigation-sim/.../mdp/navigation/path_generator.py` | `get_path_local` 增加 `include_start` / `raw_log_distance`；默认值保持旧行为，观测项显式传新值 |
| `.../mdp/observations.py`、`.../navigation/goal_commands.py` | 局部路径观测与新参数透传 |
| `.../config/path_aware.py` | `LOCAL_PATH_HORIZON_M=2.0`、`LOCAL_PATH_NUM_POINTS=5`、2 m/5 点/不含起点/raw log、噪声 0.15 m/0.05 rad |
| `.../config/rl_cfg.py` | `near_far_attention` / `local_path_points` / `local_path_horizon_m` / `path_dropout_prob` |
| `.../config/b2w/agents/rsl_rl_cfg.py` | `path_length=80`、near/far 开启、dropout 0.2（MDPO 与 PPO）；MDPO `log_std_max_initial=-0.4`、`log_std_anneal_start=300`（sigma 修正）、`log_std_tail_* = 4000/5500/−1.386`（续训尾段） |
| `.../config/go2w/agents/rsl_rl_cfg.py` | Go2W path-aware 显式关掉 near/far 与 dropout，只继承 80 维布局 |
| `rsl_rl/networks/sru_memory/attention.py` | `_CrossAttentionFuseBase`（公共管线）、`HeadGroupCrossAttention`、`NearFarCrossAttentionFuseModule`；旧模块行为不变 |
| `rsl_rl/modules/actor_critic_sru.py` | near/far 选择、near token 构造（槽位修正版）、`apply_path_dropout`、固定前向锚点、4 个导出 wrapper |
| `rsl_rl/algorithms/{ppo,mdpo}.py` | `path_dropout_prob`；`act` 中 mask 观测、`process_env_step` 在 dones 处重采样 |
| `rsl_rl/runners/on_policy_runner.py` | checkpoint 载入时 optimizer state 不兼容则警告并新建（模型仍 strict） |
| `sru-navigation-sim/scripts/eval_policy.py` | legacy 模式关闭 near/far 与 dropout；新增 `--v15_layout` 让 model_4000 等旧 checkpoint 在旧布局（15 点/6 m、path 120、单 query）上可评测；`--query_lookahead` 的 query 槽位修正为 13:16 / 16（旧脚本写的是 12:15 / 15，归因报告 §7 的零样本探针受此影响） |
| `scripts/surgery_v1p6.py` | 可选工具（续训旧 checkpoint 用）；在 `model_4000.pt` 上已验证 strict 载入成功；从头训练不使用 |
| `sru-navigation-sim/tests/test_v16_nearquery.py` | 10 条新断言（局部路径采样、观测契约、手术恒等、near pool、mask 语义、batch/legacy） |

验证：`pytest sru-navigation-sim/tests -q` → **53 passed**；`surgery_v1p6.py` 在
`2026-12-01_09-06-58_b2w_pathfix_v1p5d/model_4000.pt` 上 strict load 成功；JIT/ONNX 导出均可运行。

**未做**：部署仓库的 2657 契约、`analyze_freeze_trace.py` 的 near/far 探针（只更新了
`probe_v1p5_layer_attribution.py` 的调用签名）、实际训练。

**Go2W 对应实验（2026-12-03）**：新增 `Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0`，runner 完全继承
B2W（seed 60、6000 轮、near/far、2 m/5 点、dropout 0.2、σ 修正 + 4000→5500 尾段）；env 继承
`Go2WNavigationEnvCfg_Paper` → `B2WNavigationEnvCfg`，地形、奖励、事件、90 s 回合和 path-aware v2
层都与 B2W 相同，仅 robot / 低层 locomotion / 接触体名 / 相机不同。相机用**实机实测**部署值：
离地 0.498 m、16.0° 下俯、+3.5° 横滚，848×480 K 缩到 64×40（fx 32.2538 / fy 35.6136 / cx 31.8263 /
cy 20.3702），深度 0.15–10 m；安装随机化沿用 B2W（±0.1 m、±5°）。另加 **real-mask 深度空洞回放**
（actor-only，5374 帧实机 mask，p_active 0.7 / stairs 0.6 / severe 0.5）、**10 级 ×0.30 m 踏面长楼梯**
（步高 0.15–0.18 m、平台 1.5–1.8 m、净宽 1.35 m、两侧墙、中心 1 格出生区）和 **1.1 m 窄门地形**
（`doors` 子地形 proportion 0.10，PRM 门中心线节点配对，解决 1.0–1.2 m 不可规划）。旧的 Go2W V2
回退配置保留。单测 63 条通过。
