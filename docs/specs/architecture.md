# B2W Path-Aware 导航系统架构（活文档）

> **这份文档描述"现在是什么"**，而不是"当初想做什么"。`specs/agent_doing.md` 是 v1 的设计稿，
> `reports/*.md` 是每一轮失败的分析。三者冲突时以本文件为准，本文件与代码冲突时**以代码为准**，
> 然后把本文件改对。
>
> 维护规则见 §0。当前对应代码：`sru-navigation-sim` 工作区 + `sru-navigation-learning`（rsl_rl），
> 最后一轮改动是 **v1.3**（commit `518964f`）。

---

## 0. 怎么维护这份文档

### 0.1 每个数字的来源

| 内容 | 权威来源 |
|---|---|
| 奖励表、终止项、事件、场景 | `isaaclab_nav_task/navigation/config/b2w/navigation_env_cfg.py`（实例化后的 `B2WNavigationEnvCfg`） |
| 路径管线与共享层 | `isaaclab_nav_task/navigation/config/path_aware.py::apply_path_aware_v2` |
| 训练超参 | `isaaclab_nav_task/navigation/config/b2w/agents/rsl_rl_cfg.py::B2WNavMDPORunnerCfg` |
| 网络结构 | `sru-navigation-learning/rsl_rl/modules/actor_critic_sru.py::ActorCriticSRU` |
| 算法 | `sru-navigation-learning/rsl_rl/algorithms/mdpo.py` |
| 时序 | `IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py::step` |

### 0.2 什么时候必须改这里

改了下面任何一项，**同一个 commit 里**要更新对应小节，并在 §14 追加一行：

- 奖励项/权重/`params` → §9
- 观测项或维度 → §5（**必须同时改 `path_length` 与网络断言**）
- 终止项 → §10
- 网络结构 → §7
- 算法超参 → §8
- 环境/场景/时序 → §2、§3
- 路径管线 → §4

单测在 `sru-navigation-sim/tests/`（当前 35 条），
跑法：`PYTHONPATH="$PWD/sru-navigation-learning:$PWD/sru-navigation-sim" ~/miniforge3/envs/sru-pathaware/bin/python -m pytest sru-navigation-sim/tests -q`。

### 0.3 同步是强制的，不是自觉

- `CLAUDE.md` §1 把上面的映射写成工作规则，每个会话都会读到；
- `.githooks/pre-commit`（+ `scripts/check_arch_sync.py`）在**提交时**检查：
  暂存区里有被监视目录的改动、却没有本文件 → 拒绝提交，并打印"哪个文件对应哪一节"。
  启用：`git config core.hooksPath .githooks`（`setup.sh` 会做）。确实是纯注释/格式化时
  用 `ARCH_SKIP=1 git commit ...` 放行；
- `/arch-sync` 这个 slash command 是"照着 diff 更新本文件"的固定流程；
- `scripts/dump_env_cfg.py` 打印**实例化后**的奖励表/终止项/观测顺序，用来核对 §5、§9、§10
  里的数字（Isaac Kit 会吞 stdout，所以写 `/tmp/b2w_env_cfg.md` 再 cat）。

---

## 1. 系统全貌

```
                 ┌──────────────── 规划层（每回合一次，5 Hz 可在部署时替换）────────────────┐
                 │ 地形高度场 → free_mask → PRM + A*/GBFS → 稀疏点 → 视线(LOS)平滑 → 稠密路径 │
                 └──────────────────────────────────┬─────────────────────────────────────────┘
                                                    │ 15 个全局点 + 15 个局部点（机器人系）
┌───────────────────────────────────────────────────▼─────────────────────────────────────────┐
│ 跟踪层（本仓库训练的 RL 策略，5 Hz）                                                          │
│  观测 [proprio 17 | path 120 | depth 2560] → ActorCriticSRU → 动作 (vx, vy, ω)                 │
└───────────────────────────────────────────────────┬─────────────────────────────────────────┘
                                                    │ 速度指令（经 tanh、缩放、一阶低通）
┌───────────────────────────────────────────────────▼─────────────────────────────────────────┐
│ 执行层（冻结的 locomotion 策略，50 Hz）                                                       │
│  [base_vel, gravity, cmd, joint_pos/vel, last_action] → 关节位置/速度目标 → PD               │
└───────────────────────────────────────────────────────────────────────────────────────────────┘
```

三层是**解耦的**：执行层是一个训练好、不再更新的盲走策略（`policy_b2w_new_2.pt`）；
跟踪层看到的一切路径信息都来自规划层，**策略本身不做全局重规划**——它只在
"贴着路径走"和"绕开路径上没有的东西"之间做局部取舍。

### 1.1 设计目标与硬约束

1. **严格跟路径**：部署时机器人必须走规划出的路线，"抄近道"是失败而不是优化。
2. **局部自主**：路径上没有的新障碍要能绕，绕完要回来。
3. **不切大弯**：拐角必须走到拐角，不能把 L 形路径当弦走。
4. **可部署**：不引入部署时给不出的观测量（例如"1.5 m 处路径的绝对角度"——
   路径点已经在机器人系里，角度可以自己算）。

这三条互相拉扯：1 和 3 要求贴线，2 要求允许偏离。解决办法不是调一个折中权重，
而是**把"该走多少路"和"允许偏多远"分成两个不同的机制**（§4.4 的支付门 vs §9.1 的走廊惩罚）。

---

## 2. 时序

| 频率 | 周期 | 内容 |
|---|---|---|
| 物理仿真 | 200 Hz | `sim.dt = 0.005` |
| 跟踪层（策略） | **5 Hz** | `decimation = 40`，`step_dt = 0.2 s` |
| 执行层（locomotion） | 50 Hz | `low_level_decimation = 4` |
| 深度相机 / 高度扫描 | 5 Hz | `update_period = decimation * sim.dt` |
| 接触力 | 200 Hz | 保留 40 步历史 |

一个策略步 = 450 步（90 s 上限）。`Episode_Reward/*` 在日志里被除以 `episode_length_s`，
所以**每回合总收入 = 日志值 × 90**。

### 2.1 一步之内的顺序（重要，决定了"滞后"）

```
step():
  1. episode_length_buf += 1
  2. 执行动作（40 个物理步，低层策略 4 次）
  3. termination_manager.compute()      ← 驻留计数 steps_at_goal 在这里更新
  4. reward_manager.compute()           ← 所有奖励项读到的都是【上一步】的路径度量
  5. _reset_idx(env_ids)                ← 回合状态清零
  6. command_manager.compute()          ← 路径度量在这里刷新（_refresh_path_metrics）
  7. observation_manager.compute()
```

第 4 步在第 6 步之前，所以 `progress_along_path`、`path_deviation_penalty`、
`heading_progress_to_path` 的胡萝卜位置、以及 `at_goal_navigation` 用的目标向量，
全部**滞后一步（0.2 s，约 16 cm）**。这是已知缺陷，没有修（见 §12-3）；
但驻留计数（第 3 步）与驻留势函数（第 4 步）在同一步内是一致的，不受影响。

---

## 3. 场景与随机化

### 3.1 地形

`MAZE_TERRAIN_CFG`：每块 30 m × 30 m，6 行 × 30 列，`horizontal_scale = 0.1 m`，
`vertical_scale = 0.005 m`。四类子地形：

| 子地形 | 比例 | 说明 |
|---|---:|---|
| `maze` | 0.30 | 15×15 格、格宽 2 m、随机墙（比例 0.5）、带楼梯与目标槽 |
| `non_maze` | 0.20 | 同上但无迷宫结构（开阔地） |
| `stairs` | 0.30 | 5 级台阶，每级 0.2 m 高、0.4 m 深，总爬升 1 m（26.6°） |
| `pits` | 0.20 | 深坑 |

训练用 `num_rows=6, num_cols=30`（180 块，按 1046 envs 分摊）。**Play 与评测共用同一个网格**
（`config/path_aware.py` 的 `EVAL_TERRAIN_ROWS/COLS` = 4×12 = 48 块）：原来 Play 缩到 2×2 = 4 块，
比子地形种类还少，一次 playback 里经常一块楼梯都没有——而楼梯正是评测里最差的一档（SR 0.333，
15 局 11 局撞停）。`eval_policy.py` 因此不再默认覆盖地形尺寸，`--terrain_rows/cols` 只作实验用。

生成器在每个瓦片上额外产出三张掩码（`terrains/patches.py` 挂到 terrain 上）：

| 属性 | 含义 |
|---|---|
| `_height_field_valid_mask` | 可放目标的位置（已做 5 格安全 padding、边界排除、楼梯高差 padding） |
| `_height_field_spawn_mask` | 可出生的位置（6 格 padding） |
| **`_height_field_obstacle_mask`** | 生成器**实际放置**的障碍/坑，在任何 padding 之前快照；PRM 的自由格靠它排除（v1.5） |
| `_height_field_focus_mask` | 需要特定行为才能到达的目标区：楼梯平台（`platform_mask`），供 v1.5-F 的定点采样 |

楼梯**踏面**在 v1.5 起记为 valid：它们本来就是可走的，之前记成 invalid 只影响目标采样，
但有了障碍掩码之后会被误判成"墙"，让所有平台目标不可达。

### 3.2 传感器

| 传感器 | 参数 | 用途 |
|---|---|---|
| `raycast_camera` | 深度图，192×120 下采样 3 → **64×40**，水平视场 ~106°（fx 72.7），下俯 20°，量程 11 m | policy + critic |
| `height_scanner_critic` | 10 m × 10 m 网格，分辨率 0.2 m → 51×51，yaw 对齐 | **仅 critic** |

深度图送进网络前被 reshape 成 `(64, 5, 8)`（64 通道 × 5 × 8 = 2560），高度图编码成 `(64, 7, 7)`。

### 3.3 随机化

| 事件 | 范围 | 备注 |
|---|---|---|
| 出生朝向 | **yaw ∈ (−π, π)** | 故意不做朝向对齐：部署时给不了 |
| 出生位置 | 0（由地形采样决定） | |
| 关节初值 | 默认值 × [0.5, 1.5] | |
| 相机安装误差 | 高度 0.1 m、roll/pitch/yaw ±5° | |
| 摩擦 | 静 0.8–1.2，动 0.7–1.0，恢复 0–0.1 | |
| 外力推 | 每 0.2–5 s，Δv ∈ ±0.5 m/s (x,y) | 训练有、Play 无 |
| 动作低通 α | 每维 U(0.1, 0.6) | 见 §7 |
| 动作尺度 | `randomize_action_scale` | |
| 观测延迟 | `ObservationDelayManagerCfg` | |
| 深度噪声 | `DeltaTransform*Noise`：旋转 0.1 rad、平移 0.5 m、概率 0.1 | 只作用在 policy 组 |

**出生朝向全向**是这一整套奖励设计的根源：策略必须自己学会"先转身"，而转身不产生位移，
所以位置型奖励对它一个梯度都没有（这就是 `heading_progress_to_path` 存在的原因）。

---

## 4. 路径管线

代码：`navigation/mdp/navigation/prm.py`、`path_generator.py`。
B2W 用 `path_pipeline = "v2"`；Go2W 仍是 `"legacy"`，两者不要混。

### 4.1 路径类别

每回合按权重抽一个类别，决定"路径有多不完美"：

| 类别 | 权重 | 含义 |
|---|---:|---|
| `optimal` | **0.60** | A* 最优 |
| `mildly_non_optimal` | **0.25** | 轻度绕远（GBFS + 逐点视线平滑） |
| `highly_non_optimal` | **0.05** | 明显绕远（GBFS + 保守平滑，保留锯齿） |
| `infeasible` | **0.10** | 路径本身不可行（训练"不要盲从路径"） |

（v1 之前是 `[0, 0, 0.5, 0.5]`；v2 改为 `[0.45, 0.25, 0.20, 0.10]`；v1.5-F 把
`highly_non_optimal` 0.20 → 0.05、`optimal` 0.45 → 0.60——部署契约是"每段全局规划都最优"，
锯齿只是兜底。`infeasible` 保持 0.10，它是"路径拐进墙"的唯一训练来源。）

### 4.2 生成

1. **free_mask**：`[GROUND_MIN, PLATFORM_MAX] = [0, 205]`（高度单位，×0.005 = 0~1.025 m）
   **再减去生成器的障碍物掩码** `~_height_field_obstacle_mask`。
   台阶踏面（40/80/120/160）与抬高平台（200）都在高度带里——v1.1 之前用的是
   `ground(0–10) | platform(195–205)`，把整条台阶从可通行集里剔掉了，导致 stairs 瓦片的
   invalid 段数高达 8.14（修复后 0.95）。
   **v1.5 修掉的漏洞**：单靠高度判据时，障碍物（`1.5 m × U(0.5,1.5) = 0.75–2.25 m`）
   里 **≤1.025 m 的那约 18% 对规划是"自由"的**，clearance / 噪声幅度 / pinch / 阻塞事件落点
   全按"这里空着"处理，路径可以被推着穿过低障碍物。现在 `terrains/patches.py` 在
   `apply_padding` **之前**把 `~valid_mask` 存成 `_height_field_obstacle_mask`，PRM 直接读它。
2. **PRM**：N = 3000 个自由样本，k = 11 近邻，`padding = 4` 格；
   边的高度差上限 50 单位 = **0.25 m**。
3. **A***（optimal 类）或 **GBFS**（其它类）。
4. **视线平滑**：反复用直线替换子段，只要直线仍然 `segment_passable`。
5. **v2 噪声**：在**稀疏点**上加与间隙自适应的高斯噪声（`noise_max_m = 0.35`，
   `noise_clearance_frac = 0.5`，5 次重采样拒绝），**端点锁定**。
6. **阻塞事件**：`block_prob` 0.15 → 0.30 线性爬升（2000 轮），在路径中段注入一段不可行的局部段。
7. **稠密化**：沿平滑后折线重采样成 64 个点，供进度记账使用。

### 4.3 可通行性判定

`segment_passable` 对每一小段：

- 逐格（Bresenham）检查高度差 ≤ `max_height_diff = 0.25 m`；
- 最小间隙 ≥ `seg_padding_m = **0.31 m**`（实测机身半宽 + 0.05，不是 PRM 的 0.4 m）。

判定结果按**段**给出三个掩码：`seg_passable`、`relax_mask`（被噪声/阻塞夹住的段）、
`inv`（真的不可行）。

### 4.4 支付门（"该走多少路"）

每一段有自己的放款半径，三档：

| 段类型 | 门 | 含义 |
|---|---:|---|
| 正常 | **0.8 m** | 偏离超过 0.8 m，这一段的位移不计进度 |
| relax（噪声/阻塞段） | **1.2 m** | 路径本身可疑，允许更宽 |
| 不可行段 | `max(1.6 m, push + 0.6 m)` | 必须真的绕 |

### 4.5 弧长记账（v2 的核心）

两个标量，每步更新（`path_generator._v2_path_metrics`）：

- **`s_track`**：机器人投影到路径上的弧长，**每步最多前进 `SYNC_RATE = 1.0 m`**
  （= 5 m/s）。这个限速保证：投影"跳"过一段 U 形绕路不能白拿米数；
  只有当跳过的段完全不可通行（机器人真的绕过去了）才解除限速。
- **`s_reward`**：已付款的水位线。**每步与 `s_track` 同步棘轮**（只升不降）。

付款：

```
advance = clamp(s_track_new - s_reward, 0, PAY_CAP=1.5)
payable = (|s_glob - s_track_new| <= CONT_TOL=0.5) and (d_glob <= gate)
progress = payable and advance > EPS(0.04) ? advance : 0
```

要点：**没付款时水位线也涨**。所以离线期间走的米数不会被"补发"，但也不会欠账——
回到门内后 `advance` 立刻非零，马上继续收钱。**它不是延迟惩罚，只是"离开路径的那几米不给钱"。**

### 4.6 输出

- **全局路径**：15 个点 × 4（机体坐标系下的 x, y, z, log 距离）= 60 维；
- **局部路径**：从 `s_track` 起 6 m 内 15 个点 × 4 = 60 维。

### 4.7 目标落点（v1.5-F）

每回合以 `focus_goal_prob`（默认 **0.2**，`path_aware.FOCUS_GOAL_PROB`）的概率把目标抽到
**focus 区**（楼梯平台），出生点则从 focus 区**之外**抽——这样两者的连线必须翻过楼梯。
其余回合照旧从 `valid_mask` 抽（平台点仍按原逻辑重复 10 倍）。

存在的理由：v1p4 的 200 局评测里 190 局的路径起伏 < 5 cm，而起伏 0.2–0.5 m 的 3 局全失败；
"路径要爬楼梯"在训练分布里几乎没有（`reports/v1p4_freeze_diagnosis_2026-11-30.md`）。

> 窄门（1.0 m 开口）**没有**落进这一版：实测 PRM 穿不过 1.0–1.2 m 的洞（`v1p5_obstacle_plan.md` §0.5），
> 需要先改规划器。

---

## 5. 观测

两组都用 `concatenate_terms = True`，顺序即拼接顺序。

| # | term | 维度 | policy | critic | 噪声 |
|---|---|---:|---:|---:|---|
| 1 | `base_lin_vel` | 3 | ✓ | ✓ | U ±0.2（仅 policy） |
| 2 | `base_ang_vel` | 3 | ✓ | ✓ | U ±0.1 |
| 3 | `projected_gravity` | 3 | ✓ | ✓ | U ±0.1 |
| 4 | `last_action` | 3 | ✓ | ✓ | — |
| 5 | `target_position`（方向 xyz + log 距离） | 4 | ✓ | ✓ | Δtransform |
| 6 | **`distance_to_path`** | **1** | ✓ | ✓ | — |
| 7 | **`target_path`**（15 点全局） | **60** | ✓ | ✓ | Δtransform-path |
| 8 | **`target_path_local`**（15 点局部 6 m） | **60** | ✓ | ✓ | Δtransform-path |
| 9 | `time_normalized` | 1 | — | ✓ | — |
| 10 | `height_scan_critic` | 3136 | — | ✓ | — |
| 11 | `depth_image` | 2560 | ✓ | ✓ | 深度噪声（仅 policy） |
| | **合计** | | **2697** | **5834** | |

### 5.1 布局契约（最容易踩的坑）

`ActorCriticSRU` 是**按位置切片**的：

```
actor  = [proprio 17] [path 120] [image 2560]
critic = [proprio 17] [path 120] [time 1] [height 3136] [image 2560]
```

所以：

- `distance_to_path` 必须插在 `target_path` **之前**（它属于 proprio 块）；
- `target_path_local` 必须紧跟 `target_path`（它扩展 path 块）；
- 新观测项**不能**直接用 `group.__dict__[...] = ...` 追加——那会落到 `depth_image` 之后，
  静默破坏切片。用 `path_aware.insert_obs_terms(group, before=..., after=...)`。
- 任何维度变化都要同步 `rsl_rl_cfg.py` 的 `path_length`（= 120）与
  `image_input_dims` / `height_input_dims`，否则网络里的断言会报"proprio 维度不一致"。

### 5.2 为什么没有"路径朝向"观测

v1.1 曾讨论加 2 维（1.5 m 处路径的 cos/sin），**被否决**：
部署时单独给一个"1.5 m 处路径角度"既不直观也不可靠，而且路径点已经在机体系里，
角度可以从相对坐标推出来。朝向信息只用在一个纯训练期的奖励项里（§9.3）。

---

## 6. 动作

链路（`navigation_se2_actions.py::process_actions`）：

```
原始动作 a (3)  →  tanh(a)  →  + |v_base|·policy_bias(=0)  →  × [1.5, 1.0, 1.0]
                →  一阶低通 v ← α·v_prev + (1−α)·cmd,  α ~ U(0.1,0.6) 每 env 每维
                →  (vx, vy, ω) 速度指令
                →  低层策略（50 Hz，盲走）→ 关节位置（腿，scale 0.5）+ 关节速度（轮，scale 5.0）
```

`use_raw_actions = True`：跳过 `scale * a + offset` 的仿射变换，直接 tanh。
`policy_distr_type = "gaussian"`：所以动作是**高斯采样再 squash**，不是 Beta。

两点要注意：

1. 低通是**每维独立**、α 每回合重采样，等效时间常数 0.33–2 s。它把大半个动作噪声平均掉了，
   但也意味着**指令本身有滞后**——想要"停住"，必须先一步给零，这在 §9.4 的终端设计里很关键。
2. 低层策略是**冻结**的，不属于本仓库的训练目标。它能爬 §3.1 的楼梯、能原地转身
   （实测 0.98 rad/s，P0 D1），所以策略层不该出现"转不动"这种行为——出现就是奖励的问题。

---

## 7. 网络

`ActorCriticSRU`（`actor_critic_sru.py`），每套策略各一份，MDPO 有两套。

```
                        ┌── depth (64,5,8) ──► CrossAttentionFuseModule(64→64, heads=4, info=proprio)
proprio (17) ───────────┤
                        ├── height (64,7,7) ─► CrossAttentionFuseModule(64→64, heads=4, info=proprio)  [critic]
                        └── 融合后: actor 17+64=81 / critic 17+64+64=145
                                       │
                                  MemorySRU (LSTM-SRU, hidden 512, 1 层)      ← 时序记忆
                                       │ 512
path (120 = 30 点 × 4) ──► PathEncoder(d_model=32, heads=4) ──► 32 dims
                                       │
              actor : [512 | 32]        = 544 → LinearDropout → MLP [512, 256, 128] → 3
              critic: [512 | 32 | 8]    = 552 → LinearDropout → MLP [512, 256, 128] → 1
                                                              （8 = time 的嵌入）
```

- 图像/高度用**跨注意力**：proprio（含最终目标方向与 log 距离）作 query，图像 token 作 key/value，
  把"看到的东西"按当前目标/状态加权；
- **已观测到的退化（model_4000）**：图像 cross-attention 对 query 的**方向**几乎不敏感
  （方向间平均 |ΔW| 0.06；goal 方位–落点列相关 −0.01），而**距离**仍敏感（0.5 m 时行均值 1.23、
  熵 2.59；≥3 m 为 2.25、1.56）。判断：query 是最终目标，长路径下终点在深度图之外；路径分支
  已经提供方向，图像注意力没有压力维持方向性。作为对照，无路径的 Go2W 部署策略
  （`nav_policy.onnx`）方向间 |ΔW| 0.29、方位–落点列相关 −0.98。详见
  `docs/reports/v1p5d_model4000_freeze_attribution_2026-12-01.md` §9–§10。
- 路径用**自注意力编码器**，输出一个 32 维隐向量，**旁路 RNN** 直接接到 MLP 输入端
  （路径不需要记忆，它是当前帧的静态地图）；
- RNN 只吃 视觉+本体，所以记忆里存的是"我在哪、我在干什么"，不是地图；
- `dropout = 0.2`，dropout 掩码在时序上保持一致（`SimpleConsistentDropout`）；
- 动作噪声是**可学习的 `log_std` 参数**（不是状态相关的），
  `init_noise_std = 1.0`，`log_std_min = −2.5`，上界由日程移动（§8.3）。

参数规模（实测）：**每套 3.78 M**，其中 LSTM-SRU 占 2.68 M、跨注意力 182 k、路径编码器 26 k、
MLP 329 k。MDPO 两套共 **7.56 M**。

---

## 8. 算法

### 8.1 MDPO（Meta Distilled Policy Optimization）

`mdpo.py`。**两套完全独立的 ActorCriticSRU**，各自吃一半环境，互相蒸馏：

```
loss_i = PPO_loss_i + distill_coef · KL(π_i || π_j)
```

- `distill_coef = 0.02`（默认值，未在 B2W 配置里覆盖）；
- **优化器**：默认 `use_muon=True`，隐藏层权重走 Muon（`SingleDeviceMuonWithAuxAdam`），
  偏置/最后一层/1 维参数走 AdamW；Muon 不可用时自动退回 Adam。学习率日程对两组都生效；
- 两套策略的 rollout 各自存 `RolloutStorage`，mini-batch 生成器**按序列配对**（recurrent generator）；
- 训练完用 `policy_idx` 选其中一套做部署/eval。**两套之间不共享参数**，
  所以"哪一套更强"要自己挑—— `eval_policy.py --policy_idx`。

### 8.2 PPO 细节

| 参数 | 值 | 说明 |
|---|---:|---|
| `num_steps_per_env` | 16 | 每次迭代每 env 16 步（1046 envs × 16 ≈ 1.67 万样本/迭代） |
| `num_learning_epochs` | 5 | |
| `num_mini_batches` | 4 | 每 epoch 4 个小批，同时喂给两套策略 |
| `clip_param` | 0.2 | 策略比率裁剪 |
| `value_clip_param` | **5.0** | **v1.3 放开**；0.2 时 critic 每迭代最多动 0.2（§12-1） |
| `gamma` | 0.999 | 450 步后衰减到 0.64 |
| `lam` | 0.95 | GAE |
| `value_loss_coef` | 0.02 | |
| `learning_rate` | 1e-3 → **1e-4**，cosine | 下限不是 0 |
| `max_grad_norm` | 1.0 | |
| `desired_kl` | 0.01 | **不生效**：MDPO 没有 adaptive LR |

### 8.3 三个日程（都在 `mdpo.update()` 里按 iteration 推进）

| 日程 | 起点 | 中点 | 终点 | 作用 |
|---|---|---|---|---|
| 学习率 | 1e-3 @0 | — | 1e-4 @4000 | 余弦 |
| 熵系数 | 0.001 保持到 **400** | 2600 步衰减到 0 | 0 | 余弦 |
| `log_std` 上界 | **+0.1** 保持到 **600** | −0.6 @2200 | −1.0 @3600 | 余弦；σ 从 1.105 → 0.55 → 0.37 |

`log_std` 是**硬夹取**（不是投影），所以下移上界会强制优化器继续压低 σ，
而不是让它贴在新墙上不动。

### 8.4 奖励平移

`reward_shifting_value = 0.05`：MDPO runner 在算 GAE 前给每一步奖励 `+0.05`，
写日志时再减回去。作用是让价值函数别在 0 附近打转，对策略没有影响（常数偏移）。

---

## 9. 奖励设计

### 9.1 完整表

所有项都被 `RewardManager` 乘 `dt = 0.2`；`weight == 0.0` 的项**不会被求值**。

| term | 权重 | 实付 | 作用 | 失败模式（历史） |
|---|---:|---|---|---|
| `progress_along_path` | **1.2** | 1.2 / 米（已付的米） | **主信号**：沿路径前进 | 支付门太松→抄近道 |
| `progress`（直连） | 0.15 | 0.15 / 米 | 直接朝目标的位移 | v1 里它压过路径项 22:1 → 无视路径 |
| `heading_progress_to_path` | **1.0** | 1.0 / 弧度 | 转向路径切线的势函数 | 势函数不封闭 → 15.4/回合 |
| `goal_dwell_progress` | **1.0** | 25 分按 8 步付 | 终端：刹车并停稳 | 一次性 +25 = 赌局 |
| `velocity_at_goal` | **−1.0** | −1.0 × 0.8 m 内速度 | 别高速掠过目标 | v1.3 的 −0.2 太弱，策略用倒车当刹车（v1p3） |
| `standstill_penalty` | **−0.5** | −0.5 × 静止步（2 s 窗口内净位移 < 0.25 m 且净偏航 < 0.3 rad、圈外） | 别冻住不动（v1.5-F3c） | 撞 −50 立刻、超时 −50 在 450 步后（折现 −32）→ 停住更划算；瞬时速度判据（连续 5 步 < 0.1 m/s）在 140 万环境步里一次没触发 |
| `path_deviation_penalty` | −0.15 | −0.15 / 米（超过 1.5 m） | 走廊护栏 | 0.5 m 走廊挡不住绕障 |
| `reach_goal` | **0** | 0 | （已废弃） | 目标旅馆：34.2/回合 |
| `reach_goal_xy_soft` / `_tight` | **0** | 0 | （已废弃） | 同上 |
| `action_rate_l1` | −0.02 | | 动作平滑 | |
| `lateral_movement` | −0.02 | | 抑制横移 | |
| `rot_movement` | −1e−5 | | 抑制无效旋转 | |
| `joint_acc_l2_joint` | −1e−7 | | 关节加速度 | |
| `time_out_penalty` | **−250** | −50 / 次 | 90 s 超时 | 权重 −50 实际只付 −10（dt 陷阱） |
| `episode_termination` | **−250** | −50 / 次 | 撞墙 / 侧翻 | 只付 −10，比超时便宜 5 倍 |

### 9.2 三条势函数不变量（新加势函数时必须满足）

1. **有界**：一回合总收入不能超过"初始状态决定的某个上界"（朝向项：π；驻留项：25）。
2. **长度无关**：同一轨迹形状，回合拉长不能多收。支付里**不能出现**与状态无关的乘子
   （`fade · delta` 就是反例，见 §12-2）。
3. **不是占用项**：站着不动不能持续收钱。要么是势（只付差值），要么是**一次性**事件。

### 9.3 朝向势函数

```
err  = |路径 1.5 m 处切线的方位角| ∈ [0, π]
q    = fade(dist_goal) · err              fade = clamp(dist_goal / 1.0, 0, 1)
delta = clamp(ref − q, ±0.2)              ref 是被积分的参照量
ref  = clamp(ref − delta, 0, π)           只在"实付"时移动
pay  = delta / dt                         （再乘 dt 抵消）
```

- `fade` 让"离目标越近，朝向越不重要"——否则它会在终点附近和目标吸引力打架；
- `fade` 必须乘在**状态**上，不能乘在支付上（否则总额不再是 `q₀ − qT`）；
- 每步最多 0.2 rad，所以 90° 拐角不会出现奖励尖峰；
- 回合总额 = `q₀ − qT ≤ π`，且与回合长度无关。

### 9.4 驻留势函数

```
每步:  highwater = max(highwater, steps_at_goal)      （每回合从 0 开始）
       pay = (highwater_new − highwater_old) · 25/8
```

- 8 步 = 1.5 s，每步 3.125，总额 25；
- **一步只有在"0.8 m 半径内 且 速度 < 0.25 m/s"时才计数**（v1.4）。只判距离时，圈内移动和圈内
  停住挣得一样多，v1p3 因此学会了以 1.2–1.7 m/s 摆过目标（见 §12 的 v1p3 诊断）；
- 离开后 `steps_at_goal` 归零，但**水位不降**，所以再进来不会重复领；
- 于是"尝试完成"的期望值 = `p·25 + (1−p)·(部分信用 − 50)`，**恒优于放弃**（放弃 = −50）。

### 9.5 终端经济学（设计意图）

| 结果 | 收益 |
|---|---:|
| 完成 | +25（逐步到账） |
| 撞墙 / 侧翻 | −50 |
| 90 s 超时 | −50 |

**撞墙和超时同价**是刻意的：只要"提前退出"更便宜，任何成功率低于 `p*` 的策略都会去撞墙。
`p* = (C_crash − C_to)/(B − C_to)`，撞墙 −10 / 超时 −50 时是 **0.53**——v1.2 实际跑在 0.26，
于是撞墙率随成功率一起涨（0.31 → 0.49）。同价之后 `p*` 归零。

### 9.6 每回合预算（理想 25 m 路径 ≈ 125 步）

```
progress_along_path   +30      （25 m × 1.2）
progress（直连）       +2.5
heading_progress      +3        （180° 起步满额 π）
goal_dwell_progress   +25
path_deviation        ~0        （1.5 m 内不罚）
velocity_at_goal      -(慢速入圈)
action_rate/lateral   ~-2
──────────────────────────────
完成一局            ≈ +58
超时一局            ≈ -50 + 走过的米数
```

---

## 10. 终止与度量

### 10.1 终止项

| term | `time_out` | 触发 | 价格 |
|---|---|---:|---:|
| `early_termination`（成功） | **True** | 连续 8 步在 0.8 m 内**且速度 < 0.25 m/s** | 不罚 |
| `time_out` | **True** | 450 步 | −50 |
| `terrain_fall` | **True** | z < −2.0 m | 不罚（本任务**从不触发**） |
| `base_contact` | False | base/hip/thigh 接触力 > 1.0 | −50 |
| `large_pitch_angle` | False | 俯仰 > 40° | −50 |

`episode_termination` 读的是 `termination_manager.terminated`，**只包含 `time_out=False` 的项**——
所以"完成"和"超时"都不会被它额外扣钱，只有撞墙/侧翻会。

### 10.2 成功判据

连续 **8 步**（1.5 s）在目标 **0.8 m** 内，**且每一步都必须慢于 0.25 m/s**，离开或超速即计数归零
（`at_goal_navigation(speed_threshold=...)`，Go2W 用默认 0.0 关闭该门）。超时那一步即使人在圈内**也不算成功**
（`strict_success=True`），只记在 `metrics/in_goal_at_timeout`。

### 10.3 训练日志里的 success_rate 不能直接用

`Metrics/robot_goal/success_rate` 是**每个 env 最近 10 局的滚动平均**，只在回合结束时写入。
1046 envs、回合 200 步时，窗口 ≈ **100 轮**，所以它既滞后又平滑。
判断"这一轮到底行不行"，优先看：

- `Episode_Termination/early_termination`（= 完成率）
- `Episode_Reward/goal_dwell_progress × 90 / 25`（= 完成/局）
- `Episode_Termination/base_contact`、`/time_out`

### 10.4 干净评测

`scripts/eval_policy.py`：Play 配置（无噪声、无外力、60 s 协议），逐回合记录，
按地形分档。它用的是**当前环境的终止规则**，所以和 `Metrics/success_rate` 不可比
（后者是历史口径）。基线：旧策略 SR 0.480（驻留口径）。

逐局记录里有 `freeze_frac`（`|v| < 0.1 m/s` 且 `|ωz| < 0.15` 的步占比）、`d_path_at_freeze`、
`dz_max_m`（规划路径最大高差）。v1p4 就是靠这三个字段把"超时"拆成"冻住"、把"路径没有垂直结构"
量出来的：90 s 的 10 个超时 `freeze_frac` 全部 ≥ 0.34，190/200 局 `dz_max < 0.05 m`。
诊断见 `reports/v1p4_freeze_diagnosis_2026-11-30.md`。

训练侧的对应量是 `Metrics/robot_goal/standstill_frac`（本回合处在静止窗口的步占比），外加窗口判定
用的 `standstill_disp_m` / `standstill_dyaw_rad`。窗口由命令项按 `standstill_window_s`（2 s = 10 步）
闭合，重置步开窗（`episode_length_buf == 0`），阈值 0.25 m / 0.3 rad 就是 0.125 m/s / 0.15 rad/s
乘窗口长度。**逐步测速度测不到冻结**：动作是 1.5 m/s 量纲的速度指令，warm start 的探索噪声
σ ≈ 0.9（v1p4 收尾也有 0.37），采样指令每步抖动 ±0.5 m/s 量级，机器人从不"瞬时静止"——而冻结是
**均值策略**的性质。把 2 s 的净位移积掉零均值抖动后才看得见。

---

## 11. 参数速查

```
环境      : sim.dt 0.005 | 策略 5 Hz (decimation 40) | 低层 50 Hz | 回合 90 s (450 步)
地形      : 30×30 m 块, 6×30 | maze .30 / open .20 / stairs .30 / pits .20
相机      : 64×40 深度, 60° FOV, 20° 下俯, 11 m 量程
高度扫描  : 10×10 m @ 0.2 m (51×51), 仅 critic
观测      : actor 2697 = 17 + 120 + 2560 | critic 5834 = 17 + 120 + 1 + 3136 + 2560
动作      : tanh → ×[1.5,1,1] → EMA(α~U(.1,.6)) → (vx,vy,ω)
网络      : 视觉/高度 跨注意力(64) | 路径 编码器(32, heads 4) | LSTM-SRU 512 | MLP [512,256,128]
算法      : MDPO ×2, distill 0.02 | PPO clip .2 / value clip 5.0 | γ .999 / λ .95
            LR 1e-3→1e-4 (cosine) | entropy .001→0 (hold 400, span 2600)
            σ 上界 +0.1 → −0.6 @2200 → −1.0 @3600
路径      : 类别 [.60,.25,.05,.10] | padding 0.31 m | 门 0.8/1.2/max(1.6,·)
            记账 SYNC 1.0 m/步, CONT_TOL 0.5, PAY_CAP 1.5
训练规模  : 1046 envs ≈ 13.6 GB 显存（24 GB 卡上不要并发第二个 sim）
```

### 训练与评测命令

```bash
cd /home/yichangfeng/sru-path-aware && ./train_b2w_pathaware.sh --task Isaac-Nav-MDPO-B2W-v0 --num_envs 1046 --max_iterations 4000 --seed 60 --run_name b2w_pathfix_v1p3 --headless --no_debug_vis
```

```bash
cd /home/yichangfeng/sru-path-aware && PYTHONPATH="$PWD/sru-navigation-learning:$PWD/sru-navigation-sim" ~/miniforge3/envs/sru-pathaware/bin/python sru-navigation-sim/scripts/eval_policy.py --task Isaac-Nav-MDPO-B2W-Play-v0 --checkpoint <run>/model_3999.pt --episodes 200 --out docs/evals/<name>.md
```

日志分析：

```bash
python3 skills/sru-training-analysis/scripts/analyze_rsl_rl_events.py <run_dir> --windows 0-150,150-300,300-600
```

---

## 12. 已知的坑

1. **`value_clip_param` 是 critic 的速率限制**：`max(unclipped², clipped²)` 一旦 `|V−target| > clip`
   就选中梯度为 0 的那支，于是 V 每迭代最多动 `clip`。对 25/−50 量级的回报，0.2 → 需要 200+ 轮
   才能有意义（v1p2 的 explained variance：0.002 @50 → 0.155 @200 → 0.72 @500）。**已改为 5.0**。
2. **支付里带状态相关的乘子会破坏势函数**：`fade · delta` 让总额变成 `Σ fade·Δ`，
   随终端停留时间漂移（121/181/301 步同样起终点：1.29/1.41/1.67）。**v1.3 已修**。
3. **所有路径奖励滞后一步**（§2.1）。常驻 0.2 s 信用错位，目前接受。
4. **`Episode_Reward/*` ÷ 90**：换算每回合要 × 90；权重再 × dt 才是实付。这两个系数坑过三次
   （−50 实际只付 −10）。
5. **`is_terminated` 只算 `time_out=False`**：名字有歧义，`is_terminated_term` 才是"按名字过滤"。
6. **观测必须按位置切片**（§5.1）：追加一项就会静默破坏 proprio/path/image 的划分。
7. **`MemorySRU.reset` 在 batch=1 时等于不重置**（随机索引恒为 0）：eval 用 `--num_envs 20` 可避开。
8. **RSL-RL 的加载路径**：默认解析到 `~/sru-path-aware-official` 那份，工作区改动必须靠
   launcher 的 `PYTHONPATH` 才生效（跑测试同理）。
9. **`terrain_fall` 从不触发**：这套地形掉不到 −2 m，所以"掉坑免费"的推理没有实际意义。
10. **两套 MDPO 策略不共享参数**：eval 要分别看，`policy_idx` 选谁部署。

---

## 13. 当前状态与未决项

- **v1.3 已落地**（§14），尚未跑完一轮训练；判据见 `reports/v1p2_early_analysis_2026-11-27.md` §9.4：
  圈内速度下降、`base_contact` 下降、`head` 与 `ep_len` 解耦、EV 前 100 轮过 0.5。
- **未做**：观测补 `s_track/L`、`s_reward/L`、`gate`（与"不加观测维"的决定冲突）；
  重写 `step()` 让度量与奖励对齐当步；`time_step_cost` 接线。
- **楼梯**：低层能爬（P0 D1b），但策略层是否学会"左转→上梯→右转"仍未验证（v1 的分档 SR = 0）。

---

## 14. 变更记录

| 版本 | 提交 | 内容 |
|---|---|---|
| v1 | — | 首次全量；发现"目标旅馆"（圈内 34.2/回合 vs 完成 5.4） |
| v1.1 | — | `reach_goal*` 清零；加朝向势函数；楼梯踏面加入 free mask；relax 语义改为双边膨胀 |
| v1.2 | `77e2ad9`, `ca239ef` | 势函数改为有界积分器；超时罚 −250（实付 −50）；走廊 0.5 → 1.5 m |
| **v1.3** | `518964f` | 势函数的 `fade` 乘进状态；`goal_dwell_progress` 取代一次性 +25；撞墙与超时同价 −50；`value_clip_param` 5.0 |
| — | `41dec43`, `273c4ea` | 分析：v1p2 早期读数、外部结论逐条复核（本文 §12 的 1/2 就是那两轮的结论） |
| **v1.4** | （本次） | 驻留判定加**速度门**（< 0.25 m/s）+ 半径 0.5 → 0.8 m；`velocity_at_goal` −0.2 → −1.0 并覆盖 0.8 m；评测脚本的 in-goal 统计同步读该配置 |
| **v1.5-A** | （本次） | Play 地形 2×2 → **4×12，与评测同网格**（`EVAL_TERRAIN_ROWS/COLS`）；`eval_policy.py` 默认不再覆盖地形尺寸 |
| **v1.5-F1** | （本次） | 路径类别配比 `[0.45,0.25,0.20,0.10]` → **`[0.60,0.25,0.05,0.10]`**（部署契约是每段最优，锯齿降为兜底） |
| **v1.5-F2** | （本次） | 规划自由格 **减去生成器的障碍掩码**（`_height_field_obstacle_mask`，padding 前快照）；楼梯踏面改记 valid（否则会被当成墙） |
| **v1.5-F3** | （本次） | 目标落点：`focus_goal_prob = 0.2` 抽楼梯平台做目标、出生点抽在平台外；新增 `standstill_penalty`（−0.5，连续 ≥ 5 步静止、圈外、圈内豁免） |
| **v1.5-F3b** | （本次） | 静止罚的判据改为 **< 0.1 m/s 且 < 0.15 rad/s**（与评测 `freeze_frac` 同口径）：0.05 m/s 在首轮 1346 轮里一次都没触发 |
| **v1.5-F3c** | （本次） | 静止罚改判 **2 s 窗口的净位移/净偏航**（0.25 m / 0.3 rad，窗口在命令项里闭合），奖励项只读 `standstill_active`；新增 `Metrics/robot_goal/standstill_{frac,disp_m,dyaw_rad}`。瞬时判据在第二轮 80 轮里仍为 0：动作是 1.5 m/s 量纲的速度指令，σ ≈ 0.9 时机器人从不瞬时静止 |
