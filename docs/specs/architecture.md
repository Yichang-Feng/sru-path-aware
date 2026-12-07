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
│  观测 [proprio 17 | path 80 | depth 2560] → ActorCriticSRU → 动作 (vx, vy, ω)                  │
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
| `stairs` | 0.30 | 默认 5 级 ×0.2 m（0.4 m 深，1.0 m 平台）；**Go2W v1.6 统一任务覆盖为 9 级 ×0.2 m（0.5 m 深，1.8 m 平台，4.5 m 长）** |
| `pits` | 0.20 | 深坑 |

训练用 `num_rows=6, num_cols=30`（180 块，按 1046 envs 分摊）。**Play 与评测共用同一个网格**
（`config/path_aware.py` 的 `EVAL_TERRAIN_ROWS/COLS` = 4×12 = 48 块）：原来 Play 缩到 2×2 = 4 块，
比子地形种类还少，一次 playback 里经常一块楼梯都没有——而楼梯正是评测里最差的一档（SR 0.333，
15 局 11 局撞停）。`eval_policy.py` 因此不再默认覆盖地形尺寸，`--terrain_rows/cols` 只作实验用。

**v1.6 长楼梯与窄门（2026-12-03）**：`HfMazeTerrainCfg` 新增 `stair_num_steps / stair_cell_pixels /
stair_step_height_min/max / stair_side_walls / stair_width_m / center_clear_half_cells / doors /
door_width_m / door_wall_thickness_m`，默认 5 / 20 / 0.2 / 0.2 / false / 0 / 1 / false 保持旧行为。
`Go2WNavigationEnvCfg_PathAwareV1p6` 对地形生成器 deepcopy 后：
- `stairs` 子地形 = **10 级、30 px（0.30 m 踏面、3.0 m 长）**，步高 **0.15–0.20 m（2026-12-04 起；
  Go2W 低层换成 rl_sar 后放开，此前 0.18 m）**，平台 1.5–2.0 m，**两侧墙**，净宽
  **1.35 m**（30 px 中左右各 8 px 墙），中心只清 1 格出生区。步高范围的依据是**手动遥操实测**
  （`scripts/teleop.sh --low_level rlsar`）：rl_sar 低层在 0.15 m 和 0.20 m 上都能爬完 10 级，
  0.25 m 较困难；旧的开环探针（`scripts/probe_go2w_v1p6_stairs_lowlevel.py`，恒定 vx、不修正
  朝向）会把"上台阶时机身偏航、几级后斜着蹭侧墙"误判成"只能上第一步"，因此低估了能力。
  `_sample_stair_step_height` 在 `max ≤ 0.20` 时改为在 `[min, max]` 均匀采样（避免空的陡峭区间）；
- **2026-12-06：楼梯宽度可手动分档**（`GO2W_STAIR_WIDTH`，训练任务读取；`_PLAY` 强制回 1.35 m）。
  1.35 m 净宽在 PRM 的 4 格（0.4 m）padding 下只剩约 0.55 m 的可规划宽度；纯楼梯评测 1.35 m
  时 SR 0.220、58 % 超时（超时局冻结比例 0.5），加到 2.0 m 超时降到 24 % 但早终止升到 46 %、
  SR 仅 0.299。宽度课程的做法是先在 2.0 m 学会爬升，再手动窄回 1.35 m。
- **2026-12-07：台阶高度可手动分档**（`GO2W_STAIR_STEP_MIN` / `GO2W_STAIR_STEP_MAX`，训练任务读取；
  `_PLAY` 强制回部署几何 0.15–0.20 m，宽度同时钉回 1.35 m）。用途：先用 0.10–0.12 m 的低台阶
  确认策略能否学出爬升步态，再手动抬回部署高度。宽度不加宽。
- **2026-12-07：stairs 瓦片不再放坑**。`_add_stairs` 的散落障碍走 `make_random_obstacle`，
  后者默认有 15% 概率生成**负障碍（坑）**；实测 **20/20** 个 stairs 瓦片都带坑
  （最深 −2.25 m），其中一个离平台边缘只有 0.1 m。现在 `is_pit=False`，stairs 瓦片只留墙/柱。
  坑属于 `pits` 子地形。
- 新增 `doors` 子地形（proportion 0.10）：整面墙 + **1.1 m 门洞**；生成器把门中心线两个节点写进
  `height_field_door_points`，PRM 强制配对——纯随机采样无法穿 1.0–1.2 m 的门（v1.5 方案 §0.5）；
- 比例调整为 maze .30 / non_maze .20 / stairs .25 / pits .15 / doors .10。
- **2026-12-04：同一套地形移到 `B2WNavigationEnvCfg`**（`import copy` + 同样是 10/30/0.15/0.18/墙/
  1.35、doors 1.1、比例同上），B2W 训练/评测/Play 与 Go2W v1.6 使用完全一致的地形。依据：
  B2W v1.6 `model_4000`（旧 5×0.4 踏面训练）在新几何上直接评测，陡坡 SR 0.15 m → 0.607、
  0.18 m → 0.475、0.20 m → 0.189，freeze 0.02–0.03，说明 0.15–0.18 m 在 B2W 已学到的能力范围内。
  **B2W 仍保持 0.15–0.18 m**（它的低层 `policy_b2w_new_2.pt` 没换）；Go2W 在换成 rl_sar 后单独
  放开到 0.15–0.20 m，两边地形从此不再逐字相同。
- 只观察这三类地形时用 `Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-View-v0`：同一 Play 协议（无噪声、
  无空洞回放、无推力），但子地形只保留 maze / stairs / doors 且比例各 1/3；地形网格缩到
  **1 行 × 3 列**并强制 `curriculum=True`（统一 Go2W env 默认关闭课程，会按 tile 随机抽子地形），
  因此列 0 maze、列 1 stairs、列 2 doors 是确定的；默认 3 个 env 各占一个瓦片，地形生成约 0.3 s；
  相机不做任何接管，和普通 Play 一样由用户自己调；另设 `descent_goal_prob=0.4` 观察下楼。
其他任务仍用默认 5 级、无门洞。

生成器在每个瓦片上额外产出四类数据（`terrains/patches.py` 挂到 terrain 上）：

| 属性 | 含义 |
|---|---|
| `_height_field_valid_mask` | 可放目标的位置（已做 5 格安全 padding、边界排除、楼梯高差 padding） |
| `_height_field_spawn_mask` | 可出生的位置（6 格 padding） |
| **`_height_field_obstacle_mask`** | 生成器**实际放置**的障碍/坑，在任何 padding 之前快照；PRM 的自由格靠它排除（v1.5） |
| `_height_field_focus_mask` | 需要特定行为才能到达的目标区：楼梯平台（`platform_mask`），供 v1.5-F 的定点采样 |
| **`_height_field_door_points`** | 窄门中心线两个节点 `(x, y)`（height-map cells）；PRM 添加并强制配对，穿 1.1 m 门（v1.6） |

楼梯**踏面**在 v1.5 起记为 valid：它们本来就是可走的，之前记成 invalid 只影响目标采样，
但有了障碍掩码之后会被误判成"墙"，让所有平台目标不可达。

### 3.2 传感器

| 传感器 | 参数 | 用途 |
|---|---|---|
| `raycast_camera` | 深度图，192×120 下采样 3 → **64×40**，水平视场 ~106°（fx 72.7），下俯 20°，量程 11 m | policy + critic |
| `height_scanner_critic` | 10 m × 10 m 网格，分辨率 0.2 m → 51×51，yaw 对齐 | **仅 critic** |

深度图送进网络前被 reshape 成 `(64, 5, 8)`（64 通道 × 5 × 8 = 2560），高度图编码成 `(64, 7, 7)`。

**Go2W v1.6（2026-12-03，env 与 B2W 完全统一）**：`Go2WNavigationEnvCfg_PathAwareV1p6`
继承 `Go2WNavigationEnvCfg_Paper` → `B2WNavigationEnvCfg`，因此地形（6×30、difficulty 0.5–1.0）、
B2W 奖励集、事件/观测噪声、动作低通、90 s 回合和 path-aware v2 层全部与 B2W 相同；只有机器人
asset、低层 locomotion 控制器、接触体名和相机不同。相机切到 `realsense_d435_deploy`——Intel
RealSense D435，64×40（640×480 降采样），87°×58°（fx 33.72 / fy 36.08），20° 下俯，深度 **0.15–10 m**，
与 `~/sru-local` 的 `640×480 @ 15 Hz`、`min_depth=0.15`、`max_depth=10.0` 对齐。旧 Go2W 任务
（Phase/Paper/V2）保持各自的 env；ZED-X 噪声模型（`go2w`）和 4 m 上限的 D435 配置（`go2w_d435`）不变。

**Go2W v1.6 相机位姿与随机化**：安装位姿用**实机实测值**（`~/nav_logs/session_20261203_103342_stairs_down`，
几何推导见 `sru-pathaware-deploy/analysis/stairs_20261203_run2/report.md`）：
`offset.pos = (0.285, 0.0, 0.098)`（Go2W `base` 系；z = 实测离地 0.498 m − base 0.400 m；x 仍是
安装假设，日志没有测前向偏移），`offset.rot` 对应**16.0° 下俯 + 3.5° 横滚**，四元数
`(0.9898062, 0.0302413, 0.1391082, −0.0042501)`。射线 pattern 用实机 848×480 的 K 缩到 64×40：
**fx 32.2538 / fy 35.6136 / cx 31.8263 / cy 20.3702**（FOV 89.5°×58.6°）。安装随机化仍直接继承
**B2W 相机（2026-12-04）**：B2W 也切到同一套 `realsense_d435_deploy`（相同内参、16° 下俯 + 3.5° 横滚），
并把**离地高度对齐 Go2W 的 0.498 m**：B2W `base_link` 在 0.75 m，所以 offset z = **−0.252 m**
（挂点在腿部高度）。raycast 只对 `/World/ground` 求交，相机位于机体内不会遮挡。这样 B2W 与 Go2W
的深度视图（高度、俯仰、内参、噪声模型）完全一致，B2W 训练的策略可直接迁移到 Go2W 部署。

B2W 的 `randomize_camera_height`（每回合 reset 时重采样）：位置 x/y ~ N(0, 0.05 m) 截断 ±0.1 m、
z ~ U(±0.1 m)；roll/yaw ~ N(0, 2.5°) 截断 ±5°、pitch ~ U(±5°)。深度图 5 Hz
（`update_period=0.2 s`）。注意 `target_position` 观测上的 `delta_transformation_noise`
（rotation 0.1 rad、translation 0.5 m、prob 0.1）是**目标/路径**噪声，不是相机噪声。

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
B2W 与 Go2W 的 path-aware 任务（V2 / V1p6）都用 `path_pipeline = "v2"`；Go2W 的 Phase/Paper 等旧任务仍是
`"legacy"`，两者不要混。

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

1. **free_mask**：高度下界 `GROUND_MIN = 0`（排除坑），**再减去生成器的障碍物掩码**
   `~_height_field_obstacle_mask`；**有掩码时不再施加绝对高度上限**。
   v1.1 用的是 `[0, PLATFORM_MAX = 205]`（0–1.025 m），那是按 **5 级 × 0.2 m** 的台阶写的。
   Go2W v1.6 是 **10 级 × 0.15–0.20 m**，平台在 **1.55–1.98 m（309–396 单位）**：实测
   **100% 的平台格、74% 的踏面格**都在 `PLATFORM_MAX` 之上（2026-12-07）。后果是上层踏面和
   整个平台不在 free 空间、PRM 不在那里撒点；`reset_start_goal` 把**目标点本身**插成节点后，用
   `is_traversable`（只查高度差与 padding，**不查 free 空间**）把它连到最近的几个下层节点——
   于是一条**长直线弦**从平台穿过整条楼梯落到底部（观感就是"路径一条直线穿过去"；实测旧数据里
   规划长度中位数是直线距离的 1.36 倍，只有 9.5 % 退化成纯直线，多数是"下段正常 + 上段一条弦"）。
   同时这些格 clearance = 0、`segment_passable` 全判无效（stairs 的 `invalid_frac` 0.64 正是这条）。这套地形的楼梯**本来就比墙高**（2.0 m vs 1.5 m），
   绝对上限不可能对，生成器的障碍掩码才是权威（v1.5 的理由）。没有掩码的老环境仍走
   `[0, PLATFORM_MAX]` 兜底。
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
8. **A* 失败 = 直线兜底，不产生信用**：`GlobalPath.a_star_failed` 原来只作为
   `Metrics/a_star_failed_frac` 暴露出来。v1.8 起 `_v2_path_metrics` 在该标志为真时把 progress
   支付置 0——否则策略会被奖励"沿一条穿墙/掉平台的直线前进"，而策略本身没有识别坏路径的能力
   （2026-12-07 观察：直线穿墙时直接撞墙、直接走下高台）。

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
- **局部路径**：从 `s_track` 起 2 m 内 5 个点（0.4–2.0 m，不含起点）× 4 = 20 维；距离用 raw
  `log(1+d)`，同时作为图像 cross-attention 的 near query。

### 4.7 目标落点（v1.5-F）

每回合以 `focus_goal_prob`（默认 **0.2**，`path_aware.FOCUS_GOAL_PROB`）的概率把目标抽到
**focus 区**（楼梯平台），出生点则从 focus 区**之外**抽——这样两者的连线必须翻过楼梯。
其余回合照旧从 `valid_mask` 抽（平台点仍按原逻辑重复 10 倍）。

**下楼（仅观察）**：`RobotNavigationGoalCommandCfg.descent_goal_prob`（默认 **0.0**）是它的镜像：
按该概率把**出生点**抽到 focus 区、目标抽到区外，于是唯一路线是下楼梯。训练保持 0.0（学习分布
只有上楼）；`…-V1p6-Play-View-v0` 设为 **0.4**，用于在 GUI 里观察下楼行为。

存在的理由：v1p4 的 200 局评测里 190 局的路径起伏 < 5 cm，而起伏 0.2–0.5 m 的 3 局全失败；
"路径要爬楼梯"在训练分布里几乎没有（`reports/v1p4_freeze_diagnosis_2026-11-30.md`）。

**窄门必穿（v1.6-D）**：`door_cross_prob`（默认 **1.0**，`path_aware.DOOR_CROSS_PROB`）作用于
`height_field_door_points` 有效的门瓦片。随机采样时两个端点只有 **17/30** 落在墙的两侧（View
任务实测），其余回合门只是布景、路线是一条直线。开启后这些回合改为按门中心解析放置，四种布局
等概率：直行穿过、**门前直角转弯**、**门后直角转弯**、两者皆有（Z 形）；转弯方向与穿行方向逐回合
随机。两端各距墙面 `door_cross_axial_m`（3–6 m），横向偏移 `door_cross_lateral_m`（3–6 m）。
门瓦片除墙外全是平地，z 取 0，由 `_resample_command` 照常加目标高度与出生间隙。
实测（40 回合）：**40/40** 穿越、四种布局齐全、门洞处 |y| 中位 0.1 m（2/40 的非最优路径类别
会削到墙角，与 v2 路径类别设计一致）。坐标换算用 `PositionSampler.border_pixels`——直接用 PRM 的
原始 cell 公式会让整扇门偏 0.1 m（实测 y 恒为 −0.10）。

> 窄门（1.0 m 开口）**没有**落进 v1.5-F 这一版：实测 PRM 穿不过 1.0–1.2 m 的洞（`v1p5_obstacle_plan.md` §0.5），
> 需要先改规划器。v1.6 加门节点后已可穿（见上，以及 §3.1 的 doors 子地形）。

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
| 8 | **`target_path_local`**（5 点局部 2 m，0.4–2.0 m，不含起点） | **20** | ✓ | ✓ | Δtransform-path（0.15 m / 0.05 rad） |
| 9 | `time_normalized` | 1 | — | ✓ | — |
| 10 | `height_scan_critic` | 3136 | — | ✓ | — |
| 11 | `depth_image` | 2560 | ✓ | ✓ | 深度噪声（仅 policy） |
| | **合计** | | **2657** | **5794** | |

v1.6 的局部路径同时承担两个职责：PathEncoder 的输入（5 个 token），以及图像 cross-attention 的
near query（每个点一个 query token）。距离用 raw `log(1+d)`，与 `target_position` 的距离槽位同语义；
`include_start=False` 避开机器人在零距离处的退化方向。全局 path 点数与 `target_path` 不变。

**v1.6 深度空洞回放（2026-12-03，v1.7 修订）**：policy 的 `depth_image` 在立体噪声之后、VAE 编码之前叠加**实机
录到的零值 mask**（`assets/data/depth_masks/hole_masks_64x40.npz`，5374 帧：2026-12-03 stairs
session 147 帧 + 旧 door session 5227 帧）。每回合按 **0.7** 概率激活；来源 stairs **0.6** / door
**0.4**；组内默认不再抽严重帧（`p_severe = 0`，v1.7 之前是 0.5）；mask 每 **5 个策略步**（= 1 s，
录像本身是 1 Hz）在同一 session 内推进 1–3 帧，每回合随机水平翻转 + ±2 px 平移。critic 仍用
`depth_image_prefect`，不注入。实现：`mdp/depth_utils/hole_augment.py` +
`DepthNoiseEncoder.forward(hole_mask=...)`；Play 环境关闭。

v1.7 用实机数据重标定了三个量（当前安装 = 0.498 m、16° 下俯、+3.5° 横滚）：

1. **严重度**：147 帧 stairs 的中位数只有 14.8%、均值 16.3%，只有 4/147 帧 ≥30%（都是楼梯沿口那
   2 秒整幅塌陷）。旧采样 `p_severe 0.5` 让 50.9% 的回合 ≥30%、23.2% ≥50%，把 1–5 m 障碍带
   （图像 2–16 行）的空洞率从实测 21.2% 抬到 44.3%。现改为按录制分布出现（≥30% 占 1.6%）。
2. **行位置**：door session 是旧挂载（`base_link + (0.34, 0, 0.25)`、无俯角），直接把它的 mask
   贴到 16° 下俯的相机上，长廊尽头那条空洞会落到 1–10 m 的地面（正好是 2–5 m 低障碍物的像位）。
   建库时按世界仰角重投影（`row_remap(0° → 16°)`，行 10–31 → 行 0–12），npz 里同时记录
   `recorded_pitch_deg` 供以后按每回合相机姿态重投影。
3. **时间**：录像 1 fps、策略 5 Hz，旧的"每步推进 1–3 帧"等于把序列播放快 5–15 倍，时序相关性
   名存实亡；`advance_every_steps = 5` 恢复成 1 帧/秒。

改完后有效空洞率 12.5%（实机 stairs 16.3%）、2–16 行 19.1%（21.2%）、22–38 行 6.2%（10.2%）。
相机姿态仍是基准 16°±5°、±0.1 m 的每回合随机化；**平视（0°）目前不在训练分布内**。

### 5.1 布局契约（最容易踩的坑）

`ActorCriticSRU` 是**按位置切片**的：

```
actor  = [proprio 17] [path 80] [image 2560]
critic = [proprio 17] [path 80] [time 1] [height 3136] [image 2560]
```

所以：

- `distance_to_path` 必须插在 `target_path` **之前**（它属于 proprio 块，索引 12）；
- `target_path_local` 必须紧跟 `target_path`（它扩展 path 块；v1.6 为最后 5 个点 = 20 维）；
- 新观测项**不能**直接用 `group.__dict__[...] = ...` 追加——那会落到 `depth_image` 之后，
  静默破坏切片。用 `path_aware.insert_obs_terms(group, before=..., after=...)`。
- 任何维度变化都要同步 `rsl_rl_cfg.py` 的 `path_length`（= 80）、`local_path_points`（= 5）
  与 `image_input_dims` / `height_input_dims`，否则网络里的断言会报"proprio 维度不一致"。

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
                →  低层策略（50 Hz，盲走）→ 关节位置（腿）+ 关节速度（轮）
```

动作缩放按机器人分开：

| | 腿 | 轮 | 说明 |
|---|---|---|---|
| Go2W（v1.7） | 适配层内置 ×0.125 / 0.25 | ×5.0 | 动作项 `scale=1.0`，rl_sar 的尺度写进 checkpoint 里 |
| B2W | 动作项 ×0.5 | ×5.0 | `policy_b2w_new_2.pt` 自带 |

**速度上限**：Go2W v1.8 是 `policy_scaling = [1.5, 1.0, 1.0]`（`GO2W_MAX_SPEED` 可覆盖）。v1.7 曾降到
**1.0**，理由是 rl_sar 只在 `lin_vel_x ∈ [-1.0, 1.0]` 上训练、多给 50% 会让它在门口超速。实测不支持
这个推理：同一 checkpoint 在 1.0 和 1.5 下的完成率塌陷**完全一样**（说明限速不是瓶颈），而限速唯一
确凿改变的是**停车位置**——"任意时刻进过 0.5 m 圈"从 **0.650（1.5）→ 0.170（1.0）**，即 1.0 时它停在
0.5–0.8 m 这一带而不是贴到航点；整体成功率在 1.0 下也没有更好（0.805 vs 0.840）。部署要求贴点停车，
所以 v1.8 恢复 1.5。B2W 一直是 `[1.5, 1.0, 1.0]`。

**Go2W 低层（v1.7 起是 rl_sar，不再是 DreamWaQ）**：`policy_go2w_rlsar.pt` =
`~/rl_sar/policy/go2w/robot_lab/policy.pt` 外面包了一层适配层（Isaac↔rl_sar 关节重排、
`ang_vel×0.25`、`dof_vel×0.05`、车轮 `dof_pos` 置零、输出乘上面的动作尺度），内部是
57 维 MLP 512-256-128。配套契约必须一起换，否则同一份权重只会"撑住腿"：
执行器 **Kp 20 / Kd 0.5**（DreamWaQ 是 50 / 1.0）、站姿 **前 0.5 / 后 0.8 / −1.5**、base 高度
**0.38 m**（DreamWaQ 是 0.67 / −1.30、0.40 m）。低层观测组 `low_level_policy` 仍是 57 维
（ang_vel / gravity / cmd / 关节相对位置 / 关节速度 / 上一步动作，`base_lin_vel=None`、无噪声），
两侧适配层各自做缩放。依据：手动遥操 `scripts/teleop.sh --low_level rlsar` 能爬完 10 级
0.15–0.20 m 楼梯，DreamWaQ 在楼梯前纹丝不动。

`use_raw_actions = True`：跳过 `scale * a + offset` 的仿射变换，直接 tanh。
`policy_distr_type = "gaussian"`：所以动作是**高斯采样再 squash**，不是 Beta。

两点要注意：

1. 低通是**每维独立**、α 每回合重采样，等效时间常数 0.33–2 s。它把大半个动作噪声平均掉了，
   但也意味着**指令本身有滞后**——想要"停住"，必须先一步给零，这在 §9.4 的终端设计里很关键。
2. 低层策略是**冻结**的，不属于本仓库的训练目标。它能爬 §3.1 的楼梯、能原地转身
   （实测 0.98 rad/s 是 DreamWaQ 的数字，换成 rl_sar 后**尚未复测**），所以策略层不该出现
   "转不动"这种行为——出现就是奖励的问题。

---

## 7. 网络

`ActorCriticSRU`（`actor_critic_sru.py`），每套策略各一份，MDPO 有两套。

```
                        ┌── depth (64,5,8) ──► NearFarCrossAttentionFuseModule  [actor, v1.6]
proprio (17) ───────────┤                        far: 2 头, query = MLP(proprio 17)
local path (5×4) ───────┤                        near: 2 头, query = MLP([proprio12, d_path, wp])
                        ├── height (64,7,7) ─► CrossAttentionFuseModule(64→64, heads=4, info=proprio)  [critic]
                        └── 融合后: actor 17+64=81 / critic 17+64+64=145
                                       │
                                  MemorySRU (LSTM-SRU, hidden 512, 1 层)      ← 时序记忆
                                       │ 512
path (80 = 20 点 × 4) ──► PathEncoder(d_model=32, heads=4, max_len=20) ──► 32 dims
                                       │
              actor : [512 | 32]        = 544 → LinearDropout → MLP [512, 256, 128] → 3
              critic: [512 | 32 | 8]    = 552 → LinearDropout → MLP [512, 256, 128] → 1
                                                              （8 = time 的嵌入）
```

- 图像用**头组分工的跨注意力**（v1.6）：旧 4 头的 `cross_attn` 精确拆成两个 2 头子层，
  far 组仍用完整 proprio（含最终目标方向与 log 距离）作 query，near 组用本地路径 5 个点作 5 个
  query token（槽位对齐：`[proprio 0:12 | d_path | wp 方向 xyz | wp raw log(1+d)]`），两组输出相加。
  参数是旧权重的切片，`near_pool` 初始化为 mean；**从头训练不需要手术**，`surgery_v1p6.py`
  只是续训旧 checkpoint（如 model_4000）时的可选工具。
- **图像注意力退化的历史**（model_4000，v1.5d）：旧单 query 对方向几乎不敏感（方向间 |ΔW| 0.06），
  距离仍敏感；判断是"query 指向 10–30 m 外的终点、在深度图之外，且路径分支已提供方向"。
  作为对照，无路径的 Go2W 部署策略方向间 |ΔW| 0.29。详见
  `docs/reports/v1p5d_model4000_freeze_attribution_2026-12-01.md` §9–§10。
  v1.6 用 near/far 分工 + 路径 dropout 重新给图像分支职责，判据见同目录 v1.6 方案稿。
- **路径 dropout**（训练期，actor-only，p=0.2，episode 级）：在算法层把 policy 观测的全局路径、
  局部路径与 `distance_to_path` 遮掉；局部路径换成前向固定锚点（方向 (1,0,0)、0.4–2.0 m），
  目标命令保持不变。被 mask 的观测就是存进 rollout 的观测，所以 PPO 重算无需额外的 mask 状态。
  Go2W 的 path-aware runner 把概率置 0、并保持单 query 模块。
- 路径用**自注意力编码器**，输出一个 32 维隐向量，**旁路 RNN** 直接接到 MLP 输入端
  （路径不需要记忆，它是当前帧的静态地图）；
- RNN 只吃 视觉+本体，所以记忆里存的是"我在哪、我在干什么"，不是地图；
- `dropout = 0.2`，dropout 掩码在时序上保持一致（`SimpleConsistentDropout`）；
- 动作噪声是**可学习的 `log_std` 参数**（不是状态相关的），
  `init_noise_std = 1.0`，`log_std_min = −2.5`，上界由日程移动（§8.3）。

参数规模（实测）：v1.5 每套 3.78 M；v1.6 多出 `near_pool`（5.2 k），**约 3.79 M**。
LSTM-SRU 占 2.68 M、跨注意力 182 k、路径编码器 26 k、MLP 329 k。MDPO 两套共约 **7.57 M**。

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
| `log_std` 上界 | **−0.4** 保持到 **300** | −0.6 @2200 | −1.0 @3600 | 余弦；σ 从 0.67 → 0.55 → 0.37 |
| `log_std` 续训尾段 | 保持 −1.0 到 **4000** | — | −1.386（σ 0.25）@**5500** | v1.6 4000→6000 续训启用；之后保持 |

`log_std` 是**硬夹取**（不是投影），所以下移上界会强制优化器继续压低 σ，
而不是让它贴在新墙上不动。

**v1.6 sigma 修正（2026-12-01）**：初始上界从 +0.1（σ 1.105）降到 −0.4（σ 0.67），
anneal start 从 600 提前到 300。从零训练时熵奖励会把 `log_std` 推向旧上界：sigma 在 650 轮达到
0.93（与 B12 warm-start 事故相同），success 从 σ≈0.60 时的 0.436 跌到 σ≈0.93 时的 0.15。
压低并提前移动墙后，σ 保持在峰值附近的 0.55–0.67。Go2W 的 PathAwareV2 runner 覆盖回旧值。

**v1.6 续训尾段（2026-12-02）**：4000 轮续训到 6000 时，主日程在 3600 已到 −1.0（σ 0.368）。
新增可选的 `log_std_tail_start / log_std_tail_end / log_std_tail_max`：从 4000 起再按余弦降到
`ln(0.25) = −1.386` @5500 并保持。只改尾段，0→3600 的主日程不变；Go2W PathAwareV2 把
`log_std_tail_start` 置 0（关闭）。

**v1.8 低噪声臂（2026-12-06，`GO2W_NOISE_STD_FLOOR`）**：Go2W v1.6 runner 支持用环境变量把
**墙的下限**改成任意 σ（写进 `log_std_max_final` 与 `log_std_tail_max`，并关闭尾段）。
`log_std` 在采样前是硬夹取（`actor_critic_sru.py` 里 `clamp(log_std, max=log_std_max)` 再 `exp`），
所以续训的第一个 iteration 就生效。动机：动作噪声加在三个速度维的 pre-tanh 单位上、
`policy_scaling = [1.5, 1.0, 1.0]`，σ 0.25–0.37 就是每步 0.25–0.37 m/s 的侧向指令和 rad/s 的偏航指令；
1.35 m 楼梯两侧有墙、`base_contact` 在 base/hip/thigh 上 1 N 就终止，噪声下一次蹭墙就结束回合，
楼梯样本因此几乎只以失败被采样，策略学到的是"别上楼梯"。不设该变量时与 v1.6 逐字相同。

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
       pay = (highwater_new − highwater_old) · 25 / required_steps_at_goal
```

- `required_steps_at_goal` 就是当前门槛：3 步门槛每步 8.33、5 步 5.0、8 步 3.125，**每档总额都封顶 25**；
- **一步只有在"0.8 m 半径内 且 速度 < 0.25 m/s"时才计数**（v1.4）。只判距离时，圈内移动和圈内
  停住挣得一样多，v1p3 因此学会了以 1.2–1.7 m/s 摆过目标（见 §12 的 v1p3 诊断）；
- 离开后 `steps_at_goal` 归零，但**水位不降**，所以再进来不会重复领；
- 于是"尝试完成"的期望值 = `p·25 + (1−p)·(部分信用 − 50)`，**恒优于放弃**（放弃 = −50）。

**价格随门槛走，所以门槛必须手升（v1.8 rev 4）**：门槛从 3 升到 5，策略已经学会的那个行为的边际
收入就从 8.33 掉到 5.0（−40 %）；升到 8 掉到 3.125（−62.5 %）。实测两次都是断崖而不是台阶：自动升档
（rev 1）在 1100 轮把成功率从 0.43 打到 0.07；直接上 8 步（rev 2）15 轮内打到 0.005。而"该不该升档"
这个判断在探索噪声下也读不出来（σ≈0.6 时 8 步驻留只有约 0.2 % 的采样能完成，见 §10.2）。所以
**档位由人决定**：`GO2W_DWELL_STEPS=3/4/5/...` 设定训练门槛，每档跑完用确定性评测判一次，再决定是否
升下一档；一次升 1 步（每步约 −20~25 %）比 3→5（−40 %）平缓得多。评测/Play 从 rev 8 起按 **3 步**打分。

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
| `early_termination`（成功） | **True** | 连续 `required_steps_at_goal` 步（当前 **3**，rev 8）在 0.8 m 内**且速度 < 0.25 m/s** | 不罚 |
| `time_out` | **True** | 450 步 | −50 |
| `terrain_fall` | **True** | z < −2.0 m | 不罚（本任务**从不触发**） |
| `base_contact` | False | base/hip/thigh 接触力 > 1.0 | −50 |
| `large_pitch_angle` | False | 俯仰 > 40° | −50 |

`episode_termination` 读的是 `termination_manager.terminated`，**只包含 `time_out=False` 的项**——
所以"完成"和"超时"都不会被它额外扣钱，只有撞墙/侧翻会。

### 10.2 成功判据

连续 **`required_steps_at_goal` 步**（当前 **3 步 = 0.6 s**，rev 8；此前为 8 步 = 1.5 s）在目标 **0.8 m** 内，**且每一步都必须慢于 0.25 m/s**，离开或超速即计数归零
（`at_goal_navigation(reset_on_exit=True, speed_threshold=GOAL_STOP_SPEED_MPS)`，由
`config/path_aware.py` 统一写入；legacy Go2W 任务才用默认 `speed_threshold=0.0` 关掉速度门）。超时那一步即使人在圈内**也不算成功**
（`strict_success=True`），只记在 `metrics/in_goal_at_timeout`。

**v1.8 训练期驻留门槛：手动分档（rev 4，2026-12-05）**。训练门槛由环境变量 `GO2W_DWELL_STEPS`
给出（3 / 4 / 5 / …；不设 = 部署判据 8 步），写进 `commands.robot_goal.required_steps_at_goal`，
`RobotNavigationGoalCommand._init_tracking_buffers` 读它；**Play / 评测永远按 8 步打分**，并且显式把这个
字段置回 `None`，防止训练用的环境变量泄漏进评测。自动课程（`mdp/curriculums.py:dwell_steps_curriculum`，
3 → 5 → 8、按 EMA 升档）保留代码与单测但**不注册**。

为什么改成手动：

1. **升档是价格断崖，不是难度台阶**。`goal_dwell_progress` 每步付 `bonus / required_steps_at_goal`：
   3 → 5 是 8.33 → 5.0（−40 %），3 → 8 是 8.33 → 3.125（−62.5 %）。实测自动升档（rev 1）第 1100 轮：
   `goal_dwell_progress` 0.16 → 0.08，成功率 24 步内 0.43 → 0.27、1336 轮 0.07，800 轮后仍在"放弃"
   均衡；直接按 8 步续训（rev 2）15 步内掉到 **0.005**。升档时机由人决定，才能在一档站住之后再付这个价。
2. **升档判据本身在噪声下读不出来**。σ≈0.6 时，"圈内速度 < 0.25 m/s"的单步存活概率约 0.46，连续 8 步
   只有约 **0.2 %** 的采样能完成——不管平均策略多好，训练侧 `success_rate` 和 EMA 都趴在低位（同一份
   权重确定性推理：训练配置 8 步 SR **0.530**、Play **0.755**）。所以"这一档学没学会"只能靠确定性评测判。
3. 一档一档升（每步约 −20~25 %）比 3→5（−40 %）平缓得多，每一档都有机会被单独判定。

判读流程：跑一档 → 停训 → `eval_policy.py` 在 Play 和训练配置下各评一次（固定 8 步判据）→ 满意才把
`GO2W_DWELL_STEPS` 加 1 续训。完整操作手册与判定线见 `docs/ops/training_strategy_v1p8_2026-12-05.md`。

**rev 8（2026-12-07）：门槛降到 3 步，训练与评测同一口径。** 部署时"是否到点"由**定位直接判定并停止
输出**，不再需要策略自己"停稳 1.5 s"，所以 8 步驻留被搁置：训练用 `GO2W_DWELL_STEPS=3`，`_PLAY` 也把
`required_steps_at_goal` 显式置为 **3**（`eval_policy.py --goal_dwell_steps 8` 仍可临时回到旧口径）。
已知代价：门槛与部署门槛不一致时，策略会精确停在门槛步数（4 步档实测"停 4 步就走"，Play 最久驻留
中位从 7 掉到 3），所以这一版把两边都对齐到 3。

> 历史背景（保留）：DreamWaQ 低层在低速段有**死区**（开环实测：指令 0.4 m/s 只走 0.014 m/s），
> "到点后几乎不动"在动作空间里占很宽的一片，随机策略早期就能碰巧凑满 8 步并被强化；rl_sar 低层近似
> 线性（0.4 → 0.33），把这个"白拿"的窗口关掉了，于是同等权重下 `goal_dwell_progress` 从第 25 轮起低
> 2–3 倍。

### 10.3 训练日志里的 success_rate 不能直接用

`Metrics/robot_goal/success_rate` 是**每个 env 最近 10 局的滚动平均**，只在回合结束时写入。
1046 envs、回合 200 步时，窗口 ≈ **100 轮**，所以它既滞后又平滑。
判断"这一轮到底行不行"，优先看：

- `Episode_Termination/early_termination`（= 完成率）
- `Episode_Reward/goal_dwell_progress × 90 / 25`（= 完成/局）
- `Episode_Termination/base_contact`、`/time_out`
- `Metrics/robot_goal/dwell_run_max`（本局最长连续驻留步数）。**它被当前门槛截断**：凑满门槛的那一步
  回合就结束了，所以训练侧看到的上限恒等于当前档位（现在就是 8）。门槛之上的余量只能在评测侧看
  （`eval_policy.py --no_dwell_termination`，此时 `max_dwell_run` 不封顶）。
- `Curriculum/dwell_steps_curriculum/*`（v1.8 rev 1 才有）：`stage` 档位、`dwell_required_steps` 当前步数、
  `dwell_run_frac_ema` 达标比例、`dwell_stage_episodes` 本档已跑局数、`dwell_promoted` 是否刚升档。
  rev 2 起训练不注册这个 term，所以日志里**看不到这组 tag**；再看到它们说明有人又把课程打开了。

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
观测      : actor 2657 = 17 + 80 + 2560 | critic 5794 = 17 + 80 + 1 + 3136 + 2560
            path 80 = 15 全局点 + 5 局部点（2 m, 0.4–2.0 m, raw log 距离）
动作      : tanh → ×[1.5,1,1] → EMA(α~U(.1,.6)) → (vx,vy,ω)
网络      : 图像 near/far 头组（2+2, 64）| 高度 跨注意力(64) | 路径 编码器(32, heads 4, max_len 20)
            | LSTM-SRU 512 | MLP [512,256,128]
            B2W 路径 dropout p=0.2（episode 级，Go2W path-aware 置 0）
Go2W v1.6 : runner 与 B2W 完全相同（seed 60, 6000 it）| env 与 B2W 完全统一（地形/奖励/事件/90 s，
            仅 robot/low-level/camera 不同）| 相机实测 0.498 m、16° 下俯、+3.5° 横滚，
            D435 848×480 K 缩到 64×40（fx 32.25 / fy 35.61）、0.15–10 m
深度空洞  : real-mask replay（actor-only，VAE 前；p_active .7，stairs .6，severe 0；5374 帧，
            door 组按 0°→16° 重投影；1 帧/秒 = advance_every_steps 5）
楼梯      : Go2W v1.6 stairs 10×0.30 m 踏面、步高 0.15–0.20 m、平台 1.5–2.0 m、净宽 1.35 m、
            两侧墙（GO2W_STAIR_WIDTH 可临时加宽，GO2W_STAIR_STEP_MIN/_MAX 可临时降低台阶，
            v1.8 rev 6/7；Play 强制回 1.35 m + 0.15–0.20 m）（B2W 仍为 0.15–0.18 m）；doors 1.1 m 门洞（PRM 门节点）
低层      : Go2W = rl_sar robot_lab（Kp 20 / Kd 0.5，0.5/0.8/−1.5 @0.38 m）| B2W = policy_b2w_new_2.pt
算法      : MDPO ×2, distill 0.02 | PPO clip .2 / value clip 5.0 | γ .999 / λ .95
            LR 1e-3→1e-4 (cosine) | entropy .001→0 (hold 400, span 2600)
            σ 上界 −0.4（保持到 300）→ −0.6 @2200 → −1.0 @3600 → −1.386 @5500（续训尾段）
            Go2W 可用 GO2W_NOISE_STD_FLOOR=<σ> 把 3600 之后的下限改为 ln σ（v1.8 rev 5）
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
| **v1.6** | （本次） | **局部路径 15 点 / 6 m → 5 点 / 2 m**（0.4–2.0 m、不含起点、raw `log(1+d)`，噪声 0.15 m / 0.05 rad）；`path_length` 120 → **80**，actor 观测 2697 → **2657**、critic 5834 → **5794**。**图像 cross-attention 拆成 near/far 头组**（far=旧 heads 0,1 仍用目标 query；near=heads 2,3 用 5 个局部路径 token，`near_pool` mean 初始化），`surgery_v1p6.py` 可从旧 checkpoint 精确移植（可选，续训用；从头训练不需要）；新增训练期 **路径 dropout p=0.2**（episode 级、actor-only，mask 进存储的观测）。Go2W path-aware runner 显式关掉 near/far 与 dropout，只继承 80 维 path 布局 |
| **v1.6-sigma** | （本次） | 从零训练的第一次 6000 轮在 **iteration ~650** 出现 success 从峰值 0.436（σ≈0.60）跌到 0.15（σ≈0.93）；定位为 **B12 同机制**：`log_std` 初始上界 +0.1（σ 1.105）让熵奖励把 σ 推到 0.93，移动墙从 600 才开始、余弦起步太慢。修正：B2W MDPO 的 `log_std_max_initial` 0.1 → **−0.4**（σ 0.67），`log_std_anneal_start` 600 → **300**；Go2W PathAwareV2 覆盖回旧值。从头重训 |
| **v1.6-sigma-tail** | （本次） | 4000→6000 续训新增 `log_std_tail_start/end/max`：主日程保持 −1.0 到 4000，再余弦降到 **ln(0.25) = −1.386（σ 0.25）@5500** 并保持；Go2W PathAwareV2 关闭。单测 54 条通过 |
| **v1.6-go2w-rs** | （本次） | 新增 `Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0`：Go2W **env 与 B2W 完全统一**（继承 `Go2WNavigationEnvCfg_Paper` → `B2WNavigationEnvCfg`：地形、奖励、事件、90 s、path-aware v2 全部相同；仅 robot / 低层控制器 / 接触体名 / 相机不同），runner 也完全继承 B2W（near/far、2 m/5 点、dropout 0.2、σ 修正 + 4000→5500 尾段、seed 60、6000 轮）；相机为部署 RealSense D435（`realsense_d435_deploy`：0.15–10 m、64×40、87°×58°、20° 下俯）。旧 Go2W V2/Phase 任务不变。单测 57 条通过 |
| **v1.6-go2w-cam** | （本次） | 用实机数据（`~/nav_logs/session_20261203_103342_stairs_down`，推导见 `sru-pathaware-deploy/analysis/stairs_20261203_run2/report.md`）校准 Go2W v1.6 相机：离地 **0.498 m**（base+0.098）、**16.0° 下俯 + 3.5° 横滚**，848×480 K 缩到 64×40 的 **fx 32.2538 / fy 35.6136 / cx 31.8263 / cy 20.3702**；安装随机化仍继承 B2W（±0.1 m、±5°，每回合 reset）。之前的 unified run 从零重启 |
| **v1.6-depth-holes** | （本次） | 新增 real-mask 深度空洞回放：`scripts/build_depth_hole_masks.py` 从 12-03 stairs session（147 帧，当前安装）与旧 door session（5227 帧，形状多样性）构建 `hole_masks_64x40.npz`；`DepthHoleAugment` 在 policy 深度 VAE 编码前按 episode 回放（p_active 0.7、stairs 0.6、severe 0.5、同一 session 内 1–3 帧/步、翻转 + ±2 px），critic 保持 clean。单测 61 条通过 |
| **v1.6-longstairs** | （本次） | 楼梯按实测加长/加宽：`HfMazeTerrainCfg` 新增 `stair_num_steps / stair_cell_pixels / stair_step_height_min/max / stair_side_walls / stair_width_m / center_clear_half_cells`（默认 5/20/0.2/0.2/false/0/1 不变）；`Go2WNavigationEnvCfg_PathAwareV1p6` 的 `stairs` 子地形设为 **10/30/0.15/0.25/true/1.35/0**（10 级、0.30 m 踏面、步高 80% 0.15–0.20 / 20% 0.20–0.25、平台 1.5–2.5 m、净宽 1.35 m、两侧墙、中心 1 格出生区） |
| **v1.6-doors** | （本次） | 新增 `doors` 子地形（proportion 0.10）：整面墙 + **1.1 m** 门洞；生成器写 `height_field_door_points`，PRM 添加门中心线节点并强制配对，解决 1.0–1.2 m 纯随机采样不可规划的问题；stairs/pits 比例调为 0.25/0.15。单测 63 条通过（含 PRM 穿门连通性） |
| **v1.6-view** | （本次） | 新增调试任务 `Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-View-v0`：Play 协议不变，但子地形只保留 maze / stairs / doors（比例各 1/3），网格缩到 **1 行 × 3 列**并强制 `curriculum=True`（否则 3 个 tile 按比例随机抽，可能没有门），列 0 maze、列 1 stairs、列 2 doors 因此确定；默认 3 个 env 各占一瓦片；相机仍由用户自己控制；用于 GUI 观察长楼梯与窄门，不参与训练/评测 |
| **v1.6-descent-view** | （本次） | 目标命令新增 `descent_goal_prob`（默认 0.0）：按该概率把出生点抽到 focus 区（楼梯平台）、目标抽到区外，形成**下楼**回合。训练保持 0.0；View 任务设为 0.4，用于观察只有上楼分布的策略在下楼梯时的行为。`goal_commands_cfg.py` + `goal_commands.py`（`sample_on_focus` / `sample_outside_focus`） |
| **v1.6-door-cross** | （本次） | 目标命令新增 `door_cross_prob`（默认 1.0，`DOOR_CROSS_PROB`）：门瓦片上的回合不再靠随机采样碰运气（实测仅 17/30 跨墙），改为按门中心解析放置到墙两侧，四种布局等概率——直行、门前直角转弯、门后直角转弯、Z 形，转弯方向与穿行方向逐回合随机。新增 `door_cross_axial_m (3,6)` / `door_cross_lateral_m (3,6)`。坐标用 `PositionSampler.border_pixels` 换算（PRM 原始公式偏 0.1 m）。View 实测 40/40 穿越、四布局齐全。单测 66 条通过 |
| **v1.6-stairs-018** | （本次） | Go2W v1.6 长楼梯步高上限 **0.25 → 0.18 m**（15–18 cm）：低层探针显示 DreamWaQ Go2W 仅在 vx≈1.0 m/s 能爬完 0.15 m 级楼梯、0.24 m 级任何速度都不行（`docs/reports/go2w_v1p6_stairs_climb_capability_2026-12-04.md`）；`_sample_stair_step_height` 在 `max ≤ 0.20` 时改为 `[min, max]` 均匀采样，避免空的陡峭区间。单测更新 Go2W v1.6 步高断言 |
| **v1.6-b2w-terrain** | （本次） | `B2WNavigationEnvCfg` 采用与 Go2W v1.6 相同的长楼梯/窄门地形（10×0.30 m 踏面、步高 0.15–0.18 m、两侧墙、1.35 m 净宽；doors 1.1 m；比例 .30/.20/.25/.15/.10），B2W 从头训练使用该地形；Play 测试的每类子地形最小瓦片数断言按 5 类比例放宽到 ≥4.5。依据：B2W v1.6 在新几何上陡坡 SR 0.607/0.475/0.189（0.15/0.18/0.20 m） |
| **v1.6-b2w-camera** | （本次） | B2W 的深度相机从 `b2w`（ZED-X 模型、offset (0.387,0,0.28)、离地 ~1.03 m）换成与 Go2W v1.6 相同的 `realsense_d435_deploy`；相机离地高度对齐 **0.498 m**（B2W base_link 0.75 m → offset z −0.252），rot 16° 下俯 + 3.5° 横滚、实测内参 64×40。raycast 只打 `/World/ground`，机体内挂点不遮挡。单测 66 条通过 |
| **v1.7-go2w-rlsar** | （本次） | Go2W 低层 locomotion **DreamWaQ → rl_sar robot_lab**：新增 `Policies/locomotion/go2w/policy_go2w_rlsar.pt`（= `~/rl_sar/policy/go2w/robot_lab/policy.pt` + Isaac↔rl_sar 适配层，与旧 `policy_go2w_adapted.pt.bak_rl_sar` 同字节），`Go2WNavigationEnvCfg_Paper` 同步换成 rl_sar 的执行器契约：**Kp 20 / Kd 0.5**、站姿 **0.5 / 0.8 / −1.5**、base **0.38 m**。依据：手动遥操（`scripts/teleop.sh --low_level rlsar`）能爬完 10 级 0.15–0.20 m 楼梯，DreamWaQ 同一座楼梯前不动；开环探针低估能力是因为恒定指令无法修正上台阶引起的偏航。新增单测 `test_go2w_low_level_is_rlsar`（检查适配层动作尺度、57 维 actor 与前向），67 条通过 |
| **v1.7-stairs-020** | （本次） | Go2W v1.6 楼梯步高 **0.15–0.18 → 0.15–0.20 m**（平台 1.5–2.0 m）：rl_sar 低层在 0.20 m 上经手动实测可爬完，0.25 m 较困难。**B2W 保持 0.15–0.18 m**（其低层未变），两边地形不再逐字相同。`_sample_stair_step_height` 在 `max ≤ 0.20` 时已是 `[min, max]` 均匀采样，无需改代码；单测更新 Go2W 步高断言 |
| **v1.7-go2w-vx10** | （本次） | Go2W 速度上限 vx **1.5 → 1.0 m/s**（`policy_scaling[0]`，`GO2W_MAX_SPEED` 可覆盖）：rl_sar 策略只在 `lin_vel_x ∈ [-1.0, 1.0]` 上训练过（robot_lab 基类默认；Go2W 的 ±1.5 覆盖被注释）。依据：第一版 v1.7 run 到 118 轮时 `in_goal_at_timeout` 与 DreamWaQ 基线相当（17.3 % vs 20.4 %）但成功率只有 0.003（基线 0.170）、`goal_dwell_progress` 为 0、in-goal 速度罚是基线的 1.8 倍——到得了门口停不下来。B2W 不变 |
| **v1.7-depth-holes** | （本次） | 深度空洞回放按实机数据重标定：**`p_severe 0.5 → 0.0`**（147 帧 stairs 中位 14.8 %、仅 4/147 ≥30 %；旧采样让 50.9 % 的回合 ≥30 %，1–5 m 障碍带空洞率 21 %→44 %）；**door 组按世界仰角从旧挂载 0° 重投影到当前 16°**（`scripts/build_depth_hole_masks.py::row_remap`，行 10–31 → 0–12；npz 增 `recorded_pitch_deg`）；**`advance_every_steps = 5`**（录像 1 fps、策略 5 Hz，旧实现快 5–15×）。改后有效空洞 12.5 %（实机 16.3 %）、障碍带 19.1 %（21.2 %）、脚下 6.2 %（10.2 %）。新增 `test_frames_advance_once_per_second_of_sim_time`，68 条通过。相机仍 16°±5°、±0.1 m 随机化，平视 0° 不在分布内 |
| **v1.8-dwell-curriculum** | （本次） | 训练期**驻留课程**：`required_steps_at_goal` 由 8 步固定值改为 3 → 5 → 8 分档（`mdp/curriculums.py:dwell_steps_curriculum`，只在 `Go2WNavigationEnvCfg_PathAwareV1p6` 注册，`_PLAY` 关闭）；升档判据是"当前门槛下最近约 2000 局（`DWELL_EMA_WINDOW_EPISODES`）里有 50 % 触到门槛"（`dwell_run_ema`，按门槛归一化所以跨档可比），不降档、不超 8。新增训练指标 `Metrics/robot_goal/dwell_run_max`（被门槛截断）与 `Curriculum/dwell_steps_curriculum/*`。依据（2026-12-04 实测）：rl_sar 低层从 1.0 m/s 指令刹停仅需 0.12 m、低速跟随近似线性（0.4 → 0.33），而 DreamWaQ 有死区（0.4 → 0.014）——"到点几乎不动"原本靠死区偶然拿到，换成 rl_sar 后必须真学，同等配置下 `goal_dwell_progress` 从第 25 轮起低 2–3 倍、完成率在 0.018 停了 200 轮。低层本身无罪：同一 checkpoint `model_4000` 换 rl_sar 低层 SR 0.805–0.840，换回 DreamWaQ 0.725。`eval_policy.py` 新增 `--goal_dwell_steps`（评测固定打最终 8 步）、`--no_dwell_termination`（读门槛之上的余量）、`--low_level` / `--policy_scale_vx`（单变量换低层）、`--terrain_seed`（同时播种全局 RNG；实测只设 `TerrainGeneratorCfg.seed` 不够，补播后两次同参数仍派发到不同 tile，跨组横比仍要按分档看）。最终成功判据**一个字没改**。单测 70 条通过 |
| **v1.8-go2w-vx15** | （本次） | Go2W 速度上限 **1.0 → 1.5 m/s** 回滚（`policy_scaling[0]`，`GO2W_MAX_SPEED` 可覆盖）。v1.7-go2w-vx10 的推理（rl_sar 只见过 ±1.0，多给 50% 会超速刹不住）被实测否定：同一 checkpoint 在 1.0 / 1.5 下完成率塌陷完全相同，而限速唯一确凿改变的是**停车位置**——"任意时刻进过 0.5 m 圈"0.650（1.5）→ 0.170（1.0），整体成功率 1.0 下也没有更好（0.805 vs 0.840）。部署要贴点停车，故回滚。单测 70 条通过 |
| **v1.8-curriculum-fix** | （本次） | 修驻留课程的两个缺陷（第 1000 轮判读触发）。① **步长差一**：`at_goal_navigation` 在 `command_manager.compute` 之前执行、`_reset_idx` 夹在中间，所以回合重置时 `Metrics/robot_goal/dwell_run_max` 比实时的 `steps_at_goal` 慢一步——凑满门槛那一步没被记录，`dwell_run_frac_ema` 的上限被压到 `(bar-1)/bar`。实测第 1000 轮 EMA 只有 0.37 而 `early_termination` 已报 48 %，等效于要求 90 % 达标，第 1 档永远升不上去。改为在 `reset()` 里先取 `max(metric, steps_at_goal)` 再 `_resample`（后者会清零）。② `promote_frac` **0.60 → 0.50**（修正后 EMA 才等于达标比例）；③ 启动时那次全量 `env.reset()` 不再计入 `min_episodes`（`episode_length_buf > 0` 才计）。单测 71 条通过 |
| **v1.8-curriculum-off** | （本次） | **驻留课程关闭**（`Go2WNavigationEnvCfg_PathAwareV1p6` 不再注册 `dwell_steps_curriculum`，训练直接从部署判据 8 步起步；term 代码与单测保留）。依据：① `model_1000` 在 8 步判据下 SR **0.755**（200 局，`docs/evals/go2w_v1p8_1000_dwell8_90s.md`），训练侧 0.47 是口径差（stairs 占比 0.25 vs 评测 13.5 %、训练开噪声与外推力）；② 第 1100 轮 3 → 5 升档把 `goal_dwell_progress` 收入砍 40 %，成功率 24 步内 0.43 → 0.27、1336 轮 0.07，800 轮后仍在"放弃"均衡（time_out 0.48 / base_contact 0.39 / mean_reward −44），继续训练无望。训练与评测自此同一口径。单测 71 条通过 |
| **v1.8-dwell-price** | （本次） | **驻留势函数分段定价**（`goal_dwell_progress(shape_steps=3)`，Go2W path-aware 启用）：前 3 步每步 25/3，第 4 步起每步 25/8，3 步停住拿满 25、完整 8 步拿 40.625（默认 `shape_steps=None` 时价仍是 `bonus/required_steps`，B2W/legacy 不变）。依据：关闭课程后直接按 8 步续训（rev 2），price 3.125/步，训练侧成功率 15 步内 0.48 → **0.005**、`time_out` 0.59、`mean_reward` −50；而同一 checkpoint 在**训练配置**下确定性推理、8 步判据 SR = **0.530**（100 局，`docs/evals/go2w_v1p8_1000_traincfg_bar8.md`）。结论：8 步不是天花板，训练期塌陷来自探索噪声（`mean_noise_std ≈ 0.62`）让 1.5 s 驻留几乎不可能成功——此时唯一可学的信号就是稠密信用，而升门槛恰好把它砍了 62.5 %。单测 72 条通过 |
| **v1.8-dwell-manual** | （本次） | **驻留奖励改回原样 + 门槛改为手动分档**（撤销 rev 3 的 `shape_steps` 分段定价：`goal_dwell_progress` 恢复为每步 `bonus / required_steps_at_goal`、每档总额 25）。新增 `RobotNavigationGoalCommandCfg.required_steps_at_goal`（`None` = 按 `GOAL_DWELL_TIME_S` 推出 8 步），训练任务从环境变量 `GO2W_DWELL_STEPS` 取值，`_PLAY` 显式置回 `None` 防泄漏。理由：自动课程（rev 1）在 1100 轮升 3 → 5 时把驻留收入砍 40 %、成功率 0.43 → 0.07；且升档判据在探索噪声下读不出来（σ≈0.6 时 8 步驻留采样完成率约 0.2 %，而确定性推理 SR 0.530 / Play 0.755）。改为一档一跑、每档用确定性评测判定后再升 1 步（每次约 −20~25 %）。单测 72 条通过 |
| **v1.8-noise-floor** | （本次） | Go2W v1.6 runner 新增 `GO2W_NOISE_STD_FLOOR=<σ>`：把 `log_std_max_final` 与 `log_std_tail_max` 设为 `ln σ`、关闭续训尾段，即从当前 iteration 起把动作噪声墙压到该 σ（`log_std` 在采样前硬夹取，续训第一步就生效）；不设时与 v1.6 逐字相同。动机（2026-12-06）：动作噪声加在三个速度维的 pre-tanh 单位上、`policy_scaling=[1.5,1,1]`，σ 0.25–0.37 等于每步 0.25–0.37 m/s 侧向与 rad/s 偏航；1.35 m 楼梯两侧有墙，`base_contact`（base/hip/thigh，1 N）一蹭就终止，楼梯样本几乎只以失败被采样，策略学成"回避楼梯"而非"爬楼梯"。因此不能拿当前策略的楼梯 SR 当能力上限，需在低噪声下重训后再评。新增单测 `test_v18_noise_floor_override_lowers_the_ceiling` |
| **v1.8-stair-width** | （本次） | Go2W v1.6 楼梯宽度支持手动分档：训练任务 `__post_init__` 读 `GO2W_STAIR_WIDTH=<米>` 覆盖 `stairs_cfg.stair_width_m`，`_PLAY` 在最后强制回 1.35 m（防止课程阶段的宽楼梯泄漏进评测）。动机（2026-12-06）：纯楼梯评测 `model_3999` SR 0.220、58 % 超时（超时局 50 % 的步数在原地不动），加宽到 2.0 m 后超时降到 24 % 但早终止从 20 % 升到 46 %、SR 仅 0.299——窄走廊放大了"停在楼梯前"，而爬升技能本身不足。计划先在 2.0 m 学会爬升、再窄回 1.35 m。新增单测 `test_v18_stair_width_is_staged_by_hand_and_never_leaks_into_eval` |
| **v1.8-stairs-path-fix** | （本次） | 三个与"楼梯上不去 / 路径穿墙"直接相关的修复（2026-12-07，Isaac Play 观察驱动）。① **stairs 瓦片不再生成坑**：`_add_stairs` 的散落障碍改为 `is_pit=False`（`make_random_obstacle` 默认 15 % 概率出负障碍，实测 20/20 个 stairs 瓦片带坑，最深 −2.25 m，一个离平台 0.1 m）。② **PRM free_mask 去掉绝对高度上限**：`[0, PLATFORM_MAX=205]`（1.025 m）是按 5 级×0.2 m 台阶写的，Go2W v1.6 平台在 1.55–1.98 m，实测 100 % 平台格 + 74 % 踏面格被判成非自由 → PRM 不撒点，目标节点被 `is_traversable` 用一条长直线弦连到下层节点、stairs `invalid_frac` 0.64。有 `_height_field_obstacle_mask` 时只用"高度 ≥ GROUND_MIN 且非障碍"，无掩码的老环境保留旧上限。③ **A* 失败的直线兜底不再支付 progress**：`a_star_failed` 原来只是指标，现在 `_v2_path_metrics` 在它为真时把 progress 置 0，避免奖励"沿穿墙直线前进"（观察到的直接撞墙/走下高台）。新增单测 `test_v18_ten_step_stair_platform_is_free_and_reachable`、`test_v18_stairs_tiles_never_get_pits`、`test_v18_a_star_failure_path_pays_no_progress`（三条均在旧实现上验证失败），共 77 条通过 |
| **v1.8-stair-height** | （本次） | Go2W v1.6 台阶高度支持手动分档：训练任务读 `GO2W_STAIR_STEP_MIN` / `GO2W_STAIR_STEP_MAX` 覆盖 `stairs_cfg.stair_step_height_min/max`，`_PLAY` 在最后把宽度钉回 1.35 m、步高钉回 0.15–0.20 m（防泄漏）。用途（2026-12-07）：路径侧修好后三个模型纯楼梯仍是 0.180–0.225，说明卡在爬升技能本身；先用 0.10–0.12 m 低台阶确认能否学出爬升，再抬回部署高度。宽度不加宽、噪声不动。新增单测 `test_v18_stair_height_is_staged_by_hand_and_never_leaks_into_eval`（已在旧实现上验证失败），共 78 条通过 |
| **v1.8-dwell3-play** | （本次） | **门槛统一降到 3 步**：训练用 `GO2W_DWELL_STEPS=3`，`_PLAY` 把 `required_steps_at_goal` 从 `None`（=8 步）改为显式 **3**，Play/评测从此按 3 步判成功（`eval_policy.py --goal_dwell_steps 8` 仍可回到旧口径）。依据（2026-12-07）：部署时由定位直接判定到点并停止输出，8 步驻留不再是要学的能力；而训练门槛低于部署门槛会让策略精确停在门槛步数（4 步档实测"停 4 步就走"），所以训练与评测必须同一口径。更新 `test_v18_dwell_bar_is_staged_by_hand_and_never_leaks_into_eval`，新增 `test_v18_play_judges_the_three_step_bar`，共 79 条通过 |
