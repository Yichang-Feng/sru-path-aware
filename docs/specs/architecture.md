# B2W / Go2W Path-Aware 导航系统架构（活文档）

> 本文描述**当前代码是什么**，不是设计意图。权威顺序：**代码 > 本文 > `current_state.md`**。
> 进度与待办见 [`current_state.md`](current_state.md)；`docs/reports/` 是历史诊断（本地、不提交）；
> 已完成的设计稿已归档到 [`../archive/2026-12-07/`](../archive/2026-12-07/)，只在追溯推导时参考。
> 本文与代码冲突时以代码为准，并把本文改对。维护规则见 §0，变更记录见 §14。

---

## 0. 维护与事实来源

| 内容 | 权威来源 |
|---|---|
| 奖励、终止、事件、场景 | `navigation/config/b2w/navigation_env_cfg.py`、`navigation/navigation_env_cfg.py` |
| 路径管线与共享层 | `navigation/config/path_aware.py`、`mdp/navigation/{prm,path_generator}.py` |
| 训练超参 | `navigation/config/b2w/agents/rsl_rl_cfg.py`（Go2W 见 `config/go2w/agents/rsl_rl_cfg.py`） |
| 网络 | `sru-navigation-learning/rsl_rl/modules/actor_critic_sru.py` |
| 算法 | `sru-navigation-learning/rsl_rl/algorithms/ppo.py`（当前首选）、`mdpo.py`（保留兼容） |
| 时序 | `IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py::step` |

**同步是强制的。** 改奖励/终止/观测/路径/网络/算法/时序后，同一个 commit 更新本文对应小节，
并在 §14 追加一行。提交前跑：

```bash
python3 scripts/check_arch_sync.py --staged
```

`.githooks/pre-commit` 会执行同一个检查；确实与文档无关（纯注释、格式化）时用
`ARCH_SKIP=1 git commit ...`。单测（当前 **195 条**）：

```bash
PYTHONPATH="$PWD/sru-navigation-learning:$PWD/sru-navigation-sim" \
  ~/miniforge3/envs/sru-pathaware/bin/python -m pytest sru-navigation-sim/tests -q
```

---

## 1. 系统全貌

```
         ┌────────────── 规划层（每回合一次；部署时可替换，5 Hz 量级）──────────────┐
         │ 高度场 → free_mask → PRM + A*/GBFS → 稀疏点 → 视线平滑 → 稠密路径        │
         └──────────────────────────────────┬───────────────────────────────────────┘
                                            │ 15 个全局点 + 5 个局部点（机体系）
┌───────────────────────────────────────────▼───────────────────────────────────────┐
│ 跟踪层（本仓库训练的 RL 策略，5 Hz）                                               │
│  观测 actor [proprio 12 | path 24/80 | depth 2560] → ActorCriticSRU → 动作 (vx,vy,ω) │
└───────────────────────────────────────────┬───────────────────────────────────────┘
                                            │ 速度指令（tanh、缩放、一阶低通）
┌───────────────────────────────────────────▼───────────────────────────────────────┐
│ 执行层（冻结的 locomotion 策略，50 Hz）                                            │
│  [base_vel, gravity, cmd, joint_pos/vel, last_action] → 关节位置/速度目标 → PD      │
└───────────────────────────────────────────────────────────────────────────────────┘
```

三层解耦：执行层是**冻结**的盲走策略；跟踪层看到的一切路径信息都来自规划层，策略本身
**不做全局重规划**——它只在“贴着路径走”和“绕开路径上没有的东西”之间做局部取舍。

（以上是默认布局。`GO2W_ACTOR_LOCAL_ONLY=1` 时 actor 改为 6 个非均匀局部点 0.4–4.5 m、
无全局路径，见 §5.4 与 §5.2；`GO2W_WORLD_PATH=1` 的 critic/奖励参考见 §4.8。）

### 1.1 设计目标与硬约束

1. **严格跟路径**：部署时机器人必须走规划出的路线，“抄近道”是失败而不是优化。
2. **局部自主**：路径上没有的新障碍要能绕，绕完要回来。
3. **不切大弯**：拐角必须走到拐角，不能把 L 形路径当弦走。
4. **可部署**：不引入部署时给不出的观测量（路径点已经在机体系里，角度可以自己算）。

1 和 3 要求贴线，2 要求允许偏离。解决办法不是调一个折中权重，而是把“该走多少路”和
“允许偏多远”拆成两个机制：**支付门**（§4.4，决定进度给不给钱）与**走廊惩罚**
（§9.1，决定偏多远开始罚）。

---

## 2. 时序

| 频率 | 周期 | 内容 |
|---|---|---|
| 物理仿真 | 200 Hz | `sim.dt = 0.005` |
| 跟踪层（策略） | **5 Hz** | `decimation = 40`，`step_dt = 0.2 s` |
| 执行层（locomotion） | 50 Hz | `low_level_decimation = 4` |
| 深度相机 / 高度扫描 | 5 Hz | `update_period = decimation * sim.dt = 0.2 s` |
| 接触力 | 200 Hz | 保留 40 步历史 |

训练回合 **90 s = 450 步**；Play 配置为 60 s = 300 步，评测脚本可传 `--episode_length_s 90`
与训练同口径。`Episode_Reward/*` 日志被除以 `max_episode_length_s`，所以**每回合总收入 =
日志值 × 90**（Play 的 60 s 回合则为 ×60）。

### 2.1 一步之内的顺序（决定了“滞后”）

`ManagerBasedRLEnv.step()`：

```
1. episode_length_buf += 1
2. 执行动作（40 个物理步，低层策略 4 次）
3. termination_manager.compute()      ← 驻留计数 steps_at_goal 在这里更新
4. reward_manager.compute()           ← 奖励读到的是【上一步】的路径度量
5. _reset_idx(env_ids)                ← 回合状态清零
6. command_manager.compute()          ← 路径度量在这里刷新（_refresh_path_metrics）
7. observation_manager.compute()
```

第 4 步在第 6 步之前，所以 `progress_along_path`、`path_deviation_penalty`、
`heading_progress_to_path` 的胡萝卜位置、以及 `at_goal_navigation` 用的目标向量，都**滞后
一步（0.2 s，约 16 cm）**。这是已知缺陷（§12-3），未修。驻留计数（第 3 步）与驻留势函数
（第 4 步）在同一步内一致，不受影响。

---

## 3. 场景与随机化

### 3.1 地形

`MAZE_TERRAIN_CFG`：每块 30 m × 30 m，训练网格 **6 行 × 30 列**（180 块，按 1046 envs
分摊），`horizontal_scale = 0.1 m`，`vertical_scale = 0.005 m`，`difficulty_range = [0.5, 1.0]`，
课程关闭（`curriculum=False`）。B2W 与 Go2W v1.6 共用同一套子地形与比例：

| 子地形 | 比例 | 说明 |
|---|---:|---|
| `maze` | 0.30 | 15×15 格、格宽 2 m、随机墙比例 0.5，带楼梯与目标槽 |
| `non_maze` | 0.20 | 同尺寸开阔地，无迷宫结构，随机障碍 |
| `stairs` | 0.25 | 长楼梯：**10 级、30 px（0.30 m 踏面、3.0 m 长）**、两侧墙、净宽 **1.35 m**、中心只清 1 格出生区；**不再生成坑** |
| `pits` | 0.15 | 深坑 |
| `doors` | 0.10 | 整面墙 + **1.1 m 门洞**（墙厚 0.2 m），生成器写门中心线节点 |

**长楼梯的步高按机器人分开**（两侧低层不同）：

| | 步高 | 平台高度 |
|---|---|---|
| B2W | **0.15–0.18 m** | 1.5–1.8 m |
| Go2W v1.6 | **0.15–0.20 m** | 1.5–2.0 m |

`_sample_stair_step_height` 在 `max ≤ 0.20` 时在 `[min, max]` 内均匀采样。训练可用环境变量
临时改几何，**Play/评测会钉回部署值**：

| 变量 | 作用 |
|---|---|
| `GO2W_STAIR_WIDTH` | 覆盖 Go2W 楼梯净宽（默认 1.35 m；Play 强制回 1.35） |
| `GO2W_STAIR_STEP_MIN` / `_MAX` | 覆盖 Go2W 台阶高度（默认 0.15–0.20；Play 强制回 0.15–0.20） |

Play 要查看与低台阶训练（如 0.10–0.12 m）一致的楼梯时，必须显式传
`play.py --stair_step_min 0.10 --stair_step_max 0.12`（走
`apply_stair_step_height_override`，只改专用 `stairs` 子地形步高，不改宽度）；启动时
会打印 `[play] stairs step height: [...] m, width ... m`。环境变量 `GO2W_STAIR_STEP_*` 仍不会
影响 Play/评测。

`_add_stairs` 的散落障碍使用 `make_random_obstacle(is_pit=False)`：该函数默认有 15 % 概率
生成坑，实测曾让 20/20 个 stairs 瓦片带坑。坑只属于 `pits` 子地形。

**Play 与评测共用同一网格**：`EVAL_TERRAIN_ROWS/COLS = 4×12 = 48` 块。按比例约为
maze 14 / non_maze 10 / stairs 12 / pits 7 / doors 5 块（具体分配由生成器决定）。
`eval_policy.py` 不再默认覆盖地形尺寸，`--terrain_rows/cols` 只作实验用。
（Go2W PathAwareV2 的 Play 是例外：仍是 2×2 = 4 块。）

**观察专用任务** `Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-View-v0`：只保留
`maze / stairs / doors`（比例各 1/3），网格 1 行 × 3 列并强制 `curriculum=True`，所以
列 0 maze、列 1 stairs、列 2 doors 确定；3 个 env 各占一个瓦片；`descent_goal_prob=0.4`
用来观察下楼。

生成器在每个瓦片上产出六类数据（`terrains/patches.py`）：

| 属性 | 含义 |
|---|---|
| `_height_field_valid_mask` | 可放目标的位置（5 格安全 padding、边界排除、楼梯高差 padding） |
| `_height_field_spawn_mask` | 可出生的位置（6 格 padding） |
| `_height_field_obstacle_mask` | 生成器**实际放置**的障碍/坑，在任何 padding 之前快照；PRM 用 `~mask` 排除 |
| `_height_field_focus_mask` | 需要特定行为才能到达的目标区（楼梯平台），供定点采样 |
| `_height_field_door_points` | 门中心线两个节点 `(x, y)`；PRM 强制配对以穿过 1.1 m 门 |
| `_height_field_stair_mask` | 可走楼梯**踏面**（两侧墙已剔除；无楼梯的瓦片全 False）；供 `base_contact` 的地形感知豁免读取（§10.1） |
| `_height_field_plan` | 干净规划高度图；已知墙/楼梯/坑都在，unmapped blockers 不在 |
| `_height_field_unmapped_blocker_mask` | 只在 H_world/物理/深度中存在、规划不可见的 blocker 格 |
| `_height_field_blocker_eligible` | 每个子地形一个布尔标量；专用 stairs/doors/pits=False |

楼梯**踏面**自 v1.5 起记为 valid（它们本来就可走）；此前记 invalid 会让平台目标不可达。

**楼梯出口（v1.8-rev13）**：3×3 平台/楼梯结构的每条楼梯低端开在**结构边界**上，正对结构外的
迷宫/障碍格；这些格子独立放置，可能把出口封死（下楼梯直接撞墙、整块平台不可达）。生成器现在：
① 放置结构时把每条楼梯低端的走廊向外打通到最近的开阔地面，并把这些迷宫格保留（后续不再放障碍）；
② 整瓦片生成后做可走连通性检查（4 邻接、高差 ≤ 0.25 m），仍不在主自由分量的平台，沿最近方向
切一条 1.2 m 宽的地面走廊接过去。两步都在 `height_field_obstacle_mask` 快照**之前**完成，规划器
才能把走廊当作可走。此前这也是 stairs 瓦片 A* 失败与直线兜底集中的原因之一。

**H_plan / H_world（Phase 2/3，默认 off）**：

- `GO2W_BLOCKER_MODE=static_terrain`：maze/non_maze 地形生成时把 1–3 个 0.4–0.8 m 方块写入
  H_world，H_plan 保持干净；只有 `blocker_eligible=True` 的瓦片可投放，stairs/doors/pits 专用
  瓦片为 False。maze 内嵌楼梯允许在其它平地投放，但候选 footprint 不得覆盖 stair mask。
- `GO2W_BLOCKER_MODE=episode_prop`：场景中为每个 env 按尺寸类预创建一个 kinematic 方块池
  （`GO2W_BLOCKER_SIZES`，默认底面边长 `[0.2, 0.35, 0.5, 0.6, 0.8, 1.2, 1.6, 2.0] m`，高度保持原
  0.6:0.6:0.8 比例 = 边长 ×4/3；每类 `RigidObject` prim `{ENV_REGEX_NS}/episode_blocker_s<k>`）。
  每局 reset 按均匀分布选一个尺寸类，把选中类的方块 teleport 到路径上，其余类停 z=−20 m；
  `GO2W_BLOCKER_PLACEMENT_ATTEMPTS`（默认 1）>1 时，如果首类在路径上没有合法候选，按循环顺序
  再试至多 N−1 个不同尺寸类（每类在路径上仍走同样的 footprint/净空/局部绕行门控；首个成功的
  类生效，其余停 z=−20）。这提高实际投放到的 blocker 回合比例（大尺寸拒绝后不会整局作废），
  同时保持各尺寸类的相对权重与首类均匀分布不变（2026-12-22）。
  这样 PhysX collider 与深度 raycast 网格都来自启动时各尺寸类自己的几何，避免运行中改 USD scale
  使 simulation view 失效。方块投放仍服从 `block_probability` 课程：默认使用 path cfg 的 0.15→0.30；评测强制
  `GO2W_BLOCKER_PROB_START=END=1` 时不因概率跳过，但仍受下面的 eligibility / 净空 / 局部绕行参考
  门控约束（未通过则本局不投放，因此即使概率为 1 也不是每局必投）。2026-12-13 的从 0 训练使用
  0.10→0.50 / 4000 轮，避免开局同时面对全部导航和全部 blocker。
  每次 path rebuild 后只在 eligible、无 stair/door/pit 的瓦片上选择路径中段点（距两端
  ≥2.5 m、路径长 ≥6 m）。候选必须按本局抽到的 `blocker_size_m` 满足：footprint（边长＝size、
  半格 ceil(size/2/h_scale)）全部在 H_world free、单侧连续净空 ≥1.2 m（从 footprint 外沿算起），
  并在加入 prop footprint 后由 `Prm.local_world_reference_path` 在 nominal polyline 的 2.0 m
  tube 内找到局部绕行、同时保留 nominal 前缀/后缀（2026-12-16 起取代原来的“全程 spawn→goal
  H_world A*”门控——后者会在 maze 里跳到完全不同的走廊，见 §4.8）；blocked 段与锚点在 nominal 的
  0.1 m 密化采样上确定，绕行在 blocker 前约 0.5–1 m 起弯并汇回；大尺寸在狭窄地形（maze corridor /
  door / pits）可能放不下或 tube 内无解；`GO2W_BLOCKER_PLACEMENT_ATTEMPTS=1` 时跳过本局不投放，
  >1 时继续尝试下一个尺寸类（不改变原有 tile eligibility）。
  通过后 teleport 选中类方块（中心 z = ground + height/2 + 0.01），其余类归位 z=−20，并同步标记
  footprint 覆盖的所有 nominal segments 及 world blocker 坐标；新增 `Metrics/robot_goal/blocker_size`
  = 本局实际投放的 footprint 边长（未投放 0）。
- 两种模式都要求 `GO2W_DETOUR_REWARD=1` 才能形成完整的 no-pay/no-punish/rejoin 训练语义；
  `GO2W_BLOCKER_MODE` 未设置时默认 `off`；若设为 static/prop 但 detour reward 未开启，
  环境构造直接报错，避免沿穿障路径 legacy 实时付款。

### 3.2 传感器

| 传感器 | 参数 | 用途 |
|---|---|---|
| `raycast_camera` | RealSense D435 部署模型，64×40（640×480 降采样），**~89.5° × 58.6°**（fx 32.254 / fy 35.614 / cx 31.826 / cy 20.370），16° 下俯 + 3.5° 横滚，深度 **0.15–10 m** | policy + critic |
| `height_scanner_critic` | 10 m × 10 m 网格，分辨率 0.2 m → 51×51，yaw 对齐 | **仅 critic** |

深度图送进网络前被编码成 `(64, 5, 8)`（2560 维），高度图编码成 `(64, 7, 7)`（3136 维）。

**相机安装（B2W 与 Go2W v1.6 共用）**：实机实测 D435，安装位姿四元数
`(0.9898062, 0.0302413, 0.1391082, −0.0042501)`（16.0° 下俯 + 3.5° 横滚），内参为
848×480 K 缩到 64×40。**离地高度统一为 0.498 m**：

- Go2W：`base` 高 0.40 m → offset z = **+0.098 m**，x = 0.285 m；
- B2W：`base_link` 高 0.75 m → offset z = **−0.252 m**，x = 0.285 m。

普通 `RayCasterCamera` 只对单一静态 mesh `/World/ground` 求交，挂点在机体内不会自遮挡。
这样两个机器人的深度视图（高度、俯仰、内参、噪声模型）一致，B2W 策略可直接迁移到 Go2W 部署。
旧 Go2W Phase/Paper/V2 任务仍用各自相机（Paper 为 ZED-X 噪声模型 `go2w`）。

**episode_prop 的 blocker 深度可见性（2026-12-15）**：`RayCaster` 只支持一个静态 mesh，而
`episode_prop` 的方块是独立的 kinematic `RigidObject` prim
（尺寸类池 `{ENV_REGEX_NS}/episode_blocker_s<k>`，默认 0.2–2.0 m 边长、高度=边长×4/3），
此前深度图和 critic height scan 都只打 `/World/ground`，
**完全看不到这个方块**（actor 只能直行撞上去/接触终止）。现在 `GO2W_BLOCKER_MODE=episode_prop`
时 `raycast_camera` 换成 `BlockerAwareRayCasterCameraCfg`（`MultiMeshRayCasterCameraCfg` 子类，
`class_type = FastGroundMultiMeshRayCasterCamera`），目标为 `/World/ground` +
对每个尺寸类各加一个 `RaycastTargetCfg("{ENV_REGEX_NS}/episode_blocker_s<k>", is_shared=True, track_mesh_transforms=True)`（同类几何共享一个 Warp mesh；停在地下的尺寸类无命中），
保持相同的内参/位姿/`data_types`/`update_period` 和深度编码管线；其它 blocker 模式仍用普通
`RayCasterCamera`。`FastGroundMultiMeshRayCasterCamera` 覆写 `_initialize_warp_meshes`，对静态字符串
目标 `/World/ground` 预先使用静态 `RayCaster` 的 USD 直读 fast path 填 Warp mesh 缓存，避免
`MultiMeshRayCaster` 用 `trimesh.Trimesh` 转换整张 180-tile 地形（数千万三角形，实测卡住
`sim.reset` 数分钟）；小型 blocker 立方体仍走 MultiMesh 动态网格跟踪。critic 的
`height_scanner_critic` 仍只看 `/World/ground`。纯 `RayCaster` 场景下 `/World/ground` 仍是单一
Mesh，depth 数值与旧相机一致。

**深度噪声**：`DeltaTransform*Noise`（旋转 0.1 rad、平移 0.5 m、概率 0.1）只作用在 policy
组。注意 `target_position` / `target_path` 上的同类噪声是**目标/路径**噪声，不是相机噪声。
相机安装误差在每回合 reset 时重采样（§3.3）。

### 3.3 随机化

| 事件 | 范围 | 备注 |
|---|---|---|
| 出生朝向 | **yaw ∈ (−π, π)** | 故意不做朝向对齐：部署时给不了 |
| 出生位置 | 0 | 由地形采样决定 |
| 关节复位 | B2W：默认值 × [0.5, 1.5]；Go2W：固定默认站姿（×1.0）+ 关节速度 0（不随机化） | Go2W（DreamWaQ/rl_sar）需要固定站姿；每回合 reset 写回（2026-12-18 修复：此前 `events.reset_robot_joints=None` 会让关节位姿/速度跨回合残留并可能在下一局第 1 步翻倒） |
| 相机安装误差 | 高度 0.1 m、roll/pitch/yaw ±5° | 每回合 reset |
| 摩擦 | 静 0.8–1.2，动 0.7–1.0，恢复 0–0.1 | |
| 外力推 | 每 0.2–5 s，Δv ∈ ±0.5 m/s (x,y) | 训练有、Play 无 |
| 动作低通 α | 每维 U(0.1, 0.6) | B2W/Go2W v1.6；见 §6 |
| 动作尺度 | x ∈ [0.8, 1.2]、y ∈ [0.6, 1.0]、θ ∈ [0.8, 1.2] 等 | `randomize_action_scale` |
| 观测延迟 | `ObservationDelayManagerCfg` | |
| 深度噪声 | 旋转 0.1 rad、平移 0.5 m、概率 0.1 | 只作用在 policy 组 |

**出生朝向全向**是整套奖励设计的根源：策略必须自己学会“先转身”，而转身不产生位移，
所以位置型奖励对它没有梯度——这就是 `heading_progress_to_path` 存在的原因。

---

## 4. 路径管线

代码：`mdp/navigation/prm.py`、`path_generator.py`、`config/path_aware.py`。
B2W 与 Go2W 的 path-aware 任务（V2 / V1p6）都用 `path_pipeline = "v2"`；Go2W 的
Phase/Paper 等旧任务仍是 `"legacy"`，两者不要混。

### 4.1 路径类别

每回合按权重抽一个类别，决定“路径有多不完美”：

| 类别 | 权重 | 含义 |
|---|---:|---|
| `optimal` | **0.70** | A* 最优 |
| `mildly_non_optimal` | **0.30** | 轻度绕远（GBFS + 逐点视线平滑） |
| `highly_non_optimal` | **0.00** | 已关闭（2026-12-18，v1.8-rev22） |
| `infeasible` | **0.00** | 已关闭（2026-12-18，v1.8-rev22） |

2026-12-18：`[0.60, 0.25, 0.05, 0.10]` → `[0.70, 0.30, 0.00, 0.00]`，训练只用最优/次优路径。
原因：unseen-obstacle 课程现在由物理 `episode_prop` blocker（case A + world-path teacher）承担；
同时 oracle 审计发现 invalid 段并非只来自 `infeasible`（optimal 46% / mildly 49% / highly 47% /
infeasible 45% 都有 `world_segment_passable` 失败），根因是 PRM/重采样没有遵守 0.31 m 净空口径
（见 §4.2/§4.3）。

### 4.2 生成

1. **plan free_mask**：H_plan 高度 `>= GROUND_MIN = 0`（排除坑），并减去生成器的障碍掩码
   `~_height_field_obstacle_mask`。**有掩码时不设绝对高度上限**：旧上限 `PLATFORM_MAX =
   205`（1.025 m）按 5 级 × 0.2 m 台阶写成，会截断长楼梯 1.5–2.0 m 的平台与上层踏面；
   无掩码的旧环境仍用 `[0, PLATFORM_MAX]` 兜底。掩码在任何 padding 之前快照。
2. **PRM**：每瓦片 `N = 3000` 个自由样本，`k = 11` 近邻，`padding = 4` 格（0.4 m），
   边的高度差上限 50 单位 = **0.25 m**；门瓦片额外加入门中心线节点并强制配对。
   **净空口径统一（2026-12-18）**：`sample_free_point` 只采样 `free_mask & ~padding & clearance≥
   seg_padding_m + 0.5 格` 的节点，`is_traversable(..., check_padding=True)` 额外要求整条线逐格
   `free` 且 `clearance ≥ seg_padding_m + 0.5 格`（`PrmConfig.seg_padding_m` 由
   `apply_path_aware_v2` 从 `GlobalPathConfig.seg_padding_m` 同步）。0.5 格（0.05 m）是给后续
   15 点重采样 Bresenham 重新栅格化的余量，同时保持 0.8 m 门洞（中心 clearance 0.4 m）可通。
3. **A***（optimal 类）或 **GBFS**（其它类）。PRM 是**稀疏随机图**：窄走廊（1.35 m 楼梯井、
   maze 缝）里可能断连。`GO2W_ASTAR_MODE=prm_only`（默认）禁止网格兜底，只允许 PRM 可搜索的
   episode 启动，用于隔离路径分布实验；`GO2W_ASTAR_MODE=grid_fallback`（显式开启）在 PRM A*
   失败后先跑一次**网格 A* 兜底**（见第 8 条），再决定是否直线兜底。
4. **视线平滑**：反复用直线替换子段，只要直线仍然 `segment_passable`（规划用
   `seg_padding_m + 0.5 格`）。
5. **v2 噪声**：在**稀疏点**上加与间隙自适应的高斯噪声（`noise_max_m = 0.35`，
   `noise_clearance_frac = 0.5`，5 次重采样拒绝），**端点锁定**；候选点对
   **已更新的左邻点 `noisy[i-1]`** 和右邻点做 `segment_passable` 拒绝采样（2026-12-18 修复：
   此前对原 `path[i-1]` 校验，相邻两个被移动的路点可形成未校验弦切角）。
6. **阻塞事件（legacy）**：仅 `GO2W_BLOCKER_MODE=off` 且 `GO2W_INJECT_BLOCKING_EVENT!=0`
   时启用；`block_prob` 0.15 → 0.30 线性爬升。static/prop 模式关闭旧注入，避免混合两种机制。
7. **重采样 + 高度回填 + 地形峰值补点 + 稠密化**：路点用 `resample_path_preserving_vertices`
   重采样到 `num_smooth_points = 15`（2026-12-18：保留折线拐点，只按长度细分各段；此前等弧长
   采样会连接来自不同路段的采样点，把拐角切掉导致 15 点路径出现 clearance <0.31 的 invalid
   段；顶点 > 15 时才按 `segment_passable` 贪心删点），随后把每个 in-bounds 路点的 z 重新设为
   所在地表高（`snap_path_z_to_heightfield`，2026-12-18）。
   **2026-12-22 地形跟随补丁**：`segment_passable` 只要求逐格高度差 ≤0.25 m，因此一条 LOS
   直线可以合法地跨过整段“上楼梯—平台—下楼梯”（每级台阶 0.10–0.20 m）；当 15 点大多被平台
   拐角占用时，这段 hill 可能只剩两个地面端点，两端的 snapped z 都是地面，3D 路径会保持 z=0.5 m
   水平穿过 1–2 m 的楼梯实体，`build_dense_path` 又沿这 15 点线性插值 z，使 actor 的 6 点局部路径
   观测 / FiLM path context 在楼梯上也是错的（`dir_z`、log 距离）。修复：
   - `_refine_terrain_waypoints` 检查每个 15 点弦的地表穿透（`_segment_worst_cut`，容差 0.10 m）；
     若某段在地上穿过山丘，就在最大穿透处沿同一已验证 xy 直线插入一个地形峰值点（子段仍在
     原直线上，保持可通行）；预算已满时删除 xy 偏离最小、shortcut 仍 `segment_passable` 且合并后
     不切地形的内部拐点腾出位置。仍有少部分路径因所有 15 个拐点都承担窄角/侧墙绕行而无法
     再插入峰值点——这类 15 点全局路径的 z 只能近似，但 dense 局部路径已完全修正（见下）。
   - `build_dense_path` 仍用顶点保持重采样保证 xy 不切角，但**每个 64 点 dense 点的 z 都重新
     按 height map 回填**（再统一 +`z_offset`），不再对稀疏点做线性 z 插值；Play 的
     `_update_path_marker` 改用 `paths_dense_w` 绘制，青色路径不再穿过楼梯。
   步骤 6 的注入判断使用回填后的 z，因此楼梯上的 `|dz|` 保护也恢复生效。
8. **A* 失败的处理（v1.8-rev12/rev19）**：`grid_fallback` 模式下，PRM A* 失败后先在 0.1 m 自由格上跑 8 邻接 A*
   （要求 `free_mask & ~padding_mask`、到障碍的 clearance ≥ `seg_padding_m = 0.31 m`、相邻格高度差
   ≤ `max_height_diff`），把格子连通但 PRM 断连的回合救回来，`a_star_failed` 置 False，
   `a_star_grid_fallback` 置 True。只有网格也断连（spawn 真的在封闭口袋）才退回直线；
   `_v2_path_metrics` 在 `a_star_failed` 为真时把 progress 支付置 0，避免奖励“沿穿墙/掉平台的直线前进”。
   `prm_only`（默认）跳过整个网格兜底；失败 episode 在 reset 阶段成对重抽 spawn/goal，重抽耗尽直接
   报错，不把无效路径放进 rollout。`Metrics/robot_goal/a_star_grid_fallback_frac` 记录最终路径
   来自网格兜底的比例，PRM-only 下必须为 0。
9. **episode prop（Phase 3）**：路径在 H_plan 上重建后，从稀疏点中选距两端 ≥2.5 m 的中段点，
   把物理立方体 teleport 到该点；规划路径不修改，只把相邻两段写入 `world_blocker_mask`，
   因此后续 `seg_passable/relax/gate` 立即反映该障碍。

### 4.3 可通行性判定

路径生成/噪声/A* 使用 H_plan 的 `segment_passable`（规划阈值 = `seg_padding_m + 0.5 格`）；最终
`compute_segment_masks` 使用 H_world 的 `world_segment_passable`（阈值 `seg_padding_m = 0.31`）。
因此路径可能是在干净地图上规划、随后穿过物理障碍（也有约 2–5% 的规划路径因 15 点重采样仍留
单个略低于 0.31 的段，由 case-B teacher 局部修复或 `prm_only` 重抽处理）。

`world_segment_passable` 对每一小段：

- 逐格（Bresenham）检查高度差 ≤ `max_height_diff = 0.25 m`；
- 最小间隙 ≥ `seg_padding_m = 0.31 m`（实测机身半宽 + 0.05，不是 PRM 的 0.4 m）。

判定结果按**段**给出：`seg_passable`、`world_blocker_mask`、`relax_mask`、
`inv`（真的不可行）。

### 4.4 支付门（“该走多少路”）

每一段有自己的放款半径：

| 段类型 | 门 | 含义 |
|---|---:|---|
| 正常 | **0.5 m**（2026-12-18 从 0.8 m 收紧） | 偏离超过 0.5 m，这一段的位移不计进度 |
| relax（噪声/阻塞段） | **1.2 m** | 路径本身可疑，允许更宽 |
| 不可行段 | `max(1.6 m, push + 0.6 m)` | 必须真的绕 |

世界路径（`GO2W_WORLD_PATH=1` 的 active 回合）用单独的 `gate_world_path_m = 0.8 m`（见 §4.8），
不随 nominal 正常段收紧。

### 4.5 弧长记账（v2 核心）

两个标量，每步更新（`path_generator._v2_path_metrics`）：

- **`s_track`**：机器人投影到路径上的弧长，**每步最多前进 `SYNC_RATE = 1.0 m`**（= 5 m/s）。
  限速保证投影“跳”过 U 形绕路不能白拿米数；只有当跳过的段完全不可通行（机器人真的绕过去）
  才解除限速。
- **`s_reward`**：已付款的水位线，只升不降。legacy / 关闭 detour 时**每步与 `s_track` 同步棘轮**；
  `GO2W_DETOUR_REWARD=1` 时**只在 `payable` 步推进**（否则 blocked 段的棘轮会把待结算的绕行弧长
  提前记成已付款；2026-12-12 的 settlement 修复）。

付款（`_v2_path_metrics_legacy` / `_v2_path_metrics_detour`）：

```
advance  = clamp(s_track_new - s_reward, 0, PAY_CAP = 1.5)
slide    = !jump_over_invalid and advance > 2.0 * step_displacement
advance  = slide ? min(advance, 1.5 * step_displacement + 0.02) : advance   # v1.8-rev18（S1b 开时）
jump_credit = min(unpaid_disp + 0.1, PAY_CAP)
advance  = jump_over_invalid ? min(advance, jump_credit) : advance           # detour 结算（见下）
payable  = |s_glob - s_track_new| <= CONT_TOL (0.5)  and  d_glob <= gate
           [and nearest_passable   # 仅 GO2W_DETOUR_REWARD=1]
progress = payable and advance > EPS (0.04) ? advance : 0
unpaid_disp = progress > 0 ? 0 : payable ? unpaid_disp
                      : unpaid_disp + min(step_displacement, PAY_CAP)
```

`GO2W_DETOUR_REWARD=1`（默认 `0`）时，R1 给 `payable` 再加
`nearest_passable = seg_passable[idx_glob]`：最近段 invalid 时不再实时付款；`unpaid_disp` 无论
S1b 是否开启都会累计，`jump_over_invalid` 按累计真实位移 + 0.1 m 结算。该分支的
`jump_over_invalid` 还包含“最近段 invalid→valid 且 paid frontier 后方仍有未付弧长”的重逢
（`rejoined_with_unpaid_arc`，不要求投影跳变超过 `SYNC_RATE`），命中时 `s_track` 直接追上
`s_glob`。开关关闭时直接调用原 `_v2_path_metrics_legacy`，返回值与 `s_track/s_reward/_unpaid_disp`
均逐位不变。

以上门控与 S1b 封顶只适用于 nominal 路径。`GO2W_WORLD_PATH=1` 的 active 回合改用
`WorldPathTracker` 付款（见 §4.8）：2026-12-15 工作区修复后同样施加 `gate_m`
（`path_cfg.gate_world_path_m` = 0.8 m，2026-12-18 起与 nominal 的 `gate_normal_m` 分开）、
`CONT_TOL` 与可选 S1b 位移封顶，但没有 invalid/relax/settlement 分支（连续付款）。

**按真实位移封顶（v1.8-rev14 → rev18，S1b）**：`step_displacement` 是机器人本体在两次
`update()` 之间的 3D 位移（含垂直分量，楼梯的竖向米数不被误伤）。路径弧长不是行走距离：在
折角/被注入的阻塞段上，投影会沿折角两腿“上坡再下坡”，`s_track` 可以前进到本体位移的约 2 倍。
2026-12-09 在 r3 `model_3998` 上实测：最近段 invalid 的步每步付 **0.140 m**，valid 只有
**0.070 m**，且 **69%** 的已付米数来自 invalid 段（撞墙局更是 81%）——等于奖励“沿坏路径走”。

rev18 把封顶改成两条：

1. **比率封顶**：只有 `advance > 2 × step_displacement` 时才封顶，上限 `1.5 × 位移 + 0.02 m`。
   旧的加性 `位移 + 0.05` 在爬行（0.005 m/步）时相当于 10 倍位移、在 0.25 m/s 时是 2 倍、
   在 1 m/s 时只有 0.25 倍——低速时形同虚设（投影贴墙滑行照样付钱），高速时反而给切角和弯道
   上税（5000 轮 A/B 里 pits −8pp 的可疑来源之一）。
2. **jump 补付按真实绕行结算**：`jump_over_invalid`（投影跳过整段不可行内部）不再无条件付
   `PAY_CAP`，而是按“gate 关闭以来累计的本体位移 + 0.1 m”封顶（`_unpaid_disp`：付款即清零，
   只在不可付款的步累加，单步累加量本身封在 `PAY_CAP` 以防 episode 重置瞬移刷额度）。
   真有绕行才付得出；停在障碍旁让投影翻面最多付 0.1 m。这是封顶后剩下的最大刷钱通道——
   S1b 之后 invalid 付款份额仍有 66.6%（69.6% → 66.6%）。

**A/B 开关（v1.8-rev15）**：`GO2W_S1B_DISPLACEMENT_CAP=0` 关闭该封顶，复现 S1b 之前的付款，
用于 plain-resume 对照臂；默认 `1`（已提交行为不变）。`MultiPath.__init__` 读取，关闭时训练
日志打印 `[S1b] displacement cap DISABLED`；单测覆盖开/关两种语义。

要点：**没付款时水位线也涨**。离线期间走的米数不会被补发（除非触发 `jump_over_invalid`），
但也不欠账——回到门内后 `advance` 立刻非零，马上继续收钱。它不是延迟惩罚，只是“离开路径的
那几米不给钱”。

### 4.6 输出

- **全局路径**：`num_smooth_points = 15` 个点 × 4（机体系单位方向 xyz + **归一化** log 距离）
  = 60 维；
- **局部路径**：从 `s_track` 起 2 m 内 5 个点（0.4, 0.8, 1.2, 1.6, 2.0 m，不含起点）× 4 = 20 维；
  距离用 **raw `log(1+d)`**，与（critic 保留的）`target_position` 距离槽位同语义，同时作为图像
  cross-attention 的 near query。

### 4.7 目标落点

- **focus 目标**：`focus_goal_prob = 0.2` 的回合把目标抽到 focus 区（楼梯平台），出生点抽到
  区外，于是路径必须爬楼梯。其余回合从 `valid_mask` 抽。
- **下楼（仅观察）**：`descent_goal_prob`（默认 0.0）是它的镜像——按概率把出生点抽到 focus
  区、目标抽到区外。训练保持 0；View 任务设为 0.4。
- **窄门必穿**：`door_cross_prob = 1.0`（`path_aware.DOOR_CROSS_PROB`）作用于有门节点的
  门瓦片。随机采样只有 17/30 的回合两个端点落在墙两侧；开启后按门中心解析放置，四种布局
  等概率（直行穿过、门前转弯、门后转弯、Z 形），转弯与穿行方向逐回合随机。两端距墙
  3–6 m、横向偏移 3–6 m。坐标换算用 `PositionSampler.border_pixels`（用 PRM 原始 cell
  公式会让整扇门偏 0.1 m）。
- **无解回合重采样**（v1.8，2026-12-07）：PRM 的 A* 只能在瓦片 roadmap 的**同一连通分量**内连线，
  而 `valid_mask`/`spawn_mask` 只编码离障碍间距、不编码连通性。生成器在 0.5–1.0 难度下会封死
  部分自由区（被墙围住的楼梯平台、结构与瓦片边界之间的地面口袋、无桥的坑区），实测 stairs
  6.3 %、pits 10.5 % 的回合端点落在两个分量里——这种局只能拿直线兜底且不付 progress，训练
  什么也学不到。历史模式对 `a_star_failed` 的 env **只重抽 goal**、保留 spawn 与机器人位姿
  （最多 `A_STAR_RESAMPLE_TRIES = 3` 次尝试）；门瓦片按已保留的 spawn 把 goal 镜像到墙的另一侧。
  v1.8-rev12 起，`grid_fallback` 模式在重抽前还会先走网格 A* 兜底（§4.2 第 8 条）。
  `GO2W_ASTAR_MODE=prm_only`（v1.8-rev19 引入，2026-12-11 起默认）则每次重抽同时重抽 spawn+goal，
  默认最多 `GO2W_ASTAR_PRM_ONLY_RESAMPLE_TRIES = 32` 次；仍有失败时直接报 reset 错误，保证无效
  path 不进入训练。最终失败率仍记在 `Metrics/robot_goal/a_star_unplannable_frac`。

### 4.8 世界可行参考路径（`GO2W_WORLD_PATH=1`，case A/B 特权参考）

`episode_prop` 投放时 `select_episode_blocker_vertex`（`goal_commands.py`）调用
`Prm.local_world_reference_path`（带按本局 blocker 尺寸生成的 footprint，`clearance_m = 0.31`，`tube_radius_m = 2.0`）
生成 H_world 参考路径，返回 `(vertex_idx, world_path_h)`；路径经 `rescale_points_to_world` 存入
`WorldPathTracker`（`path_generator.py`，每 env 最多 512 点）。**actor 永远看不到**这条路径。

**2026-12-16 改为局部绕行参考（修复“H_world 全局重规划跑远”）**：旧实现用
`Prm.world_astar_path(start, goal, footprint)` 从 spawn 到 goal 重新做一次全局 cell A*，它不锚定
nominal 路线；PRM nominal 路径本身可能非网格最短（且训练有 40% non-optimal/infeasible+噪声类别），
实测 Play maze forced-prop 回合里 nominal 30.5 m 的北侧绕行 + 箱子被替换成 18.4 m 的南侧直穿路线，
最近点离箱子仍有 **9.9 m**。actor 只看 nominal 局部路径 + depth，这种参考让 critic 和
progress/deviation/heading 奖励指向策略不可见的另一条走廊，绕路学习信号失效。现在：
`local_world_reference_path` 先把 nominal polyline 按 0.1 m（一格）密化采样，再逐格检查 H_world
（叠加 footprint）下是否可通行：**可通行口径与 nominal `world_segment_passable` 一致**——
`world_free`（不先扣 PRM cliff padding）+ `_world_clearance_np` clearance ≥ 0.31 m + 相邻格高度差
约束；有 footprint 时 clearance 距离取 `min(world clearance, EDT(~footprint)*h_scale)`。对每段连续
的 blocked/invalid 跨度用 8 邻域 cell A* 在 nominal polyline 的 `EPISODE_BLOCKER_LOCAL_TUBE_M =
2.0 m` tube 内求局部绕行，**保留 nominal 前缀与后缀（含原 z 与 `GlobalPathConfig.z_offset = 0.5 m`
抬高；patch 点用 world height + 同一偏移），绕过后立即汇回 nominal**。锚点取密化采样上 blocked
run 两侧最近的可通格，因此即使 15 点 nominal 的 waypoint 间距有 1.5–2.5 m，起弯/汇回点稳定在离
blocker 中心约 0.7–0.8 m（实测 20 m 直线与 36 m U 形 15 点路径均为 0.76 m，最近 0.67–0.70 m）。
patch 输出使用贪心 chord-safe 简化（替代旧 `cells[::3]` 抽稀）：仅当两点之间直线经过的所有 cell
都满足 `allowed`（free + clearance ≥ 0.31，含 footprint 距离）且相邻高度差 ≤ `max_height_diff` 时才
合并，否则保留中间拐点，因此不会出现抽稀弦切角导致的 clearance 下降。锚点 `dense_point_ok` 同时要求
`round` 与 `int(floor)` 对应的格 allowed（两者在 fractional 坐标跨格时可能不同）；对 0.1 m 密化采样漏掉
的稀疏 nominal 整段 chord 坏格，只在原始段内把最近密化点两侧的 dense step 标 blocked 做局部修复，
不会把整个稀疏段扩大成 patch。
路径中心离方块边缘约 0.4–0.7 m（body clearance 0.31 m + cell 量化；小/大尺寸均按各自 footprint
计算：中心离方块中心约 size/2 + 0.5 m 左右），额外长度随该局 blocker 尺寸增大；大尺寸（到 2.0 m 边长）
在 maze/non-maze 可用位置更少、在窄走廊/门/楼梯会被门控跳过（实测 24 envs×12 resets：maze 21/36、
non_maze 12/48、pits 9/72、stairs 0/120、doors 0/12 投放，全部 8 个尺寸类在 maze/non-maze 都出现过）。tube 内找不到局部绕行时返回 `None` → 不投放该候选 / 跳过 case-B teacher，不再退而接受远处
的全局改道。

**双侧对称参考路径（2026-12-16，case-A blocker）**：`episode_prop` 投放调用
`Prm.local_world_reference_paths(..., both_sides=True)`（`local_world_reference_path` 仍返回第一条，供
case-B 单侧修复与既有测试使用）。**只有与 footprint 相交的 blocked run** 的 cell A* 分别以
`side_preference=+1`（nominal 前进方向左侧）和 `-1`（右侧）运行：对 opposite-side cell 加 1000/step
惩罚，并要求结果顶点相对局部 nominal polyline 的带符号横向距离不越过中线的 1 格容差；其他 blocked
run（noisy/invalid nominal 段）统一使用同一条单侧修复（side=0），保证两条候选路线只在 blocker 段
不同。两侧都得到纯侧且两条 patch 折线的 Hausdorff 分离 ≥ 2 格（0.2 m）时返回两条完整路线（共享
nominal 前缀/后缀；两侧路径在对称环境里镜像等长），只有一侧可通、非纯侧或两条路线近重合时退回单条
路线。`select_episode_blocker_vertex(..., with_alternative=True)` 返回
`(vertex_idx, primary, alternative)`；`_place_episode_blocker` 在 alternative 非空时调用
`WorldPathTracker.set_pair`，否则仍 `set` 单条。`WorldPathTracker` 同时保存两条路线与各自 cum/mask：
`update` 每步把机器人分别投影到两条路线，未锁定前选较近的一条（并用于 critic 路径观测和各奖励
参考），当机器人进入距分歧点 `divergence_arc + 0.25 m` 之后、两条路线距离差 >0.25 m 且最近距离
≤`gate_m` 时锁定所选侧；锁定后 `selected_side` 不再切换，避免同一回合在两侧之间切换重复领取
progress。只有一侧可通时 `has_alt=False`，行为与原单路线完全一致；case-B teacher 仍只有单条路线。
实测 24 envs×10 resets 的 5 次 actual blocker placement 中 2 次（0.2 / 0.6 m）得到双侧路线、3 次
（较大尺寸或障碍靠近一侧）为单侧；两条路线端点一致、最大分离 >0.2 m、点数最大 37。2026-12-16
1024 envs×20 resets 审计后修复两处：旧版 `cells[::3]` 抽稀在 42/59 条路线切出 clearance < 0.31 段
（6/59 < 0.26 m），以及旧版对所有 blocked run 分侧导致 dirty nominal 上 3/20 个近重合伪 pair；修复
后离线复核 20 个真实样本：40 条路线（20 对）0 条 clearance 违例（min 0.316）、0 footprint/oob/height/
not_free；64 envs×8 resets 实际环境探针得到 18 对/24 单侧、无近重合 pair（Hausdorff 最小 0.65 m）、
无异常；dirty nominal 上非 blocker 段产生伪 pair 的场景由新增 `test_local_world_reference_two_sides_
ignores_non_blocker_blocked_runs` 锁定。见 §5、§9、§14。

**2026-12-15 分支 `exp/go2w-caseb-detour-reward`：case B 也纳入同一特权教师**。两类绕行对 actor
都是「nominal 局部路径 + 深度图」，不增加任何 actor 观测标志/局部重规划：
- **case A**（路径穿过物理 blocker）：使用带 prop footprint 的局部参考路线；
- **case B**（nominal 路径因噪声/invalid chord 进墙，无物理 blocker）：`_assign_success_buckets`
  标出 `invalid_non_blocker = ~seg_passable & ~world_blocker_mask`；`_seed_case_b_world_paths`
  对尚无 active world path 的这类 env 调用
  `Prm.local_world_reference_path(path_h, extra_obstacle_mask=None, clearance_m=0.31,
  tube_radius_m=2.0)`：只把 invalid 段局部修绕、其余沿用 nominal，写入 `WorldPathTracker`。
  两类 episode 统一使 `world_paths.active=True`，于是 critic 路径观测与
  `progress_along_path` / `path_deviation_penalty` / `heading_progress_to_path` 都以绕行/可通行
  参考路线为准；`actor` 仍只看 nominal local path + depth。新增训练诊断指标
  `Metrics/robot_goal/{world_path_teacher_frac,case_b_teacher_frac,invalid_path_episode}` 与
  `success_invalid_path` 桶（与 bloker 桶同 200 局窗口）。
- **额外绕行进度奖励**：新增可选 `detour_path_progress`（`rewards.py`，`B2WRewardsCfg`），仅在
  `world_path_active()` 回合按同样 gated `progress` 再付一次每米奖励（`per_metre`），权重由
  `GO2W_DETOUR_PROGRESS_WEIGHT` 控制（代码默认未设=0；2026-12-22 新训练配方设为 **0.8/m**，
  使 world-path active 回合沿 detour 的总进度付款从 1.2 提升到 2.0/m；nominal 回合为 0）。
- **无 footprint 世界 A* 的 numba 加速（2026-12-15）**：`Prm.world_astar_path(extra_obstacle_mask=None)`
  的 numba 编译 8 邻域 A*（`_world_astar_fast` / `_world_astar_fast_raw`）与原纯 Python 参考
  `_world_astar_python` 仍保留为通用工具与单测覆盖；**2026-12-16 起培训和投放/teacher 路径不再调用
  `world_astar_path`**（改走 `local_world_reference_path`），该加速不在训练热路径上。
  约束/代价保持一致：`free & ~padding`、clearance ≥ `clearance_m`、相邻格高度差 ≤
  `max_height_diff`、对角步要求两正交格可通行、start/goal 豁免、单位/√2 步长；只可能在等代价最优路
  上因 tie-break 选另一条同样合法等长路线。`_get_numba_world_astar` 在 `coverage` 尚未导入时临时
  屏蔽 AppLauncher 注入的旧 bundled `coverage` 以修复 numba import。单测覆盖：fast/reference 全路径
  约束与总长一致、返回抽稀路径端点、以及强制 numba 缺失时回退 Python（无 numba 环境跳过对比测试）。

- **critic 观测**：`apply_world_path_observations`（`path_aware.py`）把 critic 的 `target_path` /
  `target_path_local` 换成 `generated_path_world_reshaped` / `generated_path_local_world_reshaped`；
  active 回合读 `WorldPathTracker` 的无噪声路径，非 active 回退 nominal（actor 仍看 stale、带噪的
  nominal 局部路径）。
- **奖励参考**：`progress_along_path` / `path_deviation_penalty` / `heading_progress_to_path` 经
  `get_reward_path_*` 读世界路径；active 回合 `get_reward_relax_at_nearest=False`；
  `rejoin_bonus` 自 2026-12-22 起在 active 回合恢复发放（nominal tracker 只做诊断，world tracker
  的连续 progress 付绕行路线，R4 作为一次性完成信号；非 active 且 R1 settlement 已付时仍抑制）；
  `blocked_standstill_penalty` 仍按 nominal relax 生效。
- **每步更新**：`WorldPathTracker.update` 把本体投影到世界路径上，用 `SYNC_RATE=1.0 m/step`
  限速 `s_track`、`PAY_CAP=1.5` 封顶 `progress = clamp(s_track_new - s_reward, 0, PAY_CAP)`；
  因为世界路径全程可行，付款是连续的、没有 invalid/relax/settlement 分支。
- **2026-12-15 修复（已提交，`2a4ec16`；启动于 `83db57e` 的 phase4 进程当时跑的是修复前代码，只影响其历史日志）**：
  1. **reset 步双 `update` 清零 `progress`**：`_sample_and_place` 不再调用带状态的 `update`，改为
     `world_paths.refresh_frame(inv_pos, inv_rot)` 只刷新编码用的机体系变换；`update` 仍只在
     `_update_command` 每步调用一次。
  2. **付款纳入支付门 / CONT_TOL / S1b**：`update` 中 `payable = active & best_d <= gate_m &
     |s_glob - s_track_new| <= CONT_TOL`，`gate_m` 由 `path_cfg.gate_world_path_m` 传入（默认 0.8）；
     `GO2W_S1B_DISPLACEMENT_CAP` 开时对 `advance` 应用与 nominal 相同的比率封顶（reset 后第一步
     不封顶，重置标记 `_prev_pos_valid`）。`s_reward` 仍按 active 步棘轮、不欠账。
  3. **重试残留**：`_place_episode_blocker` 每次尝试先 `world_paths.reset(env_ids_tensor)`，
     不再只在 `_resample_command` 循环前 reset 一次。
  4. **投影参数与段长**：`t = sum((robot - a) · seg) / |seg|²`（此前误写成负号，会把投影钉在段起点）；
     段长改用 `|seg| + 1e-9`（旧实现用 `|seg| + EPS`=0.04 m 参与投影与弧长，`s_glob` 与
     由真实段长构建的 `cum` 不一致，短段上会把投影/付款虚增 ~15%）。
- 新增单测：`refresh_frame` 不吞掉本步 progress、gate/CONT_TOL、S1b 开/关、重试清除 world path
  （`tests/test_path_pipeline.py`；含 2026-12-15 相机与分桶测试共 151 条全过）。

---

## 5. 观测

policy 与 critic 两组都用 `concatenate_terms = True`，**顺序即拼接顺序**。

| # | term | 维度 | policy | critic | 噪声 |
|---|---|---:|---:|---:|---|
| 1 | `base_lin_vel` | 3 | ✓ | ✓ | U ±0.2（仅 policy） |
| 2 | `base_ang_vel` | 3 | ✓ | ✓ | U ±0.1 |
| 3 | `projected_gravity` | 3 | ✓ | ✓ | U ±0.1 |
| 4 | `last_action` | 3 | ✓ | ✓ | — |
| 5 | `target_position`（方向 xyz + log 距离） | 4 | **✗** | ✓ | —（critic 保留但无噪声；原 policy 侧的 Δtransform 噪声随该观测一并移除） |
| 6 | **`target_path`**（15 点全局） | **60** | ✓ | ✓ | Δtransform-path 0.1 rad / 0.5 m / p 0.1 |
| 7 | **`target_path_local`**（5 点局部 2 m，0.4–2.0 m，不含起点） | **20** | ✓ | ✓ | Δtransform-path 0.05 rad / 0.15 m / p 0.1 |
| 8 | `time_normalized` | 1 | — | ✓ | — |
| 9 | `height_scan_critic` | 3136 | — | ✓ | — |
| 10 | `depth_image` | 2560 | ✓ | ✓ | 深度噪声（仅 policy） |
| | **合计** | | **2652** | **5793** | |

局部路径同时承担两个职责：PathEncoder 输入（5 个 token）与图像 cross-attention 的 near
query（每个点一个 query token，见 §5.2 的宽度说明）。`include_start=False` 避开机器人在零距离
处的退化方向。

**2026-12-18：`target_position` 从 actor 观测中移除**（critic 保留）。actor 的 proprio 块从
16 维变为 **12 维**（`base_lin_vel/ang_vel/projected_gravity/last_action` 各 3）：路径为局部
跟随任务提供路线信息，而 `target_position` 是 A* 的终点——它此前同时进入 actor 的 goal query
（`far_attn`）与 SRU 输入（探针：path-aware 模型在 d_goal<1 m 时 goal query 的扰动可达
Δcmd 0.4–1.3，>2 m 时 ≤0.08）。移除后 actor 观测 2656→2652，SRU 输入 80→76；critic 不变。

> **`distance_to_path` 不再是观测**（v1.8 rev 9，2026-12-07）。它是机器人到折线的 3D 偏移，
> 实机上只和 map↔odom 对齐一样好（一次 frame 错位让它在刚锁存路径时报了 ~3 m 偏航），
> 所以从 policy 与 critic 两组里都删掉了。奖励与路径门控仍在内部计算它，
> `Metrics/robot_goal/distance_to_path` 仍会记录——删的只是那 1 维观测。

### 5.1 深度空洞回放（仅 Go2W v1.6）

policy 的 `depth_image` 在立体噪声之后、VAE 编码之前叠加**实机录到的零值 mask**
（`navigation/assets/data/depth_masks/hole_masks_64x40.npz`，5374 帧）。参数：

| 参数 | 值 |
|---|---|
| 激活概率 | `p_active = 0.7` |
| 来源 | stairs 0.6 / door 0.4 |
| 严重帧 | `p_severe = 0.0`（按录制分布出现，≥30 % 空洞约 1.6 %） |
| 时序 | 每 **5 个策略步**（= 1 s）在同一 session 内推进 1–3 帧 |
| 增强 | 每回合随机水平翻转 + ±2 px 平移 |
| critic | 用 `depth_image_prefect`，不注入；Play 关闭 |

门 session 录制于旧挂载（无俯角），建库时按世界仰角重投影到当前 16°（行 10–31 → 0–12）。
改后有效空洞率 12.5 %（实机 stairs 16.3 %）、2–16 行 19.1 %（实测 21.2 %）、22–38 行
6.2 %（实测 10.2 %）。相机姿态仍为 16° ± 5°、±0.1 m；**平视 0° 不在训练分布内**。

### 5.2 布局契约（最容易踩的坑）

`ActorCriticSRU` 是**按位置切片**的：

```
actor  = [proprio 12] [path 80] [image 2560]        # 2652
critic = [proprio 16] [path 80] [time 1] [height 3136] [image 2560]   # 5793
```

`GO2W_ACTOR_LOCAL_ONLY=1` 时 actor 的布局变成 `[proprio 12] [local path 24] [image 2560]`
（总数 2596），critic 不变（5793）。`ActorCriticSRU` 用 `path_length`（actor）与
`critic_path_length` 两个长度分别切片；PathEncoder 的 `max_len` 也随之不同（6 vs 20）。
actor 与 critic 的 proprio 现在**故意不等宽**（actor 无 `target_position`，critic 保留 16 维）；
`ActorCriticSRU` 在构造时按 `actor_proprioceptive_input_dim == critic_proprioceptive_input_dim`
自动判断 actor 是否保留 goal block（也可显式传 `actor_has_target_position`），不再要求两者相等。

actor proprio 索引（非 local-only 布局）：

```
0–2 base_lin_vel | 3–5 base_ang_vel | 6–8 projected_gravity | 9–11 last_action
12–71 target_path (15×4) | 72–91 target_path_local (5×4) | 92–2651 depth_image
```

`GO2W_ACTOR_LOCAL_ONLY=1` 时：`0–11 proprio | 12–35 local path (6×4) | 36–2595 depth_image`。

- `target_path_local` 必须紧跟 `target_path`（扩展 path 块，最后 5 个点 = 20 维）；
- 新观测项**不能**直接用 `group.__dict__[...] = ...` 追加——那会落到 `depth_image` 之后，
  静默破坏切片。用 `path_aware.insert_obs_terms(group, after=...)`；
- 任何维度变化都要同步 `rsl_rl_cfg.py` 的 `path_length`（= 80）、`local_path_points`（= 5）
  与 `image_input_dims` / `height_input_dims`，否则网络断言会报维度不一致。

> **query token 的宽度约束**（2026-12-18 更新）：所有图像 cross-attention 的 query token
> 共用 `info_proj`，宽度 = `attn_info_dim = near_info_prefix_dim + path_input_dim`（=16）。
> - actor 无 `target_position`（当前 path-aware 任务）：`near_info_prefix_dim = proprio 12`，
>   token = `[proprio 12 | 该局部点的 4 维]`；goal/state query 分支拿同一个 token 布局但后 4 槽
>   填零（`goal_pad_width = 4`），因此不再有任何目标点信息进入 query 或 SRU 输入；
> - actor 保留 goal block（旧 checkpoint / 15+5 布局 / Heading 任务，proprio 16）：
>   `near_info_prefix_dim = proprio - 4 = 12`，goal query = 完整 `proprio 16`，与历史行为逐位一致；
> - 宽度由 `attn_info_dim` 决定，**不再等于 actor_proprioceptive_input_dim**（后者现在 12）。
> - 4 个 exporter 里有独立实现，`test_v16_jit_exporter_reproduces_the_near_query` 与
>   `test_actor_obs_without_target_position_feeds_no_goal_info_to_query_or_sru` 钉住两边一致。

### 5.3 为什么没有“路径朝向”观测

v1.1 曾讨论加 2 维（1.5 m 处路径的 cos/sin），**被否决**：部署时单独给一个“1.5 m 处路径
角度”既不直观也不可靠，而路径点已经在机体系里，角度可以从相对坐标推出来。朝向信息只用
在一个纯训练期的奖励项里（§9.3）。

### 5.4 actor-local-only 观测（opt-in，2026-12-14）

`GO2W_ACTOR_LOCAL_ONLY=1` 时（默认关闭；只由 Go2W `PathAwareV1p6` 环境与
`Go2WNavMDPORunnerPathAwareV1p6Cfg` 读取，Play/View/eval 继承同一开关）：

| # | term | 维度 | policy | critic | 噪声 |
|---|---|---:|---:|---:|---|
| 1–4 | proprio（base_lin_vel/ang_vel/projected_gravity/last_action） | 12（policy）/ 12+4（critic，含 `target_position`） | ✓ | ✓ | 同 §5 |
| 5 | `target_position` | 4 | **✗** | ✓ | 仅 critic 保留 |
| 6 | `target_path`（15 点全局） | 60 | **✗** | ✓ | 仅 critic；无噪声 |
| 7 | `target_path_local` | 24（policy）/ 20（critic） | ✓ | ✓ | policy：6 点非均匀 `[0.4,0.8,1.2,2.0,3.0,4.5] m`，0.05 rad / 0.15 m / p 0.1；**critic：5 点 2 m，无噪声** |
| 8–10 | time / height / depth | — | — | ✓ / ✓ | 同 §5 |
| | **合计** | | **2596** | **5793** | |

- actor proprio 索引：`0–11` 本体状态（**无 target_position**）；`12–35` 6 个局部路径点；
  `36–2595` depth。critic 布局完全不变（5793，含 `target_position`）。
- actor 的 6 个局部点仍是图像 query 的 6 个 token（`local_path_points = 6`）。默认
  `near_query_points = 0` 时 6 个点全部进单个 near 组；`GO2W_NEAR_QUERY_POINTS=4` 时前 4 个点
  （0.4/0.8/1.2/2.0 m）进 near 组，后 2 个点（3.0/4.5 m）进独立的 far path-query 组
  （`NearFarPathGroupCrossAttentionFuseModule`，见 §7）。两种模式观测维度不变（2596）；
  `GO2W_PATH_CONTEXT_GATE=1` 则在 actor 内对 `img_feat` 与 `[sru_h|path_embed]` 施加来自这 6 个
  局部点的零初始化 FiLM 条件化（同样不改变观测维度，见 §7）；默认关闭；
- actor `PathEncoder.max_len = 6`，critic 仍为 20（`critic_path_length = 80`）；
- path dropout 的 fallback 锚点按 `local_path_distances_m` 构造（方向 +x，`log(1+d)`）
  （Go2W V1p6 已把 path dropout 置 0，见 §7）；
- 旧 checkpoint 不兼容（actor 路径切片 80→24、PathEncoder 20→6；且 2026-12-18 起 actor
  proprio 16→12 / SRU 输入 80→76）；`ActorCriticSRU.export_onnx` 的内部 JIT/ONNX exporter 从
  模块读取 `path_length`/`num_waypoints`/`local_path_points` 与 `actor_has_target_position`，
  无需额外分支。
  **部署侧已同步到 `sru-local` 的 `path-aware-deploy` 分支**（2026-12-23，commits `e02bb27` /
  `5e022c1`）：`path_obs.py` 已改为 actor-local-only 2596 契约（6 点 `[0.4,0.8,1.2,2.0,3.0,4.5] m`、
  无 `target_position`/全局路径、顶点保留 15/64 重采样、水平 xy 投影），ROS 节点去掉 goal/path
  观测并加入非倒车 `min_forward_velocity=0.0` clamp；`policy.onnx` 按 model_3500→model_4000
  （obs 2596，FiLM + near/far split4）重新导出。`sru-path-aware` 工作区内的
  `sru-pathaware-deploy/export/` 与测试副本仍保留旧 2656 布局，部署以 `sru-local` 分支为准。
- `GO2W_WORLD_PATH=1`（默认关闭）时 **critic** 的 `target_path` / `target_path_local` 改读
  投放时生成的局部绕行 H_world 参考路径（`WorldPathTracker`，无噪声；非 active 回合回退 nominal）；actor 不变。
- 依据：离线探针（`docs/reports/go2w_sru_architecture_diagnosis_2026-12-14.md`）显示 actor 的
  全局路径注意力只有 0.5–31 % 且无行为收益，而 32 维 `path_embed` 旁路占首层输入 67 %。

---

## 6. 动作

链路（`navigation_se2_actions.py::process_actions`）：

```
原始动作 a (3) → tanh(a)
              → [Go2W v1.6 默认 forward-only：vx := max(tanh(a_vx), 0)，vx 的 policy_bias 置 0]
              → + |v_base|·policy_bias → × policy_scaling
              → [min_forward_velocity 下限截断：Go2W v1.6 默认 vx ≥ 0.0]
              → 一阶低通 v ← α·v_prev + (1−α)·cmd，α ~ U(0.1, 0.6) 每 env 每维
              → (vx, vy, ω) 速度指令
              → 冻结低层策略（50 Hz）→ 关节位置（腿）+ 关节速度（轮）
```

`policy_bias` 与 `policy_scaling` 在每回合 reset 时由 `randomize_action_scale` 重采样：scaling 再乘
x U(0.8,1.2) / y U(0.6,1.0) / θ U(0.8,1.2)，bias ∈ ±0.1 / ±0.2 / ±0.1（乘以当前速度模后加到动作上）。
下表的 `[1.5, 1.0, 1.0]` 是重采样前的名义上限，单个 env 的实际上限会被 scaling 缩放。

| | 腿动作 scale | 轮动作 scale | 速度上限 `policy_scaling` |
|---|---:|---:|---|
| B2W | 0.5 | 5.0 | `[1.5, 1.0, 1.0]` |
| Go2W v1.6 | 1.0（适配层内部再缩放） | 1.0（同上） | `[1.5, 1.0, 1.0]`，`GO2W_MAX_SPEED` 可覆盖 vx |

Go2W v1.7 曾把 vx 上限降到 1.0（rl_sar 只在 ±1.0 上训练），v1.8 实测否定该推理：同一
checkpoint 在 1.0 / 1.5 下完成率塌陷完全相同，而限速唯一确凿改变的是**停车位置**——
“任意时刻进过 0.5 m 圈”从 0.650（1.5）掉到 0.170（1.0），部署要求贴点停车，所以恢复 1.5。
B2W 一直是 `[1.5, 1.0, 1.0]`。

**低层执行力（冻结，不属于本仓库训练目标）**：

| | 策略 | 执行器 / 站姿 |
|---|---|---|
| B2W | `policy_b2w_new_2.pt` | 由该 checkpoint 自带 |
| Go2W v1.6 | `policy_go2w_rlsar.pt`（rl_sar robot_lab + Isaac↔rl_sar 适配层，57 维 MLP 512-256-128） | **Kp 20 / Kd 0.5**；前 0.5 / 后 0.8 / −1.5；base **0.38 m** |

换成 rl_sar 后，低层在 0.15 / 0.20 m 台阶上都能爬完 10 级（手动遥操实测），DreamWaQ 在
同一座楼梯前不动；DreamWaQ 旧契约是 Kp 50 / Kd 1.0、0.67 / −1.30、0.40 m。

两点注意：

1. 低通是**每维独立**、α 每回合重采样（U(0.1, 0.6)，等效时间常数约 0.09–0.39 s）。它把
   大半个动作噪声平均掉了，但也意味着**指令本身有滞后**——想“停住”必须先一步给零，
   这在 §9.4 的终端设计里很关键。
2. 低层是冻结的，能爬 §3.1 的楼梯、能原地转身。所以策略层不该出现“转不动”这种行为——
   出现就是奖励或观测的问题。

`use_raw_actions = True` 跳过 `scale * a + offset`；`policy_distr_type = "gaussian"`，动作是
**高斯采样再 squash**，不是 Beta。

**禁止倒车（2026-12-21，Go2W V1p6 默认）**：动作项新增 `nonnegative_vx` 与 `min_forward_velocity`。
Go2W PathAwareV1p6（含 Play/View）在 `__post_init__` 中默认 `nonnegative_vx=True`、
`min_forward_velocity=0.0`：先对 `tanh(a)` 的 `vx` 做 `max(·, 0)`，并把 vx 的 `policy_bias` 置 0，
再乘 `policy_scaling`（名义 `v_max=1.5`，每回合随机 scaling 0.8–1.2），所以名义上
`vx = v_max * max(tanh(a_vx), 0)`；负 raw 动作对应精确 0 前进速度（整个负半轴都是“停”，
不用 sigmoid 那样逼近 0），`vy/ω` 不受影响。低通前后仍保留 `min_forward_velocity` 下限截断并
同步截断 `_prev_filtered_velocity_commands[:,0]` 作为安全兜底。`GO2W_MIN_FORWARD_VELOCITY=-1.5`
同时关闭 `nonnegative_vx` 并恢复原来的可倒车动作空间用于 A/B。`last_action` 观测仍是 tanh 前的
raw 动作（见 §5）。原因：V1p6 使用 B2W 奖励表，`backward_movement_penalty` 权重为 `-0.0`（Go2W
旧奖励配置里的 `-1.0` 未进入 v1.6），近期 phase4/PPO/MDPO checkpoint 在阻塞/楼梯失败时学会了
倒车避让或倒车刹车（历史 eval JSON 的 `reverse_frac`（`vx_b < -0.1 m/s` 步占比）均值：r3
3.6%–5.4%，phase4/PPO/MDPO 8%–35%，stairs deploy 档 30%–35%），而 r3 的失败行为只是停下。
奖励项 `backward_movement_penalty` 仍为权重 0，不参与该约束；部署侧需同步 `max(tanh(raw_vx),0)`
映射和 vx bias 处理。

**动作状态每回合 reset（2026-12-18）**：`PerceptiveNavigationSE2Action.reset(env_ids)` 由
`ActionManager.reset` 调用，清零被 reset env 的 raw/processed 导航动作、低通滤波状态
`_prev_filtered_velocity_commands`、以及低层策略上一拍的 `_low_level_{position,velocity}_actions`
与其 prev 缓冲（此前 `reset_low_pass_filter` 从未被调用，缓冲跨回合残留）。环境 step 的
40 个物理步是低层 decimation=4 的整数倍，每步首个物理子步都会重算低层输出。

---

## 7. 网络

`ActorCriticSRU`（`actor_critic_sru.py`），每套策略各一份，MDPO 有两套。

```
                        ┌── depth (64,5,8) ──► NearFarCrossAttentionFuseModule  [actor]
proprio (actor 12) ─────┤                        far: 2 头, query = MLP([proprio12, 0×4])（无目标点；旧布局为 proprio16）
local path (6×4) ───────┤                        near: 2 头, query = MLP([proprio12, wp])
                        ├── height (64,7,7) ─► CrossAttentionFuseModule(64→64, heads=4, info=critic proprio16)  [critic]
                        └── 融合后: actor 12+64=76 / critic 16+64+64=144
                                       │
                                  MemorySRU (LSTM-SRU, hidden 512, 1 层)      ← 时序记忆
                                       │ 512
path (80 = 20 点 × 4) ──► PathEncoder(d_model=32, heads=4, max_len=20) ──► 32 dims
                                       │
              actor : [512 | 32]        = 544 → LinearDropout → MLP [512, 256, 128] → 3
   （actor proprio 无 target_position：2026-12-18 起 actor proprio=12，SRU 输入=76）
              critic: [512 | 32 | 8]    = 552 → LinearDropout → MLP [512, 256, 128] → 1
                                                              （8 = time 的嵌入）
```

- **图像 near/far 头组**（v1.6）：旧 4 头 `cross_attn` 拆成两个 2 头子层。far 组（goal/state
  query）在有 `target_position` 的旧布局里用完整 proprio 16（含目标方向与 log 距离）作 query；
  当前 path-aware actor 观测已删掉 `target_position`，该组改喂 `[proprio 12 | 0×4]` 的
  状态-only token（宽 16，与 near token 同槽位，后 4 槽为零）。near 组用本地路径点作 query
  token（槽位对齐 `[proprio12 | wp 方向 xyz | wp raw log(1+d)]`），两组输出相加。
  参数是旧权重的切片，`near_pool` 初始化为 mean；**从头训练不需要手术**，`surgery_v1p6.py`
  只在续训旧 checkpoint 时可选。宽度约束见 §5.2。
- **sru-local 暖启动移植**（2026-12-18，`scripts/surgery_srulocal_path.py`）：把部署版
  sru-local ONNX（`~sru-local/.../deployment_policies/nav_policy.onnx`，16 proprio + depth，单 4 头
  `CrossAttentionFuseModule`，无 path）转成当前 local-only actor（`near_far_attention=False`，
  单 query，actor 2596 维）。因为 actor 观测已删除 `target_position`（4 维），移植时把旧 query/SRU
  对 `target_position` 的线性依赖折叠成常量伪目标 `t = [dir_xyz, log(1+d)]`（默认正前方 25 m）：
  `info_proj.0.bias += W[:,12:16] @ t`，SRU `linear_all`/`transform_gate` 丢掉最后 4 列并
  `bias += W[:,76:80] @ t`；Actor MLP 首层 512→544，32 列 `path_embed` 零初始化；PathEncoder
  与 critic 从 r3 `model_3998` 拷贝（pe 截成 6 行）。验证：在伪目标下与 sru-local 前向 logits
  最大差 ~1e-6。搭配 `GO2W_SRULOCAL_FINETUNE=1`（强制单 query、lr 2e-4→2e-5、`log_std` 固定
  σ=0.33）与 `GO2W_FREEZE_ACTOR_MODULES=attn_image_net,memory_a` 可在低风险下微调。
- **路径 query 近/远分组**（2026-12-17，opt-in `GO2W_NEAR_QUERY_POINTS=n`）：
  `NearFarPathGroupCrossAttentionFuseModule` 在保留 goal query（`far_attn`）之外，把本地路径
  点拆成 near 组（前 `n` 个点，`near_attn` + `near_pool`）和 far 组（剩余点，
  `far_path_attn` + `far_path_pool`），三组输出相加。动机：离线探针对 `model_4000` 显示 2 m 附近
  的深度/attention 可区分楼梯与障碍，而 3–4.5 m 处二者融合特征 cosine 0.93–0.99；原实现把
  4.5 m token 与 2 m token 混在同一个 `near_pool`（4.5 m 贡献 16–23%）。Go2W 用 `n=4`
  （near=0.4–2.0 m，far=3.0/4.5 m）；默认 `0` 保持旧布局和旧 checkpoint 兼容。
  `scripts/surgery_path_query_split.py` 可把旧的 6-token 权重严格转换成新结构（初值下输出与旧
  网络逐元素一致：`far_path_attn` 复制旧 `near_attn`，旧 `out_proj.bias` 只留在 near 组，
  `near_pool` 列按 token 分给两组 pool）；optimizer state 丢弃。4 个 exporter 同步支持
  `near_query_points`。见 §5.4、§11、§14。
- **path-context FiLM 门控**（2026-12-17，opt-in `GO2W_PATH_CONTEXT_GATE=1` / `path_context_gate`）：
  用原始 local path 几何（`local_path_points * path_input_dim` 维）经两个零初始化
  `PathContextFiLM` 小 MLP 分别调制 cross-attention 融合后的 `img_feat`（64 维）和 actor MLP
  前的 `[sru_h | path_embed]`（544 维）：`h = h * (1 + tanh(gamma(ctx))) + beta(ctx)`。
  动机：离线探针显示 PathEncoder 编码了 path z（`path_embed` 变化 10–18%）但策略几乎不把
  楼梯高度转化为速度决策（r3 path z 对 vx 贡献 ≤0.03 m/s，model_4000 最多 0.17% 级），而
  depth 视觉又难区分楼梯与障碍；FiLM 给 path 几何直接调制视觉/决策的通路。末层零初始化使
  开启时与未开启网络在初始化逐位一致；不改变观测维度（仍 2596），旧 checkpoint 不兼容仅
  因新增 FiLM 参数（关闭时无新增参数）。4 个 JIT/ONNX exporter 同步支持。见 §5.4、§11、§14。
- **路径 dropout**（训练期、actor-only、episode 级）：在算法层把 policy 观测的全局
  路径与局部路径遮掉；局部路径换成前向固定锚点（方向 (1,0,0)、0.4–2.0 m，local-only 布局下为
  `local_path_distances_m` 的 0.4–4.5 m），本体块（12 维）保持不变。被 mask 的观测就是存进
  rollout 的观测，所以 PPO 重算无需额外的 mask 状态。**B2W** 保留 p=0.2；**Go2W PathAwareV2**
  把概率置 0 并保持单 query 模块；**Go2W v1.6 自 2026-12-15 起把概率置 0**（此前继承 B2W
  的 0.2）：dropout 回合整局看不到真实路径而奖励仍按真实路径支付，策略只学到了“没路径→站住”
  （`--ablate_path zero` 的 SR 0.005 / freeze 0.97），并让约 20% 训练回合超时，形成
  `time_out≈0.17–0.19` 的日志伪影地板；local-only 下这 6 个局部点还是 actor 全部路径输入，
  更无保留价值（eval/Play 从不施加 dropout）。若以后要做无路径/路径失效鲁棒性，需先改
  dropout 回合的奖励语义再开启。
- 路径用自注意力编码器，输出 32 维隐向量，**旁路 RNN** 直接接到 MLP 输入端（路径不需要记忆，
  它是当前帧的静态地图）；RNN 只吃视觉 + 本体，所以记忆里存的是“我在哪、我在干什么”，不是地图。
  `GO2W_ACTOR_LOCAL_ONLY=1` 时 actor 的 PathEncoder 只有 6 个 token（24 维局部路径），critic 仍为
  20 个 token（80 维），两者通过 `path_length` / `critic_path_length` 分别切片。
- `dropout = 0.2`，掩码在时序上保持一致（`SimpleConsistentDropout`）。
- 动作噪声是可学习的 `log_std`（不是状态相关），`init_noise_std = 1.0`，`log_std_min = −2.5`，
  上界由 §8.3 的日程移动。
- **目标圈内噪声抑制（v1.8-rev16，rev20 起默认关闭）**：`GO2W_GOAL_NOISE_RADIUS` / `_RAMP` /
  `_MIN`（默认 `0` / `1.5` / `0.05`；设 `_RADIUS=0.8` 开启）在 `act()` 里按观测中的**目标 log
  距离**缩放 exploration std（**2026-12-18 起 actor 观测无 target_position，该特征自动禁用、
  `_goal_noise_scale` 返回 None**）：半径内 ×`_MIN`，`_RAMP` 外 ×1，中间线性；`act_inference` 完全不改。
  缩放是观测的确定性函数，rollout 与 PPO 更新重建同一分布，log-prob 比值一致。动机：dwell
  要求 3 步 < 0.25 m/s，而训练噪声约 0.55 m/s/步（std 0.37 × 1.5 m/s），连续慢速几乎采不到，
  策略会学出周期均值来对冲；到点抑制噪声让"停住"可学。A/B（500 轮，同起点同 seed，见
  `docs/reports/go2w_goalnoise_500_2026-12-10.md`）：`in_goal_at_timeout` 31.5→1.4、stairs200
  SR 0.45→0.55（摔倒局 89→61）、mixed200 持平、doors200 0.975→0.990；代价是近目标样本的 PPO
  ratio 更易被 clip（稳态 KL ≈0.28 vs 0.21，学习率按迭代调度不受影响）。

  **rev20 改为默认关闭**：那次 A/B 是**从 r3 续训**，r3 已经有 0.17 m/s 的停车余量，抑制只是
  把它保留住。从零训练时抑制拿掉了"带噪声也必须停稳"的压力：2026-12-11 的从零 run 在确定性
  eval 里到得了目标（非楼梯失败局 `min_dist` 中位 0.07–2.1 m）但停在 0.21–0.22 m/s，离 0.25
  的门只有 0.03–0.04 余量，3 步连续条件反复失败——mixed200 出现 **17 局到点超时**（r3 为 0），
  in-goal 体速 p50 0.21–0.22 vs r3 0.17。训练侧 `in_goal_at_timeout` 看不出来（两者 3000 轮都
  是 ~12%），因为它读的是带采样噪声的 rollout。需要时用 `GO2W_GOAL_NOISE_RADIUS=0.8` 显式开启
  （续训实验）。

参数规模（当前 local-only split4、12 维 actor proprio 实测）：每套 **3.78 M**（3,778,807），MDPO 两套共约 **7.56 M**（旧的 16 维 proprio 布局为 3.77 M）。开启 `GO2W_PATH_CONTEXT_GATE=1` 后为 **3.86 M**（3,861,047，+82,240 个 FiLM 参数）。
其中 LSTM-SRU 约 2.68 M、MLP（两个首层投影 + actor/critic 输出头）约 0.89 M、跨注意力约 0.18 M、
路径编码器约 0.026 M。

---

## 8. 算法

### 8.0 算法选择（2026-12-18 起：优先 PPO）

**今后 Go2W path-aware 新训练优先使用 PPO**（`Isaac-Nav-PPO-Go2W-PathAware-V1p6-v0`，
`Go2WNavPPORunnerPathAwareV1p6Cfg`，以及对应的 `*-Play-v0` / `*-Play-View-v0`）。MDPO 保留用于
兼容旧 run/checkpoint 或明确标注的对照实验，不再作为默认训练方式。

依据：SRU 原作加 DML/MDPO 的正则是为了"逼"网络学习较慢的长时程空间记忆（论文 Table 4：SRU 加
DML 78.9% vs 不加 63.5%）；当前任务的全局路线由外部规划并以 path token 提供，策略只做局部路径
跟随 + 短时程障碍避让，不需要该正则。MDPO 的结构性代价反而更直接：两个独立 critic 各只看一半
env 的 rollout（每个 mini-batch 样本减半）、actor 的 KL 互蒸馏梯度绕过 critic 且会把退化的策略
一起拖住、checkpoint 只保存 `actor_critic_1`、日志指标混合两套策略。

`Go2WNavPPORunnerPathAwareV1p6Cfg` 继承 `Go2WNavMDPORunnerPathAwareV1p6Cfg` 的全部 v1.6 环境/
观测开关（local-only 6 点路径、near/far 分组、`GO2W_PATH_CONTEXT_GATE`、`GO2W_NEAR_FAR_ATTENTION`、
`GO2W_SRULOCAL_FINETUNE`、`GO2W_FREEZE_ACTOR_MODULES`、path dropout 0、seed 60、6000 it），只把算法
换成单 `ActorCriticSRU` 吃全部 env：

| 参数 | PPO v1.6 值 | 说明 |
|---|---:|---|
| `value_loss_coef` / `clip_param` / `value_clip_param` | 0.02 / 0.2 / **5.0** | 与 v1.6 MDPO 相同的 critic 自由度 |
| `gamma` / `lam` / `max_grad_norm` | 0.999 / 0.95 / 1.0 | |
| `learning_rate` / `schedule` | **2.5e-4 → 2.5e-5**，**cosine**（`min_learning_rate` 2.5e-5） | 2026-12-21：PPO 接入与 MDPO 同语义的按迭代日程；首轮 no-reverse PPO 用 1e-3 在 iter 500 后漂移退化，3e-4 在 12-21 运行中仍有 iter 140–200 的全局保守坍塌。2026-12-22 降至 2.5e-4 并提前噪声退火。原 `adaptive`（desired_kl 0.01）在 ~iter 3000 触到硬编码 1e-5 下限并冻结 |
| `entropy_coef` | 0.001 → **0**（cosine，hold 400 / span 2600，约 3000 归零） | 2026-12-21：从固定 0.001 改为与 B2W/MDPO v1.6 相同的退火日程 |
| `target_kl` | **0.03** | 2026-12-22：每个 mini-batch 用 `E[ratio−1−log(ratio)]` 近似 KL；超过 0.03 时提前结束该 iteration 剩余 epoch/mini-batch，并把平均 KL、clip fraction、实际更新 batch 数写入 `Loss/{kl_divergence,clip_fraction,ppo_update_count}`。针对两次 run 都在 iter 130–190 出现的全局坍塌；0 表示关闭 |
| `policy.log_std_max` | −0.6（σ 0.55）保持到 **100** → −0.7（σ 0.50）@**1800** → −1.0（σ 0.37）@**3200** → **−1.386（σ 0.25）@4000–5500** | 2026-12-22：3e-4 运行在 σ=0.67 固定、value loss 飙升的 iter 140–200 坍塌进 timeout 盆地，恢复后 blocker 只剩 ~0.10；因此降低初值并把退火提前。`GO2W_NOISE_STD_FLOOR`/`GO2W_SRULOCAL_FINETUNE` 可覆盖 |
| `reward_shifting_value` | 0.0 | runner 的 +0.05 平移只在 MDPO 生效 |
| `GO2W_SRULOCAL_FINETUNE=1` | `schedule="fixed"`，LR 2e-4，σ 0.33 | 防止 adaptive LR 把暖启动微调 LR 抬回 1e-3 |

### 8.1 MDPO（Meta Distilled Policy Optimization）

`mdpo.py`。**两套完全独立的 ActorCriticSRU**，各自吃一半环境，互相蒸馏：

```
loss_i = PPO_loss_i + distill_coef · KL(π_i || π_j)
```

- `distill_coef = 0.02`（默认值，B2W 配置未覆盖）；
- **优化器**：默认 `use_muon=True`，隐藏层权重走 Muon（`SingleDeviceMuonWithAuxAdam`），
  偏置/最后一层/1 维参数走 AdamW；Muon 不可用时自动退回 Adam。学习率日程对两组都生效；
  2026-12-18 起 `_separate_parameters` / Adam fallback（MDPO 与 PPO 同样）跳过
  `requires_grad=False` 的参数，供 `GO2W_FREEZE_ACTOR_MODULES` 冻结模块微调使用；
- 两套策略的 rollout 各自存 `RolloutStorage`，mini-batch 生成器按序列配对；
- 训练完用 `policy_idx` 选一套做部署/评测。两套之间**不共享参数**，谁更强要自己挑
  （`eval_policy.py --policy_idx`）。

### 8.2 PPO 细节

下表是 **Go2W v1.6 PPO**（`Go2WNavPPORunnerPathAwareV1p6Cfg`，2026-12-21 稳定化后）的值：

| 参数 | 值 | 说明 |
|---|---:|---|
| `num_steps_per_env` | 16 | 每 env 16 步（1046 envs × 16 ≈ 1.67 万样本/迭代） |
| `num_learning_epochs` | 5 | |
| `num_mini_batches` | 4 | 每 epoch 4 个小批（单策略 PPO 全量 env；MDPO 才是两套策略各半） |
| `clip_param` | 0.2 | 策略比率裁剪 |
| `value_clip_param` | **5.0** | v1.3 放开；0.2 时 critic 每迭代最多动 0.2（§12-1） |
| `gamma` | 0.999 | 450 步后衰减到约 0.64 |
| `lam` | 0.95 | GAE |
| `value_loss_coef` | 0.02 | |
| `learning_rate` | **2.5e-4 → 2.5e-5**，cosine（Go2W v1.6 PPO；MDPO 仍 1e-3 → 1e-4） | 下限不是 0；1e-3 Adam PPO 在 no-reverse 首轮已证实漂移；3e-4 仍在 iter 140–200 出现保守坍塌，2026-12-22 再降并提前噪声退火 |
| `max_grad_norm` | 1.0 | |
| `desired_kl` | 0.01 | **不生效**：PPO/MDPO 的 cosine 日程不走 adaptive LR |
| `target_kl` | **0.03**（Go2W v1.6 PPO） | 仅 PPO：mini-batch `approx_kl = mean(ratio−1−log(ratio))` 超阈值即提前结束 update；同时记录 clip fraction / 实际 batch 数；MDPO 不读取 |
| `reward_shifting_value` | 0.0（Go2W v1.6 PPO） | 见 §8.4；B2W PPO 与 MDPO 仍为 0.05 |

> **B2W PPO runner（`Isaac-Nav-PPO-B2W-v0` → `B2WNavPPORunnerCfg`）尚未同步上述稳定化**：
> 仍是 `value_clip_param=0.2`、`gamma=0.995`、`learning_rate=1e-3 / schedule="adaptive"`、
> `entropy_coef=0.00375`（无熵退火）、`log_std_max=0.1`、`reward_shifting_value=0.05`、
> `path_dropout_prob=0.2`。代码注释把它标为消融臂；跑 B2W PPO 前需先对齐这些超参（§12-1 的
> `value_clip_param=5.0` 修复目前只覆盖 MDPO 与 Go2W v1.6 PPO）。

### 8.3 训练日程（`mdpo.update()` 与 `ppo.update()` 都按 iteration 推进）

| 日程 | 起点 | 中点 | 终点 | 作用 |
|---|---|---|---|---|
| 学习率 | 1e-3 @0 | — | 1e-4 @ `start_iter + max_iterations`（从零跑：B2W 4000、Go2W v1.6 6000） | 余弦 |
| 熵系数 | 0.001 保持到 **400** | — | 0 @3000 | 余弦，span 2600 |
| `log_std` 上界 | **−0.4** 保持到 **300** | −0.6 @2200 | −1.0 @3600 | 余弦；σ 0.67 → 0.55 → 0.37 |
| `log_std` 续训尾段 | −1.0 保持到 **4000** | — | −1.386（σ 0.25）@**5500** | 4000→6000 续训启用；之后保持 |

上表是 MDPO runner（B2W 与 Go2W v1.6）的日程。**PPO runner（Go2W v1.6，2026-12-22 稳定化后）**
使用同一套实现与语义，但采用更保守的 LR/noise 日程：LR 2.5e-4→2.5e-5 cosine
（`min_learning_rate=2.5e-5`）；熵 0.001→0（hold 400 / span 2600）；`log_std` 上界 −0.6（σ 0.55）
保持到 100 → −0.7 @1800 → −1.0 @3200 → −1.386（σ 0.25）@4000–5500 尾段；并启用
`target_kl=0.03` 早停与 KL/clip 日志。12-21 的 3e-4/σ0.67 配方在 iter 140–200 发生全局坍塌；
12-22 的 2.5e-4/σ0.55 + detour0.8/att3 配方仍在 ~iter 135–190 重复第一次坍塌（证明单纯降低
LR/σ 不足以阻止），并在 450–530 出现第二次坍塌（base_contact 0.46、d_path 0.6、timeout 0.33）；
之后改为“先只加 KL 早停、detour/att3/大尺寸池退回旧值”的单变量基线重训。

`log_std` 是**硬夹取**（不是投影），所以下移上界会强制优化器继续压低 σ，而不是贴在新墙上不动。

- **v1.6 sigma 修正**：初始上界从 +0.1（σ 1.105）降到 −0.4（σ 0.67），anneal start 从 600
  提前到 300。从零训练时熵奖励会把 σ 推向旧上界：σ 在 650 轮达到 0.93，success 从 σ≈0.60
  时的 0.436 跌到 0.15。压低并提前移动墙后，σ 保持在峰值附近的 0.55–0.67。
- **v1.6 续训尾段**：4000→6000 续训新增 `log_std_tail_start/end/max`，主日程 0→3600 不变。
- **Go2W runner 差异**：`PathAwareV2` 把上界覆盖回 +0.1、anneal start 600、关闭尾段，并关闭
  near/far 与路径 dropout；**`PathAwareV1p6` 继承 B2W 的其余全部**（near/far、5 点局部路径、
  sigma 修正、尾段、seed 60），**唯一路径 dropout 置 0**（B2W 仍为 0.2，见 §7）。
- **v1.8 低噪声臂**：`GO2W_NOISE_STD_FLOOR=<σ>` 把 `log_std_max_final` 与 `log_std_tail_max`
  设为 `ln σ` 并关闭尾段，从当前 iteration 起把噪声墙压到该 σ（采样前硬夹取，续训第一步生效）。
  不设时与 v1.6 逐字相同。

### 8.4 奖励平移

`reward_shifting_value = 0.05`：MDPO runner 在算 GAE 前给每一步奖励 `+0.05`，写日志时再减
回去。作用是让价值函数别在 0 附近打转，对策略没有影响（常数偏移）。

---

## 9. 奖励设计

### 9.1 完整表

所有项都被 `RewardManager` 乘 `dt = 0.2`；`weight == 0.0` 的项**不会被求值**。B2W 与
Go2W v1.6 使用同一张表。下表中标注 `/米`、`/弧度` 的项在函数内部已经除以 `dt`，权重就是
每米/每弧度的收入；其余项由 manager 再乘 `dt`。`time_out` / `episode_termination` 的
−250 是权重，实际一次性 −50。

| term | 权重 | 语义 | 作用 | 失败模式（历史） |
|---|---:|---|---|---|
| `progress_along_path` | **1.2** | 1.2 / 米（已付的米） | **主信号**：沿路径前进 | 支付门太松 → 抄近道 |
| `progress`（直连） | 0.15 | 0.15 / 米 | 直接朝目标的位移 | v1 里它压过路径项 22:1 → 无视路径 |
| `heading_progress_to_path` | **1.0** | 1.0 / 弧度 | 转向路径切线的势函数 | 势函数不封闭 → 15.4/回合 |
| `goal_dwell_progress` | **1.0** | 25 按 `required_steps_at_goal` 逐步付 | 终端：刹车并停稳 | 一次性 +25 = 赌局 |
| `velocity_at_goal` | **−1.0** | −1.0 ×（0.8 m 内线速度 + 0.5×abs(ωz)），每步再 ×dt | 别高速掠过目标 | −0.2 太弱，策略用倒车当刹车（v1p3） |
| `standstill_penalty` | **−0.5** | −0.5 × 激活步，每步再 ×dt | 别冻住不动 | 撞 −50 立刻、超时在 450 步后 → 停住更划算；瞬时速度判据一次没触发 |
| `path_deviation_penalty` | −0.15 | −0.15 × 超出 0.5 m 的**水平**距离米数（cap 2.0），每步再 ×dt；relax 段乘 (1−relax)=0 | 走廊护栏（2026-12-18 从 1.5 m 收紧；绕行交给 relax 豁免 + detour 奖励，宽松死区只让常驻侧偏免费） | 旧 1.5 m 死区对 0.3–0.6 m 常驻侧偏完全免罚 |
| `reach_goal` | **0** | 0 | （已废弃） | 目标旅馆：34.2/回合 |
| `reach_goal_xy_soft` / `_tight` | **0** | 0 | （已废弃） | 同上 |
| `action_rate_l1` | −0.02 | 每步再 ×dt | 动作平滑 | |
| `lateral_movement` | −0.02 | 每步再 ×dt | 抑制横移 | |
| `rot_movement` | −1e−5 | 每步再 ×dt | 抑制无效旋转 | |
| `joint_acc_l2_joint` | −1e−7 | 每步再 ×dt | 关节加速度 | |
| `time_out_penalty` | **−250** | 权重 × dt = **−50 / 次** | 90 s 超时 | 权重 −50 实际只付 −10（dt 陷阱） |
| `episode_termination` | **−250** | 权重 × dt = **−50 / 次** | 撞墙 / 侧翻 | 只付 −10，比超时便宜 5 倍 |

R1–R3 的统一开关是 `GO2W_DETOUR_REWARD`，默认关闭。关闭时 R1/R2 直接分派到 legacy 实现，
R3 的 `blocked_standstill_penalty` 权重为 0，`progress`/`lateral_movement` 走旧输出；开启后：

| term | 启用后语义 |
|---|---|
| `progress_along_path` | 最近段 invalid 不实时付款；绕行 jump 后按真实位移结算 |
| `heading_progress_to_path` | `relax_at_nearest=True` 时 `delta=0`，参照量跟随当前 `q` |
| `blocked_standstill_penalty` | 权重 −1.5，仅 `standstill_active × relax` |
| `lateral_movement` | 权重仍 −0.02，但 relax 区乘 `(1-relax)`，横移免罚 |
| `progress`（直连） | 权重仍 0.15，但 relax 区乘 `(1-relax)` |
| `rejoin_bonus`（R4） | 配置权重 1.0，但仅 `GO2W_DETOUR_REWARD=1` 时生效（否则函数返回 0）；**2026-12-22 起 world-path active 回合也发放**（作为绕过 blocker 的一次性完成信号；连续 progress 付绕行路线），**仅非 active 回合在 R1 `jump_over_invalid` settlement 已支付（`get_last_settlement_diagnostics()` 的 `jump_paid > 0`）时抑制**，避免重复结算；成功汇入后一次性 **+0.5/回合**（函数返回 `bonus/dt`，manager 再乘 dt）。触发条件：最近段 `nearest_passable` 由 False→True、blocked 持续 ≥2 步、且 `s_track` 已越过进入 blocked 时的弧长 +0.1 m；每回合最多一次，防振荡刷分 |

**`GO2W_WORLD_PATH=1`（2026-12-14，changes 2/3，默认关闭）**：prop 回合以及 case B invalid/noisy 回合
在投放/重置时由 `Prm.local_world_reference_path(s)` 在 nominal 的 2 m tube 内生成局部绕行并记入
`WorldPathTracker`（2026-12-16 起取代早期的全程 H_world A*，见 §4.8；分支
`exp/go2w-caseb-detour-reward` 已合并提交）。开启后：

- **critic** 的 `target_path` / `target_path_local` 改读该世界路径（无噪声；无 prop 回合回退到
  nominal，形状与维度不变，actor 完全不变——它仍看 stale、带噪的本地路段，保持部署契约）；
  case-A blocker 两侧都可通时，tracker 同时保存左右两条局部绕行，按机器人接近的一侧选择并锁定，
  critic 观测与 `progress_along_path` / `path_deviation_penalty` / `heading_progress_to_path` /
  `detour_path_progress` 自动跟随所选侧（单侧可通时仍只有一条）；active 回合 `rejoin_bonus`
  按 nominal invalid→valid 事件照常发放（2026-12-22 修复；非 active 回合若本步 R1
  `jump_paid_m > 0`，R4 仍返回 0）；
- `progress_along_path`、`path_deviation_penalty`、`heading_progress_to_path` 改以世界路径为参考
  （设计为连续付款：世界路径全段可行，所以没有 invalid/relax/settlement，
  `get_reward_relax_at_nearest` 对 active 回合返回 False；当前实现问题见下方注意）；
- `rejoin_bonus` 在 active 回合不再置 0（2026-12-22）：连续 progress 付路线米数、R4 是一次性
  完成信号，避免成功绕完后没有“通过障碍”的事件信用；非 active 回合的 R1 settlement 去重保留。
  `blocked_standstill_penalty` 仍按 nominal relax 生效（站在障碍区附近仍要罚）；
- `MultiPath` 的 nominal 路径、R1 诊断、`Metrics/robot_goal/*` 仍照旧计算，只用于观测/日志。
- **注意（历史，2026-12-15）**：world-path 付款的 gate / CONT_TOL / S1b 与 reset 步 `progress`
  清零问题已修复并提交（§4.8，`2a4ec16`）；在修复前启动的 phase4 训练进程（`83db57e`）日志里，
  active 回合的 `progress_along_path` 仍会接近 0，分析那段旧日志时要注意。

`standstill_penalty` 的判据是**命令项上的 2 s 窗口**：净位移 < 0.25 m 且净偏航 < 0.3 rad
（即 0.125 m/s / 0.15 rad/s），且不在目标圈内。奖励项只读 `standstill_active`。

Phase 0 绕障诊断（2026-12-11）只增加观测量，不参与奖励：
`Metrics/robot_goal/{paid_m_valid,paid_m_invalid,invalid_payment_share,blocked_step_frac,
blocked_standstill_frac,detour_distance,rejoin,path_through_blocker_frac,
jump_over_invalid_frac,jump_paid_m,unpaid_disp_m}` 分别记录最近段
valid/invalid 的已付米数、
invalid 付款占比、投影落在 relax 段的步数占比、其中的 standstill 占比、blocked 期间最大
`d_path`，以及本回合是否从 relax 最近段回到非 relax 段。`blocked` 使用
`relax_at_nearest`，与 Phase 1 的 heading/standstill 门控一致；付款分解仍使用
`seg_passable`。当前旧注入机制下 `path_through_blocker_frac = mean(push_per_seg > 0)`；
Phase 2 接入 world blocker mask 后改为真实路径穿障段占比。评测 JSON/Markdown 使用同一口径。
`jump_over_invalid_frac` 是发生 jump-over-invalid 的决策步占比；`jump_paid_m` 是该 jump 实际
付出的米数（`min(路径弧长进度, 真实位移+0.1, PAY_CAP)`，不是绕行总长度）；`unpaid_disp_m`
是截至该步仍未结算的真实位移 credit 峰值。三者用于验证“blocked 停付 → 绕行 → 重逢结算”
是否在训练中实际发生。
评测汇总另报 `relax-blocked episode frac` 与 `path-blocker episode frac`：前者是策略实际
投影进入 relax 邻域的比例，后者才表示路径确实包含 blocker（旧注入或物理 prop）。
训练侧 `Metrics/robot_goal/blocked_episode` 也随之改为 `world_blocker_mask.any()`，不再只表示
`push_per_seg > 0`；依赖旧“仅注入事件”语义的 dashboard/脚本需同步。
历史 69% 付款口径还要求 `dist_block_min < 2 m`；命令项记录到注入 waypoint 的逐局最小 XY
距离，汇总的付款占比、blocked step/standstill、detour 与 rejoin 都在
`injected-blocker-near` 子集上计算，避免远离障碍的步稀释基线。
该距离现在来自 blocker 的真实世界坐标：旧注入取被推入墙的 waypoint（`i`，不是 blocked
segment 的起点 `i-1`），静态 blocker 取穿越段内 blocker cell 的质心，episode prop 取
teleport 后的实际 body centre。
最近段 passability 另分 valid/invalid 步数累计，汇总 `paid_m_valid_per_step` /
`paid_m_invalid_per_step`，直接对应 2026-12-09 的 0.070 / 0.140 m per step 诊断。
强制 blocked 诊断时可设置 `GO2W_BLOCKER_PROB_START=1`、`GO2W_BLOCKER_PROB_END=1`、
`GO2W_BLOCKER_CURRICULUM_ITERS=1`；变量未设置时 training 配置逐值不变。

### 9.2 三条势函数不变量（新加势函数时必须满足）

1. **有界**：一回合总收入不能超过“初始状态决定的某个上界”（朝向项：π；驻留项：25）。
2. **长度无关**：同一轨迹形状，回合拉长不能多收。支付里**不能出现**与状态无关的乘子
   （`fade · delta` 就是反例，见 §12-2）。
3. **不是占用项**：站着不动不能持续收钱。要么是势（只付差值），要么是**一次性**事件。

### 9.3 朝向势函数

```
err   = |路径 1.5 m 处切线的方位角| ∈ [0, π]
q     = fade(dist_goal) · err              fade = clamp(dist_goal / 1.0, 0, 1)
delta = clamp(ref − q, ±0.2)               ref 是被积分的参照量
ref   = clamp(ref − delta, 0, π)           只在“实付”时移动
pay   = delta / dt                         （再乘 dt 抵消）
```

启用 R2 后保存 `prev_relax`。`relax_at_nearest=True` 时令 `delta=0` 且 `ref=q`：blocked
期间朝障碍物方向偏转既不付款也不受罚；在 `relax → strict` 的首步也强制 `delta=0, ref=q`，
再下一步才从当前朝向继续，不补付或追罚。

- `fade` 让“离目标越近，朝向越不重要”，否则它会在终点附近和目标吸引力打架；
- `fade` 必须乘在**状态**上，不能乘在支付上（否则总额不再是 `q₀ − qT`）；
- 每步最多 0.2 rad，所以 90° 拐角不会出现奖励尖峰；
- 回合总额 = `q₀ − qT ≤ π`，且与回合长度无关。

### 9.4 驻留势函数

```
每步:  highwater = max(highwater, steps_at_goal)      （每回合从 0 开始）
       pay = (highwater_new − highwater_old) · 25 / required_steps_at_goal
```

- 一步只有在**0.8 m 半径内且速度 < 0.25 m/s**时才计数；离开后 `steps_at_goal` 归零，
  但**水位不降**，所以再进来不会重复领；
- `required_steps_at_goal` 的每档总额都封顶 25：3 步门槛每步 8.33、5 步 5.0、8 步 3.125；
- 于是“尝试完成”的期望值 = `p·25 + (1−p)·(部分信用 − 50)`，**恒优于放弃**（放弃 = −50）。

**门槛按机器人分开（当前）**：

| | 训练门槛 | Play/评测门槛 | 来源 |
|---|---|---:|---|
| B2W | 8 步（1.5 s） | 8 步 | 未覆盖，默认 `GOAL_DWELL_TIME_S / step_dt` |
| Go2W v1.6 | 由 `GO2W_DWELL_STEPS` 指定，**当前 3 步** | **3 步**（显式写死） | `required_steps_at_goal`；Play 防环境变量泄漏 |

**门槛必须手升**：价格随门槛走，3 → 5 是 −40 %，3 → 8 是 −62.5 %。自动升档实测在 1100 轮
把成功率从 0.43 打到 0.07；直接按 8 步续训 15 轮内到 0.005；σ≈0.6 时 8 步驻留在采样中只有
约 0.2 % 能完成，训练侧判据读不出来。所以按“跑一档 → 确定性评测 → `GO2W_DWELL_STEPS`
加 1 续训”走（每步约 −20~25 %）。

**Go2W 为什么是 3 步**：部署由定位直接判定到点并停止输出，不再要求策略自己停稳 1.5 s；
而训练门槛低于部署门槛会让策略精确停在门槛步数（4 步档实测“停 4 步就走”），所以两边
对齐到 3。

### 9.5 终端经济学（设计意图）

| 结果 | 收益 |
|---|---:|
| 完成 | +25（逐步到账） |
| 撞墙 / 侧翻 | −50 |
| 90 s 超时 | −50 |

**撞墙和超时同价**是刻意的：若提前退出更便宜，成功率低于 `p*` 的策略都会去撞墙。
`p* = (C_crash − C_to)/(B − C_to)`，撞墙 −10 / 超时 −50 时是 0.53；v1.2 实际跑在 0.26，
撞墙率随成功率一起涨（0.31 → 0.49）。同价后 `p*` 归零。

### 9.6 每回合预算（理想 25 m 路径 ≈ 125 步）

```
progress_along_path   +30      （25 m × 1.2）
progress（直连）       +2.5
heading_progress      +3        （180° 起步满额 π）
goal_dwell_progress   +25
path_deviation        ~0        （0.5 m 内不罚；relax 段豁免）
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
|---|---|---|---:|
| `early_termination`（成功） | **True** | 连续 `required_steps_at_goal` 步在目标半径内且速度 < 0.25 m/s | 不罚 |
| `time_out` | **True** | 达到回合上限（训练 450 步 / Play 300 步） | −50 |
| `terrain_fall` | **True** | z < −2.0 m（B2W / Go2W v1.6；Go2W PathAwareV2 沿用基类 −0.35 m） | 不罚 |
| `base_contact` | False | base / hip / thigh 接触力 > 1.0 N；**base 在楼梯踏面上且离踏面 > 0.25 m 时豁免**（垂直接触扩展默认关闭，见 §10.1） | −50 |
| `large_pitch_angle` | False | 俯仰或横滚 > 40° | −50 |

`episode_termination` 读的是 `termination_manager.terminated`，**只包含 `time_out=False`
的项**——所以“完成”和“超时”都不会被它额外扣钱，只有撞墙/侧翻会。

**`base_contact` 的楼梯豁免（v1.8-rev10/rev11/rev20）**：当前 locomotion 上/下长楼梯时，底盘
蹭台阶边缘不可避免，但这不是导航策略的错误；不豁免会把 `stairs` 回合的 `base_contact` 推高，
等于教策略“楼梯是禁区”。只有机器人所在格在 `_height_field_stair_mask` 内（只含可走踏面，两侧
墙已剔除）时才可能豁免。默认（rev20，= r3 训练规则）：

1. **底盘站立高度**：base 且离地 **> 0.25 m**——非垂直的底盘接触也豁免；hip/thigh 一律终止。

**垂直接触扩展是 opt-in**（rev11 规则；`GO2W_STAIR_VERTICAL_EXEMPT=1` 或
`stair_vertical_exempt=True`）：`|fz| > |fh|` 且 `root_z − 踏面高度 > 0.18 m` 时 base / hip /
thigh 都不终止——台阶面刷碰产生垂直力。水平力主导的接触（侧墙、正面撞立面）无论离地多高都
照旧终止；塌在台阶上/侧翻（离地低于阈值）也终止。

为什么 rev20 把垂直扩展改为默认关闭：它只在**已经练好的 r3** 上验证过 eval（stairs 0.360→
0.515），没有做过从零训练验证；2026-12-11 的从零 run 带它训练后，stairs 的失败从“冻结”变成
更多**早停/摔倒**（failure 中早停 77% vs r3 65%），说明从零学出的步态依赖了被豁免的接触。
没有豁免身体（`stair_exempt_bodies=()`、`stair_vertical_bodies=()`）时回到原逻辑；没有楼梯
掩码的地形（legacy、非 maze 管线）同样行为不变。实现见
`navigation/mdp/terminations.py::illegal_contact_navigation` / `_stair_tread_state`。

### 10.2 成功判据

连续 **`required_steps_at_goal` 步**在目标 **0.8 m** 内，且每一步都必须慢于 **0.25 m/s**；
离开或超速即计数归零（`at_goal_navigation(reset_on_exit=True, speed_threshold=0.25)`，由
`config/path_aware.py` 统一写入；legacy Go2W 任务才用默认 `speed_threshold=0.0`）。超时那
一步即使人在圈内也不算成功（`strict_success=True`），只记在 `metrics/in_goal_at_timeout`。

当前门槛见 §9.4：**B2W 8 步；Go2W v1.6 当前阶段训练用 `GO2W_DWELL_STEPS=3`，Play 固定
3 步**（代码默认仍是 8，环境变量不设时回到 8）。Go2W 评测可用
`eval_policy.py --goal_dwell_steps 8` 临时回到旧口径。

**口径不同不能横比**：3 步口径的 SR 会整体高于 8 步口径。历史评测数据大多是 8 步口径。

### 10.3 训练日志里的 success_rate 不能直接用

`Metrics/robot_goal/success_rate` 是**每个 env 最近 10 局的滚动平均**，只在回合结束时写入。
1046 envs、回合 200 步时，窗口 ≈ **100 轮**，所以它既滞后又平滑。判断“这一轮到底行不行”，
优先看：

- `Episode_Termination/early_termination`（= 完成率）
- `Episode_Reward/goal_dwell_progress × 90 / 25`（= 完成/局）
- `Episode_Termination/base_contact`、`/time_out`
- `Metrics/robot_goal/dwell_run_max`（本局最长连续驻留步数）。**它被当前门槛截断**，门槛之
  上的余量只能在评测侧看（`eval_policy.py --no_dwell_termination`）。
- `Metrics/robot_goal/blocker_size`（本局实际投放的 blocker 底面边长，m；未投放为 0；配
  `success_{invalid_path,blocker_near,...}` 分桶和 `blocked_episode` 看不同尺寸的使用情况）。
- `Curriculum/dwell_steps_curriculum/*`：当前训练**不注册**这个 term，日志里看不到；再看到
  说明有人把自动课程打开了。

训练期另有一组**分桶成功率**（2026-12-15 新增，`goal_commands.py::BucketSuccessTracker`）：
`Metrics/robot_goal/success_{stairs,stairs_up,stairs_down,stairs_flat,blocker,blocker_near,no_blocker,invalid_path}`
与配套样本数 `n_{...}`。每局在 reset 时按“本局 terrain label + 规划路径首尾 z 差 + 路径 blocker mask /
blocked_steps / dist_block_min”归档，结果取 termination 写入的 `success_tracker`（与
`early_termination` 同成功口径），每个桶保留最近 200 个结束回合的滚动窗口（窗口满前 `n_* < 200`）。
`stairs` 用与 eval 相同的 `_height_field_platform_mask`/door/visual 分类；up/down 用路径首尾 z 差
阈值 ±0.3 m；`blocker_near` 与 C1 near 同口径（`blocked_steps > 0 & dist_block_min < 2 m` 且路径含
blocker）；`invalid_path` 桶统计路径含非 blocker invalid 段的回合（case B 监控）。
`world_path_teacher_frac` 是本学段 active 世界路径回合占比（case A+B），`case_b_teacher_frac`
仅 case B，`invalid_path_episode` 为本局是否存在非 blocker invalid 段。这些键只进 metrics 日志，
不改变观测/动作/奖励/终止/RNG。详表与判读见 `docs/ops/train_log_reading_guide_2026-12-08.md` §2.1，
C1 同口径字段定义见 `docs/ops/eval_protocol.md` §4.1。

### 10.4 干净评测

`scripts/eval_policy.py`：Play 配置（无噪声、无外力、默认 60 s，可 `--episode_length_s 90`），
逐回合记录，按地形分档。它用的是**当前环境的终止规则**，所以和 `Metrics/success_rate`
不可比（后者是历史口径）。基线：旧策略 SR 0.480（8 步驻留口径）。

逐局记录里有 `freeze_frac`（`|v| < 0.1 m/s` 且 `|ωz| < 0.15` 的步占比）、`d_path_at_freeze`、
`dz_max_m`（规划路径最大高差）。v1p4 靠这三个字段把“超时”拆成“冻住”、把“路径没有垂直
结构”量出来：90 s 的 10 个超时 `freeze_frac` 全部 ≥ 0.34，190/200 局 `dz_max < 0.05 m`。

训练侧对应量是 `Metrics/robot_goal/standstill_frac`（窗口 2 s，净位移 0.25 m / 净偏航
0.3 rad）。**逐步测速度测不到冻结**：动作是 1.5 m/s 量纲的速度指令，探索噪声让机器人从不
瞬时静止；冻结是**均值策略**的性质，2 s 净位移积掉零均值抖动后才看得见。

---

## 11. 参数速查

```
环境      : sim.dt 0.005 | 策略 5 Hz (decimation 40) | 低层 50 Hz | 训练 90 s (450 步) / Play 60 s
地形      : 30×30 m 块, 训练 6×30 | maze .30 / non_maze .20 / stairs .25 / pits .15 / doors .10
            长楼梯 10 级 × 0.30 m 踏面、净宽 1.35 m、两侧墙；B2W 步高 0.15–0.18 m，
            Go2W v1.6 0.15–0.20 m；doors 1.1 m 门洞
相机      : B2W 与 Go2W v1.6 共用 RealSense D435 deploy，64×40，~89.5°×58.6°，16° 下俯 + 3.5° 横滚，
            离地 0.498 m，深度 0.15–10 m（B2W offset z −0.252，Go2W +0.098）
高度扫描  : 10×10 m @ 0.2 m (51×51) → 64×7×7，仅 critic
观测      : actor 2652 = 12 + 80 + 2560（无 target_position）| critic 5793 = 16 + 80 + 1 + 3136 + 2560
            path 80 = 15 全局点 + 5 局部点（2 m, 0.4–2.0 m, raw log 距离）
            GO2W_ACTOR_LOCAL_ONLY=1：actor 2596 = 12 + 24 + 2560（6 点 0.4–4.5 m），critic 仍 5793
            actor query 宽 16 = [proprio12 | local point4]；far/goal query = [proprio12 | 0×4]
            可选 GO2W_NEAR_QUERY_POINTS=4：近组 0.4–2.0 m（4 点）/远组 3.0–4.5 m（2 点）分别 attention+pool
            可选 GO2W_PATH_CONTEXT_GATE=1：local path 几何经零初始化 FiLM 调制 img_feat 与 544 维 head 输入
动作      : tanh → ×[1.5,1,1] → EMA(α~U(.1,.6)) → (vx,vy,ω)
网络      : 图像 near/far 头组（2+2, 64）| 高度 跨注意力(64) | 路径 编码器(32, heads 4, max_len 20)
            | LSTM-SRU 512 | MLP [512,256,128] | 每套 3.78 M（开启 PathContextFiLM 后 3.86 M）
            B2W：near/far + 路径 dropout p=0.2；Go2W v1.6：near/far（可选 path near/far 分组 2+2+2）、路径 dropout 0；
            Go2W PathAwareV2：单 query、dropout 0
Go2W v1.6 : env 与 B2W 统一（地形/奖励/事件/90 s，仅 robot / low-level / contact bodies / 相机位姿不同）
            MDPO runner 基本继承 B2W（seed 60, 6000 it，path dropout 置 0）；PPO v1.6 runner 单独稳定化
            （LR 2.5e-4→2.5e-5 cosine、σ 上界 −0.6@100→−0.7@1800→−1.0@3200、entropy 0.001→0、
            reward shift 0），与 B2W PPO runner 不同（§8.2）
深度空洞  : 仅 Go2W v1.6，actor-only，VAE 前；p_active .7、stairs .6、severe 0；5374 帧，
            door 组按 0°→16° 重投影；1 帧/秒 = advance_every_steps 5
低层      : Go2W = rl_sar robot_lab（Kp 20 / Kd 0.5，0.5/0.8/−1.5 @0.38 m）
            B2W = policy_b2w_new_2.pt（腿 scale 0.5 / 轮 5.0）
算法      : 优先 PPO（Go2W v1.6：单 ActorCriticSRU，clip .2 / value clip 5.0 / γ .999 / λ .95 /
            LR 2.5e-4→2.5e-5 (cosine) / σ 上界 −0.6 保持到 100 → −0.7 @1800 → −1.0 @3200 →
            −1.386 @5500（σ .25 尾段）/ entropy .001→0 (hold 400, span 2600) / no reward shift /
            target_kl 0.03 early-stop + Loss/{kl_divergence,clip_fraction,ppo_update_count} 日志）
            MDPO（保留兼容旧 checkpoint）：×2, distill 0.02 | clip .2 / value clip 5.0 | γ .999 / λ .95
            LR 1e-3→1e-4 (cosine) | entropy .001→0 (hold 400, span 2600)
            σ 上界 −0.4（保持到 300）→ −0.6 @2200 → −1.0 @3600 → −1.386 @5500（续训尾段）
路径      : 类别 [.70,.30,0,0]（仅 optimal/mildly）| PRM N=3000, k=11, padding 4 格；节点/边 clearance ≥ seg_padding+0.05 m | seg padding 0.31 m
            门 0.5 / 1.2 / max(1.6,·)（world-path 0.8）| 记账 SYNC 1.0 m/步, CONT_TOL 0.5, PAY_CAP 1.5,
            付款：投影>2×本体位移时封顶 1.5×位移+0.02 | jump≤累计绕行位移+0.1（rev18）
驻留门槛  : B2W 8 步 | Go2W v1.6 训练 GO2W_DWELL_STEPS（当前 3），Play 固定 3
训练规模  : 1046 envs ≈ 13.6 GB 显存（随开关变化：含相机的 phase4/world-path 实测约 16.8–23.2 GB；
            24 GB 卡上不要并发第二个 sim）
```

**训练用环境变量**：

| 变量 | 作用 | Play/评测是否钉回 |
|---|---|---|
| `GO2W_DWELL_STEPS` | Go2W 训练驻留门槛（3/4/5/…） | 是（3 步） |
| `GO2W_STAIR_WIDTH` | Go2W 楼梯净宽（米） | 是（1.35 m） |
| `GO2W_STAIR_STEP_MIN/_MAX` | Go2W 台阶高度范围（米） | 是（0.15–0.20 m） |
| `GO2W_MAX_SPEED` | Go2W vx 上限（默认 1.5） | 否 |
| `GO2W_MIN_FORWARD_VELOCITY` | Go2W V1p6 vx 下限（默认 0.0，并启用 `nonnegative_vx` 的 `v_max*max(tanh(a),0)` 参数化；`-1.5` 同时关闭非负参数化恢复可倒车 A/B） | 否 |
| `GO2W_NOISE_STD_FLOOR` | 把动作噪声墙压到给定 σ 并关闭尾段 | — |
| `GO2W_GOAL_NOISE_RADIUS/_RAMP/_MIN` | 目标圈内动作噪声缩放；默认 `0`（关闭，r3 配方）；续训可设 `0.8/1.5/0.05` | 否（`act_inference` 不受影响） |
| `GO2W_STAIR_VERTICAL_EXEMPT` | 楼梯 base/hip/thigh **垂直接触**豁免；默认 `0`（base-only，= r3 规则）；`1` 开启 rev11 规则 | 否 |
| `GO2W_ASTAR_MODE` | PRM A* 失败后的模式：`prm_only`（默认；禁止网格兜底，成对重抽 spawn+goal）/ `grid_fallback`（显式开启网格兜底） | 否 |
| `GO2W_ASTAR_PRM_ONLY_RESAMPLE_TRIES` | `prm_only` 下成对重抽 spawn+goal 的最大次数（默认 32，耗尽 raise） | 否 |
| `GO2W_S1B_DISPLACEMENT_CAP` | S1b 位移封顶；默认 `1`；`0` 关闭（复现 S1b 之前的付款） | 否 |
| `GO2W_DETOUR_REWARD` | 开启 R1–R4 detour 奖励语义（invalid 停付 + 结算、relax heading 冻结、blocked standstill 罚、rejoin bonus）；默认 `0` | 否 |
| `GO2W_BLOCKER_MODE` | `off`（默认）/ `static_terrain` / `episode_prop`；非 off 要求 `GO2W_DETOUR_REWARD=1` | 否 |
| `GO2W_BLOCKER_PROB_START` / `_END` / `_CURRICULUM_ITERS` | 覆盖 path cfg 的 `block_prob_start/end/ramp_iters`（旧注入 + episode_prop 共用；强制评测常设 `1/1/1`） | 否 |
| `GO2W_STATIC_BLOCKER_PROB` / `_COUNT_MIN` / `_COUNT_MAX` | `static_terrain` 模式的静态盲区 blocker 投放概率（默认 0.5）与每块数量（默认 1–3） | 否 |
| `GO2W_INJECT_BLOCKING_EVENT` | 旧注入事件开关（默认 `1`）；`GO2W_BLOCKER_MODE != off` 时强制关闭 | 否 |
| `GO2W_ACTOR_LOCAL_ONLY` | actor 改用 6 点非均匀局部路径 0.4–4.5 m、删全局 15 点（2596 维，proprio 12）；默认 `0`。训练/Play/eval 必须一致，旧 checkpoint 不兼容 | 否 |
| `GO2W_NEAR_QUERY_POINTS` | actor-local-only 下把 6 个局部路径 query 拆成 near/far 两组：设 `4` 时 near=0.4/0.8/1.2/2.0 m、far=3.0/4.5 m，各自 attention+pool；默认未设/`0`=旧的单 near 组（旧 checkpoint 兼容） | 否 |
| `GO2W_PATH_CONTEXT_GATE` | 启用 `PathContextFiLM`（`path_context_gate=True`）：local path 原始几何分别 FiLM 调制 `img_feat`（64）与 pre-MLP `[sru_h\|path_embed]`（544），零初始化恒等；默认未设/`0` 关闭（旧 checkpoint 兼容），要求 `local_path_points > 0` | 否 |
| `GO2W_NEAR_FAR_ATTENTION` | 显式覆盖 V1p6 actor 是否使用 near/far 2+2 头组（`0/1`）；默认继承 B2W 的 `true`；sru-local 移植 checkpoint（单 4 头）必须设 `0` | 否 |
| `GO2W_SRULOCAL_FINETUNE` | V1p6 的 sru-local 暖启动预设：强制 `near_far_attention=False`、LR `2e-4→2e-5`、`log_std` 固定 σ=0.33（`log_std_schedule=fixed`、关闭尾段）；用于 `surgery_srulocal_path.py` 产出的 checkpoint | 否 |
| `GO2W_FREEZE_ACTOR_MODULES` | 逗号分隔的 `ActorCriticSRU` actor 模块名（如 `attn_image_net,memory_a`），初始化后把这些模块所有参数 `requires_grad=False`；优化器不再更新它们；用于保留 sru-local 视觉/SRU 避障表征 | 否 |
| `GO2W_WORLD_PATH` | prop + case B invalid 回合的 critic 路径观测与 progress/deviation/heading 奖励改读 `WorldPathTracker` 局部绕行 H_world 参考路径；默认 `0`（见 §4.8） | 否 |
| `GO2W_DETOUR_PROGRESS_WEIGHT` | 可选额外 `detour_path_progress` 奖励权重（每米；仅 world-path active 回合）；默认未设=0（见 §4.8、§9.1） | 否 |
| `GO2W_BLOCKER_SIZES` | episode_prop blocker 底面边长尺寸类（逗号分隔米），默认 `0.2,0.35,0.5,0.6,0.8,1.2,1.6,2.0`；高度按 ×4/3 比例，每局均匀抽一类（见 §3.1） | 否 |
| `GO2W_BLOCKER_PLACEMENT_ATTEMPTS` | episode_prop 单局允许尝试的尺寸类个数（默认 `1`；首类失败后按循环顺序再试，提高实际 blocker 回合占比，见 §3.1） | 否 |
| `GO2W_MAX_LATERAL_SPEED` / `GO2W_MAX_YAW_RATE`、`GO2W_INIT_LEVEL`、`B2W_HEADING_PHASE` | 仅 legacy 任务使用（Go2W 旧配置的速度缩放/初始地形等级、B2W heading 任务）；Go2W V1p6 不读取 | 否 |

### 11.1 训练与评测命令

> 2026-12-18 起新训练优先使用 **PPO**（§8.0）。Go2W v1.6 用
> `Isaac-Nav-PPO-Go2W-PathAware-V1p6-v0` / `*-Play-v0` / `*-Play-View-v0`；B2W 用
> `Isaac-Nav-PPO-B2W-v0` / `*-Play-v0`。`*-MDPO-*` 任务保留用于加载/续训旧 checkpoint 或对照实验。

```bash
cd /home/yichangfeng/sru-path-aware && ./train_b2w_pathaware.sh --task Isaac-Nav-PPO-B2W-v0 --num_envs 1046 --max_iterations 4000 --seed 60 --run_name b2w_pathfix_v1p3 --headless --no_debug_vis
```

```bash
cd /home/yichangfeng/sru-path-aware && PYTHONPATH="$PWD/sru-navigation-learning:$PWD/sru-navigation-sim" ~/miniforge3/envs/sru-pathaware/bin/python sru-navigation-sim/scripts/eval_policy.py --task Isaac-Nav-PPO-B2W-Play-v0 --checkpoint <run>/model_3999.pt --episodes 200 --out docs/evals/<name>.md
```

日志分析：

```bash
python3 skills/sru-training-analysis/scripts/analyze_rsl_rl_events.py <run_dir> --windows 0-150,150-300,300-600
```

sru-local 暖启动 + path encoder 微调（2026-12-18 新增；优先 PPO task）：

```bash
# 1) 生成 warm-start checkpoint（需 ~/sru-local 的 nav_policy.onnx 与 r3 model_3998.pt）
PYTHONPATH="$PWD/sru-navigation-learning:$PWD/sru-navigation-sim" \
  ~/miniforge3/envs/sru-pathaware/bin/python scripts/surgery_srulocal_path.py \
  --output IsaacLab/logs/rsl_rl/go2w_navigation_mdpo_pathaware_v1p6/srulocal_path_init/model_0.pt
# 2) 冻结视觉 attention/SRU 微调 path encoder + MLP（PPO；预设自动把 schedule 固定为固定 LR）
GO2W_ACTOR_LOCAL_ONLY=1 GO2W_SRULOCAL_FINETUNE=1 \
GO2W_FREEZE_ACTOR_MODULES=attn_image_net,memory_a \
GO2W_DWELL_STEPS=3 GO2W_STAIR_STEP_MIN=0.10 GO2W_STAIR_STEP_MAX=0.12 WANDB_MODE=offline \
./train_go2w_pathaware.sh --task Isaac-Nav-PPO-Go2W-PathAware-V1p6-v0 \
  --num_envs 1046 --max_iterations 4000 --seed 60 --run_name srulocal_path_ft_freeze_4000 \
  --headless --no_debug_vis --warm_start \
  --load_run '.*srulocal_path_init' --load_checkpoint 'model_0.pt'
```

---

## 12. 已知的坑

1. **`value_clip_param` 是 critic 的速率限制**：`max(unclipped², clipped²)` 一旦
   `|V−target| > clip` 就选中梯度为 0 的那支，于是 V 每迭代最多动 `clip`。对 25/−50 量级的
   回报，0.2 → 需要 200+ 轮才有意义（v1p2 的 explained variance：0.002 @50 → 0.155 @200 →
   0.72 @500）。**MDPO 与 Go2W v1.6 PPO 已改为 5.0；B2W PPO runner 仍为 0.2（见 §8.2）。**
2. **支付里带状态相关的乘子会破坏势函数**：`fade · delta` 让总额变成 `Σ fade·Δ`，随终端
   停留时间漂移（121/181/301 步同样起终点：1.29/1.41/1.67）。**v1.3 已修**。
3. **所有路径奖励滞后一步**（§2.1）。常驻 0.2 s 信用错位，目前接受。
4. **`Episode_Reward/*` ÷ episode_length_s**：换算每回合要 ×90（Play ×60）；权重再 × dt
   才是实付。这两个系数坑过三次（−50 实际只付 −10）。
5. **`is_terminated` 只算 `time_out=False`**：名字有歧义，`is_terminated_term` 才是“按名字
   过滤”。所以成功/超时不会被 `episode_termination` 再扣钱。
6. **观测必须按位置切片**（§5.2）：追加一项就会静默破坏 proprio/path/image 的划分。
7. **`MemorySRU.reset` 在 batch=1 时等于不重置**（随机索引恒为 0）：eval 用 `--num_envs 20`
   可避开。
8. **RSL-RL 的加载路径**：默认解析到 `~/sru-path-aware-official` 那份，工作区改动必须靠
   launcher 的 `PYTHONPATH` 才生效（跑测试同理）。
9. **`terrain_fall` 在 B2W / Go2W v1.6 从不触发**：它们沿用 −2.0 m，而这套地形掉不到 −2 m；
   Go2W PathAwareV2 沿用基类的 −0.35 m，坑里会触发。所以“掉坑免费”的推理只对前两者成立。
10. **两套 MDPO 策略不共享参数**：eval 要分别看，`policy_idx` 选谁部署。
11. **驻留门槛按机器人不同**：B2W 8 步、Go2W 3 步（§9.4）；跨口径的 SR 不能直接比较。
12. **旧 checkpoint 不兼容（多轮结构变更叠加）**：2026-12-07 之前是 17 维 proprio（含
    `distance_to_path`）；当前是 actor proprio **12**（无 `target_position`）+ critic proprio 16。
    2026-12-18 的 actor 观测改造（16 → 12、local-only 2596、near/far 分组、PathContextFiLM）
    又让此前的 16 维 actor checkpoint 全部不兼容；旧 run 不能续训，也不能直接评测。
    （`distance_to_path` 与 near query 槽位偏差在 v1.8 rev 9 删除，§5.2、§14。）
13. **`WorldPathTracker.update` 是每步状态推进，不能在同一仿真步调两次**（2026-12-15 发现并
    修复，已提交 `2a4ec16`）：此前 reset 步里 `_sample_and_place` 对全 batch 调一次 `update`，同一
    仿真步的 `_update_command` 再调一次；第二次位姿不变，`s_track_new - s_reward = 0`，`progress`
    被重写为 0。1046 envs、平均回合 ~142 步时几乎每步都有 env reset，`GO2W_WORLD_PATH=1` 的
    active 回合因此拿不到 `progress_along_path`（同时 nominal progress 被覆盖、`rejoin_bonus` 被
    抑制）。修复：reset 步只用 `refresh_frame` 更新机体系变换，带状态的 `update` 仍只在
    `_update_command` 调一次；同批修复加入 gate/CONT_TOL/S1b、重试清除与投影符号（§4.8）。
    启动于修复前的 phase4 进程（`83db57e`）日志仍受原问题影响（仅历史）。

---

## 13. 当前边界与未决项

> 运行状态与最新数字以 [`current_state.md`](current_state.md) 为准（本节 2026-12-23 同步）。

- **上楼梯（P0，部分解决）**：路径与地形侧已修（stairs 不再带坑、PRM 不再截断上层踏面/平台、
  A* 失败不付 progress）。`model_5999`（probcur 6000）低台阶 0.10–0.12 m 纯 stairs **0.705**、
  mixed **0.780**；部署高度（Play 固定 **0.15–0.20 m**）纯 stairs **0.260**，但 `--no_base_contact`
  后 **0.900** → 会爬，失败主因是身体擦碰触发接触终止。phase4（local-only + world-path）在
  3000 轮 mixed 0.10–0.12 0.840、stairs 0.10–0.12 0.665、deploy stairs 0.275。2026-12-21 首轮
  no-reverse PPO `model_500` 的 5 项评测：A1 0.780 / A2 0.775 / B1 0.687 / B2 0.190 / C1 0.312。
- **物理绕障（2026-12-23：当前最佳 run 已明确学会，侧后接触仍是短板）**：2026-12-22 稳定基线
  run `klstab_pathz_lr25_e100_blk05_10_2000_gridfb_6000` 的 `model_3000`/`model_3500` 在 lab82
  C1 `prop_maze400` 的 near-blocked 子集 SR 分别 **0.619**（n=265）/ **0.614**（n=277），C1 总
  SR **0.698 / 0.690**（均 PASS）；成功局 detour p50 ≈ 0.9 m、rejoin 0.66–0.67；near 失败以
  绕行宽度不足/绕行中侧后接触（base_contact 80/53 局）与绕出后未闭合（timeout 20/52 局）为主。
  相对 `model_2500` 的 near SR 0.464（FAIL）已跨过 0.50 判定线；实机部署 `model_4000` 后观察到
  部分绕障、基本无正面碰撞，但绕障时对侧墙/后方没有感知（actor 只有前方深度 + 局部路径，SRU
  隐状态不是可靠的度量空间记忆），侧后接触代表当前观测/训练分布的上限，后续需侧向净空约束
  或更针对性的记忆/多传感器训练。早期 `model_5999` 强制 prop maze C1 near SR 0.004、phase4
  `model_3000` near SR 0.000（unblocked 0.945）仅作历史对照。
- **PPO 稳定化与禁止倒车（2026-12-21 → 2026-12-23）**：首轮 no-reverse PPO（LR 1e-3、σ 0.67
  保持到 1500、entropy 固定 0.001）在 iter ~790 因保守漂移退化（stairs_up 0.585→0.108、
  success_blocker 0.236→0.10、timeout 0.024→0.18）手动停止；3e-4/σ0.67@300 版在 iter 140–200
  仍发生全桶保守坍塌，恢复后 blocker 停在 ~0.10（iter ~2950 于 12-22 手动停止，model_3000
  已保存，C1 near SR 0.114）。2026-12-22 起采用 LR 2.5e-4→2.5e-5、σ 上界
  −0.6@100→−0.7@1800→−1.0@3200，并配套地形跟随路径、detour 进度/R4、blocker 投放回退，
  以及 PPO `target_kl=0.03` 早停与 KL/clip 日志。当前稳定基线 run
  `klstab_pathz_lr25_e100_blk05_10_2000_gridfb_6000` 的 `model_3000/3500` 评测：
  A1 0.801/0.755、A2 0.885/0.905、B1 0.810/0.811（PASS）、B2 0.280/0.365、C1 0.698/0.690
  （near SR 0.619/0.614，PASS）；该 run 在 3100–3300 出现瞬态保守漂移（blocker
  0.60→0.34–0.40、stairs_up 0.82→0.39–0.43、timeout 0.08→0.23–0.24、standstill↑，base_contact
  基本不变；KL≈0.017、clip≈0.16、EV 0.87→0.93 均稳定），3400–3500 自行恢复（SR 0.719）。
  `model_4000` 于 2026-12-23 17:16 保存并作为当前实机部署模型（同架构 obs 2596；尚未做 lab82
  全套餐评测）；run 截至 2026-12-23 傍晚仍在运行。
- **驻留印记（P1，已搁置）**：门槛与部署门槛不一致时，策略会精确停在门槛步数；Go2W 现在
  训练与评测都对齐 3 步，暂时不追。
- **评测抽样噪声（P2）**：200 局里楼梯只有 7–53 局，±7–10 pp 不可判定；跨档比较必须
  n ≥ 150 的专项评测 + Wilson 区间。
- **未做**：观测补 `s_track/L`、`s_reward/L`、`gate`（与“不加观测维”的决定冲突）；
  重写 `step()` 让度量与奖励对齐当步；`time_step_cost` 接线。
- **历史基线（2026-12-11，自主绕障 Phase 0–3，仅供追溯）**：`model_3998` 在 maze 专项 400 局、
  强制旧 `block_prob=1` 下，176 局为 injected-blocker 且 `dist_block_min < 2 m`：SR 0.778、
  timeout 0.165、invalid payment share 0.313、rejoin 0.756，横向 >1.2 m 为 0 局；Phase 1 A/B
  修复后 invalid payment share 0.316→0、SR 0.784→0.750；Phase 2/3 验证了静态双高度场与路径
  中点 prop 环境的投放/路径穿障（旧 `model_3998` SR 0.15），但都不代表策略已会绕行。详见 §14
  与 `docs/reports/`。
- **文档纪律**：`docs/reports/` 自 2026-12-07 起不提交；报告只留本地。

---

## 14. 变更记录

| 版本 | 提交 | 内容 |
|---|---|---|
| v1 | — | 首次全量；发现“目标旅馆”（圈内 34.2/回合 vs 完成 5.4） |
| v1.1 | — | `reach_goal*` 清零；加朝向势函数；楼梯踏面加入 free mask；relax 语义改为双边膨胀 |
| v1.2 | `77e2ad9`, `ca239ef` | 势函数改为有界积分器；超时罚 −250（实付 −50）；走廊 0.5 → 1.5 m |
| **v1.3** | `518964f` | `fade` 乘进状态；`goal_dwell_progress` 取代一次性 +25；撞墙与超时同价 −50；`value_clip_param` 5.0 |
| v1.4 | — | 驻留加**速度门**（< 0.25 m/s）+ 半径 0.5 → 0.8 m；`velocity_at_goal` −0.2 → −1.0；评测 in-goal 统计同步 |
| v1.5-A | — | Play 地形 2×2 → **4×12，与评测同网格**（`EVAL_TERRAIN_ROWS/COLS`）；`eval_policy.py` 默认不再覆盖地形尺寸 |
| v1.5-F | — | 路径类别 `[0.60,0.25,0.05,0.10]`；规划自由格减去生成器障碍掩码；楼梯踏面改 valid；`focus_goal_prob=0.2`；新增 `standstill_penalty`（2 s 窗口，v1.5-F3c） |
| **v1.6** | — | 局部路径 15 点 / 6 m → **5 点 / 2 m**（`path_length` 120 → 80，actor 2697 → 2657、critic 5834 → 5794）；图像 cross-attention 拆成 near/far 头组；路径 dropout p=0.2（episode 级、actor-only） |
| v1.6-sigma | — | `log_std_max_initial` +0.1 → **−0.4**，`log_std_anneal_start` 600 → **300**（从零训练 σ 爬到 0.93 导致 success 0.436 → 0.15）；新增 4000→5500 续训尾段到 σ 0.25 |
| v1.6-Go2W | — | 新增 `Go2W-PathAware-V1p6`：env 与 B2W 完全统一（仅 robot / low-level / contact bodies / 相机不同），runner 完全继承 B2W；相机换为部署 D435（离地 0.498 m、16° 下俯 + 3.5° 横滚、实测内参）；B2W 同步换同一相机与地形 |
| v1.6-terrain | — | 长楼梯（10 级 × 0.30 m 踏面、1.35 m 净宽、两侧墙）+ 窄门子地形（1.1 m 门洞、PRM 门节点配对）；比例 .30/.20/.25/.15/.10；View 任务（1×3、maze/stairs/doors）与 `descent_goal_prob`；`door_cross_prob=1.0` 四种穿门布局 |
| v1.7 | — | Go2W 低层 DreamWaQ → **rl_sar robot_lab**（Kp 20 / Kd 0.5、0.5/0.8/−1.5 @0.38 m）；楼梯步高放开到 0.15–0.20 m（B2W 保持 0.15–0.18）；深度空洞回放按实机重标定（`p_severe` 0.5 → 0.0、door 组重投影到 16°、`advance_every_steps=5`） |
| v1.8 | — | 速度上限 1.0 → 1.5 回滚；`GO2W_NOISE_STD_FLOOR` 低噪声臂；楼梯宽度/高度手动分档；驻留自动课程**关闭**，改为 `GO2W_DWELL_STEPS` 手动分档；门槛统一 3 步（Go2W） |
| v1.8-path-fix | `cfb160e` | stairs 瓦片不再生成坑；PRM free_mask 去掉绝对高度上限（有障碍掩码时）；A* 失败的直线兜底不再支付 progress |
| — | `3a8de3a` | Play 按 3 步判成功（Go2W）；文档与测试同步 |
| **v1.8-rev9** | `0857828` | **删除 `distance_to_path` 观测**（policy 与 critic 各 −1 维：actor 2657 → 2656、critic 5794 → 5793；`path_length` 仍 80）。理由：实机上该量依赖 map↔odom 对齐，不可靠；路径几何已由 15+5 个机体系点提供。奖励/门控内部仍计算它，metric 仍记录。同时修掉 near query 的槽位偏差与 4 个 exporter 里重复的 `−5`：near token 改为 `[proprio 前 12 维 | 局部点 4 维]`（16 宽）。部署侧 `path_obs.py` / exporter / ROS 节点 / ONNX 同步（ONNX 需用新 checkpoint 重导出）。**旧 checkpoint 全部不兼容。** |
| — | 本次 | 文档整理：按 v1.8 rev 9 同步 16 维观测 / 2656 / 5793；把 `agent_doing.md` 与 `v1p5_obstacle_plan.md` 归档到 `docs/archive/2026-12-07/`；删除过期状态与互相矛盾的口径，统一 B2W/Go2W 差异 |
| — | 本次 | 复核修正：实测参数 3.77 M / 7.55 M 并补全模块拆分；`large_pitch_angle` 同时判横滚；LR 余弦按 `start_iter + max_iterations`；注明 Go2W PathAwareV2 的 `terrain_fall` 为 −0.35 m、Play 网格为 2×2；`policy_bias` 实为每回合重采样而非 0 |
| — | 本次 | A* 失败的回合在 reset 时**只重抽 goal**、保留 spawn 与位姿（最多 `A_STAR_RESAMPLE_TRIES = 3` 次尝试），新增 `Metrics/robot_goal/a_star_unplannable_frac`。理由：0.5–1.0 难度下实测 stairs 6.3 % / pits 10.5 % 的回合端点落在瓦片自由空间的两个连通分量里，只能拿直线兜底且不付 progress，纯浪费 rollout 且可能教“忽略 path”；不重抽 spawn 是为了不把“出生在死角”这类难局采样掉。见 §4.7 |
| **v1.8-rev10** | — | 生成器新增 `height_field_stair_mask`（可走踏面，剔除两侧墙）；`base_contact` 对 **base** 做地形感知豁免：仅当 base 位于踏面格内且 `root_z − 踏面 > 0.25 m` 时不终止，hip/thigh 与塌陷姿态仍终止，无掩码地形行为不变。理由：上楼蹭台阶边缘不可避免，stairs 回合 33–56 % 因 base_contact 重置，等于教“楼梯禁区”；侧墙蹭碰由 hip 检出，豁免 base 不漏检。见 §3.1、§10.1 |
| **v1.8-rev11** | — | 踏面豁免扩展到**垂直接触**：踏面格内、`\|fz\| > \|fh\|`、离地 > 0.18 m 时 base/hip/thigh 都不终止（台阶面刷碰）；水平力（侧墙/立面）与低离地塌陷仍终止。依据：model_3998 在部署台阶上 14 次楼梯接触中 5 次是垂直台阶面刷碰（41–743 N），水平撞墙 616–2971 N，力方向可清楚分开。见 §10.1 |
| **v1.8-rev12** | — | PRM A* 失败后先跑**网格 A* 兜底**（0.1 m 自由格、8 邻接、`free & ~padding`、clearance ≥ `seg_padding_m`、高度差 ≤ `max_height_diff`）：格子连通但 PRM 断连（stairs/maze 窄走廊）的回合不再给直线，`a_star_failed=False`，新增 `GlobalPath.a_star_grid_fallback`；只有网格也断连（真封闭口袋）才保留直线兜底与 goal 重抽。单测：U 形墙 PRM 断连 → 网格必经门洞；密封口袋 → 仍直线。见 §4.2、§4.7 |
| **v1.8-rev13** | — | stairs 生成器打通楼梯出口（`_open_stair_exits`）并做平台连通性后处理（`_connect_stair_platforms`）：低端出口外的障碍格清成地面并保留，孤立平台用 1.2 m 走廊接到主自由区；两步都在障碍掩码快照前。此前楼梯低端直接对墙，平台可能整块不可达，stairs 的 A* 失败与直线兜底由此产生。单测：8 个种子生成的 stairs 瓦片全部平台可达；去掉修复后至少一个种子出现封闭平台。见 §3.1 |
| **v1.8-rev14** | — | **进度付款按真实 3D 位移封顶（S1b）**：`MultiPath.update` 记录 `step_displacement`，`_v2_path_metrics` 把 `advance` 限制在 `step_displacement + 0.05 m`，`jump_over_invalid` 豁免。理由：折角/注入阻塞段让投影弧长跑到本体位移的约 2 倍，r3 上 invalid 段每步付 0.140 m（valid 0.070 m）、占全部付款 69%（撞墙局 81%），等于奖励“沿坏路径走”。单测：0.6 m 投影/0.2 m 位移只付 0.25 m；跳段仍付 1.5 m。诊断见 `docs/reports/go2w_r3_obstacle_freeze_diagnosis_and_s1b_fix_2026-12-09.md`。见 §4.5 |
| **v1.8-rev15** | — | S1b 增加运行期开关 `GO2W_S1B_DISPLACEMENT_CAP`（默认 `1`）：设 `0` 时跳过位移封顶，复现 S1b 之前的付款，用于 plain-resume 对照臂；构造 `MultiPath` 时读取，关闭时打印 `[S1b] displacement cap DISABLED`。单测覆盖开/关两种语义。见 §4.5 |
| **v1.8-rev16** | — | **目标圈内动作噪声抑制**：`ActorCriticSRU.act()` 按观测中的目标 log 距离缩放 exploration std（`GO2W_GOAL_NOISE_RADIUS` / `_RAMP` / `_MIN`，默认关闭）；半径内 ×`_MIN`，`_RAMP` 外 ×1。缩放是观测的确定性函数，rollout 与 PPO 更新重建同一分布，log-prob 比值一致；`act_inference` 不变。动机：dwell 要 3 步 <0.25 m/s，而训练噪声约 0.55 m/s/步，策略可能学出周期均值对冲。单测覆盖缩放因子与 std 缩放。见 §7 |
| **v1.8-rev17** | — | 目标圈内噪声抑制**改为默认开启**（`GO2W_GOAL_NOISE_RADIUS` 默认 `0` → `0.8`，ramp 1.5 / min 0.05 不变；设 `0` 关闭）。依据 500 轮同起点同 seed 的 A/B：训练 `in_goal_at_timeout` 27.6→1.4、stairs200 SR 0.45→0.55、mixed200 持平、doors200 0.975→0.990。报告 `docs/reports/go2w_goalnoise_500_2026-12-10.md`。见 §7 |
| **v1.8-rev18** | — | **S1b 精细化**：① 位移封顶改为比率触发——仅 `advance > 2×位移` 时封顶，上限 `1.5×位移 + 0.02 m`（旧 `位移 + 0.05` 在爬行速度是 10 倍位移、在 1 m/s 只有 0.25 倍，低速挡不住滑行、高速给切角上税）；② `jump_over_invalid` 补付改为按“gate 关闭以来累计本体位移 + 0.1 m”封顶（`_unpaid_disp`，付款清零、单步累加封在 `PAY_CAP`），停在障碍旁让投影翻面最多付 0.1 m。单测覆盖比率触发两侧与 jump 结算。见 §4.5 |
| **v1.8-rev19** | `d73825f` | **PRM-only A* 实验模式**：`GO2W_ASTAR_MODE=prm_only` 禁止网格 A* 兜底；reset 对 PRM 搜索失败的 episode 成对重抽 spawn+goal（默认最多 32 次），耗尽后报错而不是把无效路径放进 rollout。默认 `grid_fallback` 保持原行为；新增 `Metrics/robot_goal/a_star_grid_fallback_frac`。见 §4.2、§4.7 |
| **v1.8-rev20** | — | **回退两处从零训练有害的默认项，恢复 r3 配方**：① `GO2W_GOAL_NOISE_RADIUS` 默认 `0.8`→`0`（目标圈噪声抑制改为 opt-in，续训时显式开启）；r3 训练未开启，从零开启后在 2026-12-11 的确定性 eval 出现 17 局到点超时、in-goal 体速 p50 0.21–0.22（r3：0 局 / 0.17），训练侧 `in_goal_at_timeout` 看不出来。② 楼梯**垂直接触豁免**默认关闭，回到 r3 的 base-only（`GO2W_STAIR_VERTICAL_EXEMPT=1` 可开启）；从零带它训练后 stairs 失败中早停占比 77%（r3 65%）、freeze 0.07（r3 0.16）。楼梯地形/网格 A* 修复保留。单测已改为默认断言语义。见 §7、§10.1 |
| **Phase 0 detour metrics** | `fd27cca` | 新增 valid/invalid 付款分解、invalid payment share、blocked step/standstill 占比、blocked 最大 `d_path` 与 rejoin 的纯观测指标；训练 `Metrics/` 与 eval JSON/Markdown 同口径，不改变奖励、终止、路径生成或 RNG。见 §9.1 |
| **Phase 1 detour rewards** | `fd27cca` | `GO2W_DETOUR_REWARD` 默认关闭；启用 R1（invalid 最近段停止实时付款 + jump 按真实位移结算）、R2（relax heading 冻结）、R3（blocked standstill −1.5、relax 区免除 lateral/direct progress）。关闭时 R1/R2 分派到 legacy、R3 权重为 0；单测锁定逐位一致。见 §4.5、§9。 |
| **Phase 2/3 blocker environments** | `fd27cca` | 新增 H_plan/H_world、patches/mask、PRM world clearance/passability；static terrain 与 episode kinematic prop 两种模式，默认 off。stairs/doors/pits 0 静态投放，prop 距端点 ≥2.5 m；旧 inject 在非 off 模式关闭。见 §3.1、§4.2/4.3。 |
| **Detour safety fixes** | `fd27cca` | blocker 模式强制 `GO2W_DETOUR_REWARD=1`；episode prop 增加 blocker eligibility、单侧 1.2 m 净空、footprint 检查和 H_world A*；R2 增加 relax→strict 切换冻结；blocker 距离改用真实世界坐标（注入 waypoint/静态质心/prop centre）；episode prop 同步 per-env segment mask。见 §3.1、§4、§9。 |
| **Store-path anchor regression fix** | `fd27cca` | `_store_path` 用 `path.prm` 转换 blocker anchor，修复旧 inject/static 首次 rebuild 的 `NameError`；新增非空 `blocker_anchor_h` 回归测试。修复后重跑 Phase 1 A/B 与 static smoke。见 §4.5、§13。 |
| **v1.8-rev21** | `fd27cca` | **A* 默认模式改为 `prm_only`**：不设 `GO2W_ASTAR_MODE` 时禁止网格 A* 兜底，失败 episode 在 reset 成对重抽 spawn+goal（默认 `GO2W_ASTAR_PRM_ONLY_RESAMPLE_TRIES = 32`），耗尽报错，不把直线兜底放进 rollout；`GO2W_ASTAR_MODE=grid_fallback` 显式恢复旧行为。评测若不想被单局不可规划 abort，需显式设 `grid_fallback`。`astar_mode()` 默认值单测改为显式设置两种模式，既有的 grid-fallback 测试显式设回 `grid_fallback`。见 §4.2、§4.7、§11。 |
| **Phase 3 R4 rejoin bonus + settlement diagnostics** | `83db57e` | 新增 `rejoin_bonus`：最近段 `nearest_passable` invalid→valid、blocked ≥2 步且 `s_track` 越过 entry+0.1 m 时一次性 +0.5/回合（每回合最多一次）；新增 `Metrics/robot_goal/{jump_over_invalid_frac,jump_paid_m,unpaid_disp_m}` 与 eval 同名字段。2026-12-12 forced-prop 400 局发现 222 个 blocker&near 回合仅结算 0.1 m、`unpaid_disp_m` 中位 4.13 m：R1 在 blocked 段仍 ratchet `s_reward`，导致 rejoin 时弧长已被记作付过。现在 detour 分支只在 `payable` 步推进 paid frontier；settlement 在“跨 invalid interior 的投影跳变”或“paid frontier 后方仍有未付弧长的 invalid→valid 小步 rejoin”时触发。eval Markdown 直接报 near n、结算 episode 比例、每局实付和未结算位移。见 §9.1 |
| **Episode-prop probability curriculum** | `83db57e` | 2026-12-13 从 0 的 settlefix run 在 2000 轮检测到完成率 0.22→0.13、timeout 0.25→0.46、rejoin 0.29→0.16，删除碰撞未上升，判定为过早持续物理 blocker 导致的保守失败退出。`episode_prop` 不再无条件投放，改为复用 `block_prob_start/end/ramp_iters` 做逐局概率课程；默认 0.15→0.30，强制评测仍设 1→1（仍受 eligibility/全程门控）。见 §3.1、§14 |
| **World-valid reference path (changes 2/3)** | `83db57e` | `GO2W_WORLD_PATH=1`（默认关闭）：prop 投放时保存全程 H_world A* 路径到 `WorldPathTracker`；critic 的 global/local path 观测改读该路径（无噪声，非 prop 回合回退 nominal）；`progress_along_path`/`path_deviation_penalty`/`heading_progress_to_path` 改以世界路径为参考（连续付款），active 回合 `rejoin_bonus=0`、`get_reward_relax_at_nearest=False`；actor 与部署契约不变。单测：tracker 进度/编码、世界 A* 返回路径、critic term 切换、默认关闭语义。见 §4.8、§5.4、§9、§14 |
| **Episode-prop full-route gate** | `83db57e` | 投放检查从“局部前后点连通”扩展为“局部 + 全程 spawn→goal H_world A*（0.31 m clearance）”：2026-12-14 实测已投放 prop 的回合局部 100%、全程仅 89%（0.2 m 档 97%、几何连通 97.8%），失败来自路线其余窄点；全程每局最多尝试 2 次，失败不投放。门控后复测：投放率 350/720 = 48.6%（门控前 62.6%），已投放样本的全程 A* 在 0.31–0 m 全部阈值下 100%。prop 密度下降约 22%，可用 `block_prob_end` 0.50→~0.62 补偿，不需要备用 env。新增单测：宽走廊 + 别处 0.4 m 窄缝 → 不投放。见 §3.1 |
| **Actor-local-only observations** | `83db57e` | `GO2W_ACTOR_LOCAL_ONLY=1`（默认关闭，仅 Go2W PathAwareV1p6）：actor 删除 15 点全局路径，改为 6 个非均匀局部点 `distances_m=[0.4,0.8,1.2,2.0,3.0,4.5]`（24 维，仍作 6 个 near query），critic 保留 60 维全局路径且其局部路径改为无噪声 5 点 2 m。`ActorCriticSRU` 新增 `critic_path_length` / `local_path_distances_m`，actor/critic 的 PathEncoder max_len 分别为 6 / 20，path-dropout fallback 按显式距离构造；`get_path_local`/`generated_path_local_reshaped` 支持 `distances_m`。维度 policy 2600 / critic 5793，旧 checkpoint 不兼容。依据：离线探针显示 actor 全局路径注意力 0.5–31 % 且无行为收益、32 维旁路占首层输入 67 %。见 §5.2、§5.4、§7 |
| **文档同步（2026-12-15）** | `917bb55` | 对照当前代码修正活文档：单测 148；§4.5 补 `GO2W_DETOUR_REWARD=1` 的 `payable`/`s_reward`/`jump` 语义与 world-path 支付契约；新增 §4.8 `WorldPathTracker` 说明及 2026-12-15 工作区修复（`refresh_frame` 修复 progress 清零、投影符号、gate/CONT_TOL/S1b、重试清除）；§5.4 更正部署 exporter 尚未同步 local-only 布局；§9.1 修复 world-path 段落导致的断表并补 active 回合说明；§11 补 local-only 观测与缺失的环境变量；§12 更新第 13 条已知坑；§13 同步 2026-12-14/15 评测结果与 Phase 4 状态；§14 回填历史行 commit（`fd27cca` / `83db57e`） |
| **World-path payment/timing fixes** | `917bb55` | `WorldPathTracker` 新增 `refresh_frame`（reset 步不再调用 `update`，修复 `progress` 被清零）并修正投影 `t` 的符号；付款加入 `gate_m`（`path_cfg.gate_normal_m`）/ `CONT_TOL` / S1b 位移封顶（`GO2W_S1B_DISPLACEMENT_CAP`）；`_place_episode_blocker` 每次投放尝试先 reset 旧 world path。新增 4 条单测：`refresh_frame` 不吞 progress、gate/CONT_TOL、S1b 开/关、重试清除（随后又有 2 条相机测试，共 148 条全过）。见 §4.5、§4.8、§12-13 |
| **Episode-prop blocker depth visibility (A)** | `917bb55` | `GO2W_BLOCKER_MODE=episode_prop` 时 `raycast_camera` 由 `RayCasterCamera` 换成 `BlockerAwareRayCasterCameraCfg`（`MultiMeshRayCasterCameraCfg` 子类 + `FastGroundMultiMeshRayCasterCamera`）：目标 `/World/ground` + 对每个尺寸类各加一个 `RaycastTargetCfg("{ENV_REGEX_NS}/episode_blocker_s<k>", is_shared=True, track_mesh_transforms=True)`（同类几何共享一个 Warp mesh；停在地下的尺寸类无命中），使 actor 深度真正看到 kinematic blocker（此前只打地面、零像素）；静态地面走静态 RayCaster 的 USD 直读路径避免 trimesh 转换数千万三角形卡死 sim.reset；保持 D435 内参/位姿/噪声/编码管线。新增 2 条配置单测，单测共 148 条；运行时 local 2/4 env 验证放置 blocker 前后 depth 有 >150 像素变化，Play 16-env smoke 完成 1 轮更新。见 §3.2 |
| **Training bucket success metrics** | `917bb55` | `goal_commands.py` 新增 `BucketSuccessTracker`、`classify_terrain_tiles` 与 `Metrics/robot_goal/success_{stairs,stairs_up,stairs_down,stairs_flat,blocker,blocker_near,no_blocker}` + `n_*`（200 局滚动窗口，outcome 取 `success_tracker` termination 结果；`blocker_near` 与 C1 near 同口径 `blocked_steps>0 & dist_block_min<2 m`）。只增加训练 metrics 日志，不改变观测/动作/奖励/终止/RNG；新增 3 条单测共 151 条。判读与 C1 `near/rejoin/detour/freeze/standstill` 定义写入 `train_log_reading_guide` §2.1、`eval_protocol` §4.1。见 §10.3 |
| **v1.8-rev23（禁止倒车动作下限）** | 本提交（2026-12-22） | `PerceptiveNavigationSE2ActionCfg` 新增 `nonnegative_vx` 与 `min_forward_velocity`；`PerceptiveNavigationSE2Action.process_actions` 在 Go2W V1p6 默认采用 `vx = v_max * max(tanh(a_vx), 0)`（vx bias 置 0、tanh 后 ReLU、再乘 scaling），缩放后/低通前低后保留下限截断并同步低通状态。`GO2W_MIN_FORWARD_VELOCITY` 默认 `0.0`（`-1.5` 同时关闭非负参数化并恢复旧动作空间）。`last_action` 仍为 raw pre-tanh。新增 `tests/test_go2w_no_reverse.py` 5 条单测。见 §6、§11 |
| **Case-B privileged teacher + detour progress reward** | 分支 `exp/go2w-caseb-detour-reward` | `GO2W_WORLD_PATH=1` 扩展到 case B（nominal 路径含非 blocker invalid 段）：`_seed_case_b_world_paths` 用 `Prm.world_astar_path(..., extra_obstacle_mask=None, clearance_m=0.31)` 生成干净 H_world 参考路线写入 `WorldPathTracker`，与 case A 的 prop 路线统一 reward/critic 参考；actor 观测不变（nominal local path + depth）。`Prm.world_astar_path` 增加无 footprint 缓存 EDT。新增可选 `detour_path_progress` 奖励（`GO2W_DETOUR_PROGRESS_WEIGHT`，仅 world-path active 回合按 gated progress 每米付款，默认 0）；新增 `success_invalid_path` 桶与 `world_path_teacher_frac`/`case_b_teacher_frac`/`invalid_path_episode` 指标。新增 2 条单测，全量 153 条。见 §4.8、§9.1、§10.3 |
| **关闭 Go2W V1p6 path dropout** | 本次 | `Go2WNavMDPORunnerPathAwareV1p6Cfg.__post_init__` 把继承自 B2W 的 `algorithm.path_dropout_prob` 从 0.2 改为 0.0（B2W 仍为 0.2）。理由：dropout 回合是 episode 级整局屏蔽路径（local-only 下 6 个局部点即 actor 全部路径输入），奖励仍按不可见的真实路径支付，策略学成“没路径→站住”（`--ablate_path zero`：SR 0.005、freeze 0.97），约 20% 训练回合以超时结束，r3/probcur 训练 `time_out` 长期钉在 0.17–0.19 的伪影地板；关闭后训练分布与 eval/Play（从不施加 dropout）一致。单测：Go2W v1.6 `path_dropout_prob == 0`、B2W 仍 0.2（新断言在旧实现上失败）。见 §5.4、§7、§8.3、§11 |
| **numba 加速无 footprint 世界 A*** | 本次 | `prm.py`: `Prm.world_astar_path(extra_obstacle_mask=None)` 新增 numba 编译的 8 邻域 A* fast path（`_world_astar_fast`；约束/代价与参考完全一致，等代价最优路 tie-break 可能不同），原 Python 实现保留为 `_world_astar_python` 作为带 footprint（case A）与 numba 不可用/溢出时的 fallback；`_get_numba_world_astar` 惰性编译并临时屏蔽 AppLauncher 注入的旧 bundled `coverage` 以修复 numba import。单测新增 2 条（fast/reference 约束与总长一致、numba 缺失回退），共 155 条。见 §4.8 |
| **局部绕行 H_world 参考路径** | 本次 | **根因**：旧 case-A/case-B 参考路径用 `Prm.world_astar_path(start, goal, ...)` 做全局 cell A*，不锚定 nominal 路线；2026-12-16 对 `model_3000` 的 Play maze forced-prop 轨迹复查发现 nominal 30.5 m 的北侧路线被替换为 18.4 m 的南侧近直线路线，离箱体最近 9.9 m——actor 只看 nominal 局部路径+depth，critic/reward 指向不可见走廊，绕路/进度奖励失效。**修复**：`prm.py` 新增 `Prm.local_world_reference_path` + `_local_detour_cells`：在 nominal 的 0.1 m 密化采样上找被 footprint / invalid 段覆盖的连续 run，用 8 邻域 cell A* 在 nominal polyline 的 `tube_radius_m = 2.0 m` tube 内局部绕行并保留 nominal 前缀/后缀；可通行口径与 nominal `world_segment_passable` 一致（`world_free` 不扣 padding、world clearance ≥ 0.31、高度差、对角不切角、footprint 距离取 min），保留原 z 与 `z_offset=0.5 m`；tube 内无解返回 `None`。锚点取密化采样上 blocker 两侧最近可通格，实测 15 点 nominal（间距 1.4–2.5 m）起弯/汇回距 blocker 中心稳定在 0.76 m、最近 0.67–0.70 m。`goal_commands.py`：`select_episode_blocker_vertex` 与 `_seed_case_b_world_paths` 改用该函数；删除 `EPISODE_BLOCKER_FULL_ROUTE_ATTEMPTS`（不再有全局重规划门控），新增 `EPISODE_BLOCKER_LOCAL_TUBE_M = 2.0`；`world_detour_exists`/`world_astar_path` 不再被训练路径调用（保留 API 与测试）。新增单测：U 形 nominal 局部参考留 tube 内且离箱子 0.5–1.4 m（旧全局 A* 偏离 >5 m）、局部被封死时拒绝全局绕行、`select_episode_blocker_vertex` 返回局部参考、15 点稀疏 nominal 的锚点/ z_offset 回归、非零 padding 下按 nominal clearance 判定、case-B teacher stub 更新。全量 160 条通过。见 §3.1、§4.8、§11 |
| **Randomized blocker sizes** | 本次 | `episode_prop` blocker 尺寸随机化：`detour_reward.py` 新增 `blocker_size_classes()`/`GO2W_BLOCKER_SIZES`（默认 0.2,0.35,0.5,0.6,0.8,1.2,1.6,2.0 m 底面边长，高=边长×4/3）与 `blocker_asset_name()`；`b2w/navigation_env_cfg.py` 每 env 预创建每尺寸类一个 kinematic `episode_blocker_s<k>`，`navigation_env_cfg.py` 深度相机对每类各建一个 transform-tracked raycast target（`is_shared=True`）；`goal_commands.py` 每局 reset 按均匀分布选类，按 `blocker_size_m` 做 footprint/侧净空/局部参考门控（`select_episode_blocker_vertex(..., blocker_size_m)`），只有选中类 teleport 到路径、其余归位 z=−20，`mark_episode_blocker` 标记 footprint 覆盖的所有 nominal segments，新增 `Metrics/robot_goal/blocker_size`；`trace_episodes.py` 兼容尺寸类池。新增 3 条单测（尺寸类解析/校验、尺寸缩放选择与走廊拒绝、放置类选择/高度/归零），全量 163 条通过；24 envs×12 resets 实测 maze/non_maze/pits 各尺寸可投放、stairs/doors 0 投放且无错误，深度按尺寸类正确变化。见 §3.1、§3.2、§4.8、§10.3、§11 |
| **Two-sided local detour reference** | 本次 | case-A blocker 两侧都可通过时生成左右两条对称局部绕行并都纳入奖励参考：`prm.py` 新增 `local_world_reference_paths(..., both_sides=True)` 与带符号横向侧约束/惩罚的 `_local_detour_cells(side_preference=±1)`，两侧均纯侧且不同则返回两条（共享 nominal 前缀/后缀），单侧可通退回单条；`goal_commands.py` `select_episode_blocker_vertex(..., with_alternative=True)` 返回三元组并在投放时写 `WorldPathTracker.set_pair`；`path_generator.py` `WorldPathTracker` 保存 alt 路线/cum/mask，`update` 先选较近侧、在越过分歧点后按距离差/门限锁定侧，禁止两侧切换重复领 progress，编码/奖励自动取所选侧；`trace_episodes.py` 记录所选路线。单测新增 4 条（对称双侧、单侧退回、tracker 选边锁定/不重复支付、投放写入两条），全量 167 条通过；24 envs×10 resets 实测 2/5 次 blocker 投放得到双侧路线（0.2/0.6 m）且端点一致、无错误。见 §4.8、§5、§9 |
| **Fix two-sided detour reference bugs** | 本次 | 2026-12-16 1024 envs×20 resets 审计修复两处：1) `prm.py` `local_world_reference_paths` 的 patch 输出从盲抽 `cells[::3]` 改为贪心 chord-safe 简化（每段直线需所有经过格在 `allowed` 内且高度差 ≤ max_dh，否则保留中间点），消除弦切角造成的 clearance < 0.31/穿 footprint/高度弦问题；2) `both_sides=True` 只对与 footprint 相交的 blocked run 做左右侧 A*，其余 invalid/noisy 段统一单侧修复，并要求 pair 两侧 patch 折线分离 ≥ 2 格（0.2 m），避免 dirty nominal 路径产生近重合伪 pair。新增 2 条回归单测（synthetic maze-like map 的 clearance/footprint/height 弦断言；wall-crossing + one-sided blocker 的 pair 拒绝断言，均在旧实现上失败），全量 169 条通过；离线复核 20 个真实样本：40 条路线全部 clearance ≥ 0.31（min 0.316）、0 footprint/非 free/oob/height；64 envs×8 resets 实际环境探针 18 对/24 单侧、无近重合 pair（Hausdorff 最小 0.65 m）、无异常。见 §4.8 |
| **Suppress duplicate rejoin bonus after R1 settlement** | 本次 | `rewards.py` `rejoin_bonus` 在原有 `world_path_active()` 屏蔽之外，增加对 `pm.get_last_settlement_diagnostics()` 的 `jump_paid > 0` 判断：同一 rejoin 事件已由 R1 `jump_over_invalid` 按米结算时不再支付 +0.5 的 R4 bonus；无 settlement 的 rejoin 仍按原逻辑付一次。新增单测 `test_r4_rejoin_bonus_is_suppressed_when_r1_settlement_already_paid`（旧实现会返回 bonus，新实现返回 0），全量 170 条通过。见 §9.1 |
| **Split path query tokens into near/far groups** | `9fbc9d8` | 离线探针显示 2 m 可区分楼梯/障碍而 3–4.5 m 融合特征 cosine 0.93–0.99，且旧 6-token near_pool 中 4.5 m token 占 16–23% 贡献。新增 `NearFarPathGroupCrossAttentionFuseModule`（保留 goal `far_attn`；near 组前 n 个局部点 + `near_attn`/`near_pool`；far 组剩余点 + 独立 `far_path_attn`/`far_path_pool`；三组相加）；`rl_cfg.py`/`ActorCriticSRU` 新增 `near_query_points`，Go2W runner 在 actor-local-only 下读取 `GO2W_NEAR_QUERY_POINTS`（默认 0 兼容旧 checkpoint；4 启用 4+2 分组）；4 个 JIT/ONNX exporter 与 eval `--ablate_attn` 同步支持；新增 `scripts/surgery_path_query_split.py` 将旧 model_4000 严格转换为 split4（初始输出与旧网络一致，optimizer 丢弃）。新增 3 条单测，全量 173 条通过。见 §5.4、§7、§11 |
| **Path-context FiLM gate** | `7240c2d` | 针对 r3 model_3998 / model_4000 梯级与障碍混淆、path z 编码但不被 MLP 使用的探针结论，新增 `PathContextFiLM`（`attention.py`，零初始化末层、tanh 有界 gamma、恒等起步）；`ActorCriticSRU` 新增 `path_context_gate`，用局部路径 24 维（local_path_points×4）通过两个 FiLM MLP 调制融合图像特征与 `[sru_h\|path_embed]`；`rl_cfg.py` 与 Go2W V1p6 runner 读取 `GO2W_PATH_CONTEXT_GATE=1`（默认关闭，要求 local_path_points>0）；4 个 JIT/ONNX exporter 同步；`process_actor_input` 在 batch/unpad 模式同时支持 image/head 调制。新增 4 条单测（FiLM 零初始化恒等/context 敏感、env 配置与校验、FiLM 开启旧权重恒等与 path-z 改变动作、JIT/ONNX wrapper 一致），全量 177 条通过。见 §5.4、§7、§11 |
| **Path z heightfill + horizontal reward distance + tighter deviation/gate** | `6d05536` | 1) `GlobalPath._find_path_v2` 在 15 点重采样后调用 `snap_path_z_to_heightfield`，用高度图重填路点 z（修复 LOS 弦插值导致的路径钻入台阶 / `dir_z` 变缓坡，注入 guard 也重新生效）；2) `_v2_path_metrics_legacy/_detour` 的投影 `t`、`d_glob` 改为机体系 xy 水平距离（3D `seg_lens` 保留，爬升仍计费），修复楼梯上 3D z 失配吃掉付款门/误罚偏离；3) `path_deviation_penalty` corridor 1.5 → 0.5 m（绕行由 relax 豁免 + detour 奖励承担）；4) `GlobalPathConfig.gate_normal_m` 0.8 → 0.5 m，新增 `gate_world_path_m = 0.8 m` 供 `WorldPathTracker` 使用；5) `_update_path_marker` 用 `vec_to_quat(seg_vecs)` 做 3D 朝向（修复楼梯段水平立方体看起来断裂/穿台阶）。单测新增 2 条（水平距离不受 z 偏移影响；台阶地形路点 z 等于高度图），更新 gate/corridor 断言，全量 179 条通过；新断言在旧实现上失败已验证。见 §4.2、§4.4、§4.5、§4.8、§9.1、§9.6 |
| **Actor observation drops target_position** | `2a4ec16`（2026-12-18） | `navigation_env_cfg.py::ObservationsCfg.PolicyCfg` 删除 `target_position`（critic 保留）；actor proprio 16→12（vel/angvel/gravity/last_action 各 3），`apply_actor_local_only` 把局部路径锚点改到 `last_action` 之后。`ActorCriticSRU`：按 actor/critic proprio 维度自动判定 `actor_has_target_position`（或显式传入），不再断言两者相等；`near_info_prefix_dim` = actor 全部 12 维、`attn_info_dim` = prefix + 4 = 16；无目标点时 goal query 分支用 `[proprio12 \| 0×4]` 零填充同宽 token；SRU 输入 80→76；actor 观测 2656→2652、local-only 2600→2596；`_goal_noise_scale` 在无目标点时禁用；4 个 JIT/ONNX exporter 同步 `actor_has_target_position`/prefix/pad。单测更新 B2W/Go2W 观测项与 2652/2596/12 维度，新增 `test_actor_obs_without_target_position_feeds_no_goal_info_to_query_or_sru`（验证 query 第 4 槽为零、SRU 输入 76 维），全量 180 条通过；新断言在旧实现上失败已验证。见 §5、§5.2、§5.4、§7、§11 |
| **sru-local → path-aware warm-start & fine-tune guards** | `2a4ec16`（2026-12-18） | 新增 `scripts/surgery_srulocal_path.py`：从 sru-local ONNX（16 proprio+depth、单 4-head cross-attn）构造 `near_far_attention=False` 的 2596 维 path-aware actor；把删除的 `target_position` 4 维折叠成常量伪目标 bias（默认正前方 25 m），SRU 输入权重丢 4 列 + bias 折叠，MLP 首层 512→544 且 32 维 path 列零初始化，PathEncoder/critic 从 `model_3998.pt` 拷贝（pe 截 6 行），初始前向与 sru-local（固定伪目标）最大 logits 差 ~1e-6。`ActorCriticSRU` 读取 `GO2W_FREEZE_ACTOR_MODULES` 冻结指定 actor 模块；MDPO/PPO 优化器分割/Adam 跳过 `requires_grad=False` 参数；`Go2WNavMDPORunnerPathAwareV1p6Cfg` 增加 `GO2W_NEAR_FAR_ATTENTION` 覆盖与 `GO2W_SRULOCAL_FINETUNE` 预设（单 query、lr 2e-4→2e-5、固定 σ=0.33）。新增 `test_srulocal_finetune.py` 4 条单测（冻结标记/优化器排除/非法模块、preset、attention 覆盖），全量 184 条通过；32 envs 2 iter smoke 与冻结参数逐位不变验证通过。见 §5、§7、§8.1、§11 |
| **今后优先 PPO（Go2W v1.6 PPO runner/tasks）** | `2a4ec16`（2026-12-18） | 新增 `Go2WNavPPORunnerPathAwareV1p6Cfg`（继承 V1p6 MDPO cfg 的环境/观测开关：local-only 6 点、split near/far、`GO2W_PATH_CONTEXT_GATE`、`GO2W_NEAR_FAR_ATTENTION`、`GO2W_SRULOCAL_FINETUNE`、`GO2W_FREEZE_ACTOR_MODULES`、path dropout 0；算法换成单策略 PPO：value_clip 5.0 / clip 0.2 / γ 0.999 / λ 0.95 / LR 1e-3 adaptive desired_kl 0.01 / log_std 静态上界 −0.4 / entropy 0.001 固定 / reward shift 0；finetune 预设把 schedule 固定为 fixed 保持 LR 2e-4）并注册 `Isaac-Nav-PPO-Go2W-PathAware-V1p6-{v0,Play-v0,Play-View-v0}`。`*-MDPO-*` 任务保留兼容旧 checkpoint/对照；同步 §8.0、§11、§11.1、README、CLAUDE.md。新增 2 条单测（PPO v1.6 cfg/任务注册且 policy 特征与 MDPO v1.6 相同；finetune 预设固定 LR），全量 186 条通过。见 §8.0、§11 |
| **Go2W 回合 reset 恢复关节与动作状态** | `2a4ec16`（2026-12-18） | `go2w/navigation_env_cfg.py` 新增 `_set_fixed_stance_joint_reset`：Go2W 基类 / Paper / Heading 三个配置不再把 `events.reset_robot_joints` 置 None，而是保留 `reset_joints_by_scale` 并固定 `position_range=(1.0, 1.0)`、`velocity_range=(0.0, 0.0)`（每回合恢复默认站姿+零速、不随机化）；`navigation_se2_actions.py` 新增 `reset(env_ids)`，在 `ActionManager.reset` 时清零 raw/processed 导航动作、低通滤波状态和低层动作缓冲（替代此前从未调用的 `reset_low_pass_filter`）。动机：IsaacLab `Articulation.reset` 只重置 actuator/wrench，Go2W 之前关节状态跨回合残留，实测 env 创建后首回合部分环境关节带 ~10–20 rad/s、零指令第 1 步翻倒（roll 84°），12-env 零指令对照修前 3 局 step-1 翻倒 → 修后 0 局；maze 100 局 oracle 对照 SR 0.79→0.82、step-1 翻倒 1→0。新增 `tests/test_go2w_reset.py` 2 条单测（Go2W 配置固定站姿 reset；action reset 清零缓冲），全量 188 条通过。见 §3.3、§6 |
| **取消 invalid/highly 路径类别 + PRM/重采样净空口径统一** | `2a4ec16`（2026-12-18） | `config/path_aware.py`：`DEFAULT_PATH_CATEGORY_WEIGHTS` `[0.60,0.25,0.05,0.10]` → `[0.70,0.30,0.00,0.00]`（训练只用 optimal + mildly_non_optimal；unseen obstacle 由 episode_prop blocker 承担）；`apply_path_aware_v2` 把 `seg_padding_m` 同步到 `robot_goal.prm_cfg`。`prm.py`：`PrmConfig` 新增 `seg_padding_m`；`sample_free_point` 与 `is_traversable(check_padding=True)` 要求逐格 free 且 clearance ≥ `seg_padding_m + 0.5 格`（给 15 点重采样栅格化留 0.05 m 余量，同时 0.8 m 门洞仍可通）。`path_generator.py`：`add_shaped_noise_to_path` 改为对已更新的 `noisy[i-1]` 校验（修相邻移动点未校验弦）；新增 `resample_path_preserving_vertices`（保留拐点、按长度细分）用于 v2 15 点路径与 64 点 dense path，消除等弧长重采样切角导致的 clearance 失效。探针（`scripts/probe_case_b_repair.py`，blockers 关闭，24 envs×10 rounds=240 局）：invalid nominal 131→30（12.5%），其中 14 为 PRM A* 失败（training `prm_only` 会重抽），其余 16 全部被 case-B 修复；`prm_only` 实测 192 局 invalid 10 局全部 case-B 修复、0 未修复、0 A* 失败进 rollout。单测更新权重断言，全量 188 条通过。见 §4.1、§4.2、§4.3、§11 |
| **PPO iteration-indexed schedules (cosine LR + log_std wall)** | 本提交（2026-12-21） | （注：本行记录的 LR 1e-3→1e-4 / log_std@1500/3500/5500 / entropy 固定配置是中间版本，已被下方『PPO 稳定超参』行取代。）PPO 原先只实现 `adaptive` KL 调 LR（硬编码 1e-5 下限）并静默忽略 `entropy_schedule` / `log_std_schedule` / `min_learning_rate`；2026-12-18 的 PPO v1.6 run 里 LR 在 iter 500 已跌到 1e-4、~3000 触底 1e-5 冻结，σ 全程钉在 −0.4（0.67），完成率 0.50 @1400 掉到 0.43 结尾。`rsl_rl/algorithms/ppo.py` 新增 `_update_learning_rate`（linear/cosine/exponential，`adaptive` 分支保留）/ `_update_entropy_coef` / `_update_log_std_bounds`，语义与 `mdpo.py` 相同并在 `update()` 开头按 iteration 推进；`Go2WNavPPORunnerPathAwareV1p6Cfg` 改为 LR 1e-3→1e-4 cosine、`log_std` 上界 −0.4 保持到 1500 → −0.6 @3500 → −1.0 @5500（无尾段）、entropy 0.001 固定；`GO2W_SRULOCAL_FINETUNE` 仍固定 LR 与 σ=0.33。新增单测 `test_ppo_iteration_schedules_match_mdpo_semantics`，更新 PPO runner 配置断言，全量测试通过。见 §8.0、§8.2、§8.3、§11 |
| **Play 楼梯步高显式覆盖** | 本提交（2026-12-21） | `go2w/navigation_env_cfg.py` 新增 `apply_stair_step_height_override(env_cfg, step_min, step_max)`；`scripts/play.py` 新增 `--stair_step_min/--stair_step_max` 参数并在构造 env 前应用，启动时打印生效的 `stairs` 步高与宽度。默认行为不变（Play/View 仍钉在部署 0.15–0.20 m，`GO2W_STAIR_STEP_*` 环境变量不泄漏进 Play）；用于让 GUI 观察与低台阶训练（本次 run 为 0.10–0.12 m）一致。新增单测 `test_play_stair_step_height_override_is_explicit`。见 §3 |
| **PPO 稳定超参（3e-4 + MDPO 噪声/熵日程）** | 本提交（2026-12-21） | 首轮 no-reverse PPO 用 LR 1e-3 cosine / `log_std` 0.67 保持到 1500 / entropy 固定 0.001 时 iter 200–400 表现好（success 0.61、stairs_up 0.58、success_blocker 0.22）但随后漂移退化（iter 760–790 stairs_up 0.108、timeout 0.18、standstill 0.071、base_contact 基本不变），环境/路径/奖励分布稳定，定位为 Adam PPO 在无 KL 约束下高 LR/高噪声的优化漂移。`Go2WNavPPORunnerPathAwareV1p6Cfg` 改为 LR 3e-4→3e-5 cosine、entropy cosine 0.001→0（hold 400 / span 2600）、`log_std` 墙 −0.4@300 → −0.6@2200 → −1.0@3600、尾段 −1.386@4000–5500；其余 clip .2 / value clip 5 / γ .999 / λ .95 / 5 epochs / 4 minibatches 不变。同步 §8.0、§8.2、§8.3、§11 与单测断言；见 §14 |
| **文档同步（2026-12-22）** | 本提交（2026-12-22） | 对照代码复核活文档：§0 单测 151→**195 条**、算法权威来源补 `ppo.py`；§5 `target_position` 噪声列更正（critic 保留但无噪声）；§5.4 部署侧维度改为当前默认 actor 2652 / local-only 2596；§7/§11 参数量统一 3.78 M（3,778,807）并补 FiLM 开启 3.86 M（3,861,047）；§8.2 明确表格仅适用于 Go2W v1.6 PPO 并补 B2W PPO runner 差异（value_clip 0.2 / γ 0.995 / LR 1e-3 adaptive / entropy 0.00375 / log_std_max 0.1 / reward shift 0.05 / dropout 0.2）；§9.1 world-path 改为 `local_world_reference_path` 局部绕行参考；§11 补 legacy 环境变量行与显存口径；§12-1/§12-12/§12-13、§4.8/§9.1「工作区未提交/phase4 仍在跑」措辞更新为已提交 `2a4ec16` 与历史说明；§13 重写为 2026-12-21 状态（当前 PPO run、MDPO 对照结论、禁止倒车与稳定化待验证）；§14 修断表、回填已提交 commit（`917bb55` / `9fbc9d8` / `7240c2d` / `2a4ec16`）、把「PPO 稳定超参」行移到表尾并标注中间配置已取代。 |
| **2026-12-22：地形跟随路径 z + blocker 绕行奖励/分布/PPO 稳定性修复** | 本提交（2026-12-22） | 1) `path_generator.py`：`_refine_terrain_waypoints` 对穿透地表的 15 点弦按最大穿透插入地形峰值点（删除最小 xy 偏离且 shortcut 可行/不切地形的内部拐点），`build_dense_path` 对 64 点 dense 每点 z 按 height map 回填后再加 `z_offset`；`goal_commands._update_path_marker` 改画 `paths_dense_w`。修复 Play 截图中的“A* 路径水平穿过楼梯/平台”和 actor 局部路径 `dir_z`/FiLM 上下文错误（实测 Play 0.15–0.20 楼梯 15 点最大穿深 1.26 m→残留少量 0.98 m，dense 64 点 0.00 m）。2) `rewards.py`：`rejoin_bonus` 在 world-path active 回合恢复发放（非 active 回合仍对 R1 settlement 去重），配合 `GO2W_DETOUR_PROGRESS_WEIGHT=0.8` 强化绕行完成信用。3) `detour_reward.py`/`goal_commands.py`：新增 `GO2W_BLOCKER_PLACEMENT_ATTEMPTS`（训练用 3）尺寸类回退重试，实测可直接提高 blocker 回合占比。4) `go2w/agents/rsl_rl_cfg.py`：PPO V1p6 改为 LR 2.5e-4→2.5e-5、log_std 上界 −0.6@100→−0.7@1800→−1.0@3200、尾段 4000–5500 不变，避免 3e-4/σ0.67 运行在 iter 140–200 的全局保守坍塌。单测更新 PPO 日程断言，新增地形峰值补点/楼梯 hill dense 路径、active rejoin bonus、blocker 尺寸类回退 4 条测试。见 §3.1、§4.2、§4.8、§8.0/8.2/8.3、§9.1、§11 |
| **2026-12-22（后续）：PPO KL 监控 + target_kl 早停；二次坍塌分析与单变量基线重启** | 本提交（2026-12-22） | 12-22 第二次 run（`fix_pathz_detour_r4_lr25_std100_blk0615_att3_lg_...`）于 iter 520 确认第一次坍塌（135–190，所有桶同步下降、timeout↑）在降低 LR/σ 后仍复现，随后 450–530 出现二次坍塌（base_contact 0.46、d_path 0.6、timeout 0.33，standstill 仅 0.02）；`target_kl` 早停 + KL/clip 日志加入 `ppo.py`（返回 3 元组；runner 兼容 PPO/MDPO，记录 `Loss/{kl_divergence,clip_fraction,ppo_update_count}`），`RslRlPpoAlgorithmCfg` 新增 `target_kl` 字段，Go2W V1p6 PPO 设 0.03。新基线 run 回退 detour 0/placement attempts 1/默认尺寸池/block 0.5→1.0/2000，仅保留路径地形跟随修复与 KL 早停，从 0 重训。单测新增 PPO early-stop 测试，全量 200 passed。见 §8.0、§8.2、§8.3、§11、§14 |
| **klstab 稳定基线 run 记录（2026-12-23，当前最佳部署）** | 本提交（`exp/go2w-path-context-gate`；run 启动时工作树 diff 存档于 run 目录 `git/sru-path-aware.diff`） | **run**：`2026-12-22_18-23-58_klstab_pathz_lr25_e100_blk05_10_2000_gridfb_6000`，task `Isaac-Nav-PPO-Go2W-PathAware-V1p6-v0`，1046 envs / 6000 iter / seed 60，从 0 训练（2026-12-22 18:14 启动）。**代码**：Run 启动时未提交工作树（路径地形跟随 z + `rejoin_bonus` active 回合 + `GO2W_BLOCKER_PLACEMENT_ATTEMPTS` + PPO `target_kl=0.03` 早停/KL-clip 日志 + 非倒车 vx + actor-local-only 6 点/FiLM/near-far split4 + 路径类别 optimal/mildly `[0.7,0.3,0,0]`）与本次提交内容逐文件一致；配置快照见 run 目录 `params/{agent,env}.yaml`。**环境变量**：`GO2W_ACTOR_LOCAL_ONLY=1 GO2W_WORLD_PATH=1 GO2W_NEAR_QUERY_POINTS=4 GO2W_PATH_CONTEXT_GATE=1 GO2W_BLOCKER_MODE=episode_prop GO2W_DETOUR_REWARD=1 GO2W_ASTAR_MODE=grid_fallback GO2W_S1B_DISPLACEMENT_CAP=0 GO2W_GOAL_NOISE_RADIUS=0 GO2W_DWELL_STEPS=3 GO2W_STAIR_STEP_MIN=0.10 GO2W_STAIR_STEP_MAX=0.12 GO2W_MIN_FORWARD_VELOCITY=0.0 GO2W_DETOUR_PROGRESS_WEIGHT=0 GO2W_BLOCKER_PROB_START=0.5 GO2W_BLOCKER_PROB_END=1.0 GO2W_BLOCKER_CURRICULUM_ITERS=2000`（placement attempts 默认 1、默认尺寸池、`WANDB_MODE=offline`）。**PPO**：LR 2.5e-4→2.5e-5 cosine，entropy 0.001→0（hold 400/span 2600），log_std 上界 −0.6@100→−0.7@1800→−1.0@3200、尾段 −1.386@4000–5500，`target_kl=0.03`。**评测**（lab82，seed 7，dwell 3，5 项，记分板 `docs/evals/klstab_iter{2500,3000,3500}_scoreboard.md`）：model_2500 A1 .795/A2 .885/B1 .870/B2 .280/C1 .570（near SR .464 FAIL）；model_3000 A1 .801/A2 .885/B1 .810/B2 .280/C1 .698（near SR .619 n265 PASS）；model_3500 A1 .755/A2 .905/B1 .811/B2 .365/C1 .690（near SR .614 n277 PASS）。model_4000（2026-12-23 17:16 保存）已导出 ONNX（obs 2596）并部署到实机（`sru-local` commit `5e022c1`），尚未跑 lab82 全套餐评测。 |
