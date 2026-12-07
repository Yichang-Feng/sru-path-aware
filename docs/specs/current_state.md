# 当前状态与接手说明（2026-12-07）

> **新会话 / compact 之后先读这一页。** 它只回答"现在到哪一步了、下一步做什么、命令怎么敲"。
> 系统结构以 [`architecture.md`](architecture.md) 为准；逐档决策见
> [`../ops/training_strategy_v1p8_2026-12-05.md`](../ops/training_strategy_v1p8_2026-12-05.md)。
> 三者冲突时：**代码 > architecture.md > 本文**。

---

## 0. 30 秒总览

| 项 | 值 |
|---|---|
| 项目 | Go2W（双轮足）path-aware 导航 RL，IsaacLab + RSL-RL/MDPO，rl_sar 低层 |
| 分支 / 远端 | `main`，`origin/main` = `c20898b`（2026-12-07） |
| 正在跑 | `2026-12-07_12-00-42_go2w_v1p8_stairh010_bar3_obs16_r2`，**从 0 训练**，0 → 3999 轮，约 16 h |
| 该 run 的设定 | 门槛 **3 步**、台阶 **0.10–0.12 m**、宽度 **1.35 m**、**默认高噪声**、**观测 16 维（无 `distance_to_path`）** |
| 部署判据 | 目标 **0.8 m** 内、体速 **< 0.25 m/s**、连续 **3 步**（2026-12-07 起；部署时由定位硬停） |
| 目前最好的旧模型 | `.../2026-12-05_19-43-46_go2w_v1p8_dwell4_vx15/model_3999.pt`（17 维观测，只能与旧代码配套） |
| 最大未解问题 | **上楼梯**：路径已修好，策略仍在楼梯前 5–6 m 冻结 |

---

## 1. 最近三天发生了什么（必须知道的结论）

### 1.1 三个已修 bug（commit `cfb160e`，2026-12-07）

1. **stairs 瓦片里被塞进深坑**：`_add_stairs` 的散落障碍用 `make_random_obstacle`，它默认 15 % 概率
   生成负障碍。实测 20/20 个 stairs 瓦片都带坑（最深 −2.25 m，最近离平台 0.1 m）。已改 `is_pit=False`。
2. **PRM 自由空间的高度上限把楼梯上半段和平台全判成障碍**：free mask 上界是
   `PLATFORM_MAX = 1.025 m`，而 Go2W 是 10 级 0.15–0.20 m、平台 1.55–1.98 m。实测 100 % 平台格、
   74 % 踏面格被判非自由 → PRM 不撒点、目标节点被一条长直线弦连到下层节点。已改为"有障碍掩码时
   不加绝对高度上限"。
3. **A* 失败的直线兜底仍付 progress**：`a_star_failed` 原来只是指标。现在它为真时 progress 置 0，
   避免奖励"沿穿墙直线前进"。

效果：stairs 的 `invalid_frac` **0.64 → 0.21**、`n_invalid` **9 → 3**、`pinch_frac` **0.71 → 0.36**；
maze/pits 的自由空间**一格没变**。

### 1.2 但楼梯成功率没动（2026-12-07 重测，n=200，Play）

| 模型 | 修复前 SR | 修复后 SR |
|---|---|---|
| `dwell4/model_3999` | 0.220 | **0.225** |
| `lownoise015_bar8/model_4998` | 0.222 | **0.185** |
| `dwell3/model_2999` | — | **0.180** |

混合 Play（`model_3999`）：0.855 → **0.845**，maze 0.850→0.970、pits 0.795→0.871，非楼梯无回归。
**结论：规划路径不是楼梯失败的主因，瓶颈是策略的爬升技能与风险规避。** 失败签名：超时 58–62 %、
在楼梯前 5–6 m 冻结（`freeze_frac` 0.3–0.55）、约 20 % 摔倒；成功的局中位 67 步就爬完。

### 1.3 已被排除的假设（不要再重复验证）

| 假设 | 证据 |
|---|---|
| 探索噪声太大导致学不会楼梯 | σ0.15 跑了两轮，纯楼梯 0.025 / 0.222（基线 0.220） |
| 蹭墙终止（`base_contact`）是主因 | `--no_base_contact` 只把早终止 20 %→4 %、超时 58 %→69 %，SR 0.220→0.270（不显著） |
| 低层完全不会爬 | 策略无关探针能爬通其中一条 0.196 m/级楼梯（7/30，只在 +6°/+12° 偏航） |
| 规划路径质量 | 见 §1.1–1.2：修好路径，SR 不动 |

### 1.4 判据改为 3 步（commit `3a8de3a`）

部署时由**定位直接判定到点并停输出**，8 步（1.5 s）驻留不再是要学的能力。Go2W 的训练与
Play/评测现在统一按 **3 步**（B2W 仍是 8 步）。影响：**之前所有 SR 都是 8 步口径，换成 3 步
会整体上移，不能跨口径比较**；需要旧口径时 `eval_policy.py --goal_dwell_steps 8`。

---

## 2. 当前问题（按优先级）

1. **楼梯（P0）**：策略在楼梯入口冻结/犹豫。正在跑的低台阶训练就是为此——先确认"能不能学会爬"，
   再抬回 0.15–0.20 m。判定：同一 `--terrain_seed 7`、n=200 的纯楼梯 SR 是否明显高于 **0.225**。
   工作区已加 **`base_contact` 踏面豁免**（v1.8-rev10，见 architecture §10.1）：base 仅在踏面格内
   且离地 > 0.25 m 时豁免，hip/thigh 与塌陷姿态照旧终止。**尚未提交，且只对下一次新启动的训练
   生效**——正在跑的进程加载的是旧代码。
2. **驻留印记（P1，已搁置）**：训练门槛低于部署门槛时，策略会精确停在门槛步数（4 步档实测
   "停 4 步就走"，Play 最久驻留中位 7→3）。现在两边都对齐 3 步，暂时不追。
3. **训练侧 `success_rate` 不能判能力（P1 纪律）**：它是含噪声的采样率。能力只看确定性评测；
   日志只用来判断"有没有崩"（`base_contact`、`time_out`、`mean_reward`）。
4. **评测抽样噪声（P2）**：200 局里楼梯只有 7–53 局，±7–10 pp 不可判定；跨档比较必须 n≥150
   的专项评测 + Wilson 区间。
5. **`docs/reports/` 不提交（P3，2026-12-07 起）**：已加入 `.gitignore`，报告只留本地。

---

## 3. 正在跑的训练与怎么判

```
run : IsaacLab/logs/rsl_rl/go2w_navigation_mdpo_pathaware_v1p6/2026-12-07_12-00-42_go2w_v1p8_stairh010_bar3_obs16_r2
参数: required_steps_at_goal=3, stair_step_height=[0.10, 0.12], stair_width_m=1.35, stair_num_steps=10
观测: actor 2656 = proprio 16 + path 80 + depth 2560（2026-12-07 删掉 distance_to_path，见 architecture §14）
噪声: v1.6 默认日程（0.67 → 0.55@2200 → 0.368@3600 → 0.25@5500），未设 GO2W_NOISE_STD_FLOOR
日志: logs/train_stairh010_obs16_r2.log
```

> 2026-12-07 的两个前身：10:03 的 `..._scratch` 在 113 轮被停掉（17 维观测，checkpoint 与
> 当前代码不兼容）；10:42 的 `..._obs16` 跑到 204 轮时**随启动它的会话进程被清理而中止**
> ——不是训练错误（日志停在半句、无 traceback、显存立即释放），之后用 `setsid nohup`
> 重新拉起为 `_r2`。**长跑必须脱离会话进程**，否则会话结束时会一起被杀。

- **前 1000 轮**只看趋势：`early_termination` 抬升、`base_contact` 下降、`mean_reward` 上升；
  不要拿绝对 SR 跟老模型比（从 0 起跑）。
- **跑完**：`eval_policy.py` 纯楼梯 n=200（`--terrain_only stairs --terrain_seed 7`，Play，默认 3 步）
  + 混合 n=200，两边都跑；再决定是否把台阶抬到 0.13–0.15 → 0.15–0.20。

---

## 4. 常用命令

```bash
# 单元测试（改奖励/终止/势函数必须补断言，并验证新断言在旧实现上会失败）
PYTHONPATH="$PWD/sru-navigation-learning:$PWD/sru-navigation-sim" \
  ~/miniforge3/envs/sru-pathaware/bin/python -m pytest sru-navigation-sim/tests -q   # 88 条

# 提交前自检（.githooks/pre-commit 也会跑）
python3 scripts/check_arch_sync.py --staged

# 训练（模板；当前阶段的实参见 §3）
GO2W_DWELL_STEPS=3 GO2W_STAIR_STEP_MIN=0.10 GO2W_STAIR_STEP_MAX=0.12 WANDB_MODE=offline \
./train_go2w_pathaware.sh --task Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0 --num_envs 1046 \
  --max_iterations 3999 --seed 60 --run_name <name> --headless --no_debug_vis

# 续训
... --resume --load_run '<run 目录名>' --load_checkpoint 'model_3999\.pt'

# 评测（Play；训练配置口径把 --task 换成 ...-V1p6-v0）
ROOT=/home/yichangfeng/sru-path-aware; ENV_DIR=/home/yichangfeng/miniforge3/envs/sru-pathaware
cd "$ROOT/IsaacLab"
PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
./isaaclab.sh -p "$ROOT/sru-navigation-sim/scripts/eval_policy.py" \
  --task Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0 \
  --checkpoint <abs path>.pt --num_envs 48 --episode_length_s 90 --headless --episodes 200 \
  --terrain_only stairs --terrain_seed 7 \
  --out <x>.md --dump_json <x>.json

# 可视化（同一时刻只能有一个仿真）
DISPLAY=:1 XAUTHORITY=/run/user/1001/gdm/Xauthority CONDA_ENV_DIR="$ENV_DIR" \
  ./play_go2w_pathaware.sh --task Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-View-v0 \
  --checkpoint <abs path>.pt --num_envs 3 --gui
```

评测结果里要看的字段：`success`、`ended_early`、`invalid_frac`、`n_invalid`、`pinch_frac`、
`freeze_frac`、`min_dist`、`max_dwell_run`、`path_len`、`traveled`。
汇总脚本可参考会话内的 `/tmp/summarize_evals.py`（一次性工具，不在仓库）。

---

## 5. 纪律与已知的坑

- **不要并发起第二个 Isaac 仿真**：24 GB 卡，1046 envs 占 13.6–15.7 GB，先启动的会被搞死。
- **续训会产生多个 `events.out.tfevents.*`**：分析时取 mtime 最新或合并，否则读到续训前的旧曲线。
- **`--terrain_seed` 不能完全复现瓦片**：只播全局 RNG 不够，跨组横比必须按分档看。
- **Play 仍随机化低通 α**（B2W/Go2W v1.6 均为 U[0.1, 0.6]），同一模型两次不完全一样。
- **改代码必须同 commit 更新 `architecture.md` 并在 §14 追加一行**（见 `CLAUDE.md` §1）。
- **`docs/reports/` 不提交**（已在 `.gitignore`）。

---

## 6. 文档地图

| 想知道什么 | 读哪份 |
|---|---|
| 系统现在是什么样（时序 / 路径管线 / 奖励 / 终止 / 参数） | [`architecture.md`](architecture.md) —— **活文档** |
| 现在到哪一步、下一步做什么 | 本文 |
| 逐档训练的决策日志、判定线、历史结果 | [`../ops/training_strategy_v1p8_2026-12-05.md`](../ops/training_strategy_v1p8_2026-12-05.md) |
| 某一轮为什么失败（诊断细节） | `docs/reports/`（本地，不提交） |
| 支撑数字（逐回合 JSON + 摘要 MD） | `docs/evals/` |
| 已经被取代的文档 | `docs/archive/`（**不要再据此行动**） |

README 的完整索引见 [`../README.md`](../README.md)。

---

## 7. 下一步的几个候选（未决）

1. 低台阶训练跑完后，按结果决定抬回多少（0.13–0.15 → 0.15–0.20）。
2. 若低台阶也学不会：把楼梯起点/目标强制到楼梯段（现在目标在平台上，但机器人几乎到不了，
   样本几乎全是失败），或加楼梯专项奖励（爬升高度/前进）。
3. 若低台阶学会了但抬回后丢失：做高度课程（每 1000 轮抬 0.02–0.03 m），并复测窄走廊下的稳定性。
4. 网络结构/算法层面暂不动（v1.6 的 MDPO 与 B2W 逐字一致，是刻意保持的）。
