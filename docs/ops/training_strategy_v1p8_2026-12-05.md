# Go2W path-aware v1.8 训练思路（2026-12-05）

> 这份文档回答三个问题：**现在的训练怎么跑、为什么这么跑、每一档怎么判**。
> 系统状态以 `docs/specs/architecture.md` 为准，本文是它的操作手册与决策记录。

---

## 0. 一句话

**判据不动（8 步 / 0.8 m / 0.25 m/s），奖励按门槛定价（总额 25），门槛一档一档手动升，
每一档用"确定性推理 + 固定 8 步判据"的评测来判，而不是看训练日志里的成功率。**

---

## 1. 目标与判据（一个字没改）

| 项 | 值 | 位置 |
|---|---|---|
| 目标半径 | **0.8 m** | `config/path_aware.py` |
| 停住阈值 | 身体速度 **< 0.25 m/s** | `GOAL_STOP_SPEED_MPS` |
| 连续步数 | **8 步 = 1.5 s**，离开或超速即归零 | `GOAL_DWELL_TIME_S` |
| 成功终止 | `at_goal_navigation(reset_on_exit=True, speed_threshold=0.25)` | `mdp/terminations.py` |
| 超时那一步不算成功 | `strict_success=True` | 同上 |

v1.8 改的全部是**训练怎么到达这个判据**，不是判据本身。

---

## 2. 当前训练配置

| 项 | 现状 | 备注 |
|---|---|---|
| 任务 | `Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0` | 1046 envs，seed 60 |
| 低层 | rl_sar Go2W（`policy_go2w_rlsar.pt`） | Kp 20 / Kd 0.5 |
| 速度上限 | `policy_scaling = [1.5, 1.0, 1.0]` | `GO2W_MAX_SPEED` 可覆盖 |
| 驻留奖励 | `goal_dwell_progress`：每新增 1 步 `25 / 门槛`，每档总额封顶 25 | 3 步档 8.33/步、8 步档 3.125/步 |
| **训练门槛** | **手动**：`GO2W_DWELL_STEPS=3/4/5/...`，不设 = 8 | 写入 `commands.robot_goal.required_steps_at_goal` |
| 评测门槛 | **永远 8 步** | `_PLAY` 显式置回 `None`，防环境变量泄漏 |
| 自动课程 | 关闭（代码保留） | `mdp/curriculums.py:dwell_steps_curriculum` |
| 探索噪声 | σ：0.67 → 0.368 @3600 → 0.25 @5500 | v1.6 定的 `log_std` 余弦日程 |

---

## 3. 为什么这么设计（四次实测的结论）

### 3.1 换了 rl_sar 低层后，"到点停住"不再是白拿

DreamWaQ 在低速段有死区（开环实测：指令 0.4 m/s 只走 0.014 m/s），"几乎不动"在动作空间里占
很大一片，随机策略早期就能凑满 8 步并被强化。rl_sar 近似线性（0.4 → 0.33），这个窗口没有了。
**结论：发现变难是真的，但样本效率的瓶颈不在判据，在训练信号。**

### 3.2 自动课程失败：升档 = 降价

`goal_dwell_progress` 的每步价格是 `25 / 门槛`，门槛一升，策略已经学会的行为就贬值：

| 升档 | 每步价格 | 降幅 | 实测结果 |
|---|---|---|---|
| 3 → 5（第 1100 轮，自动） | 8.33 → 5.0 | **−40 %** | 24 步内成功率 0.43 → 0.27，1336 轮 0.07，800 轮后仍在"放弃"均衡（超时 0.48 / 摔倒 0.39 / 均分 −44） |
| 3 → 8（直接续训） | 8.33 → 3.125 | **−62.5 %** | 15 步内成功率 0.48 → **0.005**，超时 0.59，均分 −50 |

**结论：门槛必须手升，而且一次只升 1 步（每次约 −20~25 %，而不是 −40 %）。**

### 3.3 升档判据在噪声下根本读不出来

同一份 `model_1000`，三种口径：

| 口径 | 3 步判据 | 8 步判据 |
|---|---|---|
| 训练循环（含探索噪声 σ≈0.62） | 0.476 | 0.005 |
| **训练配置下确定性推理**（有噪声观测、有外推力，动作取均值） | **0.780** | **0.530** |
| Play（无噪声、无推力） | — | 0.755 |

按单步存活概率 p≈0.46 估：`p³ ≈ 0.10`、`p⁸ ≈ 0.002`——**8 步成功在 σ=0.55 时几乎不可能被
采样到**。所以训练侧的 `success_rate` 和课程 EMA 反映的是"噪声下的采样率"，不是策略能力。

**结论：每档是否学会，只能用确定性评测判；训练日志只能用来判断"有没有崩"。**

### 3.4 判读口径（重要）

| 想知道的 | 看什么 | 不要看 |
|---|---|---|
| 这一档学没学会 | 确定性评测（Play + 训练配置，固定 8 步） | 训练侧 `success_rate` |
| 有没有塌 | `base_contact`、`time_out`、`mean_reward`、`goal_dwell_progress` | 单轮波动 |
| 有没有变懒 | Play 8 步 SR 是否维持 | 低档位的训练成功率 |
| 跨 checkpoint 比总体 | **按分档看 + 按训练配比重加权** | 原始总体 SR（地形配比每次不同） |

地形配比是硬约束：每次评测随机抽瓦片（训练 mix：maze .30 / non_maze .20 / stairs .25 /
pits .15 / doors .10），楼梯只占一成多，单次 200 局里楼梯 n 只有 27–53，**±7~10 个百分点内的
差异不可判定**。比较模型时同时看原始总体与加权总体。

---

## 4. 手动分档流程（操作手册）

### 4.1 跑一档

```bash
GO2W_DWELL_STEPS=3 WANDB_MODE=offline ./train_go2w_pathaware.sh \
  --task Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0 --num_envs 1046 --max_iterations 3000 --seed 60 \
  --run_name go2w_v1p8_dwell3_vx15 --resume \
  --load_run '2026-12-05_04-00-05_go2w_v1p8_bar8_shape3_vx15' \
  --load_checkpoint 'model_2000\.pt' --headless --no_debug_vis
```

- `--max_iterations` 是**绝对轮次**，设成"当前轮次 + 1000"就能让这一档跑满 1000 轮后自己停；
- 训练门槛写进 `params/env.yaml` 的 `commands.robot_goal.required_steps_at_goal`，可以事后核对；
- **24 GB 卡上不能并发第二个 Isaac 仿真**（1046 envs 占 13.6 GB）。

### 4.2 判一档（停训后、GPU 空出）

```bash
ROOT=/home/yichangfeng/sru-path-aware; ENV_DIR=/home/yichangfeng/miniforge3/envs/sru-pathaware
D=<run 目录>
cd "$ROOT/IsaacLab"
PATH="$ENV_DIR/bin:$PATH" CONDA_PREFIX="$ENV_DIR" \
PYTHONPATH="$ROOT/sru-navigation-learning:$ROOT/sru-navigation-sim" \
./isaaclab.sh -p "$ROOT/sru-navigation-sim/scripts/eval_policy.py" \
  --task Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0 \
  --checkpoint "$D/model_3000.pt" --num_envs 48 --episode_length_s 90 --headless \
  --episodes 200 --goal_dwell_steps 8 \
  --out "$ROOT/docs/evals/<name>_play_bar8.md" --dump_json "$ROOT/docs/evals/<name>_play_bar8.json"
```

把 `--task` 换成训练任务名（`...-V1p6-v0`）就是"训练配置 + 确定性推理"那一条口径；两个都跑。

### 4.3 升档

判定通过后，把 `GO2W_DWELL_STEPS` 加 1，从本档最后一个 checkpoint 续训，重复 4.1。

---

## 5. 每档的判定线

一次判定看四个数，**全部满足才升档**：

1. **本档训练侧已饱和**：`early_termination` 稳定 ≥ 0.45、`base_contact` ≤ 0.30、`mean_reward` ≥ −15；
2. **8 步能力没丢**：Play 8 步 SR ≥ 上一档读数 − 0.03（当前基线 0.715 / `model_2000`）；
3. **训练配置确定性 SR** 不低于上一档（当前基线 0.500）；
4. **没有 "goal hotel" 迹象**：`time_out` 不因待在圈内而上升。

任一条不满足：本档再补 1000 轮；连续两档都不满足，则问题不在门槛，回到探索噪声
（`log_std` 日程）与低层跟踪上查。

---

## 6. 当前状态（2026-12-05 晚）

| run | 档位 | 轮次 | 状态 |
|---|---|---|---|
| `2026-12-04_18-34-32_…_dwell_curriculum_vx15` | 自动课程，停在 3 步 | 0 → 1000 | 训练侧 0.476 / 基线 checkpoint |
| `…_r2` | 自动课程，1100 轮升到 5 | 1000 → 2000 | **塌陷，已废弃** |
| `…_bar8_vx15` | 固定 8 步（旧奖励） | 1000 → 1150 | **塌陷，已废弃** |
| `…_bar8_shape3_vx15` | 固定 8 步 + 分段价（已撤销） | 1000 → 2000 | 训练侧 0.010；Play 0.715 / 加权 0.741 |
| **`2026-12-05_15-19-03_go2w_v1p8_dwell3_vx15`** | **手动 3 步档** | 2000 → 2999 | **训练侧 0.55、`base_contact` 0.19、均分 −1.4；8 步确定性：Play 0.890 / 加权 0.823，训练配置 0.450 / 加权 0.423 → 判定通过，升 4 步档** |

**3 步档判定（2026-12-05，`model_2999`）**：§5 四条中三条直接满足，第三条两种口径打架——
训练配置**原始** SR 0.450 < 0.500，但**按训练配比加权**是 0.413 → 0.423（略升），差异来自 doors
（n=13→17，0.692→0.471）与 pits（45→41，0.489→0.415）这两档小样本；Play 原始 0.890（上一档 0.715）、
加权 0.823（上一档 0.741，但本抽楼梯 n=2，可信区间很宽）。按"不跨配比比原始值"的纪律判定为**通过**，
升 4 步档。

**已知最大短板是楼梯**（Play 8 步：楼梯 0.19–0.26，其余分档 0.85–1.00）。数据表明楼梯的瓶颈
**不是停不住而是到不了**：Play 下楼梯的"曾进入目标圈"比例与 SR 完全相等，中位最近距离 5.4–7.6 m
（其他分档 0.4–0.6 m），训练配置下楼梯全部以摔倒结束。这一块等驻留分档收口后单独处理，判定时
用"只含楼梯、n≥150"的专门评测，而不是从 200 局里那 27–53 个楼梯瓦片推断。

---

## 7. 已知风险

- **每次升档仍是降价**：即使一档一档升，每步价格也在降（−20~25 %）。若某一档出现
  `base_contact` 抬头、`mean_reward` 跌破 −20，先退回上一档补训，不要硬升。
- **低档位变懒**：在 3 步档停留太久会强化"停 0.6 s 就走"。每档 1000 轮为上限，靠 §5 第 2 条兜底。
- **评测抽样**：原始总体 SR 每次都在动，±7~10 pp 内的差异不要当结论；跨模型比较用分档 + 加权。
- **`--terrain_seed` 不可复现**：只播种全局 RNG 仍会派发到不同瓦片，跨组横比必须按分档看。

---

## 8. 关键数字与出处

| 事实 | 数值 | 出处 |
|---|---|---|
| `model_1000` · Play · 8 步 | SR 0.755 | `docs/evals/go2w_v1p8_1000_dwell8_90s.md` |
| `model_1000` · 训练配置 · 8 步 | SR 0.530 | `docs/evals/go2w_v1p8_1000_traincfg_bar8.md` |
| `model_1000` · 训练配置 · 3 步 | SR 0.780 | `docs/evals/go2w_v1p8_1000_traincfg_bar3.md` |
| `model_1000` · 关掉驻留终止的余量 | 旧判据 0.594，最长驻留 p50 = 8 步 | `docs/evals/go2w_v1p8_1000_headroom_90s.md` |
| 自动升档 3 → 5 的塌陷 | 0.472 → 0.297 → 0.073 | run `…_r2`（TensorBoard） |
| 固定 8 步（旧奖励）的塌陷 | 0.005（15 轮内） | run `…_bar8_vx15` |
| `model_2000` · Play · 8 步 | 0.715 原始 / **0.741 按训练配比加权** | `docs/evals/go2w_v1p8_2000_play_bar8.md` |
| `model_2000` · 训练配置 · 8 步 | 0.500 | `docs/evals/go2w_v1p8_2000_traincfg_bar8.md` |
| 楼梯分档 | Play 0.185 [0.082, 0.367] → 0.264 [0.164, 0.396]（不显著） | 同上两份 |
