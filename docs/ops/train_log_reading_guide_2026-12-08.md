# 训练日志判读手册（RSL-RL / MDPO，Go2W v1.8）

> 适用：`train_go2w_pathaware.sh` 写出的 `logs/*.log`，以及 run 目录里的
> `events.out.tfevents.*`。系统结构以 [`../specs/architecture.md`](../specs/architecture.md) 为准；
> 本文只回答“每个数字是什么意思、该怎么读”。
> 工具：[`analyze_rsl_rl_events.py`](../../skills/sru-training-analysis/scripts/analyze_rsl_rl_events.py)。

## 0. 30 秒判定顺序

1. **是否在学**：`Episode_Termination/early_termination` ↑、`Train/mean_reward` ↑、
   `Train/mean_episode_length` ↓、`Episode_Termination/base_contact` ↓、
   `Loss/explained_variance` ≥ 0.8。
2. **失败结构**：把 `early_termination / base_contact / time_out / large_pitch_angle` 当比例看，
   四项近似加和为 1；先看**谁在下降、谁没动**。
3. **失败原因**：抵达/驻留（`dwell_run_max`、`in_goal_at_timeout`）、路径
   （`invalid_seg_frac`、`blocked_episode`、`a_star_*`）、冻结（`standstill_frac`）、
   优化稳定（σ、KL、EV）。
4. **不要**用 `Metrics/robot_goal/success_rate` 判能力：它是每个 env 最近 10 局的滚动平均，
   滞后且平滑；能力看 `early_termination` 的回合占比或确定性评测。

## 1. 日志分组

| 组 | 谁写的 | 记录粒度 | 含义 |
|---|---|---|---|
| `Train/*` | RSL-RL runner | 每迭代 | 本迭代结束回合的 mean reward / episode length |
| `Episode_Reward/*` | RewardManager | 每回合 | 每个奖励项的**每回合累计收入**（已按 `dt × horizon` 归一） |
| `Episode_Termination/*` | TerminationManager | 每回合 | 每类终止占“本迭代结束回合”的比例 |
| `Metrics/robot_goal/*` | `goal_commands.py` | 每回合 | 任务诊断量，**不参与奖励、不参与终止** |
| `Loss/*` | 算法 | 每迭代 | 优化状态（value loss、KL、LR、EV） |
| `Policy/*` | 算法 | 每迭代 | 探索噪声 σ、log_std 上界 |
| `Perf/*` | runner | 每迭代 | fps、采集/学习耗时 |

`Metrics/*` 的写入路径：命令项在 `reset()` 里把本局指标对**刚结束的回合**取均值返回，
`CommandManager` 包装成 `Metrics/<term>/<name>`，runner 再对本迭代收集到的值取均值，
所以 TensorBoard 上每个点 = “本迭代结束的那批回合”的均值。

## 2. `Metrics/robot_goal/*` 全表

“更新时机”一列决定怎么读：**瞬时** = 回合结束那一步的值；**回合** = 本局累计/最大；
**历史** = 从启动起累计，从不清零。

| 指标 | 更新时机 | 含义 |
|---|---|---|
| `success_rate` | 滚动 10 局 | 每个 env 最近 10 局成功率的均值；严重滞后，只作趋势 |
| `dwell_run_max` | 回合（最大） | 本局最长**连续**驻留步数：在目标半径 0.8 m 内且体速 <0.25 m/s，离开即清零。3 步门槛下成功局恰为 3，到 3 立即终止 |
| `in_goal_at_timeout` | 历史（累计） | 每次“超时且此刻在目标半径内”+1，**从不清零**。看趋势，不能当比率 |
| `velocity_magnitude` | 瞬时 | 终止时体速（m/s） |
| `velocity_toward_goal` | 瞬时 | 终止时速度在“指向目标”方向上的投影（m/s），负=远离 |
| `distance_to_path` | 瞬时 | 终止时到跟踪路径的横向距离（m） |
| `path_progress` | 瞬时 | **最后一步**实际支付的路径米数（被 gate 拦截或回退时为 0），不是累计进度 |
| `invalid_seg_frac` | 回合（路径常量） | 路径中不可通行 segment 的占比（路径质量断言） |
| `relax_frac` | 回合 | 被 relax 门允许“切角”的 segment 占比 |
| `pinch_frac` | 回合 | 被判为夹缝/卡点的 segment 占比 |
| `blocked_episode` | 回合 | 本局路径是否被注入过“新障碍”事件（0/1） |
| `a_star_failed_frac` | 回合 | 本局最终路径是否为 A* 失败后的直线兜底（0/1），应接近 0 |
| `a_star_unplannable_frac` | 回合 | 重抽 goal 3 次后仍无解的回合（0/1）；反映地形连通性 |
| `standstill_frac` | 回合 | 本局处于停滞窗口的步数占比（2 s 内位移 <0.25 m、\|Δyaw\| <0.3 rad、且不在目标圈内） |
| `standstill_disp_m` / `standstill_dyaw_rad` | 瞬时（窗口） | 最近一个 2 s 窗口结束时的位移/偏航变化，用于标定阈值 |

## 3. `Episode_Reward/*` 怎么读

- 每项都是**一局结束时的累计收入**。`RewardManager` 对每步乘 `dt = 0.2`；函数内部标了
  “/米”“/弧度”的项已经除以 `dt`，权重就是每米/每弧度的收入。
- `time_out_penalty` 与 `episode_termination` 的权重是 **−250**，乘 `dt` 后实际一次性 **−50**；
  看到 −50 是“每次超时/撞墙”的价格，不是每步。
- **跨 run 比较必须同权重**；改过奖励表就不能拿旧曲线横比。
- 势函数项（`heading_progress_to_path`、`goal_dwell_progress` 等）有界：一回合总收入不能超过
  初始状态决定的上界；出现“越久收越多”说明势函数不封闭（见 architecture §9.2）。
- 单看一项没有意义，要看“收入/回合”：例如 `progress_along_path × 90 / 25` ≈ 完成局数。

完整表与语义见 [`../specs/architecture.md`](../specs/architecture.md) §9.1。

## 4. `Episode_Termination/*` 怎么读

- 是**比例**（本迭代结束回合中由该类终止的占比），不是绝对次数；四项近似加和为 1。
- 比例不变不代表绝对数不变：成功局变短会让“每单位经验内的回合数”变多，
  同样的比例对应更多绝对事件。
- `time_out` 是“跑满 90 s（450 步）仍未成功”的残余桶；它不降，说明有一批回合
  **始终完不成**，要去看它们卡在哪里（驻留/路径/地形），而不是继续盯这个数。

## 5. `Loss/*`、`Policy/*`、`Perf/*` 怎么读

| 指标 | 读法 |
|---|---|
| `Loss/value_function` | 随 reward 尺度变化，只看趋势稳定；突然发散先查 reward/NaN |
| `Loss/surrogate` | PPO 策略损失，正常在 0 附近小幅震荡 |
| `Loss/kl_divergence` | **MDPO 的双 actor 蒸馏 KL**（schedule=exponential 时不驱动 LR），不是 PPO 自适应 KL；持续 >0.3 要注意 |
| `Loss/explained_variance` | critic 拟合质量：>0.8 健康，<0.3 说明 value 还没学起来（通常只在开头） |
| `Loss/learning_rate` | 余弦衰减；按 `start_iter + max_iterations` 走到 1e-4 |
| `Loss/entropy_coef` | 3000 轮后到 0（schedule 里固定） |
| `Policy/mean_noise_std` | 探索 σ 的日程：0.67 → 0.55@2200 → 0.37@3600 → 0.25@5500；σ 高时别用确定性行为不足解释一切 |
| `Policy/log_std_max` | log_std 上界日程，防止探索重新变大 |
| `Perf/total_fps`、collection/learning | 吞吐与瓶颈；训练变慢先看这里 |

## 6. 常见误读

1. **指标的“哪一刻”**：瞬时指标记录的是回合结束那一步，不是整局平均。
2. **指标的“哪一批回合”**：每个点是本迭代结束回合的均值；单点波动不是学习信号。
3. **`success_rate` 滞后**：1046 envs、200 步回合时窗口约 100 轮；能力看 termination。
4. **`in_goal_at_timeout` 是累计计数器**：从不清零，且均值只取“本迭代 reset 的那部分 env”，
   会随样本组成起伏；不要把它读成“超时中在目标圈内的比例”。
5. **比例 vs 绝对数**：看 `time_out` 是否真的在恶化，用
   `time_out × (envs × steps_per_iter / ep_len)` 估算每迭代绝对次数。
6. **可比性**：`--seed` 只写 `agent_cfg.seed`，环境/地形种子仍是 `null`；不同 run 的地图与
   回合抽样不同，同轮次差 2–4 pp 属于 run 间噪声。比较时对齐轮次窗口，别拿 A 的 3000 轮比
   B 的 1000 轮。

## 7. 诊断工具

```bash
python3 skills/sru-training-analysis/scripts/analyze_rsl_rl_events.py <runA> [runB ...] \
  --steps 100,500,1000,2000,3000 --windows 950-1050,1950-2050,2950-3050
```

它读取 event + `params/env.yaml`，输出本手册之外的三组派生量：

- `comp`：每回合完成数（`early_termination` 换算）；
- `to$`：一次超时的实际价格（应约 −50）；
- `paid_m`：真正支付的路径米数；`head`：朝向势函数收入（应 ≤ π）；`near`：目标圈占用收入（应为 0）；
- `devX`：超出 1.5 m 走廊的横向距离下界。

## 8. 案例：r3 的 `time_out` 平台（2026-12-08）

背景：`2026-12-07_19-20-07_..._r3`，1046 envs、台阶 0.10–0.12 m、3 步门槛。训练地形是**固定**
的（6×30 瓦片，`curriculum: false`，难度在 [0.5, 1.0] 内按瓦片采样；`max_init_terrain_level=10`
被截到 5 行，但**没有 `update_terrain_levels` 项**，行号不会推进）。混合比例：maze .30 /
non_maze .20 / stairs .25 / pits .15 / doors .10。所以“难度课程越跑越难”**不是** plateau 的原因。

1500→3286 轮的逐迭代统计：

| 量 | 1500 轮后均值 ± σ | 斜率 /100 轮 | 结论 |
|---|---:|---:|---|
| `time_out` | 0.187 ± 0.013 | **+0.000** | 完全平台 |
| `early_termination` | 0.588，0.534→0.648 | +0.007 | 仍在涨 |
| `base_contact` | 0.222，0.281→0.159 | −0.008 | 在降 |
| `dwell_run_max` | 1.813，1.68→1.94 | +0.017 | 在涨 |
| `in_goal_at_timeout` | 20.8 ± 5.4 | −0.18 | 震荡缓降 |
| `standstill_frac` | 0.020 | +0.000 | 不是冻结问题 |

**关键推导**：成功局贡献的 `dwell_run_max` 恰好是 3（到 3 即终止）。于是失败局的平均最大驻留
=`(dwell_run_max − 3 × early_termination) / (1 − early_termination)`：

- 1500 轮后：+0.11
- 2500 轮后：+0.06
- 3000 轮后：**+0.00**

也就是说，**失败回合（摔倒和超时）几乎从未获得过一次“停稳在圈内”的步**。所以：

1. `dwell_run_max` 上升主要是**成功比例上升的算术结果**，不是失败局越来越接近成功；
2. 驻留门槛/速度门不是 `time_out` 的来源，靠调驻留判据不会把这一桶降下去；
3. 1500→3286 的进步全部来自**摔倒→成功**的转换（success +11 pp、falls −12 pp），
   `time_out` 那一桶没有发生净转换；
4. `in_goal_at_timeout` 是累计计数器，和 `time_out` 的相关性只有 +0.16（≈无），它的“下降”
   不能当作“近目标超时在减少”的证据。

**加权平均的含义（以及那两个输入不成立的更正）**：`0.25×0.55 + 0.75×0.07 ≈ 0.19` 是
“全概率”式的混合估算——如果 stairs 占 25% 的 env、stairs 回合的 timeout 率是 55%，其余 75%
只有 7%，总体就是 18.7%，与平台值吻合。它的作用只是**检验某个假设能不能解释观测到的总量**，
不是证明。对本 run 来说，这两个输入都不成立：

- 0.55 来自部署高度（0.15–0.20 m）、旧 checkpoint 的纯楼梯 Play；本 run 训练高度是
  0.10–0.12 m，A/B 实测 stairs timeout 只有 **1–2%**；
- 按 `0.25 × 0.02` 计算，stairs 只贡献约 0.5 pp；剩下 75% 的 env 需要约 **24%** 的 timeout
  才能凑到 0.187，而 A/B 里 maze/doors 只有 1–2%。

所以超时核心**不在楼梯**，更可能在 View A/B 没有覆盖的 **pits（15%）与 non_maze（20%）**、
更高难度的瓦片，或 blocked/infeasible 路径（`blocked_episode ≈ 0.11`、
`invalid_seg_frac ≈ 0.22–0.25`）。但 View A/B 只有 3 个瓦片（每类 1 个、难度随机）、60 s、
40% 下楼目标，与训练的 180 瓦片、90 s、纯上楼差异很大，A/B 的每地形比率也不能直接外推。
**真正拆分需要按地形的终止统计**；训练日志没有这个维度，赛后评测补。

**下一步**：跑完后用 `eval_policy.py` 的纯楼梯 + 混合各 n=200 评测，按地形拆分终止结构
（训练日志没有这个维度）；若超时集中在楼梯，进入手动抬高台阶的阶段，而不是继续在训练里
调超时惩罚。

## 9. 最短检查清单

- [ ] 同轮次、同配置、同奖励表再比较；记住环境种子是 `null`。
- [ ] 先看 `early_termination` 的斜率，再看失败结构，最后看单项原因。
- [ ] `Metrics` 不参与训练，只用于解释；瞬时/回合/累计三种粒度不要混。
- [ ] `time_out` 不降时，先问“这批回合有没有到达并停稳”（`dwell_run_max` 残差），
      再问“卡在哪个地形”（需要评测或诊断 run）。
- [ ] 改任何奖励/终止/路径代码后同步 `architecture.md` 并跑 arch-sync。
