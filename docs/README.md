# docs 索引

按用途分四类，外加参考文献。**读的顺序通常是 `specs` → `reports` → `evals`**：先看要做什么，
再看发生了什么、为什么，最后看支撑数字。`archive/` 放已被取代的文档——**不要再据此行动**，
需要时只当史料查证。

```
docs/
├── specs/      规格 / 计划（活文档 + 已完成的设计稿）  —— "要做什么、现在是什么样"
├── reports/    分析 / 诊断                            —— "发生了什么、为什么"
├── evals/      评测与实测输出                          —— 支撑数字（.md 摘要 + .json 逐回合）
├── archive/    已被取代的文档                          —— 不要再据此行动
└── papers/     参考文献
```

## 现状入口（先读这三份）

| 想知道什么 | 读哪份 |
|---|---|
| 系统现在是什么样（时序 / 路径管线 / 奖励 / 终止 / 参数） | [specs/architecture.md](specs/architecture.md) —— 活文档，与代码冲突时**以代码为准** |
| 现在在做什么、哪些问题开着 / 关着 | [specs/v1p5_obstacle_plan.md](specs/v1p5_obstacle_plan.md) 顶部「状态总览（2026-12-01）」 |
| 最近一轮训练到底怎么样 | [reports/v1p5c_final_analysis_2026-12-01.md](reports/v1p5c_final_analysis_2026-12-01.md) |

> 版本前缀：`v1` 首次全量（目标旅馆那轮）→ `v1.1` 清零接近奖励 + 朝向势函数 →
> `v1.2` 势函数有界 + 超时罚 dt 修正 + 走廊放宽 → `v1.3` 势函数封口 + 驻留分步支付 + 出口同价 →
> `v1.4` 终端速度门 + 半径 0.8 m → `v1.5` 真实障碍物 / 楼梯落点 / 静止罚。

## specs/ —— 要做什么

| 文件 | 内容 | 状态 |
|---|---|---|
| [architecture.md](specs/architecture.md) | 系统架构（活文档）：时序、场景、路径管线、观测/动作、网络、算法、奖励、终止、参数速查、已知的坑 | **当前状态**；每次改代码同步更新并追加 §14 |
| [v1p5_obstacle_plan.md](specs/v1p5_obstacle_plan.md) | v1.5 方案 + 状态总览：障碍物掩码、楼梯落点、静止罚、窄门阻断、A* 回归、下一步排序 | **在做**（`model_2999` 的 3000 轮结果已回填，v1p5d 续训中） |
| [navigation_rewards.md](specs/navigation_rewards.md) | 导航奖励项参考：语义、量级、陷阱；Go2W reward helper 说明 | 参考；**§2 的 B2W 配置是 2026-11-24 快照，已过期**，现行见 architecture §9 |
| [agent_doing.md](specs/agent_doing.md) | B2W path-aware v2 重设计规格（Stage 0–G），v1.0 正文冻结 | 历史设计稿；附录 A 曾是系统全貌，现已被 architecture.md 取代 |
| [agent_do_qwen.md](specs/agent_do_qwen.md) | V1.1 执行手册（另一个模型提出） | 历史提案：部分采纳、三处被证伪（裁决见 `v1p1_next_plan.md` §0） |
| [v1p1_next_plan.md](specs/v1p1_next_plan.md) | V1.1 下一步计划（qwen 文档梳理 + P0 裁决） | 已完成 |

## reports/ —— 发生了什么

### 当前版本

| 文件 | 内容 |
|---|---|
| [v1p5c_final_analysis_2026-12-01.md](reports/v1p5c_final_analysis_2026-12-01.md) | **v1.5c 3000 轮**：静止罚首次触发但只抓得住"被卡住"；同轮次与 v1p4 打平（0.765）；撞车翻倍且集中在 pits；曲线未收敛 |
| [v1p5_checkpoint_comparison_2026-11-30.md](reports/v1p5_checkpoint_comparison_2026-11-30.md) | 该从 `model_3999` 还是 `model_1000` 续训 + **σ 被 clamp 上限重开**（0.37 → 0.93）的机制 |
| [b2w_pathfix_v1p5c_post_training_eval_2026-11-30.md](reports/b2w_pathfix_v1p5c_post_training_eval_2026-11-30.md) | v1.5c 自动评估摘要（`post_train_eval_b2w.sh` 生成：到达率 / 转化率 / 圈内速度） |

### v1.4

| 文件 | 内容 |
|---|---|
| [v1p4_training_report_2026-11-30.md](reports/v1p4_training_report_2026-11-30.md) | **终端解决了**：干净完成率 0.815、到达 → 完成 0.99 |
| [v1p4_freeze_diagnosis_2026-11-30.md](reports/v1p4_freeze_diagnosis_2026-11-30.md) | **第二个失败模式：看到就停**。超时全是冻结、`d_path_at_freeze` 0.28–0.41、深度打乱消融 0/200 超时 |
| [v1p4_probe_ab_2026-11-27.md](reports/v1p4_probe_ab_2026-11-27.md) | 静态障碍物探针 A/B（走廊宽度、VAE 潜特征敏感性） |
| [b2w_pathfix_v1p4_post_training_eval_2026-11-28.md](reports/b2w_pathfix_v1p4_post_training_eval_2026-11-28.md) | v1p4 自动评估摘要（脚本生成） |

### v1.3 及更早

| 文件 | 内容 |
|---|---|
| [v1p3_final_diagnosis_2026-11-28.md](reports/v1p3_final_diagnosis_2026-11-28.md) | 目标处来回摆，不是"变差" |
| [v1p3_model1000_eval_2026-11-27.md](reports/v1p3_model1000_eval_2026-11-27.md) | 到达不是瓶颈、停稳是；**深度通道承重**。当前 eval 判据的出处 |
| [v1p2_early_analysis_2026-11-27.md](reports/v1p2_early_analysis_2026-11-27.md) | v1.2 早期读数：修复生效的指纹 + 200 轮拐点 |
| [v1p1_training_analysis_2026-11-27.md](reports/v1p1_training_analysis_2026-11-27.md) | v1.1 全量：势函数被采空（15.4 vs π）、超时罚实际只有 −10 |
| [v1p1_p0_diagnosis.md](reports/v1p1_p0_diagnosis.md) | P0 诊断 D1–D8：低层能力、冻结/倒走占比、invalid 分桶、free mask 根因 |
| [phase0_baseline_report.md](reports/phase0_baseline_report.md) | Stage 0 实测 M1–M5 + v1.0 实施验收（§3/§5/§6 为 v1.0 口径，见文首提示） |
| [b2w_pathfix_v1_final_report.md](reports/b2w_pathfix_v1_final_report.md) | v1 全量分析：目标旅馆、路径跟踪、现场两个失效模式 |
| [b2w_timeout_penalty_analysis_2026-11-23.md](reports/b2w_timeout_penalty_analysis_2026-11-23.md) | path-aware 之前：加了超时罚仍站着不动（dt 折扣问题的前身） |
| [b2w_reward_recalibration_2026-11-24.md](reports/b2w_reward_recalibration_2026-11-24.md) | path-aware 之前的奖励重标定 |
| [go2w_training_analysis_2026-11-24.md](reports/go2w_training_analysis_2026-11-24.md) | Go2W 训练分析（legacy 线，仅作参考） |

## evals/ —— 支撑数字

命名约定：同名 `.md` 是摘要，`.json` 是逐回合原始数据（复核报告里每个数用）。
`--episode_length_s 90` 与训练同口径，`60 s` 只用于与更早的评测对比。

| 组 | 文件 | 说明 |
|---|---|---|
| 旧基线 | `phase0_baseline_60s_dwell`、`phase0_measurements`、`v1_*`、`v1p1_*` | v1 / v1.1 时代的验收基线（驻留口径 SR 0.480 等） |
| v1.3 | `v1p3_model1000_{baseline,90s,depthshuffle}`、`v1p3_1000_eval`、`v1p3_model2000_90s`、`b2w_pathfix_v1p3_final_*` | 终端问题定位期 |
| v1.4 | `b2w_pathfix_v1p4_{2000,3000}_90s`、`b2w_pathfix_v1p4_final_{60s,90s,depthshuffle}` | 终端修复验证 |
| v1.5 对照 | `v1p5cmp_v1p4_3999_90s`、`v1p5cmp_v1p5_1000_90s`、`v1p4_3000_90s` | 选 checkpoint / 同轮次对照 |
| v1.5c | `b2w_pathfix_v1p5c_{1000,2000}_90s`、`b2w_pathfix_v1p5c_final_{60s,90s,depthshuffle}` | 本轮 3000 轮的三档结果 |

产出命令：`sru-navigation-sim/scripts/eval_policy.py`（逐回合 eval）、
`post_train_eval_b2w.sh`（训练后自动编排：中途检查点 + 最终三组 + 摘要）。
读训练日志用 `skills/sru-training-analysis/`（按 run 自己的 `params/env.yaml` 换算 + 四条不变量检查）。

## archive/ —— 已被取代，不要再据此行动

| 文件 | 取代者 |
|---|---|
| [v1p3_early_analysis_2026-11-27.md](archive/v1p3_early_analysis_2026-11-27.md) | `reports/v1p3_final_diagnosis_2026-11-28.md`（511 轮时的中途读数） |
| [v1p3_eval_1000_2026-11-27.md](archive/v1p3_eval_1000_2026-11-27.md) | `reports/v1p3_model1000_eval_2026-11-27.md`（同一 checkpoint 的 60/90/深度打乱三组） |
| [v1p4_static_obstacles_plan.md](archive/v1p4_static_obstacles_plan.md) | `specs/v1p5_obstacle_plan.md`（v1.4 设计稿从未实施，v1.5-F2 才落地） |
| [b2w_path_aware_handoff_2026-11-25.md](archive/b2w_path_aware_handoff_2026-11-25.md) | `specs/agent_doing.md` 附录 A（奖励口径早已改写） |
| [b2w_pathfix_v1_training_analysis_2026-11-26.md](archive/b2w_pathfix_v1_training_analysis_2026-11-26.md) | `reports/b2w_pathfix_v1_final_report.md`（结论复核，三处被证伪） |
| [phase0_baseline_60s.md](archive/phase0_baseline_60s.md) / [90s](archive/phase0_baseline_90s.md) | `evals/phase0_baseline_60s_dwell.md`（锁存口径 → 驻留口径） |

## papers/ —— 参考文献

- Haro et al. 2026 — Path-conditioned RL-based Local Planning for Long-Range Navigation
- Yang et al. 2026 — Spatially-enhanced recurrent memory for long-range mapless navigation
