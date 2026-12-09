# docs 索引

**接手新会话 / compact 之后先读 [`specs/current_state.md`](specs/current_state.md)** —— 它只回答
"现在到哪一步了、下一步做什么、命令怎么敲"。系统结构以 [`specs/architecture.md`](specs/architecture.md)
为准，逐档训练决策见 [`ops/training_strategy_v1p8_2026-12-05.md`](ops/training_strategy_v1p8_2026-12-05.md)。
三者冲突时：**代码 > architecture.md > current_state.md**。

```
docs/
├── specs/          活文档（当前系统状态与接手说明；设计稿已归档）
├── ops/            操作手册、逐档训练策略（"怎么跑、怎么判"）
├── reports/        分析 / 诊断（"发生了什么、为什么"）—— 2026-12-07 起只留本地，不提交
├── evals/          评测输出（.md 摘要 + .json 逐回合）—— 支撑数字
├── archive/        已被取代的文档 —— 不要再据此行动，需要时只当史料
├── presentations/  汇报材料
└── papers/         参考文献
```

## 阅读顺序

| 想知道什么 | 读哪份 |
|---|---|
| 现在到哪一步、下一步做什么 | [specs/current_state.md](specs/current_state.md) |
| 系统现在是什么样（时序 / 路径管线 / 奖励 / 终止 / 参数） | [specs/architecture.md](specs/architecture.md) —— 活文档，与代码冲突时**以代码为准** |
| 逐档训练怎么判、历史结果 | [ops/training_strategy_v1p8_2026-12-05.md](ops/training_strategy_v1p8_2026-12-05.md) |
| 某一轮为什么失败 | `reports/`（本地） |
| 某个数字的出处 | `evals/` |

## specs/ —— 活文档

| 文件 | 内容 | 状态 |
|---|---|---|
| [architecture.md](specs/architecture.md) | 系统架构：时序、场景、路径管线、观测/动作、网络、算法、奖励、终止、参数速查、已知的坑 | **当前状态**；改代码必须同步并追加 §14 |
| [current_state.md](specs/current_state.md) | 交接说明：当前进度、正在跑的 run、已排除的假设、命令、纪律 | **当前**，随每个阶段更新 |

已完成的设计稿（`agent_doing.md`、`v1p5_obstacle_plan.md`）已移到
[`archive/2026-12-07/`](archive/2026-12-07/)，不再在 `specs/` 里维护。

## ops/ —— 怎么跑、怎么判

| 文件 | 内容 |
|---|---|
| [training_strategy_v1p8_2026-12-05.md](ops/training_strategy_v1p8_2026-12-05.md) | v1.8 逐档训练日志：手动分档协议、每档判定线、低噪声两轮、路径修复后的重测、当前的 bar-3 + 低台阶阶段 |
| [train_log_reading_guide_2026-12-08.md](ops/train_log_reading_guide_2026-12-08.md) | 训练日志判读：日志分组、`Metrics/robot_goal` 全表、奖励/终止/loss 的读法、常见误读、r3 的 time_out 平台案例 |

## reports/ —— 发生了什么（**不提交**）

2026-12-07 起整个目录加入 `.gitignore`：报告只留本地。已有历史报告仍在磁盘上，按版本命名：

- `v1p1_*` / `v1p2_*` / `v1p3_*` / `v1p4_*` / `v1p5*` —— B2W 时代逐轮诊断（冻结模式、势函数、终端速度门、静止罚）；
  `v1p1_p0_diagnosis`、`v1p2_early_analysis`、`v1p3_final_diagnosis`、`v1p4_freeze_diagnosis` 四份仍被
  `architecture.md` 引用，**不要删**。
- `b2w_*` —— path-aware 之前与 v1 的奖励/超时分析。
- `go2w_*` —— Go2W 时代：v1.6 长楼梯/门、深度注意力消融、楼梯爬升能力、v1.8 现状总结。

## evals/ —— 支撑数字

同名 `.md` 是摘要，`.json` 是逐回合原始数据。`--episode_length_s 90` 与训练同口径，`60 s` 只用于跨版本对比。

| 组 | 前缀 | 说明 |
|---|---|---|
| B2W 各阶段 | `phase0_*`、`v1_*`、`b2w_pathfix_v1p3/v1p4/v1p5c/v1p6_sigfix_*` | B2W 终端与路径修复期 |
| Go2W v1.6 | `go2w_v1p6_*`、`go2w_stairs_*` | 长楼梯、门、楼梯爬升探针 |
| Go2W v1.8 分档 | `go2w_v1p8_*` | 手动驻留分档、低噪声臂、纯楼梯与混合评测 |
| Go2W v1.8 修复后 | `go2w_v1p8_fix_*` | 2026-12-07 路径/地形修复后的重测（n=200，seed 7） |

## archive/ —— 已被取代，不要再据此行动

按归档日期分目录，每个目录一份 `README.md` 说明归档原因与替代文档。

## presentations/ —— 汇报

- `B2W_路径感知导航_新版改动汇报.pptx`（2026-12-03）及同名 PDF 预览。

## papers/ —— 参考文献

- Haro et al. 2026 — Path-conditioned RL-based Local Planning for Long-Range Navigation
- Yang et al. 2026 — Spatially-enhanced recurrent memory for long-range mapless navigation
