# 2026-12-07 归档

这批文档都已被取代。**不要据此行动**，需要追溯历史时再查。

| 文件 | 原位置 | 为什么归档 | 现在看哪份 |
|---|---|---|---|
| `agent_doing.md` | `specs/` | B2W path-aware v2 设计稿（Stage 0–G），已全部落地到 `path_aware.py` / `prm.py` / 奖励与终止配置 | `architecture.md` §4/§5/§9/§10 |
| `v1p5_obstacle_plan.md` | `specs/` | v1.5 障碍掩码、楼梯落点、静止罚、窄门与 A* 回归设计稿，已由 v1.5–v1.6 实现 | `architecture.md` §3/§4/§9 |
| `v1p1_next_plan.md` | `specs/` | v1.1 的下一步计划与 P0 裁决；V1.1 早已完成，之后又走了 v1.2–v1.8 | `architecture.md` §9/§10；`ops/training_strategy_v1p8_2026-12-05.md` |
| `agent_do_qwen.md` | `specs/` | 另一个模型提出的 V1.1 执行手册，其中三处被证据推翻；被采纳的部分已落到代码 | `architecture.md` §7/§8；v2 设计稿见本目录 `agent_doing.md` |
| `v1p6_near_query_plan.md` | `specs/` | v1.6 near-query 方案，已实现并有单测（`tests/test_v16_nearquery.py`） | `architecture.md` §7；`rsl_rl/modules/actor_critic_sru.py` |
| `navigation_rewards.md` | `specs/` | 奖励项参考文档，§2 的 B2W 配置是 2026-11-24 的快照，早已过期 | `architecture.md` §9 奖励设计 |
| `restart_checklist_2026-12-04.md` | `ops/` | 一次性的重启快照（NVIDIA 用户态升级），任务已完成 | 无 |
