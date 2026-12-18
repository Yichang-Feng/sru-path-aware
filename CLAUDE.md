# sru-path-aware — 工作约定

B2W 双轮足机器人的 path-aware 导航 RL 工作区（IsaacLab + rsl_rl/MDPO）。
`docs/specs/architecture.md` 是**当前系统状态**的唯一描述；`docs/reports/` 是每一轮失败的分析。
**接手新会话 / compact 之后先读 `docs/specs/current_state.md`**（进度、正在跑的 run、下一步、命令）；
`docs/README.md` 是文档索引，`docs/archive/` 里的东西不要再据此行动。

## 1. 改代码必须同步架构文档（强制）

改了下面任何一类东西，**在同一个 commit 里**更新 `docs/specs/architecture.md` 的对应小节，
并在 **§14 变更记录**追加一行（版本 / commit / 内容）：

| 改了 | 更新 |
|---|---|
| `mdp/rewards.py`、`navigation_env_cfg.py` 的奖励项 | §9 奖励设计 |
| `mdp/terminations.py`、成功判据 | §10 终止与度量 |
| `mdp/observations.py`、观测项顺序或维度 | §5 观测（**同时改 `path_length` 与网络断言**） |
| `mdp/navigation/{prm,path_generator}.py`、`config/path_aware.py` | §4 路径管线 |
| `mdp/navigation/actions/` | §6 动作 |
| `rsl_rl/modules/actor_critic_sru.py` | §7 网络 |
| `rsl_rl/algorithms/*`、`config/b2w/agents/rsl_rl_cfg.py` | §8 算法、§11 参数速查 |
| `navigation_env_cfg.py` 的时序/场景、`terrains/` | §2 时序、§3 场景 |

提交前自检：`python3 scripts/check_arch_sync.py --staged`。
`.githooks/pre-commit` 也会跑同一个检查并拒绝缺文档的提交（确实是纯注释/格式化时用
`ARCH_SKIP=1 git commit ...`）。

**更新文档的判断标准**：文档里写的那个数字/结构/行为，改完之后还对不对。对就不改，不对就必须改。

## 2. 其它约定

- 改训练代码前，先用一句话写清 **why / how / risk & rollback**。
- **新训练优先用 PPO**（2026-12-18 决定）：Go2W path-aware v1.6 用
  `Isaac-Nav-PPO-Go2W-PathAware-V1p6-v0`（`Go2WNavPPORunnerPathAwareV1p6Cfg`），B2W 用
  `Isaac-Nav-PPO-B2W-v0`；`*-MDPO-*` 只用于加载/续训旧 checkpoint 或明确标注的对照实验。
- 单测：`PYTHONPATH="$PWD/sru-navigation-learning:$PWD/sru-navigation-sim" ~/miniforge3/envs/sru-pathaware/bin/python -m pytest sru-navigation-sim/tests -q`
  （当前 186 条；改奖励/终止/势函数必须新增或更新对应断言，且要验证新断言在旧实现上会失败）。
- 训练日志分析走 `skills/sru-training-analysis`；分析阶段不要顺手改训练配置。
- 不要并发起第二个 Isaac 仿真（24 GB 卡，1046 envs 占 13.6 GB，先启动的会被搞死）。
- `sru-navigation-sim` 与 `sru-navigation-learning` 的上游是 ETH 的项目；B2W 的改动集中在
  `navigation/config/b2w/`、`config/path_aware.py` 和 `mdp/`，Go2W 走 legacy 管线，不要串。
