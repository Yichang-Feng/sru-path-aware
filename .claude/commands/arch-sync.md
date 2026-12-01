---
description: 把本次改动同步进 docs/specs/architecture.md（改代码后必跑）
---

把当前工作区/暂存区的改动同步进 `docs/specs/architecture.md`。

步骤：

1. **看改动**：`git diff HEAD --stat` 与 `git diff HEAD -- <相关文件>`。
   需要关注的目录：`sru-navigation-sim/isaaclab_nav_task/navigation/`、
   `sru-navigation-learning/rsl_rl/`（`tests/`、`scripts/` 除外）。

2. **定位小节**：按 `CLAUDE.md` §1 的映射表找出受影响的小节
   （§2 时序 / §3 场景 / §4 路径管线 / §5 观测 / §6 动作 / §7 网络 / §8 算法 /
   §9 奖励 / §10 终止 / §11 参数速查）。

3. **逐条核对**：对每个受影响小节，检查文档里写的**数字、结构、行为**在改动后是否仍然成立。
   不成立就改；仍然成立就不动（不要只为了让 diff 好看而改措辞）。

4. **如果改了奖励 / 观测 / 终止**，用实际配置核对一遍，不要靠记忆：
   ```bash
   PYTHONPATH="$PWD/sru-navigation-learning:$PWD/sru-navigation-sim" \
     ~/miniforge3/envs/sru-pathaware/bin/python scripts/dump_env_cfg.py
   cat /tmp/b2w_env_cfg.md
   ```
   （Isaac Kit 会吞掉 stdout，所以脚本写文件再 cat。它打印的是**实例化后**的奖励表、终止项
   `time_out` 标志、观测项顺序、动作与路径配置。）

5. **追加变更记录**：在 §14 表格末尾加一行：版本 / commit / 一句话说明。

6. **自检**：`python3 scripts/check_arch_sync.py --all`，应无输出。

汇报格式：列出改了哪几节、每节改了什么、有没有发现代码与文档不一致但本次不打算改的地方（后者单独标出来）。
