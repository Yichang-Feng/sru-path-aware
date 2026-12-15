---
name: lab82-eval
description: 在远程 lab82（RTX 4090 D，无 DISPLAY）上对本机正在训练的 Go2W/B2W path-aware checkpoint 做隔离评测：rsync 同步代码与模型、按训练开关启动 eval_battery.sh、盯着 lab82 的不稳定 CPU 做监控/重试、回收 scoreboard；也涵盖用 play.py --video 渲染效果视频。
---

# lab82 远程评测

规范全文见 `docs/ops/eval_protocol.md` §10；这里是最小操作清单。lab82 上 CPU 不稳定，进程可能无
traceback 死亡或卡死，**启动后必须监控到 manifest 生成，失败/缺测项要逐项重试**。

## 固定信息

- `ssh lab82`（10.8.8.82，user `jinchenli`），RTX 4090 D 24 GB，32 CPU
- 远程环境：`ENV_DIR=/home/jinchenli/anaconda3/envs/sru-pathaware`（必须显式传）
- 远程工作区：`~/sru-path-aware`（非 git，改代码后必须 rsync）
- 远程 ssh 无 DISPLAY，但 Xorg 在 `:1`；**2026-12-15 实测 lab82 上 `play.py --enable_cameras` 仍会在 AppLauncher 阶段 segfault（viewport texture/hydra），GUI 模式也会卡住**；看效果用 `trace_episodes.py` + `scripts/plot_trace_video.py`

## 步骤

1. **同步代码**（本机仓库根目录，checksum 只传内容差异）：
   ```bash
   rsync -avz --checksum --exclude='__pycache__/' --exclude='*.pyc' --exclude='.pytest_cache/' \
     --exclude='logs/' --exclude='wandb/' --exclude='output/' --exclude='videos/' \
     sru-navigation-sim sru-navigation-learning scripts \
     play_go2w_pathaware.sh play_b2w_pathaware.sh train_go2w_pathaware.sh \
     lab82:~/sru-path-aware/
   ```
2. **同步模型**：把 `IsaacLab/logs/rsl_rl/go2w_navigation_mdpo_pathaware_v1p6/<run>/model_<N>.pt`
   rsync 到远程同名 run 目录（~30 MB）。
3. **远程单测**：`PYTHONPATH="$PWD/sru-navigation-learning:$PWD/sru-navigation-sim"
   /home/jinchenli/anaconda3/envs/sru-pathaware/bin/python -m pytest sru-navigation-sim/tests -q`
4. **启动前确认**：
   - 远程 `nvidia-smi` 空闲，且没有残留 `eval_policy.py` / `eval_battery.sh`；
   - 导出与**训练时一致**的开关（phase4 必须 `GO2W_ACTOR_LOCAL_ONLY=1 GO2W_WORLD_PATH=1`，
     否则 actor 观测维度 2600/5793 对不上或跑错布局）；
     `eval_battery.sh` 自己会设 `GO2W_ASTAR_MODE=grid_fallback GO2W_DETOUR_REWARD=1` + dwell 3。
     **默认用 `--parallel 2` 提高效率**：4090D 上 mixed/maze/C1 每项约 **7.6–7.8 GiB**，两项并行
     约 15.5 GiB，远低于 24 GB；stairs(B1/B2) 约 12 GiB，脚本的显存门控会自动等空位/串行，不会 OOM。
     空卡且每项都小才考虑 `--parallel 3`（三项 7.8 GiB 会超过 24 GB，脚本门控通常会挡下第三项）。
     启动前先看 `nvidia-smi`：按“已有任务 + 新任务 ≈ ≤20 GiB”预算；若同时手动跑别的 eval，
     不要再叠加第三个 7.8 GiB 任务。仅当并行导致 CPU 抖动/崩溃次数明显升高时退回 `--parallel 1`。
5. **detach 启动**（见 eval_protocol §10.3 完整命令）：`setsid nohup env ENV_DIR=... <训练开关>
   scripts/eval_battery.sh --checkpoint <远程 abs 路径> --tag <run短名>_iter<N> --parallel 2
   > logs/eval_battery_<tag>.log 2>&1 < /dev/null &`
6. **监控（必做）**：循环检查 `pgrep -f "eval_battery.sh.*<tag>"`、日志最后一行、manifest 是否生成，
   约 20 s 一次；可用本机 Monitor 起 until-loop 到 `docs/evals/<tag>_manifest.json` 出现。
   判成功 = 每项 `*_seed7.json` 存在且非空 + manifest rc=0（不能只看退出码）。
7. **失败/缺测重试**：读 `logs/eval_battery_<tag>.log` 与单项 `logs/eval_<tag>_<test>.log`；
   `nvidia-smi` 清残留；用**同一 tag** 重跑缺失项
   `scripts/eval_battery.sh --checkpoint <同一 ckpt> --tag <tag> --tests A1,B2 --parallel 2`；
   日志 mtime >10 min 不动且 GPU 不活跃视为卡死，kill 后重跑该项。
8. **回收**：rsync 远程 `docs/evals/<tag>*` 和 `logs/eval_<tag>_*` 回本机；把
   `docs/evals/<tag>_scoreboard.md` 路径写进 `docs/specs/current_state.md`。
9. **可视化**（可选）：lab82 的 RTX 视频/GUI 路径不可用（见上）；用 headless `trace_episodes.py`
   导出轨迹 `.npy`，回本机 `python scripts/plot_trace_video.py trace.npy --out videos/xxx.mp4`。不要在本机训练 >13 GiB 时并发 Isaac 仿真。
