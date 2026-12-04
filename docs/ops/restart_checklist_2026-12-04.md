# 重启恢复清单（2026-12-04 09:25 CST）

> 背景：2026-12-03 18:01 手动 `apt upgrade` 把 NVIDIA 用户态升到 580.196.07，
> 但正在运行的内核仍是 6.8.0-138 + 580.178.04。重启会切到已安装的
> **6.8.0-149 + 580.196.07**（`/lib/modules/6.8.0-149-generic/kernel/nvidia-580srv/nvidia.ko`
> 已确认是 580.196.07），新旧驱动本身都没有问题。

## 1. 重启前的状态快照

### 1.1 终端（Claude 桌面版 Terminal 面板）

| tab | 标题 | 状态 | 重启后 |
|---|---|---|---|
| 0 | Terminal 1（用户） | 空闲 | 需要的话重新打开 |
| c3 | Go2W v1.6 preview 2 | 空闲（预览进程已退出） | 需要时重开（命令见 §3.5） |
| c4 | Go2W 新地形训练 | 空闲（训练已于 09:22 停在 4000） | 续训时新开 tab（§3.4） |

这些 tab 重启后不会保留；工作目录统一是 `/home/yichangfeng/sru-path-aware`。

### 1.2 训练（已停止，checkpoint 已保存）

| 项 | 值 |
|---|---|
| run 目录 | `IsaacLab/logs/rsl_rl/go2w_navigation_mdpo_pathaware_v1p6/2026-12-03_16-31-03_go2w_pathaware_v1p6_unified_longstairs_doors` |
| 停止位置 | iteration **4000 / 6000**，`model_4000.pt` 已落盘（09:22，约 30 MB） |
| 日志 | `logs/go2w_pathaware_v1p6_unified_longstairs_doors_train.log` |
| 训练 4000 轮指标 | SR 0.463、σ 0.37、d_path 0.39、timeout 0.32、base_contact 0.25、early_term 0.43 |
| 续训方式 | plain resume（**不要** `--warm_start`），从 `model_4000.pt` 续到 6000 |

### 1.3 其他进程（重启后按需恢复）

| 进程 | 端口 | 说明 | 重启后 |
|---|---|---|---|
| TensorBoard（Go2W） | 127.0.0.1:6007 | `--logdir …/rsl_rl/go2w_navigation_mdpo_pathaware_v1p6/` | §3.2 |
| TensorBoard（B2W） | 127.0.0.1:6006 | `--logdir …/rsl_rl/b2w_navigation_mdpo/` | §3.2 |
| Unsloth Studio | 127.0.0.1:8888 | `~/.unsloth/studio/unsloth_studio/bin/unsloth studio -p 8888` | §3.3 |
| NoMachine `nxnode.bin` | — | 系统/会话级，自动恢复 | 无需操作 |
| VS Code（snap）及扩展、deepseek-harness web | — | 用户自己的编辑器/服务 | 手动重开 |
| Claude 桌面版（本会话） | — | 重启后重新打开 Code 会话 | 手动 |

当前没有 ROS / rviz / 仿真进程在跑（唯一的 Isaac 进程就是上面已停的训练）。

## 2. 重启后第一件事：确认驱动对齐

```bash
nvidia-smi
uname -r
```

期望：`Driver Version: 580.196.07`，内核 `6.8.0-149-generic`。
如果 `nvidia-smi` 仍报 `Driver/library version mismatch`，说明没有启动到新内核，
用 `dpkg -l | grep linux-image` 检查，或在 GRUB 里选 6.8.0-149。

顺便可以跑一个最小 CUDA 自检（应打印 `ok`）：

```bash
/home/yichangfeng/miniforge3/envs/sru-pathaware/bin/python -c "import torch; print(torch.zeros(4).cuda().sum().item())"
```

## 3. 按顺序恢复

> 顺序很重要：**先评测，再续训**。24 GB 卡一次只能跑一个 Isaac 进程。

### 3.1 评测 model_4000（约 40–60 分钟）

```bash
cd /home/yichangfeng/sru-path-aware && ./scripts/eval_go2w_v1p6_4000.sh
```

脚本内部按顺序跑：

1. 400 局 × 48 envs × 90 s（主结果，全地形分桶）
2. 200 局 × 20 envs × 90 s（与 B2W launcher 同口径）
3. 200 局 × 20 envs × 60 s + depth shuffle（depth 是否承重）
4. `scripts/analyze_eval_buckets.py` 生成 per-tile / dir_z / dz_net 分桶报告

输出：

- `docs/evals/go2w_pathaware_v1p6_longstairs_doors_4000_90s_48env.{md,json}`
- `docs/evals/go2w_pathaware_v1p6_longstairs_doors_4000_90s_20env.{md,json}`
- `docs/evals/go2w_pathaware_v1p6_longstairs_doors_4000_60s_depthshuffle.{md,json}`
- `docs/reports/go2w_pathaware_v1p6_longstairs_doors_4000_per_terrain.md`
- 运行日志：`logs/go2w_pathaware_v1p6_longstairs_doors_4000_eval_<date>.log`

### 3.2 TensorBoard

```bash
setsid nohup /home/yichangfeng/miniforge3/envs/sru-pathaware/bin/tensorboard --logdir /home/yichangfeng/sru-path-aware/IsaacLab/logs/rsl_rl/go2w_navigation_mdpo_pathaware_v1p6/ --port 6007 >/tmp/tb_go2w.log 2>&1 &
```

```bash
setsid nohup /home/yichangfeng/miniforge3/envs/sru-pathaware/bin/tensorboard --logdir /home/yichangfeng/sru-path-aware/IsaacLab/logs/rsl_rl/b2w_navigation_mdpo --port 6006 >/tmp/tb_b2w.log 2>&1 &
```

### 3.3 Unsloth Studio（如果还需要）

```bash
setsid nohup /home/yichangfeng/.unsloth/studio/unsloth_studio/bin/python /home/yichangfeng/.unsloth/studio/unsloth_studio/bin/unsloth studio -p 8888 >/tmp/unsloth_studio.log 2>&1 &
```

### 3.4 续训 4000 → 6000（评测做完、GPU 空出来之后）

```bash
cd /home/yichangfeng/sru-path-aware && WANDB_MODE=offline CONDA_ENV_DIR=/home/yichangfeng/miniforge3/envs/sru-pathaware ./train_go2w_pathaware.sh --task Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0 --num_envs 1046 --max_iterations 6000 --seed 60 --run_name go2w_pathaware_v1p6_unified_longstairs_doors --resume --load_run 2026-12-03_16-31-03_go2w_pathaware_v1p6_unified_longstairs_doors --load_checkpoint 'model_4000\.pt' --headless --no_debug_vis 2>&1 | tee logs/go2w_pathaware_v1p6_unified_longstairs_doors_resume_2026-12-04.log
```

- `--max_iterations` 是**绝对目标**（6000），剩余轮次由 checkpoint 的 iteration 推算；
- plain resume：LR / entropy / `log_std` 尾段（4000→5500 降到 σ 0.25）按原排程继续；
- 会新建一个带时间戳的 run 目录，TensorBoard 里 run 名相同、曲线在同一个 experiment 下。

### 3.5 可选：Isaac Sim GUI 看地形

```bash
cd /home/yichangfeng/sru-path-aware && DISPLAY=:1 XAUTHORITY=/run/user/1001/gdm/Xauthority CONDA_ENV_DIR=/home/yichangfeng/miniforge3/envs/sru-pathaware ./play_go2w_pathaware.sh --task Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0 --checkpoint /home/yichangfeng/sru-path-aware/IsaacLab/logs/rsl_rl/go2w_navigation_mdpo_pathaware_v1p6/2026-12-03_16-31-03_go2w_pathaware_v1p6_unified_longstairs_doors/model_4000.pt --num_envs 4 --gui
```

## 4. 避免再次发生

长训练期间把驱动/内核包 hold 住，训练结束再放开：

```bash
sudo apt-mark hold nvidia-driver-580-server nvidia-utils-580-server libnvidia-compute-580-server linux-modules-nvidia-580-server-generic-hwe-22.04 linux-image-generic-hwe-22.04
```

```bash
sudo apt-mark unhold nvidia-driver-580-server nvidia-utils-580-server libnvidia-compute-580-server linux-modules-nvidia-580-server-generic-hwe-22.04 linux-image-generic-hwe-22.04
```

规则：**GPU 上有任务时不要 `apt upgrade`；升级后立刻重启再开任务**。
