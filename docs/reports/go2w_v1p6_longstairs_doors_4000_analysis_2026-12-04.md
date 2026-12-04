# Go2W v1.6 新地形（长楼梯 + 窄门 + 空洞回放）4000 轮评测分析（2026-12-04）

> 训练：`go2w_pathaware_v1p6_unified_longstairs_doors`，2026-12-03 16:24 起跑，2026-12-04 09:22
> 停在第 4000 轮（`model_4000.pt`，30 MB）。
> 评测：`model_4000.pt`，Play 任务 `Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0`（无观测噪声、
> 无外扰、无空洞回放），地形 4×12 = 48 tiles。
> 地形与 B2W 完全统一，仅机器人 / 低层 locomotion / 相机不同：
> 10 级 × 0.30 m 踏面长楼梯（步高 15%–25%、净宽 1.35 m、两侧 0.8 m 墙）、1.1 m 窄门（10% 瓦片）、
> 5374 帧实机深度空洞回放（p_active 0.7）、实测 RealSense 相机（离地 0.498 m、16° 下俯）。

---

## 1. 训练数据（0–4000）

| iter | SR | σ | d_path | invalid | pinch | relax | early | base_contact | timeout | freeze |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.204 | 0.67 | 0.95 | 0.41 | 0.49 | 0.55 | 0.19 | 0.45 | 0.36 | 0.05 |
| 1000 | 0.248 | 0.63 | 1.03 | 0.37 | 0.48 | 0.47 | 0.28 | 0.38 | 0.35 | 0.07 |
| 1500 | 0.218 | 0.58 | 0.78 | 0.39 | 0.44 | 0.51 | 0.31 | 0.35 | 0.34 | 0.08 |
| 2000 | 0.341 | 0.55 | 0.55 | 0.33 | 0.41 | 0.45 | 0.31 | 0.35 | 0.34 | 0.06 |
| 2500 | 0.303 | 0.53 | 0.48 | 0.38 | 0.44 | 0.51 | 0.33 | 0.33 | 0.34 | 0.12 |
| 3000 | 0.414 | 0.43 | 0.58 | 0.34 | 0.44 | 0.45 | 0.41 | 0.30 | 0.29 | 0.05 |
| 3500 | 0.443 | 0.37 | 0.47 | 0.32 | 0.40 | 0.43 | 0.46 | 0.25 | 0.29 | 0.11 |
| 4000 | 0.463 | 0.37 | 0.39 | 0.35 | 0.43 | 0.50 | 0.43 | 0.25 | 0.32 | 0.06 |

与 B2W v1.6 同一迭代点（4000，旧楼梯地形）对比：

| 指标 | B2W v1.6 | Go2W v1.6（新地形） |
|---|---:|---:|
| 训练 SR | 0.504 | 0.463 |
| σ | 0.37 | 0.37 |
| invalid_seg_frac | 0.23 | **0.35** |
| pinch_frac | 0.30 | **0.43** |
| relax_frac | 0.35 | **0.50** |
| d_path | 1.11 | 0.39 |

新地形把路径"不可通行/狭窄/放宽"三项整体抬高约 10–15 个点，训练信号与旧地形不完全同分布。

---

## 2. 评测协议

| 段 | 命令参数 | 用途 |
|---|---|---|
| 主结果 | 400 局 × **48 envs** × 90 s | 48 个 env 覆盖整张 4×12 地形，分桶最稳 |
| 同口径 | 200 局 × 20 envs × 90 s | 与 B2W launcher 默认口径一致 |
| 深度消融 | 200 局 × 20 envs × 60 s，`--ablate_depth shuffle` | depth 是否仍承重 |
| 对照 | 200 局 × 20 envs × 60 s，clean | 与上一行配对的 60 s 基线（补跑） |

**重要**：每次评测进程都会重新随机生成地形（`TerrainGeneratorCfg.seed=None`，`use_cache=False`），
20 env 只覆盖 48 个 tile 中的 20 个，分桶 n 和地形本身都不同。**raw `all` SR 与跨 run 的单项对比都有
抽样方差**；主结论只用 400 局 48 env 那一行。

产物：

- `docs/evals/go2w_pathaware_v1p6_longstairs_doors_4000_90s_48env.{md,json}`
- `docs/evals/go2w_pathaware_v1p6_longstairs_doors_4000_90s_20env.{md,json}`
- `docs/evals/go2w_pathaware_v1p6_longstairs_doors_4000_60s_clean.{md,json}`
- `docs/evals/go2w_pathaware_v1p6_longstairs_doors_4000_60s_depthshuffle.{md,json}`
- `docs/reports/go2w_pathaware_v1p6_longstairs_doors_4000_per_terrain.md`（自动生成的分桶表）
- `logs/p0_stairs_tiles_go2w_v1p6.log`（楼梯 tile 的 PRM free/clearance 探针）

---

## 3. 评测结果

### 3.1 主结果（400 局 × 48 envs × 90 s）

| bucket | n | **SR** | timeout | SPL | d_path | freeze_frac(median) |
|---|---:|---:|---:|---:|---:|---:|
| **all** | 400 | **0.757** | 0.058 | 0.620 | 0.13 | 0.043 |
| doors | 80 | **0.887** | 0.000 | 0.799 | 0.13 | 0.048 |
| non_maze | 23 | 0.913 | 0.000 | 0.783 | 0.11 | 0.050 |
| pits | 150 | 0.820 | 0.020 | 0.658 | 0.12 | 0.048 |
| maze | 107 | 0.776 | 0.019 | 0.592 | 0.14 | 0.031 |
| **stairs** | 40 | **0.125** | 0.450 | 0.098 | 0.17 | 0.041 |

按生成比例 0.30 / 0.20 / 0.25 / 0.15 / 0.10（maze / non_maze / stairs / pits / doors）加权的
**固定配比 SR = 0.658**。

按计划路径最陡段分档：

| dir_z_max | n | SR | timeout | freeze_frac(median) | d_path |
|---|---:|---:|---:|---:|---:|
| < 0.2 | 370 | 0.819 | 0.016 | 0.043 | 0.13 |
| 0.2–0.35 | 1 | 0.000 | 0.000 | 0.000 | 0.17 |
| **≥ 0.35** | **29** | **0.000** | **0.586** | **0.782** | 0.19 |

按净爬升分档：`dz_net ≥ 0.2 m`（上坡）30 局 **SR 0.000**、timeout 0.60、freeze 0.785；
平路 370 局 SR 0.819；**下坡 0 局**（当前 goal 采样只会放在平台上，不会生成"下楼梯"回合）。

### 3.2 同口径（200 局 × 20 envs × 90 s）

| bucket | n | SR |
|---|---:|---:|
| all | 200 | 0.640 |
| maze | 77 | 0.844 |
| non_maze | 14 | 0.786 |
| stairs | 28 | **0.036** |
| pits | 63 | 0.571 |
| doors | 18 | 0.833 |

固定配比 SR = 0.588。pits 这一段只有 0.571，是 20 env 抽到更难地形所致（400 局口径 0.820），
不作为回归证据。

### 3.3 深度消融（60 s，clean vs shuffle）

| bucket | clean 60 s | depth shuffle 60 s |
|---|---:|---:|
| all | **0.815** | **0.580** |
| maze | 0.854 (n=82) | 0.250 (n=28) |
| non_maze | 0.931 (n=29) | 0.762 (n=21) |
| stairs | 0.143 (n=14) | 0.000 (n=22) |
| pits | 0.853 (n=75) | 0.690 (n=100) |
| doors | —（该次抽样没有 doors tile） | 0.828 (n=29) |

深度通道仍是主要信息来源（−23.5 点，和 B2W 的 −35.8 点同量级）。maze 掉得最多；doors/pits 受影响较小。
两次 60 s 评测的地形抽样不同（clean 没有 doors，maze 局数差 3 倍），所以只看方向，不看精确差值。

### 3.4 稳定性

四次独立地形抽取里，需要爬楼梯（dir_z ≥ 0.35）的回合合计 **29 + 20 + 11 + 17 = 77 局，
成功 0 局**（400 局 90 s：29；200 局 90 s：20；60 s clean：11；60 s depth shuffle：17）。
这个结论与地形抽样无关。

---

## 4. 关键发现

### 4.1 长楼梯完全没学会（0/77）

- 29 个陡坡回合：17 个 timeout、12 个提前终止；`freeze_frac` 中位 **0.782**（90 s 里站了 ~78%）；
- 中位只走了 8.5 m / 计划 20.9 m，起点距目标 14.8 m，**最近的还差 6.8 m**；
- 只有 1 局接近到 0.73 m，其余 28 局离目标 ≥3.7 m —— 大多数回合**根本没走到楼梯**就停住了；
- 楼梯 tile 上不爬坡的 10 局 SR 0.5，说明 tile 本身可用，问题在"爬"。

对比 B2W v1.6 同迭代点（旧楼梯 5×0.2 m、1.0 m 平台、无侧墙）：dir_z ≥ 0.35 的 31 局 SR 0.677，
freeze 0.03，失败方式是提前终止（摔）而不是停住。

### 4.2 路径语义回归：新平台超出 PRM free mask 的高度上限

`Prm.compute_free_mask()` 用的是固定高度区间：

```python
free = (h >= THRESHOLDS.GROUND_MIN) & (h <= THRESHOLDS.PLATFORM_MAX)   # PLATFORM_MAX = 205 (1.025 m)
free &= ~obstacle_mask
```

而 v1.6 长楼梯的平台高度是 **1.5–2.5 m（300–500 高度单位）**，于是整段平台和上半段楼梯都不在
free mask 里，clearance 直接为 0。这正是 `docs/reports/v1p1_p0_diagnosis.md` D3（2026-11-26）修过的
同一个 bug —— 当时的修法把 `(0..10)|(195..205)` 改成 `[GROUND_MIN, PLATFORM_MAX]`，上限仍然只覆盖
1.0 m 平台，长楼梯重新踩中。

证据（400 局主结果，按 tile 中位）：

| tile | invalid_frac | pinch_frac | invalid 段最小 clearance |
|---|---:|---:|---:|
| doors | **0.00** | **0.00** | 0.31 m |
| maze | 0.21 | 0.36 | 0.28 m |
| pits | 0.25 | 0.36 | 0.10 m |
| **stairs** | **0.64** | **0.71** | **0.00 m** |

`p0_stairs_tiles.py`（已适配新楼梯的高度：改用生成器的 platform mask 而不是固定 195–205 区间）
在 Go2W v1.6 Play 地形上的输出（每个楼梯 tile 一行平台统计，标签沿用脚本旧文案，数值来自
platform mask）：

```
tile 1: platform mask frac=0.201
  clearance on raised cells: p50=0.00 p90=0.00
  platform-mask cells free: 0.000   clearance p50=0.00
tile 2: platform mask frac=0.217   clearance on raised cells p50=0.00
tile 3: platform mask frac=0.188   clearance on raised cells p50=0.00
tile 4: platform mask frac=0.253   clearance on raised cells p50=0.00
```

即：**平台格在 PRM 里 100% 不是自由格、clearance 0**。后果是爬坡段全部 `seg_passable=False`：
`relax_mask` 置位、支付 gate 从 0.8 m 放宽到 1.6 m（invalid 档）、pinch 也同时命中 —— 训练时楼梯
附近的路径监督信号和旧地形不同。

**但要诚实**：pits 的 invalid 也有 0.25、clearance 0.10，SR 仍有 0.82；invalid 本身不足以解释冻结。
free mask 是必须修的缺陷（和 D3 同类、影响 gate/relax/noise 的语义），但**不一定是 0/77 的唯一原因**。

### 4.3 窄门是成功的

doors 80 局 SR **0.887**、SPL 0.799，invalid/pinch 都是 **0.00**，clearance 0.31 m。
1.1 m 门洞 + PRM 门中心线节点配对 + 强迫边全部按设计工作，没有出现旧规划器"1.0–1.2 m 不可规划"的问题。

---

## 5. 结论与下一步

### 5.1 判断

1. 新地形的**非楼梯部分**健康：doors 0.887、non_maze 0.913、pits 0.820、maze 0.776；
   深度仍然承重（shuffle −23.5 点）。
2. **长楼梯在 4000 轮完全没学会**，而且是"停住"（freeze 0.78、timeout 0.59），不是"爬失败摔下来"。
   与实机在楼梯间停住的现象一致。
3. 路径语义有一个确定要修的回归（平台高度 > PLATFORM_MAX），它至少会让楼梯附近的训练信号失真。

### 5.2 建议顺序

1. **修 free mask**（小改动、低风险）：`compute_free_mask` 的上界不应是固定 205。两个候选：
   - 用生成器给出的 `terrain._height_field_valid_mask` 作为自由格（楼梯踏面/平台都是 valid，
     侧墙是 invalid，天然正确，且不依赖高度上限）；
   - 或把上界改为"本任务采样到的最大平台高度"（2.5 m → 520），但仍需依赖 obstacle_mask 排除
     1.5–2.5 m 的障碍物，而障碍物高度区间与之重叠，不如 valid mask 干净。
   修完用同一 checkpoint 重跑 400 局，先看 `invalid_frac/pinch_frac(clearance)` 是否回落到
   maze/pits 量级；这不需要重训。
2. **确认冻结原因**（在修完 free mask 后仍为 0 的情况下）：
   - 用 `eval_policy.py --trace_out` 抓 stairs 冻结回合的 ring buffer，配合
     `scripts/analyze_freeze_trace.py` 看冻结时 policy 看到的 near/far attention 和 SRU 状态；
   - 适配 `p0_low_level_probe.py` 的楼梯模板（它现在只匹配旧 5 级 `[0,40,80,120,160,200]`），
     在 10 级新楼梯上测低层"恒定前向"的高度增益，区分"策略不走"与"低层爬不上"。
3. **续训 4000 → 6000**：建议在 free mask 修好之后再做。当前继续 9 小时，会继续用"平台不可自由通行"
   的路径信号训练楼梯行为。

### 5.3 关于坡度和下楼的说明

本轮 goal 采样只把楼梯目标放在平台上，因此**没有下楼梯回合**（dz_net ≤ −0.2 为 0 局）。
实机楼梯间上下楼都会遇到；若下楼也要覆盖，需要在 goal/spawn 采样里加"平台出生、目标在楼下"的配对。
这不在本轮范围内，列为后续。

---

## 6. 产物清单

| 文件 | 内容 |
|---|---|
| `docs/evals/..._90s_48env.{md,json}` | 主结果（400 局） |
| `docs/evals/..._90s_20env.{md,json}` | 同口径 200 局 |
| `docs/evals/..._60s_clean.{md,json}` | 60 s clean 对照 |
| `docs/evals/..._60s_depthshuffle.{md,json}` | 深度消融 |
| `docs/reports/go2w_pathaware_v1p6_longstairs_doors_4000_per_terrain.md` | 自动分桶报告 |
| `logs/p0_stairs_tiles_go2w_v1p6.log` | 楼梯 tile 的 PRM free/clearance 探针输出 |
| `scripts/eval_go2w_v1p6_4000.sh` | 可复现的评测脚本 |
