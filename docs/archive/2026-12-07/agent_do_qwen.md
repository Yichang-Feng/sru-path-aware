**局部路径 = 前方 2 m、5 个点；全局路径 = 15 个点；5 个局部点作为图像 cross-attention 的多 token query**。三项机制（Near-Query、路径 Dropout、多头分工）合并为一次架构改动，命名为 `v1p6_nearquery`。

方案的核心取舍：**尽量做成"初始化时函数保持"的权重手术**——除了 query 内容本身的变化，网络在 resume 那一刻的计算与 model_4000 逐位一致，把分布漂移压缩到最小，让 2000 轮续训只负责"重新接线注意力"，而不是重建整个策略。

---

## 0. 总体数据流与维度

```
obs(2657) = [proprio 17 | global path 60 | local path 20 | depth 2560]
                │              │               │
                │              └──────┬────────┘
                │                     ▼
                │            PathEncoder(20 wp) ──► path_embed(32) ──┐ (post-SRU)
                │                     ▲                              │
                │            path dropout mask (p=0.2, 按 episode)    │
                ▼                                                    │
   depth tokens(40×64) ── self-attn+FFN（不变）──► x                  │
                │                                                    │
   far query:  info_proj(proprio17[含goal]) ──► heads 0,1 (2×16) ─► far_out(64)
   near query: info_proj([proprio12, wp_i(4), d_path]) ×5 ─► heads 2,3 ─► pool ─► near_out(64)
                │                                                    │
        image_feat = far_out + near_out (64)                         │
                ▼                                                    │
   SRU([image_feat, proprio17]) ──► rnn_out(512) ──► cat[path_embed] ─┘ ──► head(544→3)
```

| 量 | 旧 (v1p5d) | 新 (v1p6) |
|---|---|---|
| actor obs | 2697 | **2657** = 17+60+20+2560 |
| critic obs | 5834 | **5794** = 17+80+1+3136+2560 |
| `path_length` / PathEncoder `max_len` | 120 / 30 | **80 / 20** |
| 图像 cross-attn | 1 query × 4 头 | far: 1 query × 2 头；near: **5 query × 2 头** |
| SRU 输入 / head 输入 | 81 / 544 | **81 / 544（不变）** |

SRU、`linear_dropout_actor`、actor MLP、critic 全部形状不变——这是刻意的，`memory_a` 里存的"楼梯历史"表征得以完整保留。

---

## 1. Sim 侧：观测重构

### 1.1 `path_generator.py::MultiPath.get_path_local`

现接口 `get_path_local(horizon_m)` 固定重采样为 `num_smooth_points=15`、等弧长、含起点（wp0 在零距离处方向退化，§7 的 `[-0.05,0.03,0.998]`）。改为：

```python
def get_path_local(self, horizon_m: float = 2.0, num_points: int = 5,
                   include_start: bool = False, raw_log_distance: bool = True):
    # 弧长采样点：s_i = (i+1) * horizon_m / num_points  → 0.4 / 0.8 / 1.2 / 1.6 / 2.0 m
    # direction = (p(s_i) - root) / ||·||；第4维 = log(1 + d_i)（raw，不除 c）
```

三个要点：

- **排除 s=0**：5 个点落在 0.4–2.0 m，前两个点正好罩住 §7 实测的 0.3–0.8 m 甜区，且彻底避开 wp0 的方向奇异。
- **raw log 距离**：`observations.py` 的 docstring 写明局部路径目前用 "normalised log distance"（Haro 式 (5–6) 的 `c = max(log(1+d_i))` 归一化），而 goal 命令第 15 维是 **raw** `log(1+d)`（`goal_commands.py::_update_command`）。query token 要复用 `info_proj` 对第 15 维的已学语义，必须同尺度。2 m 内 `log(1+d) ∈ [0.34, 1.10]` 天然有界，归一化已无必要。**请在实现时核对 `get_path_local` 内部 c 是按局部子集还是全路径取的**——无论哪种，统一改 raw 即可。
- 全局路径 `get_all_tensors()`（15×4）不动。

### 1.2 `config/path_aware.py`

```python
LOCAL_PATH_HORIZON_M = 2.0
LOCAL_PATH_NUM_POINTS = 5

def local_path_term():
    return ObsTerm(
        func=mdp.generated_path_local_reshaped,
        params={"command_name": "robot_goal", "flatten": True,
                "horizon_m": 2.0, "num_points": 5,
                "include_start": False, "raw_log_distance": True},
        noise=DeltaTransformPathNoiseCfg(rotation=0.05, translation=0.15,
                                         noise_prob=0.1, remove_dist=False),
    )
```

**噪声必须缩**：原局部项 translation=0.5 m，对 0.4 m 的近点是 125% 的相对扰动，query 锚点会抖到不可用。局部项降到 0.15 m / 0.05 rad；全局项维持 0.5/0.1。`insert_obs_terms` 的位置插入逻辑不动（`distance_to_path` 仍在 proprio 块尾、`target_path_local` 紧跟 `target_path`），`[proprio, path, image]` 位置切分契约保持。

### 1.3 agent 配置（`RslRlPpoActorCriticCfg`）

`path_length: 120 → 80`。新增字段**同时声明在 cfg 类和 `ActorCriticSRU.__init__`**（仓库历史上 `**kwargs` 静默吞参的教训，MDPO 的 `log_std_schedule` 同款处理）：

```python
near_query_num_points: int = 5
near_query_horizon_m: float = 2.0
path_dropout_prob: float = 0.2
attn_head_split: tuple = (2, 2)   # (far, near)
```

奖励、终止、`focus_goal_prob=0.2`、路径类别 `[0.60,0.25,0.05,0.10]` 全部不动——本次只改观测与网络，进度奖励读的是全路径 metrics，与局部观测无关；`heading_progress_to_path` 的 1.5 m lookahead 是奖励侧独立量，也不受影响。

---

## 2. 网络侧：多头分工 + 多 token Near-Query

### 2.1 关键结构决定：加性头组拆分（可精确权重手术）

`nn.MultiheadAttention` 的所有头共享同一 query 序列，无法让不同头看不同 query。因此把现有 4 头 cross-attn **拆成两个 2 头子注意力**，并利用 `out_proj` 的线性性做加性合并：

旧计算 = `W_out[:, 0:32] @ heads01 + W_out[:, 32:64] @ heads23 + b_out`

新计算 = `far_out_proj(heads01(q_goal)) + near_out_proj(pool(heads23(q_wp×5)))`，其中 far 的 bias 取旧 `b_out`、near 取 0。**当 5 个 near query 都等于 goal 且 pool=mean 时，新旧逐位相等**——这就是 resume 的函数保持性质。

`networks/sru_memory/attention.py` 新增：

```python
class HeadGroupCrossAttention(nn.Module):
    """2 heads × 16 dim；out_proj 输出 64 维 partial（加性分支）。"""
    def __init__(self, embed_dim=64, num_heads=2, head_dim=16):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, head_dim
        self.q_proj = nn.Linear(embed_dim, num_heads * head_dim)   # 32×64
        self.k_proj = nn.Linear(embed_dim, num_heads * head_dim)
        self.v_proj = nn.Linear(embed_dim, num_heads * head_dim)
        self.out_proj = nn.Linear(num_heads * head_dim, embed_dim) # 64×32

    def attend(self, q, x, key_padding_mask=None):
        # q:(B,T,64)  x:(B,N,64) → heads:(B,T,32), weights:(B,2,T,N)
        B, T, _ = q.shape; N = x.shape[1]
        q = self.q_proj(q).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        if key_padding_mask is not None:
            logits = logits.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        w = logits.softmax(-1)
        heads = (w @ v).transpose(1, 2).reshape(B, T, -1)
        return heads, w


class NearFarCrossAttentionFuseModule(nn.Module):
    def __init__(self, image_dim=64, info_dim=17, num_near_tokens=5,
                 spatial_dims=(1, 5, 8)):
        super().__init__()
        # self_attn / ffn / norm1 / norm2 / pos_encoding / info_proj：
        # 与 CrossAttentionFuseModule 完全相同（权重直接拷贝）
        ...
        self.far_attn  = HeadGroupCrossAttention(64, 2, 16)
        self.near_attn = HeadGroupCrossAttention(64, 2, 16)
        self.near_pool = nn.Linear(num_near_tokens * 32, 32)  # 初始化为 mean
        # path 缺失时的前向虚拟锚点：dir=(1,0,0), log1p([0.4,0.8,1.2,1.6,2.0])
        self.register_buffer("near_fallback", self._make_fallback(num_near_tokens))

    def forward(self, img, info, local_wp, path_mask=None):
        x, key_mask = self._encode_tokens(img)      # 原 self-attn+FFN 管线，(B,40,64)
        B = x.shape[0]

        # far：1 token，完整 17 维（含最终目标）——语义与旧 query 完全一致
        q_far = self.info_proj(info).unsqueeze(1)
        far_heads, _ = self.far_attn.attend(q_far, x, key_mask)
        far_out = self.far_attn.out_proj(far_heads).squeeze(1)      # (B,64)

        # near：5 token，每个 = [proprio12, wp_dir3, log1p(d_wp), d_path] = 17 维
        wp = local_wp
        if path_mask is not None:
            wp = torch.where(path_mask.bool().unsqueeze(-1), self.near_fallback.expand(B, -1, -1), wp)
        info_near = torch.cat([
            info[:, :12].unsqueeze(1).expand(B, 5, 12), wp,
            info[:, 16:17].unsqueeze(1).expand(B, 5, 1)], dim=-1)   # (B,5,17)
        q_near = self.info_proj(info_near.reshape(B * 5, 17)).view(B, 5, 64)
        near_heads, _ = self.near_attn.attend(q_near, x, key_mask)  # (B,5,32)
        pooled = self.near_pool(near_heads.reshape(B, -1))          # (B,32)
        near_out = self.near_attn.out_proj(pooled)                  # (B,64)

        return far_out + near_out                                   # (B,64)
```

设计说明：

- **near token 的 17 维布局与旧 info 逐槽对齐**（goal_dir→wp_dir，goal_logdist→wp_logdist），`info_proj` 共享且原样拷贝。far 头拿到的是它训练时的原始输入；near 头拿到的正是 §7 零样本实验里那个"+0.2 m/s"的干预——现在变成永久、可训练、5 点版本。
- **`near_pool` 初始化为 mean**：`W = (1/5)·[I₃₂ I₃₂ I₃₂ I₃₂ I₃₂]`（32×160），bias=0。初始化时等价 mean-pool（函数保持），训练后可学出按弧长位置区分 5 个读出——"0.4 m 那格是台阶沿、1.6 m 那格是平台"这类信息靠 concat 保序，mean 会抹掉。
- **far/near 分工是结构强制的**：far 头永远只见 goal query，near 头永远只见近点 query，不存在单 query 下"看远还是看脚下"的梯度竞争。注意"近场头主导速度输出"不是结构保证而是下游学出来的——但 §3 的 dropout 给了它必须学出来的压力。
- 新增参数仅 `near_pool` 5152 个；其余全部来自旧权重切片。

### 2.2 `actor_critic_sru.py::process_actor_input`

```python
other_obs = observations[..., : -self.num_image_features * self.num_cameras]
path_obs  = other_obs[..., -self.path_length:]          # 80
local_wp  = path_obs[..., -20:].reshape(-1, 5, 4)
other_obs = other_obs[..., : -self.path_length].reshape(-1, 17)

if path_mask is not None:                               # (B,1)
    keep = 1.0 - path_mask
    path_obs = path_obs * keep
    other_obs = other_obs.clone()
    other_obs[:, 16] = other_obs[:, 16] * keep[:, 0]    # d_path 置零；goal(12:16)保留

image_features = self.attn_image_net(image_input, other_obs, local_wp, path_mask)
combined = torch.cat([image_features, other_obs], dim=-1)   # 81，SRU 不变
...
path_embed = self._encode_path(self.attn_path_net, path_obs, ...)  # 20 wp
```

**critic 不动**：`attn_critic_image_net` / `attn_height_net` 保持原 4 头单 query（goal）模块，仅 obs 维度与 `path_length` 随配置变化。非对称设计下 critic 有 height scan，不需要也不应该做 near-query 手术。

### 2.3 PathEncoder

`max_len 30→20`。正弦 PE 是前缀一致的：新 buffer = 旧 `pe[:20]`，精确切片即可。`input_linear / self_attn / ffn / latent_query / cross_attn` 全部原样拷贝。全局 15 点占位置 0–14、局部 5 点占 15–19，网络靠位置 + 距离尺度（raw log ≤1.1 vs 全局 ~2–3.4）区分两段；可选加一个 2×32 的 learned segment embedding，首版不加，减少变量。

---

## 3. 路径 Dropout（机制解耦）

这是针对 §9 根因（"路径给了方向 → 图像注意力没有定位压力"）的直接干预，也是 Haro §V-E "missing path 时退化为 baseline 探索"能力的显式训练化。

**规则**（actor-only，按 episode 一致，p=0.2）：

| 被 mask 的量 | 处理 | 理由 |
|---|---|---|
| 全局 60 + 局部 20 | 置零 | PathEncoder(0) 是一个确定的"无路径"常向量，策略学会识别 |
| `d_path`（proprio[16]） | 置零 | 无路径则无横向误差 |
| near query 5 点 | 换成前向虚拟点 `(1,0,0), log1p(0.4..2.0)` | **关键**：不能退化成纯本体 query（前一轮已论证那是死路）；前向锚点保住近场空间结构，§7 实测 forward+log(1.5) 有效 |
| goal（proprio[12:16]） | **保留** | goal 不是路径；无路径 episode = 原版 SRU + 前向近场锚点，方向必须靠视觉+goal，正是 Go2W 式压力 |
| critic 路径 | 不 mask | 非对称，价值估计用全信息 |

**为什么按 episode 而非按 step**：路径在 episode 内固定（Haro 的设计假设），且 on-policy 更新时重算 log-prob 必须与 rollout 一致——随机 per-forward mask 会破坏 PPO 比率。所以**完全照抄 TC-Dropout 的管线**（仓库已验证的模式）：

- `ActorCriticSRU.get_path_masks() / reset_path_masks()`，mask 在 runner 里 `dones` 处以 p=0.2 重采样；
- `RolloutStorage` 增加 `path_masks`（num_steps × num_envs × 1），generator 随 batch yield；
- `MDPO` 的两个 DML actor **共享同一 mask**（否则 KL 蒸馏项在比较两个不同观测下的分布）；
- 涉及文件：`rsl_rl/storage/rollout_storage.py`、`rsl_rl/runners/on_policy_runner.py`、`rsl_rl/algorithms/ppo.py`、`mdpo.py`、`modules/actor_critic_sru.py`。

**Gating 作为二期可选项**（Haro §VI-C 的设想）：`gate = σ(Linear(rnn_out)) ∈ R³²` 逐维调制 `path_embed`，让"最近经验说路径不可信"时降权路径。首版不做——dropout 已提供压力，gate 引入新自由度会混淆归因；若 v1p6 出现"平地过度依赖路径、infeasible 段撞墙"再加。

---

## 4. checkpoint 手术脚本（resume 的核心）

新增 `scripts/surgery_v1p6.py`，对 `model_4000.pt`：

```python
Wq, Wk, Wv = old["attn_image_net.cross_attn.in_proj_weight"].chunk(3)   # 各(64,64)
bq, bk, bv = old["attn_image_net.cross_attn.in_proj_bias"].chunk(3)
Wo = old["attn_image_net.cross_attn.out_proj.weight"]                   # (64,64)
bo = old["attn_image_net.cross_attn.out_proj.bias"]

# far = 旧 heads 0,1；near = 旧 heads 2,3（head_dim=16）
far.q_proj.weight ← Wq[0:32];  far.k_proj.weight ← Wk[0:32];  far.v_proj.weight ← Wv[0:32]
near.q_proj.weight ← Wq[32:64]; near.k_proj.weight ← Wk[32:64]; near.v_proj.weight ← Wv[32:64]
# bias 同理切片
far.out_proj.weight ← Wo[:, 0:32];  far.out_proj.bias ← bo
near.out_proj.weight ← Wo[:, 32:64]; near.out_proj.bias ← 0
near_pool.weight ← (1/5)·tile(I32, (1,5));  near_pool.bias ← 0
# info_proj / self_attn / ffn / norm* / pos_encoding：键名平移，直接拷贝
# PathEncoder（actor+critic）：pe buffer ← old_pe[:20]，其余拷贝
# memory_a / memory_c / linear_dropout_* / actor / critic / time_layer / log_std：原样
```

**观测 normalizer 重映射**（若启用 EmpiricalNormalization，actor/critic 各一份）：

| 旧区间 | 新区间 | 处理 |
|---|---|---|
| [0:17] proprio | [0:17] | 拷贝 |
| [17:77] 全局路径 | [17:77] | 拷贝 |
| [77:137] 旧局部 15×4 | [77:97] 新局部 5×4 | **重置** mean=0, var=1（语义变了：2 m/raw log），跑 100 步 rollout 重新估计 |
| [137:2697] 深度 | [97:2657] | 整体平移拷贝 |

critic 按 `[proprio, path, time, height, image]` 布局做同构映射。优化器状态：`near_pool` 与两个 HeadGroup 的参数名变了，Adam state 对手术过的键**丢弃重建**（momentum 从零），未变键保留。

---

## 5. 训练协议

```bash
# b2w_pathfix_v1p6_nearquery：model_4000 手术后 resume → 6000
./train_b2w_pathaware.sh --task Isaac-Nav-MDPO-B2W-v0 --num_envs 1046 \
  --max_iterations 6000 --seed 42 --run_name b2w_pathfix_v1p6_nearquery \
  --headless --no_debug_vis
```

- **LR**：按 v1p5d 的先例（分布变了 → WARM_START 重启 cosine），1e-3 → 1e-4 在 2000 轮内走完；**`log_std` 不重置**——移动墙从 4000 轮的当前值（≈−0.35）继续向 −0.6 走，避免把已收敛的平地行为打回 bang-bang。
- **分布**：`focus_goal_prob=0.2`、路径类别、奖励、驻留判定全部不动。爬楼样本现在同时具备：路径要求爬升（focus）+ 近点 query 指着台阶沿 + 沿路径进度奖励 + 20% 无路径压力——四个条件第一次同时成立。
- **中途评测**：4500 / 5000 / 6000，各跑 400 局 90 s 协议 + `dir_z_max` 分档 + §9 注意力探针。
- **对照臂（强烈建议）**：C = §10 原案（单 token、wp≈0.43 m、固定 log(1.5)、无 dropout、无头拆分），同样 resume 到 6000。它便宜且是"多 token+分工+dropout 是否比单点近 query 多买了东西"的唯一判据。若算力紧张，先跑 A（全案）与 C，B（A 去掉 dropout）仅在 A 平地回退 >5 点时补跑归因。

---

## 6. 验收判据与探针

| 指标 | 基线 (model_4000) | 目标 (6000) | 探针 |
|---|---|---|---|
| stairs `dir_z≥0.35` SR | 0/13 | **>0.3** | 400 局分档 |
| stairs 整体 SR | 0.327 | >0.6 | 同上 |
| all SR / 平地 | 0.833 | ≥0.78（回退≤5点） | 同上 |
| near 头方向敏感度 |ΔW| | 0.06（旧4头均值） | **≥0.15–0.25** | §9 方位扫描，对 near 头单独扫 wp 方位 |
| near 头距离敏感度 | 行均值 2.25 固定 | wp 0.4→2.0 m 时行均值单调下移 | §9 距离扫描改扫 token 弧长 |
| 冻结态注意力落点 | 行 2.36（中部） | near 头行 ≥3（近场） | §8.1 trace 重跑 |
| 深度反事实缺口 | img_feat 替换 +0.95 | 缺口收窄（刹车不再单极主导） | `analyze_freeze_trace.py` |
| 无路径鲁棒性 | — | mask 路径后 SR ≈ 无路径 SRU baseline | Haro §V-E 协议 |

**早期止损线**：4500 轮时若 `dir_z≥0.35` 仍 0 成功且 near 头 |ΔW|<0.1，说明 query 侧压力不足以翻转深度表征，应停止本线、把预算转向成功爬升经验回放/地形课程那条主线——这与 §7 的判断一致：query 是弱变量（零样本 +0.2 vs 深度 +0.95），本方案修的是"退化"这个结构前提，不承诺单独解决"楼梯=危险"的映射。

---

## 7. 导出与部署契约、风险清单

- **导出器必须重写**：`_ActorCriticSRUExporterSingleCam` / ONNX 版目前硬编码单 attn 调用与 2697 切分。需复刻：2657 切分 → 双 HeadGroup → pool → 加性合并 → SRU → PathEncoder(20)。`near_fallback` 作为常量 buffer 导出；ONNX 的 h/c 显式 I/O 接口不变。部署侧观测契约 2697→2657，需与 `sru-robot-deployment` 同步改。
- **风险 1：5 token 塌缩**。0.4–2.0 m 都落在图像下半区，softmax 后可能读出趋同。`near_pool` 的 concat 保序给了区分的容量；若探针显示 5 个读出相关 >0.95，退化为 3 token（0.4/1.0/2.0）做 ablation。
- **风险 2：局部路径噪声尺度**。0.15 m 平移噪声在 0.4 m 点上仍是 37%；若训练初期 near 注意力抖动大，先降到 0.1 再回升。
- **风险 3：raw-log 改动牵动 PathEncoder 输入分布**。局部 5 token 的第 4 维从归一化值变为 raw（数值范围反而更接近全局点的低端），`input_linear` 拷贝后这 5 个位置的激活会偏移——这是除 query 内容外唯一的初始化分布漂移，量级小，2000 轮足够吸收。
- **风险 4：dropout 与 DML 的交互**。两 actor 共享 mask 已处理；但 p=0.2 下无路径 episode 的 advantage 方差更大，若 `Loss/explained_variance` 在 resume 后长期 <0.3，把 p 降到 0.1。

一句话总结：**用"加性头组拆分 + 5 近点 token + mean 初始化的 pool"把改动做成函数保持的权重手术，用 episode 级路径 dropout（near query 退化为前向虚拟点而非纯本体）补上定位压力，SRU 与头部完全不动，2000 轮续训只学一件事——让 near 头重新学会"指着哪就看哪"。** 验收以 `dir_z≥0.35` 分档和 near 头 |ΔW| 为准，4500 轮设止损线。