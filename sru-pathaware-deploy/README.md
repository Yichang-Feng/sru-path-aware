# sru-path-aware deployment — 路径观测编码 + 部署全流程

B2W path-aware 导航策略的**部署侧**全部产物。这个文件夹是自包含的，之后可以直接作为
`sru-local` 仓库的一个分支上传。

```
sru-pathaware-deploy/
├── path_obs.py                    纯 numpy 路径编码器（无 ROS / torch / Isaac Sim）
├── export/
│   ├── export_policy.py           训练 checkpoint -> policy.onnx
│   └── export_vae.py              vae_pretrain_new.pth -> vae_encoder.onnx
├── models/                        导出的模型（默认由上面的脚本生成）
│   ├── policy.onnx
│   ├── vae_encoder.onnx
│   └── policy_meta.json
├── ros2/
│   ├── rl_nav_controller_pathaware.py    ROS 2 节点
│   ├── path_aware.launch.py              launch
│   ├── path_aware.yaml                   参数
│   ├── start_nav.sh                      启动其他节点（桥/雷达/定位/相机），不含 SRU
│   └── stop_nav.sh                       停止上述节点（--with-sru 连 SRU 一起停）
├── tools/
│   ├── selfcheck_models.py        离线端到端自检（编码 + 两个 ONNX）
│   ├── check_depth.py             一次性深度检查：反推相机俯仰角/高度、存 PNG
│   ├── record_session.py          现场采集：参数 + 原始深度字节（机器人上不做图像处理）
│   ├── analyze_cmd.py             从采集数据里选输出死区（cmd_deadband_v/w）
│   └── build_overlay.sh           隔离 overlay 编译（不改 ~/sru-local）
└── tests/
    ├── test_path_obs.py           32 条纯 numpy 单测
    ├── test_state_machine.py      13 条状态机回归（tests/ros_stubs.py 伪造 rclpy）
    ├── test_cmd_filter.py         9 条输出死区的语义 + control_step 集成
    └── test_path_obs_parity.py    8 条与 sim torch 实现的 parity
```

## 0. 它替代了什么

旧 SRU 的观测里没有路径，所以 `~/sru-local` 里设计了**前瞻点**：取 0.4–2.0 m 的 carrot
point，必要时按楼梯缩短。path-aware 策略的观测是**整条路径**：

```
policy obs 2656 = [proprio 16][path 80][depth 2560]
path 80         = [target_path 60 | target_path_local 20]
```

因此部署侧不再算前瞻点，只做两件事：把全局规划轨迹按训练形状编码；维护一个按弧长前进的
`s_track`，局部 2 m（5 点）窗口从它开始。网络内部用自注意力看完整路径。

## 1. 观测契约（逐项）

| 顺序 | 名称 | 维度 | 部署实现 |
|---|---|---:|---|
| 1–3 | `base_lin_vel` | 3 | `/odom`.twist（body 系） |
| 4–6 | `base_ang_vel` | 3 | `/odom`.twist |
| 7–9 | `projected_gravity` | 3 | odom 四元数 |
| 10–12 | `last_action` | 3 | **上一步 tanh 之前的原始动作** |
| 13–16 | `target_position` | 4 | `goal_vector()`：方向 + `log(d+1)`，不归一化 |
| 17–76 | `target_path` | 60 | 15 点全局路径 × (方向xyz, 行内归一化 log 距离) |
| 77–96 | `target_path_local` | 20 | `s_track` 起 0.4/0.8/1.2/1.6/2.0 m，5 点，**raw `log(d+1)`**（不做行归一化） |
| 97–2656 | `depth_image` | 2560 | VAE 编码：`1×1×40×64` → `1×64×5×8` 展平 |

> `distance_to_path`（机器人到折线的 3D 偏移）**不在观测里**：2026-12-07 起策略不再消费它，
> 因为实机上这个数只和 map↔odom 对齐一样好。`PathStep.distance_to_path` 仍然计算，仅作诊断
> 打印，不进入观测。

> **布局范围（2026-12-15）**：本目录的导出器 / `path_obs.py` / ROS 节点 / `policy_meta.json`
> 目前只支持上面的默认 v1.6 布局（`policy obs 2656 = 16 + 80 + 2560`，`path 80 = 15 全局 + 5 局部`）。
> 用 `GO2W_ACTOR_LOCAL_ONLY=1` 训练出的 checkpoint 是 **2600 = 16 + 24 + 2560**（6 个非均匀局部点
> 0.4/0.8/1.2/2.0/3.0/4.5 m，raw `log(1+d)`，无全局路径），**当前不能直接走这套部署链路**：
> `export/export_policy.py` 硬编码了 `NUM_ACTOR_OBS=2656` / `PATH_LENGTH=80` / `LOCAL_PATH_POINTS=5`，
> 需要同步后重新导出。

必须保持的约定：

- **base_link，不是 base_footprint**；完整四元数（含 roll/pitch），不是只取 yaw。
- 路径 z = 地形面 **+0.5 m**；目标 z 也按 +0.5 m 给（训练是 `U(0.2, 0.8)`）。
- 稠密路径由 **15 点粗路径**再重采样，不是规划原始折线。
- `s_track` 每 5 Hz 步最多跟随投影 1.0 m（训练棘轮；部署不做支付门）。
- 局部窗口从 `s_track` 开始，机器人领先时第一点会在身后——这是训练输入形状。

### 1.1 任意点数 / 任意长度的路径怎么处理

全局规划下发的 `/global_path` 点数不固定（2～几百个都合法），编码器不依赖它：

1. `_sanitize_path`：丢掉相邻重复点（规划器会把吸附终点和精确终点都追加一次），少于 2 个
   不同点直接拒绝；
2. 按**弧长**等距重采样到 **15 个粗点**——这 15 个点就是网络看到的 `target_path`；
3. 再用这 15 个点重采样出 **64 个稠密点**（不是从原始折线），拐角会被“切”掉，和训练一致；
4. 局部窗口是 `s_track + (i+1)/5 × 2 m`（0.4/0.8/1.2/1.6/2.0 m）的 5 个采样；**路径不足 2 m 时，
   超出的采样点全部塌到终点**（`searchsorted` 截断），训练里同样如此；v1.6 的局部距离用
   **raw `log(d+1)`**，不做行归一化（这些点同时是图像注意力的 near query）；
5. 全程都是 15/64 的固定形状，所以点数变化不会改变观测维度，也不会插值出“假拐点”。

唯一会退化的情况是整条路径长度 ≈ 0（起终点重合）：节点会以
`path needs at least two points` / `degenerates to a single point` 拒绝这条消息并保留旧路径。

## 2. 导出模型

默认 checkpoint 是 v1.6 sigfix 权重：

```
~/sru-path-aware/IsaacLab/logs/rsl_rl/b2w_navigation_mdpo/2026-12-02_14-24-10_b2w_pathfix_v1p6_sigfix/model_5999.pt
```

```bash
cd ~/sru-path-aware
~/miniforge3/envs/sru-pathaware/bin/python sru-pathaware-deploy/export/export_policy.py
~/miniforge3/envs/sru-pathaware/bin/python sru-pathaware-deploy/export/export_vae.py
```

- `export_policy.py` 直接用 b2w 训练常量实例化 `ActorCriticSRU` 并 `strict=True` 加载，
  维度不一致会在这里报错；导出后用 onnxruntime 跑一次零输入。
  接口：`obs (1,2656)`、`h_in/c_in (1,1,512)` → `actions (1,3)`、`h_out/c_out`。
  v1.6 的 `near_far_attention=True`、`local_path_points=5` 会一起导出（局部 5 个点同时作为
  图像注意力的 near query）。
  输出是 **pre-tanh** 动作，节点再做 `tanh(a)*[1.5,1.0,1.0]`。
  同时写 `models/policy_meta.json`（来源 checkpoint / iteration / 观测布局）。
- `export_vae.py` 按文件路径加载 sim 的 `depth_noise_encoder.py`（不启动 Kit），
  加载 `vae_pretrain_new.pth`，导出并做 torch↔onnx 数值对齐（当前最大误差 5e-6）。
- 换 checkpoint：`--checkpoint /path/to/model_XXXX.pt`；MDPO 带 `actor_critic_1.` 前缀的
  权重会自动剥掉。注意官方 `play.py --export_onnx` 写死了 `actor_critic_1`，这里不受影响
  （单策略 checkpoint 直接加载）。

## 3. 离线自检（上车前）

```bash
~/miniforge3/envs/sru-pathaware/bin/python sru-pathaware-deploy/tools/selfcheck_models.py
```

它把 `path_obs` + 两个 ONNX 串起来跑 12 步：编码 → 2656 维 → 策略 → tanh 缩放，检查动作
有限、在 tanh 包络内，并打印 `s_track` / `d_path` / cmd。

## 4. 编译与接入 sru-local

**日常验证不要改 `~/sru-local`。** 用隔离 overlay 编译：脚本把 `rl_nav_controller` 的原始包
复制到临时工作区，叠加本目录的 `path_obs.py` / 节点 / launch / config / 模型，给 `setup.py`
打两处补丁，再 `colcon build`：

```bash
sru-pathaware-deploy/tools/build_overlay.sh                 # 默认从 ~/sru-local 取原始包
sru-pathaware-deploy/tools/build_overlay.sh --clean         # 编译后删除临时工作区
sru-pathaware-deploy/tools/build_overlay.sh --sru-local /path/to/sru-local
```

脚本结束时打印 overlay 路径和 `ros2 pkg executables`，其中应出现
`rl_nav_controller_pathaware`。`~/sru-local` 的工作区始终保持干净。

只有在**真正生成 sru-local 的分支**时，才把文件按下述路径放进一个新分支（保持相对位置）：

```bash
cp sru-pathaware-deploy/path_obs.py \
   ~/sru-local/go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/
cp sru-pathaware-deploy/ros2/rl_nav_controller_pathaware.py \
   ~/sru-local/go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/
cp sru-pathaware-deploy/ros2/path_aware.launch.py \
   ~/sru-local/go2w_nav_ros2_ws/src/rl_nav_controller/launch/
cp sru-pathaware-deploy/ros2/path_aware.yaml \
   ~/sru-local/go2w_nav_ros2_ws/src/rl_nav_controller/config/
cp sru-pathaware-deploy/ros2/start_nav.sh \
   sru-pathaware-deploy/ros2/stop_nav.sh \
   ~/sru-local/sru_ws/
cp sru-pathaware-deploy/models/policy.onnx \
   sru-pathaware-deploy/models/policy_meta.json \
   ~/sru-local/go2w_nav_ros2_ws/src/rl_nav_controller/deployment_policies/
# 仓库里已有 Go2W 用的 vae_encoder.onnx（同一份 vae_pretrain_new.pth 权重，逐位一致的输出）。
# 只有目标仓库没有它时，才复制我们导出的这份：
# cp sru-pathaware-deploy/models/vae_encoder.onnx \
#    ~/sru-local/go2w_nav_ros2_ws/src/rl_nav_controller/deployment_policies/
```

在 `rl_nav_controller/setup.py` 里改两处：`entry_points` 加一行，`data_files` 加一行（安装
`policy_meta.json`，便于在机器人上确认部署的是哪个 checkpoint）：

```python
'rl_nav_controller_pathaware = rl_nav_controller.rl_nav_controller_pathaware:main',
(os.path.join('share', package_name, 'deployment_policies'), glob('deployment_policies/*.json')),
```

`deployment_policies/*.onnx` 与 `launch/*.py`、`config/*.yaml` 已经在 `data_files` 里，无需改。

```bash
cd ~/sru-local/go2w_nav_ros2_ws
colcon build --packages-select rl_nav_controller
source install/setup.bash
```

## 5. 启动

推荐两个终端：一个起其余节点，一个只起 path-aware SRU。

```bash
# 终端 1：底盘桥 + Livox + Super-LIO + 相机 + TF（tmux 分屏），不含 SRU
# 把 ros2/start_nav.sh 放到 <repo>/sru_ws/ 或仓库根目录后：
./sru_ws/start_nav.sh              # --zed / --zedx 切换相机；--dry-run 只看命令
./sru_ws/stop_nav.sh               # 停前置节点；--with-sru 连 SRU 一起停；--dry-run 只看命令

# 终端 2：path-aware SRU
source sru_ws/setup_sru.bash
ros2 launch rl_nav_controller path_aware.launch.py depth_topic:=/camera/depth/image_rect_raw
```

`start_nav.sh` 启动：底盘桥、Livox、Super-LIO、**global_planner**（发布 `/global_path` 和
`/global_planner/raw_map`，也就是 `test.rviz` 里的那张地图）、相机、TF；**不启动任何
`rl_nav_controller`**。不需要全局规划时用 `--no-global-planner`。
结束时会把 SRU 的启动命令和当前深度话题打印出来。
工作空间默认优先 `~/go2w_nav_ros2_ws`（机器狗的实际布局：桥、Super-LIO 和全部包都在这个
工作空间里），没有时才退回 `~/agile_nav_ws`；驱动默认 `~/bridge_ws`，缺失则退回主工作空间。
可用 `NAV_WS` / `DRIVER_WS` / `STACK_WS` / `LIO_WS` 显式覆盖。

或者直接启动 SRU（其余节点已在运行时）：

```bash
ros2 launch rl_nav_controller path_aware.launch.py
# 或按参数文件：
ros2 run rl_nav_controller rl_nav_controller_pathaware \
  --ros-args --params-file $(ros2 pkg prefix rl_nav_controller)/share/rl_nav_controller/config/path_aware.yaml
```

| 方向 | 话题 | 类型 |
|---|---|---|
| 入 | `/global_path` | `nav_msgs/Path`（world/map/odom 帧；其他帧要求 tf2） |
| 入 | `/goal_3d` | `geometry_msgs/PoseStamped`，可选；默认用路径终点 |
| 入 | `/odom` | `nav_msgs/Odometry`（默认 `/lio/robo/odom`） |
| 入 | 深度图 | `sensor_msgs/Image`（16UC1/mm 或 32FC1/m） |
| 入 | `/mission/control` | `std_msgs/String`：pause/stop/resume/continue |
| 入 | `/motion_enabled` | `std_msgs/Bool`（手柄 A/B，VOLATILE） |
| 出 | `/cmd_vel` | `geometry_msgs/Twist` |
| 出 | `/local_planner/status` | `std_msgs/String` JSON `{"state":..., "msgs":[...]}` |
| 出 | `/startNavi` | `std_msgs/Bool`（首次里程计后置 True，退出置 False） |

**上车顺序**：先在空场地（无动态障碍物），确认 `/cmd_vel` 符号与底盘一致 → 单段直线 →
L 形 → 楼梯 → 再接 Task Manager 多段。首轮建议把底盘限速调低（低层策略或桥的限制）。

## 6. 节点行为

- **5 Hz**：由深度帧触发，只用最新 odom；深度/里程计超时 → 刹停（默认只记录，
  `report_failure:=true` 时上报 `error`）。
- **换段**：路径终点移动 > 0.5 m 视为新任务段——**显式清零 h/c、last_action、低通状态**；
  同段内重规划只重置 `s_track`（按当前投影），保留 hidden state。
- **到点**：与 `~/sru-local` main 的全局模式一致——机器人到**路径终点**的 2D 距离 ≤
  `segment_arrive_threshold`（默认 0.45 m，sru-local 的 launch / start_*.sh 就是这个值）
  就刹停、上报 `goal_reached`，随即转 `idle`。没有速度门槛、没有连续步数：进入阈值的第一拍
  就结束（对应 sru-local 的 `path_tracker.check_arrived`）。
- **看门狗**：只有 sru-local 的 `BlockedDetector` 一个——`s_track` 4 s 内增量 < 0.1 m **且**
  速度 < 0.1 m/s → blocked（有进展或仍有速度就刷新窗口）。`report_failure=false`（默认）时只
  打日志（每 3 s 一条）**并继续控制**；只有 `report_failure=true` 才刹停并上报 `failed`。
  sru-local 没有离路径/单段超时看门狗，这里也不加：mission 级超时归上层任务管理器。
- **状态机**（与 `~/sru-local` 的全局模式一致）：

  | 事件 | 结果 |
  |---|---|
  | 启动 | 运动门默认**关闭**（未收到 `/motion_enabled=True` 前不动）；首个里程计后置 `/startNavi=True` |
  | 收到 `/global_path` | 状态 → `running`（即使运动门关着）；路径latch，机器狗刹车等待 A |
  | `/motion_enabled=True`（A） | 清除暂停闩锁；`s_track` 按当前投影重新对齐；停滞窗口重新计时；有路径则 `running` |
  | `/motion_enabled=False`（B） | 只刹停底盘，**状态保持 `running`**、保留路径；停滞窗口每周期刷新（不会误报 blocked）；按 A 恢复 |
  | `/mission/control` `pause` | 状态 → `stopped`，路径保留；之后新路径也只更新内存，**不会自动恢复** |
  | `/mission/control` `resume` | 从 `stopped`/`idle`/`failed` 回到 `running`（重新对齐 `s_track`）；`error` 不可恢复 |
  | 空路径 | 视为任务取消：刹停、清路径、`stopped` |
  | 到点 | 刹停，先上报 `goal_reached`，随即 `idle`（与 sru-local 一致） |

  关键点：**A 可以从 `stopped` 恢复**（之前只在 `running` 时处理，导致"先关运动门、后来发路径、
  再按 A"永远不动）；`running` + 运动门关闭时控制循环每周期刹车并刷新停滞窗口（之前会累积
  4 s 后误报 blocked 并永久刹停）。
- **动作链路**：`tanh(a)*[1.5,1.0,1.0]` → 一阶低通 `v←αv+(1−α)cmd`，默认
  α=[0.1,0.5,0.5]（训练 α∈[0.1,0.6]，等价旧节点 `LOW_PASS_FILTER_COEF=[0.9,0.5,0.5]`）
  → **输出死区**：任一分量 `|v| < cmd_deadband_*` 就发 0，要超过 `cmd_deadband_exit` 倍才放行
  （滞环），同时把该轴的低通状态清零，恢复从静止开始。到点附近策略会给几 cm/s 的残余速度，
  底盘把这种指令变成前后晃；死区把这些残余直接吃掉。低通之前的策略指令会发到
  `/path_aware/policy_cmd`，供采集和调阈值用。

## 7. 关键参数（`config/path_aware.yaml`）

| 参数 | 默认 | 说明 |
|---|---:|---|
| `path_z_offset` | 0.5 | 观测中路径**最终**应有的抬高（相对地形面）；训练值 |
| `goal_z_offset` | 0.5 | 观测中目标应有的抬高；训练 `U(0.2,0.8)` 的中值 |
| `planner_path_z_offset` | 0.5 | 全局规划**已经**加在 `/global_path` 上的抬高（`global_planner.yaml` 的 `path_z_offset`）；节点只补差值，避免抬两次 |
| `local_horizon_m` | 2.0 | 局部窗口长度（v1.6：2 m / 5 点；改了就和训练不一致） |
| `odom_frame` | `""` | 里程计位姿所在坐标系；留空用 `/odom` 的 header。路径/目标会按 TF 变到该帧 |
| `odom_twist_frame` | `world` | Super-LIO 的 `twist` 在 odom/world 系（v 和 w 都是，见 `ESKF::Predict` 注释）；`world` 时旋到 base 后再进观测，训练是 base 系速度 |
| `control_frequency` | 5.0 | 推理频率 |
| `invalid_depth_value` | 0.0 | 无效/过近深度填充值（训练为 0） |
| `segment_arrive_threshold` | 0.45 | 到点判据：机器人到路径终点的 2D 距离（m），与 sru-local 一致 |
| `cmd_deadband_v` / `cmd_deadband_w` | 0.08 / 0.08 | 输出死区（m/s、rad/s）。任一分量低于它就发 0；0 = 关闭该轴。到点后策略的残余小速度靠它消掉 |
| `cmd_deadband_exit` | 2.0 | 滞环放行倍数：死区中要超过 阈值×它 才重新放行，避免在边界上来回跳 |
| `cmd_deadband_radius` | 0.45 | 只在离目标这么近时才启用死区；`<=0` = 全程启用。**必须 ≤ `segment_arrive_threshold`**，否则死区会把车停在到点阈值之外 |
| `policy_cmd_topic` | `/path_aware/policy_cmd` | 低通**之前**的策略指令（`geometry_msgs/Twist`，5 Hz），只给采集/调参用；空串 = 不发布 |
| `blocked_timeout` / `blocked_min_progress` / `blocked_speed` | 4.0 / 0.1 / 0.1 | 停滞看门狗（与 sru-local 的 `BlockedDetector` 一致） |
| `use_cuda` | true | 无 CUDA provider 时自动回退 CPU |
| `report_failure` | false | 与旧 SRU 全局模式一致：看门狗只记录（每 3 s）并继续控制；置 true 才刹停并上报 |

## 8. 测试

```bash
# 纯 numpy 编码器单测（不需要 sim 仓库）
~/miniforge3/envs/sru-pathaware/bin/python -m pytest sru-pathaware-deploy/tests/test_path_obs.py -q

# 状态机回归测试（用 tests/ros_stubs.py 伪造 rclpy，不连 ROS）
~/miniforge3/envs/sru-pathaware/bin/python -m pytest sru-pathaware-deploy/tests/test_state_machine.py -q

# 输出死区（语义 + control_step 集成）
~/miniforge3/envs/sru-pathaware/bin/python -m pytest sru-pathaware-deploy/tests/test_cmd_filter.py -q

# parity（需要旁边有 sru-navigation-sim；用其无 Isaac Sim 的加载器，不占显存）
~/miniforge3/envs/sru-pathaware/bin/python -m pytest sru-pathaware-deploy/tests/test_path_obs_parity.py -q
```

parity 覆盖：`build_path` vs `GlobalPath.resample_path`、`world_to_base` vs
`transform_points+subtract_frame_transforms`、`encode_global` vs `MultiPath.update`、
投影/棘轮 vs `_v2_path_metrics`、`encode_local` vs `get_path_local`、`goal_vector` vs 目标算法；
四种路径 × 8 个位姿，容差 3e-5。做过反向验证：改坏行内归一化后失败 5 条。

## 9. 实机核对 / 已知限制

1. **低层策略必须与训练一致**（`policy_b2w_new_2.pt`，50 Hz，关节位置 0.5 / 轮速 5.0）。
   跟踪层是对着这个低层训的，换成别的速度控制器会有分布偏移。
2. **相机**：训练用 ZED 192×120（fx=fy=72.7，×3 降采样到 64×40），base_link
   +(0.387, 0, 0.28)，下俯 20°。装的是 D435 时需要按同 FOV 裁剪再 resize，否则障碍物方位会偏。
3. **深度类型**：训练是 `distance_to_image_plane`（z 深度）；RealSense `image_rect_raw` 是
   斜距，边缘会偏大。ZED 平面深度最省事。
4. **训练场景没有独立障碍物**（只有地形），人/椅子/临时堆放物在分布外——这一版不要当
   动态避障用。
5. **base_link 离地高度**：路径统一 +0.5 m，机器人站立高度不同会让竖直分量整体偏。
6. **路径重规划**：训练里路径整局冻结；节点按“换段才重置记忆”处理，同段内小改动只重投影。
7. **相机视场/安装位/低层策略**三项是上车前必须实测核对的内容。

## 10. 常见问题

- **策略输出 vx 只有 0.1～0.3、几乎不走**：先用 `debug_log:=true` 看 `cmd vx` 本身。

  v1.6 在**平直路径**上对深度很不敏感：同一路径（6.9 m 直线）只换深度图，导出的 ONNX 输出

  | 深度输入 | cmd [vx, vy, wz] |
  |---|---|
  | 训练相机几何（64×40，fx=72.7，下俯 20°，高 0.78 m） | 1.50, 0.91, 0.35 |
  | 真实相机 FOV 90°×59°、下俯 20° | 1.50, 0.59, 0.29 |
  | 真实相机 FOV、**水平 0°** | 1.50, 0.45, −0.36 |
  | 真实相机 FOV、**下俯 30°** | 1.46, 0.68, 0.57 |
  | 全 0（没有有效深度） | 1.46, 0.89, 0.52 |

  也就是说平地上深度坏了它也会往前走；深度真正起作用的场景是台阶、门口和障碍（v1.6 用
  2 m 局部路径点作为 near query 看近处几何）。如果平地上 `cmd vx` 也只有 0.1～0.2，先查：
  路径观测是否 `d_path≈0.15`、`z(base)` 是否接近 0（见下一条）、`s_track` 是否在走。

  在机器人上核对相机（可选，但不是平地慢速的首要嫌疑）。source 过 ROS 后跑一次性检查：

  ```bash
  python3 ~/sru-local/sru_ws/check_depth.py
  ```

  它会打印有效像素比例、按行的有效比例、从深度反推的**实际相机俯仰角和离地高度**，并把
  彩色深度图存到 `/tmp/depth_full.png` / `/tmp/depth_64x40.png`。判读：

  - `pitch ≈ +20°`、`height ≈ 0.7～0.8 m` → 相机与训练一致，问题在别处；
  - `pitch ≈ 0°` → 相机水平安装，而训练是下俯 20°：把相机支架调低 20° 是最省事的修法
    （或按训练相机重训）；
  - `valid < 5%` 或 `zero` 占绝大多数 → 深度流本身坏了（单位、profile、发射器）；
  - 行有效比例上半部分明显高于下半部分 → 相机装反了，图像需要翻转。


- **先关着运动门、之后发路径、再按 A —— 机器狗不动**：旧实现只在 `running` 状态处理 A，
  而路径到达时运动门关着会被置成 `stopped`，A 来了却没人把它切回 `running`。现在与 sru-local
  一致：路径到达时状态就是 `running`（只是刹车），A 从 `running`/`stopped` 都能恢复，并按
  当前投影重新对齐 `s_track`。启动日志会打印
  `[PathAware] /motion_enabled=True (state=running)` 和 `motion enabled (A): RUNNING, stall watchdog re-armed`。

- **走一段后报 `blocked` 就再也不动**：旧的实现每次控制周期都刹车并 `return`，所以一旦判定
  停滞就永久停住。现在 `report_failure=false`（默认）只记录
  `watchdog (blocked): ...; report_failure=false -> continuing`（每 3 s 一条）并**继续发指令**，
  策略还有机会蹭出去；只有 `report_failure=true` 才会刹停并上报 `failed`。另外运动门关闭期间
  停滞窗口每周期刷新，B 急停不会被算成 blocked。

- **到点后策略还在吐几 cm/s，机器狗原地前后晃、`/local_planner/status` 一直是 `running`**：
  这不是底盘坏了，是策略在"保持位置"——训练里到点就是回合结束，它没学过站着不动。**分两种量级**：

  - **几 cm/s**（`|cmd_vx|` ≲ 0.2）：由输出死区吃掉。`cmd_deadband_v/w`（默认 0.08，滞环
    `cmd_deadband_exit`，只在离目标 `cmd_deadband_radius`（默认 0.45 m，等于到点阈值）以内生效）
    把低于阈值的分量直接发 0。阈值按 §11 的 `tools/analyze_cmd.py` 从采集数据里选。死区作用在
    低通之后：单拍的 0.8 尖峰会被低通压到 0.08 以下、直接归零，正常行驶的 1.4 m/s 完全不受影响。
    注意半径别比 `segment_arrive_threshold` 大，否则死区会把车钉在阈值外。
  - **几十 cm/s～1.3 m/s**：死区压不住，也不该压（会把正常接近一起砍掉）。这和"到点判据"
    无关——判据只看距离：进入 `segment_arrive_threshold` 的第一拍就上报并刹停，不需要速度
    低于多少、也不要求连续几拍，所以不会因为还在晃而"数不满"。如果机器狗一直在阈值外
    （例如 0.5–0.8 m）徘徊，那是策略在路径末端的收敛问题：可以像 sru-local 一样把
    `segment_arrive_threshold` 调大，或者去训练侧加"到点停住"的数据。

  命令已经是精确 0 而底盘还在动（`analyze_cmd.py` 的 `span / travel` 看得出来），就是低层/
  底盘的问题，命令层改不了。

- **速度只有 0.1～0.2 m/s、走一段后 `blocked`**：用 `debug_log:=true` 启动，每秒一行

  ```
  [PathAware] cmd vx=+0.15 vy=+0.02 wz=-0.05 | odom_speed=0.12 m/s s_track=1.42 d_path=0.15
  ```

  - `cmd vx` 本身就小 → 策略在收敛，查路径观测（`d_path` 应在 ~0.15 m）和深度；
  - `cmd vx` 正常但 `odom_speed` 跟不上 → 底盘低层跟踪慢，与策略无关；
  - `s_track` 不涨 → 机器人没沿路径前进，4 s 后就会出 blocked（默认只记录）。

- **观测里的速度是错的（转弯后尤其明显）**：Super-LIO 的 `/lio/robo/odom` 与 `/loc/robo/odom`
  都把 **twist 发布在 odom/world 系**（`ESKF::Predict` 的注释写明 v 和 w 都在 odom 系）。
  节点默认 `odom_twist_frame: world`，用同一帧的姿态旋到 base_link 再进观测（训练是 base 系）。
  若你的镜像里是旧配置（`body`），速度观测会在机器人转向后被整体旋转，表现为“转向后突然变慢/发飘”。

- **`/cmd_vel` 已经给到 0.8～1.2 m/s 但底盘只有 0.1～0.2**：这说明策略没问题，是底盘跟踪慢。
  用 `ros2 topic hz /cmd_vel` 与 `/lio/robo/odom` 的实际速度对比；检查低层策略/桥的速度上限
  （见 §9.1：训练用的低层是 `policy_b2w_new_2.pt`，50 Hz，关节位置 0.5 / 轮速 5.0）。

- **路径明明在眼前，`d_path` 却有好几米**：全局规划在 `map` 帧，`/odom` 在 `world` 帧，两者
  之间有 TF 偏移。节点会把路径和目标按 TF 变到 odom 帧；如果日志里没有
  `'map' -> 'world' via TF`，说明 TF 不可用（`relocation.py` 模式可能不发布 map→world，
  用 `start_nav.sh --map-tf` 补一条静态 TF）。用 `ros2 run tf2_ros tf2_echo world map` 确认。
- **节点显示 `running` 但机器人不动**：先看 `/cmd_vel` 有没有输出（`ros2 topic hz /cmd_vel`）。
  没有输出说明 5 Hz 控制循环没跑起来，最常见的原因是深度话题没有数据。
  确认实际话题：`ros2 topic list | grep -i depth`（`realsense2_camera` 常见
  `/camera/camera/depth/image_rect_raw`）；收不到帧时节点每 2 s 打印 `no depth frames on '...'`。
- **深度话题存在但节点收不到**：相机驱动通常用 best effort 发布图像。节点已改用
  `SensorDataQoS`（best effort），同时兼容 reliable/best-effort 发布者；如果你的镜像里还是
  旧版节点，重新拉分支并 `SRU_BUILD=1 source sru_ws/setup_sru.bash`。
- **`/cmd_vel` 有输出但底盘不动**：看 `go2w_bridge` 的日志——需要先按 A 使能
  `/motion_enabled`；桥在 0.5 s 收不到 `/cmd_vel` 会打印 `timed out` 并主动 StopMove。

## 11. 现场数据采集（本地，不上传）

沿用 `~/sru-robot-deployment/go2w_nav_ros2_ws/door_diagnostic_logger.py` 的会话结构和字段口径，
但**不在机器人上处理图像**：深度帧把 `Image.data` 原样落盘，不解码、不缩放、不统计；
64x40/裁剪/健康度这些全部离线做，参数从 `session_meta.json` 里取。CPU 占用接近零。

```bash
python3 ~/sru-local/sru_ws/record_session.py stairs_down
python3 ~/sru-local/sru_ws/record_session.py stop_test --scene S3_door --note "run2" --duration 300
python3 ~/sru-local/sru_ws/record_session.py --no-depth          # 只录参数，不写深度
```

默认写到 `~/nav_logs/session_YYYYmmdd_HHMMSS_<tag>/`，并维护 `latest` 软链接。
Ctrl-C 或 `--duration` 结束。

```
trajectory.csv          --rate（默认 5 Hz）一行：位姿/姿态、odom twist、cmd_vel、raw cmd、
                        状态、motion_enabled/startNavi、goal、路径长度/剩余、IMU、深度文件指针。
                        raw cmd = /path_aware/policy_cmd（低通之前）；
                        goal_dist / path_dist_to_end 已换算到 odom(world) 系，可直接和 speed 一起看
paths/path_XXX.json     每次 /global_path 的原始点 + 收到时的 world<-frame 变换
depth_raw/depth_XXXXXX.raw  Image.data 原样（16UC1=毫米；宽高/encoding/step 在 index.csv）
depth_raw/index.csv     stamp/文件名/宽高/encoding/step/字节数
camera_info.json        深度流的第一帧 CameraInfo（k、d、尺寸）
controller_params.yaml  启动时 `ros2 param dump rl_nav_controller`（best effort）
session_meta.json       参数、话题、policy_meta、TF 快照、条数、起止时间
```

深度默认 1 Hz、上限 2 GB（`--depth-hz` / `--depth-budget-gb`）：848×480 16UC1 每帧约 814 KB，
1 Hz 约 0.8 MB/s，2 GB 大约 40 分钟；超限后停写深度、参数继续录。

离线读原始深度：

```python
import csv, numpy as np
row = list(csv.DictReader(open("depth_raw/index.csv")))[0]
d = np.fromfile("depth_raw/" + row["file"], dtype=np.uint16).reshape(int(row["height"]), int(row["width"]))
depth_m = d.astype(np.float32) / 1000.0
```

`--goal-topic` 默认 `/goal_3d`，同时旁听 `/goal_pose`（`goal_source` 标注来源）。
`--raw-cmd-topic` 默认 `/path_aware/policy_cmd`（节点发布的低通前指令）；传空串就不订阅。
`--no-imu`、`--no-param-dump`、`--camera zed`、`--depth-topic` 可按需覆盖。

**选输出死区**（到点后前后摇晃时）：录一段包含到点/停留的会话，然后

```bash
python3 sru-pathaware-deploy/tools/analyze_cmd.py ~/nav_logs/latest --out cmd.png
```

它只统计"门开着、状态 running、连续静止 ≥2 s"的段（自动丢掉起步/刹停的过渡行），打印这些段里
`|cmd_vx| / |cmd_wz|` 的 p50/p90/p95/max，以及（有 `/path_aware/policy_cmd` 时）策略原始指令的
分布。另外三块是用来判断"到底该改哪一个"的：

- **采集时的参数**：从会话里的 `controller_params.yaml` 读回 `cmd_deadband_*` 与 `action_alpha_*`。
  如果没有 `cmd_deadband_v`，说明录的时候跑的还是旧节点，这段数据说明不了滤波效果。
- **到底是命令还是底盘**：静止段里 `published cmd_vx is exactly 0 in N%`，再配合里程计的
  `span / travel / travel-span`。命令已经是精确 0 而底盘还在来回走 → 低层/底盘的问题，命令层
  滤波解决不了；命令不为 0 → 继续看 sweep。
- **sweep**：用录到的 `raw_cmd_*`（低通前）和会话里的 alpha 离线重放整条
  `低通 → 死区` 链，逐阈值打印静止段的归零比例、残余峰值、换向次数，以及半径外行驶段被误杀
  的比例。一次录制就能选出阈值，不用反复上车。表里还给一行 replay 自检（重放 vs 实发
  `/cmd_vel` 的中位差），差得大就不要信这张表。若静止段策略指令 p95 仍 >0.4 m/s 且反复换向，
  那是闭环极限环，死区压不住，需要位置 hold。最后给出 `cmd_deadband_v` / `cmd_deadband_w`
  的建议值并画图。把值填回 `path_aware.yaml` 再跑一次，看静止段 `cmd_vx` 是否恒 0、
  `goal_reached` 是否出现。

拷回本地：

```bash
scp -r agile@<robot-ip>:~/nav_logs/session_20261203_101500_stairs_down ~/Downloads/
ssh agile@<robot-ip> 'cd ~/nav_logs && tar czf - session_20261203_101500_stairs_down' > ~/Downloads/session.tgz
```
