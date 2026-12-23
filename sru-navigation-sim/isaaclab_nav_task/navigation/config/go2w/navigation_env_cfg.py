# Copyright (c) 2022-2026, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Go2W specific configuration for navigation environment (SRU-Odin 5-Phase Curriculum)."""

import os

from isaaclab.utils import configclass
from isaaclab.sensors import patterns
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import RewardTermCfg as RewTerm

from isaaclab_nav_task.navigation.navigation_env_cfg import NavigationEnvCfg, RewardsCfg
from isaaclab_nav_task.navigation.config.path_aware import (
    EVAL_TERRAIN_COLS,
    EVAL_TERRAIN_ROWS,
    actor_local_only_enabled,
    apply_actor_local_only,
    apply_path_aware_v2,
    apply_world_path_observations,
    world_path_enabled,
)
from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import (  # isort: skip
    B2WNavigationEnvCfg,
    B2WRewardsCfg,
)
import isaaclab_nav_task.navigation.mdp as mdp

from isaaclab_nav_task.navigation.assets import GO2W_CFG, ISAACLAB_NAV_TASKS_ASSETS_DIR  # isort: skip
from isaaclab_nav_task.terrains import (
    GO2W_PHASE1_TERRAIN_CFG,
    GO2W_PHASE2_TERRAIN_CFG,
    GO2W_PHASE3_TERRAIN_CFG,
    GO2W_PHASE4_TERRAIN_CFG,
    GO2W_PHASE5_TERRAIN_CFG,
    HfMazeTerrainCfg,
    apply_go2w_terrain_env_overrides,
)


LEG_JOINT_NAMES = [".*hip_joint", ".*thigh_joint", ".*calf_joint"]
WHEEL_JOINT_NAMES = [".*foot_joint"]


def _get_velocity_scale(default_vx: float = 1.5) -> list[float]:
    """Retrieve velocity scaling with environment variable override support (capped at 1.5 m/s for DreamWaQ)."""
    env_vx = os.environ.get("GO2W_MAX_SPEED", "").strip()
    vx = min(float(env_vx), 1.5) if env_vx else min(default_vx, 1.5)
    vy = float(os.environ.get("GO2W_MAX_LATERAL_SPEED", "0.3").strip())
    wz = float(os.environ.get("GO2W_MAX_YAW_RATE", "1.0").strip())
    return [vx, vy, wz]


def _set_fixed_stance_joint_reset(env_cfg) -> None:
    """Reset joints to the exact default stance (and zero joint velocity) every episode.

    Go2W's low-level controllers (DreamWaQ / rl_sar) require a fixed stance, so the B2W
    ``reset_joints_by_scale`` randomization must not run; setting the event to ``None`` (the
    previous behaviour) skipped joint resets altogether and let poses/velocities carry over from
    the previous episode's terminal state (including falls), which can make the robot tip over on
    the first step of the next episode. Scale 1.0 + velocity 0 restores the default stance.
    """
    event = env_cfg.events.reset_robot_joints
    if event is None:
        raise RuntimeError(
            "Go2W fixed-stance reset requires the inherited events.reset_robot_joints term; "
            "got None. Do not disable it — set position_range=(1.0, 1.0) instead."
        )
    event.params["position_range"] = (1.0, 1.0)
    event.params["velocity_range"] = (0.0, 0.0)


def _apply_paper_depth_camera(env_cfg) -> None:
    """Apply the paper's ZED-X depth camera model to a Go2W environment config.

    The camera pose stays at the real Go2W mount; only the intrinsics and range are
    changed to match the paper: 105° H x 78° V over 64x40 and a 10 m maximum range.
    """
    env_cfg.scene.raycast_camera.pattern_cfg = patterns.PinholeCameraPatternCfg.from_ros_camera_info(
        fx=72.7025,
        fy=72.7025,
        cx=94.4457,
        cy=62.5424,
        width=192,
        height=120,
        downsample_factor=3,  # 192x120 -> 64x40
    )
    env_cfg.scene.raycast_camera.max_distance = 10.0


@configclass
class Go2WRewardsCfg(RewardsCfg):
    """Reward terms for Go2W navigation (Refactored: Gated potential + PBRS turning + L2 lateral suppression)."""

    # 1. 门控势能引导：机头对准目标才给推进奖励，严防螃蟹步刷分 (破冰与消灭 Timeout 核心)
    progress = RewTerm(
        func=mdp.gated_progress_to_goal,
        weight=1.5,
        params={"command_name": "robot_goal", "power": 2.0, "distance_threshold": 0.5},
    )
    # 2. 调头主动旋转势能激励：奖励转向对齐目标，消除掉头真空期劣势 (PBRS 保守场无刷分漏洞)
    heading_progress = RewTerm(
        func=mdp.heading_progress_to_goal,
        weight=0.3,
        params={"command_name": "robot_goal", "distance_threshold": 0.5},
    )
    # 3. 静态航向对齐奖励：朝向目标方向提供余弦激励（在到点 0.5m 圈内平滑衰减至 0，消除原地打转）
    heading = RewTerm(
        func=mdp.heading_alignment,
        weight=0.5,
        params={"command_name": "robot_goal", "distance_threshold": 0.5},
    )
    # 4. 目标触达直接奖励 (0.5m 内触发)
    reach_goal = RewTerm(
        func=mdp.reach_goal_direct,
        weight=10.0,
        params={"command_name": "robot_goal", "distance_threshold": 0.5},
    )
    # 5. 每步时间微小成本，鼓励高效移动
    time_cost = RewTerm(func=mdp.time_step_cost, weight=-0.01)

    # 6. 关节加速度惩罚涵盖腿部与轮毂关节
    joint_acc_l2_joint = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES + WHEEL_JOINT_NAMES)},
    )
    # 7. 动作平滑与侧移带死区二次方重罚 (允许微小踏步，严惩高速螃蟹步与侧滑)
    action_rate_l1 = RewTerm(func=mdp.action_rate_l1, weight=-0.02)
    lateral_movement = RewTerm(
        func=mdp.lateral_movement_l2,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "deadzone": 0.05},
    )
    rot_movement = RewTerm(func=mdp.rot_movement, weight=-1e-5)
    episode_termination = RewTerm(func=mdp.is_terminated, weight=-50.0)
    # 8. 单向前视深度相机倒车惩罚 (与 SRU-Odin Go2 严格对齐)
    backward_movement_penalty = RewTerm(func=mdp.backward_movement_penalty, weight=-1.0)
    # 9. 到点精准制动惩罚 (在 0.5m 终点圆圈内惩罚线速度与旋转速度，强制机器狗完全停稳)
    velocity_at_goal = RewTerm(
        func=mdp.velocity_at_goal_penalty,
        weight=-1.0,
        params={"command_name": "robot_goal", "distance_threshold": 0.5},
    )

    # 10. 显式禁用原版 99% 时间掩码为 0 的稀疏项，消除干扰与死锁
    reach_goal_xy_soft = None
    reach_goal_xy_tight = None


@configclass
class Go2WNavigationEnvCfg(NavigationEnvCfg):
    rewards: Go2WRewardsCfg = Go2WRewardsCfg()
    # Depth-noise camera model key into `ROBOT_CAMERA_CONFIGS`. The historical Go2W tasks use the
    # ZED-X noise model; the v1.6 RealSense deployment task overrides this to
    # "realsense_d435_deploy".
    camera_noise_config: str = "go2w"

    def __post_init__(self):
        super().__post_init__()

        from isaaclab_nav_task.navigation.mdp.observations import initialize_depth_noise_generator
        from isaaclab_nav_task.navigation.mdp.depth_utils.camera_config import get_camera_config

        camera_noise = getattr(self, "camera_noise_config", "go2w") or "go2w"
        initialize_depth_noise_generator(robot_name=camera_noise, use_jit_precompiled=False)

        camera_config = get_camera_config(camera_noise)
        CAMERA_RESOLUTION = camera_config.resolution

        self.scene.robot = GO2W_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # Go2W root link is "base"
        self.scene.raycast_camera.prim_path = "{ENV_REGEX_NS}/Robot/base"
        # RealSense optical center: +1 cm forward, +4 cm above the built-in Go2 camera,
        # centered laterally (assumes built-in camera at (0.275, 0.0, 0.05) in the base frame).
        self.scene.raycast_camera.offset.pos = (0.285, 0.0, 0.09)
        # 20 deg downward pitch, matching the current real-world mount.
        # Domain randomization in EventsCfg still perturbs this nominal pose by +/-5 deg.
        self.scene.raycast_camera.offset.rot = (0.9848078, 0.0, 0.1736482, 0.0)
        # Replace inherited ZED ray-cast pattern with RealSense D435 intrinsics.
        # Values are the 64x40 direct-resize equivalent of 87 deg H x 58 deg V at 640x480,
        # as documented in REALSENSE_DEPLOYMENT_EVAL_AND_PARAM_TUNING_PLAN.md.
        self.scene.raycast_camera.pattern_cfg = patterns.PinholeCameraPatternCfg.from_ros_camera_info(
            fx=33.720964,
            fy=36.080955,
            cx=32.0,
            cy=20.0,
            width=64,
            height=40,
            downsample_factor=1,
        )
        self.scene.height_scanner_critic.prim_path = "{ENV_REGEX_NS}/Robot/base"

        # Apply dedicated Go2W rewards (strictly aligned with SRU-Odin)
        self.rewards = Go2WRewardsCfg()

        # 碰撞检测：涵盖 base 与所有 hip/thigh，阈值恢复为 SRU-Odin 原版的 1.0N
        self.terminations.base_contact.params = {
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base", ".*hip", ".*thigh"]),
            "threshold": 1.0,
        }

        # 跌落检测：紧缩至 -0.35m，准确捕获坑洞跌落
        self.terminations.terrain_fall.params = {"fall_height_threshold": -0.35}

        # 目标点高度范围对齐 Go2W 站高 (0.1, 0.4)m
        self.commands.robot_goal.goal_height_offset_range = (0.1, 0.4)
        self.commands.robot_goal.debug_vis = False

        # 对齐 SRU-Odin 原版每回合超时时间为 60 秒
        self.episode_length_s = 60.0

        # 单前视深度相机：永久锁定倒车惩罚（对齐 SRU-Odin Go2 单相机标准，禁止 1000 步后解除）
        self.curriculum.disable_backward_penalty = None

        # 动作空间与执行器配置（支持环境速度动态缩放）
        self.actions.velocity_command.policy_scaling = _get_velocity_scale(1.5)
        self.actions.velocity_command.low_level_position_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=[".*hip_joint", ".*thigh_joint", ".*calf_joint"], scale=1.0, use_default_offset=True
        )
        self.actions.velocity_command.low_level_velocity_action = mdp.JointVelocityActionCfg(
            asset_name="robot", joint_names=[".*foot_joint"], scale=1.0, use_default_offset=True
        )
        # 底层 Locomotion 策略：使用 DreamWaQ Go2W 适配模型 (policy_go2w_dreamwaq_adapted.pt)
        self.actions.velocity_command.low_level_policy_file = os.path.join(
            ISAACLAB_NAV_TASKS_ASSETS_DIR, "Policies", "locomotion", "go2w", "policy_go2w_dreamwaq_adapted.pt"
        )

        # 匹配 DreamWaQ 执行器刚度与阻尼 (Kp=50.0, Kd=1.0)
        if hasattr(self.scene.robot, "actuators"):
            if "legs" in self.scene.robot.actuators:
                self.scene.robot.actuators["legs"].stiffness = 50.0
                self.scene.robot.actuators["legs"].damping = 1.0
            if "legs_calf" in self.scene.robot.actuators:
                self.scene.robot.actuators["legs_calf"].stiffness = 50.0
                self.scene.robot.actuators["legs_calf"].damping = 1.0
            if "wheels" in self.scene.robot.actuators:
                self.scene.robot.actuators["wheels"].stiffness = 0.0
                self.scene.robot.actuators["wheels"].damping = 0.5

        # 匹配 DreamWaQ 标称对称站姿与站高 (Z=0.40m, thigh=0.67, calf=-1.30)
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.40)
        self.scene.robot.init_state.joint_pos = {
            ".*hip_joint": 0.0,
            ".*thigh_joint": 0.67,
            ".*calf_joint": -1.30,
            ".*foot_joint": 0.0,
        }

        # DreamWaQ 观测配置：输入 57 维 (无 base_lin_vel)，关闭高频关节角度噪声以防静止颤动
        self.observations.low_level_policy.base_lin_vel = None
        self.observations.low_level_policy.enable_corruption = False

        # 固定站姿复位（不随机缩放）；禁用随机化但保留每回合回到默认站姿，避免关节状态跨回合残留
        _set_fixed_stance_joint_reset(self)

        # 动作滤波范围对齐 SRU-Odin 原版 (0.4, 0.9)
        self.events.randomize_low_pass_filter_alpha.params = {
            "alpha_range": (0.4, 0.9),
            "action_term": "velocity_command",
            "per_dimension": True,
            "alpha_range_vx": (0.4, 0.9),
            "alpha_range_vy": (0.4, 0.9),
            "alpha_range_omega": (0.4, 0.9),
        }

        # 课程机制：自适应晋升，默认初始行设为 0
        init_level = int(os.environ.get("GO2W_INIT_LEVEL", "0").strip())
        self.scene.terrain.max_init_terrain_level = init_level
        self.scene.terrain.terrain_generator = apply_go2w_terrain_env_overrides(
            GO2W_PHASE4_TERRAIN_CFG, default_diff=(0.3, 0.8)
        )
        self.scene.terrain.terrain_generator.curriculum = True


@configclass
class Go2WNavigationEnvCfg_Paper(B2WNavigationEnvCfg):
    """Paper-aligned Go2W task: only the robot and its low-level controller differ from B2W.

    Rewards, terrain, curriculum, observation corruption, action filtering and episode settings
    are inherited unchanged from :class:`B2WNavigationEnvCfg`.
    """

    # The Go2W paper task uses the ZED-X depth-noise model; the unified v1.6 class below overrides
    # this with the deployment RealSense D435 model.
    camera_noise_config: str = "go2w"

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = GO2W_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.raycast_camera.prim_path = "{ENV_REGEX_NS}/Robot/base"
        self.scene.raycast_camera.offset.pos = (0.285, 0.0, 0.09)
        self.scene.raycast_camera.offset.rot = (0.9848078, 0.0, 0.1736482, 0.0)
        self.scene.height_scanner_critic.prim_path = "{ENV_REGEX_NS}/Robot/base"

        self.terminations.base_contact.params = {
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base", ".*hip", ".*thigh"]),
            "threshold": 1.0,
        }

        self.actions.velocity_command.low_level_position_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=[".*hip_joint", ".*thigh_joint", ".*calf_joint"], scale=1.0,
            use_default_offset=True
        )
        self.actions.velocity_command.low_level_velocity_action = mdp.JointVelocityActionCfg(
            asset_name="robot", joint_names=[".*foot_joint"], scale=1.0, use_default_offset=True
        )
        # v1.7: the low-level locomotion is rl_sar's robot_lab policy, not DreamWaQ.
        #
        # `policy_go2w_rlsar.pt` is `~/rl_sar/policy/go2w/robot_lab/policy.pt` wrapped in the
        # joint-order / observation-scale / action-scale adapter (identical bytes to the old
        # `policy_go2w_adapted.pt.bak_rl_sar`). Manual teleop on the v1.6 staircase settled the
        # question the open-loop probe could not: the adapter climbs 10 x 0.15-0.20 m at 0.8 m/s
        # and only struggles at 0.25 m, while DreamWaQ stalls at the foot of the same staircase.
        # The probe under-reported rl_sar because a constant command cannot correct the heading
        # drift the stairs induce - see docs/reports/go2w_v1p6_stairs_climb_capability_2026-12-04.md.
        self.actions.velocity_command.low_level_policy_file = os.path.join(
            ISAACLAB_NAV_TASKS_ASSETS_DIR, "Policies", "locomotion", "go2w", "policy_go2w_rlsar.pt"
        )

        # v1.8: back to 1.5 m/s. The v1.7 cap to 1.0 was added on the theory that rl_sar only ever
        # saw `lin_vel_x` in [-1, 0, 1.0] (robot_lab's base default), so asking for 1.5 was 50 %
        # over-envelope. Measurement does not support that: running the same checkpoint at 1.0 and
        # 1.5 leaves the completion collapse identical, and the one thing the cap does change is
        # where the robot stops - "ever came within 0.5 m of the goal" falls 0.650 (1.5) -> 0.510
        # (1.5, other terrain) -> 0.170 (1.0), i.e. at 1.0 it settles in the 0.5-0.8 m band instead
        # of at the waypoint. Overall success is not better at 1.0 either (0.805 vs 0.840 on the
        # same checkpoint). Deployment wants the close stop, so the cap goes.
        # `GO2W_MAX_SPEED` stays as an env override for A/B runs; vy and omega already match.
        _vx = float(os.environ.get("GO2W_MAX_SPEED", "").strip() or 1.5)
        self.actions.velocity_command.policy_scaling = [_vx, 1.0, 1.0]

        # rl_sar's native gains (Kp 20 / Kd 0.5 on the legs, 0.5 on the wheels). At DreamWaQ's
        # 50 / 1.0 the same weights only brace the legs and never step up - measured as a 0.234 m ->
        # 0.128 m drop in peak climb height on identical stairs.
        if "legs" in self.scene.robot.actuators:
            self.scene.robot.actuators["legs"].stiffness = 20.0
            self.scene.robot.actuators["legs"].damping = 0.5
        if "legs_calf" in self.scene.robot.actuators:
            self.scene.robot.actuators["legs_calf"].stiffness = 20.0
            self.scene.robot.actuators["legs_calf"].damping = 0.5
        if "wheels" in self.scene.robot.actuators:
            self.scene.robot.actuators["wheels"].stiffness = 0.0
            self.scene.robot.actuators["wheels"].damping = 0.5

        # rl_sar's trained stance: 0.5 m front thigh / 0.8 m rear thigh / -1.5 m calf at 0.38 m.
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.38)
        self.scene.robot.init_state.joint_pos = {
            ".*hip_joint": 0.0,
            "F.*thigh_joint": 0.5,
            "R.*thigh_joint": 0.8,
            ".*calf_joint": -1.5,
            ".*foot_joint": 0.0,
        }

        self.observations.low_level_policy.base_lin_vel = None
        self.observations.low_level_policy.enable_corruption = False
        # 固定站姿复位（position_scale=1.0，速度 0）；此前设为 None 会让关节状态跨回合残留
        _set_fixed_stance_joint_reset(self)


@configclass
class Go2WNavigationEnvCfg_Paper_DEV(Go2WNavigationEnvCfg_Paper):
    """Smoke-test variant with a reduced terrain grid."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 30


# =============================================================================
# Phase 1: Cold Start (Flat + Sparse Obstacles, [0.0, 0.4], vx=1.5 m/s)
# =============================================================================

@configclass
class Go2WNavigationEnvCfg_Phase1(Go2WNavigationEnvCfg):
    """Phase 1: Cold-start exploration on flat ground + sparse obstacles."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.velocity_command.policy_scaling = _get_velocity_scale(1.5)
        self.scene.terrain.terrain_generator = apply_go2w_terrain_env_overrides(
            GO2W_PHASE1_TERRAIN_CFG, default_diff=(0.0, 0.4)
        )
        init_level = int(os.environ.get("GO2W_INIT_LEVEL", "0").strip())
        self.scene.terrain.max_init_terrain_level = init_level


# =============================================================================
# Phase 2: Stabilization (Same layout, curriculum promotion, vx=1.5 m/s)
# =============================================================================

@configclass
class Go2WNavigationEnvCfg_Phase2(Go2WNavigationEnvCfg):
    """Phase 2: Policy stabilization and convergence on easy terrain."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.velocity_command.policy_scaling = _get_velocity_scale(1.5)
        self.scene.terrain.terrain_generator = apply_go2w_terrain_env_overrides(
            GO2W_PHASE2_TERRAIN_CFG, default_diff=(0.0, 0.4)
        )
        init_level = int(os.environ.get("GO2W_INIT_LEVEL", "0").strip())
        self.scene.terrain.max_init_terrain_level = init_level


# =============================================================================
# Phase 3: Intermediate Mazes + 10-15cm Stairs ([0.2, 0.6], vx=1.5 m/s)
# =============================================================================

@configclass
class Go2WNavigationEnvCfg_Phase3(Go2WNavigationEnvCfg):
    """Phase 3: Stairs climbing (10-15cm) and moderate mazes."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.velocity_command.policy_scaling = _get_velocity_scale(1.5)
        self.scene.terrain.terrain_generator = apply_go2w_terrain_env_overrides(
            GO2W_PHASE3_TERRAIN_CFG, default_diff=(0.2, 0.6)
        )
        init_level = int(os.environ.get("GO2W_INIT_LEVEL", "0").strip())
        self.scene.terrain.max_init_terrain_level = init_level


# =============================================================================
# Phase 4: High Difficulty 20cm Stairs + Dense Mazes + Pits ([0.3, 0.8], vx=1.5 m/s)
# =============================================================================

@configclass
class Go2WNavigationEnvCfg_Phase4(Go2WNavigationEnvCfg):
    """Phase 4: 20cm stairs, dense corridors, and pit edge navigation."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.velocity_command.policy_scaling = _get_velocity_scale(1.5)
        self.scene.terrain.terrain_generator = apply_go2w_terrain_env_overrides(
            GO2W_PHASE4_TERRAIN_CFG, default_diff=(0.3, 0.8)
        )
        init_level = int(os.environ.get("GO2W_INIT_LEVEL", "0").strip())
        self.scene.terrain.max_init_terrain_level = init_level


@configclass
class Go2WNavigationEnvCfg_PathAwareNoCurriculum(Go2WNavigationEnvCfg_Phase4):
    """Paper-aligned Go2W task: full 180-tile grid, no curriculum, ZED-X camera.

    Kept separate from Phase4 so the existing D435 / real-deployment task is unchanged.
    """

    def __post_init__(self):
        super().__post_init__()
        # Paper: all 180 procedurally generated terrains are available from the start;
        # no terrain curriculum and no reward-stage schedule.
        self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.terrain_generator.difficulty_range = (0.5, 1.0)
        self.scene.terrain.max_init_terrain_level = 10  # clamped to all 6 difficulty rows
        _apply_paper_depth_camera(self)


# =============================================================================
# Path-aware v2 (docs/archive/2026-12-07/agent_doing.md) - the same layer the B2W task trains with
# =============================================================================


@configclass
class Go2WPathAwareRewardsCfg(B2WRewardsCfg):
    """The B2W path-aware reward set applied to Go2W unchanged.

    Every term is robot-agnostic (metres, seconds, action deltas), and keeping a single definition
    means a future rebalance cannot land on one robot and silently miss the other. Robot-specific
    costs (joint limits, low-level controller scaling) stay in the Go2W base config.
    """


@configclass
class Go2WNavigationEnvCfg_PathAwareV2(Go2WNavigationEnvCfg_Phase4):
    """Go2W with the path-aware v2 pipeline, rewards, termination, 90 s horizon and observations.

    Built on Phase 4 so the terrain (20 cm stairs, dense corridors, pits; difficulty 0.3-0.8) and
    the D435 camera are exactly what the existing path-aware task used - only the path-following
    layer changes.
    """

    rewards: Go2WPathAwareRewardsCfg = Go2WPathAwareRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # `Go2WNavigationEnvCfg.__post_init__` assigns `self.rewards = Go2WRewardsCfg()` unconditionally,
        # so the field default above is overwritten and the path-aware set has to be re-applied here.
        self.rewards = Go2WPathAwareRewardsCfg()
        # `joint_acc_l2_joint` comes from the base `RewardsCfg`, whose joint regexes are the AoW-D
        # ones (`.*HAA` / `.*HFE` / `.*KFE` / `.*WHEEL`). B2W re-points them in its own
        # `__post_init__`; a Go2W task that inherits the *reward set* without that line fails at
        # manager construction with "Not all regular expressions are matched".
        self.rewards.joint_acc_l2_joint.params = {
            "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES + WHEEL_JOINT_NAMES)
        }

        # B2W parity on terrain coverage. Phase 4 keeps `curriculum=True` with
        # `max_init_terrain_level=GO2W_INIT_LEVEL` (default 0), and the curriculum manager has no
        # `update_terrain_levels` term wired - so every environment would stay on difficulty row 0
        # for the whole run. Turning the curriculum off spreads the environments over all six rows
        # and samples difficulty uniformly inside (0.3, 0.8), which is what the B2W task does.
        self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.max_init_terrain_level = 10  # clamped to the available rows

        apply_path_aware_v2(self)


@configclass
class Go2WNavigationEnvCfg_PathAwareV2_PLAY(Go2WNavigationEnvCfg_PathAwareV2):
    """Playback counterpart: same scene, 60 s horizon, no corruption/pushes, markers on."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 20
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 2
            self.scene.terrain.terrain_generator.num_cols = 2

        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        # Playback is for inspection: show the goal/spawn markers and the planned path.
        self.commands.robot_goal.debug_vis = True

        # Playback keeps the 60 s protocol so results stay comparable with earlier runs.
        self.episode_length_s = 60.0


# Measured on the real Go2W RealSense in `~/nav_logs/session_20261203_103342_stairs_down`;
# the geometry is derived in `sru-pathaware-deploy/analysis/stairs_20261203_run2/report.md`
# (evidence 4): camera 0.498 m above the ground, 16.0 deg down, +3.5 deg roll, 848x480 K.
# The sim ray-cast pattern is the 64x40 resize of that K. `x` is the existing mount assumption
# (the log does not measure the forward offset); `z = 0.498 - 0.400` uses the Go2W spawn base height.
GO2W_V1P6_CAMERA_POS = (0.285, 0.0, 0.098)
# Rz(0) * Ry(16 deg) * Rx(3.5 deg), quaternion (w, x, y, z).
GO2W_V1P6_CAMERA_ROT = (0.9898061986, 0.0302413145, 0.1391081894, -0.0042501396)
GO2W_V1P6_CAMERA_FX = 32.25380951503538
GO2W_V1P6_CAMERA_FY = 35.61358133951823
GO2W_V1P6_CAMERA_CX = 31.826275519604952
GO2W_V1P6_CAMERA_CY = 20.370235443115234


@configclass
class Go2WNavigationEnvCfg_PathAwareV1p6(Go2WNavigationEnvCfg_Paper):
    """Go2W path-aware v1.6: the B2W navigation environment, fully unified.

    This is :class:`Go2WNavigationEnvCfg_Paper` with the deployment RealSense D435 depth model:
    terrain, rewards, events, observation corruption, action filtering, the path-aware v2 layer and
    the 90 s horizon all come from :class:`B2WNavigationEnvCfg` unchanged. Only the robot asset, the
    low-level locomotion controller, the contact body names and the camera differ, because those
    are hardware.

    The camera pose and intrinsics are the **measured** Go2W deployment values, not the older
    nominal: 0.498 m above the ground (position z = 0.098 over the 0.40 m base), 16.0 deg down and
    +3.5 deg roll, with the 848x480 RealSense K resized to 64x40 (fx 32.25 / fy 35.61). The depth
    noise model is ``realsense_d435_deploy`` (0.15-10 m, matching the deployment launch file).
    """

    camera_noise_config: str = "realsense_d435_deploy"

    def __post_init__(self):
        super().__post_init__()
        self.scene.raycast_camera.offset.pos = GO2W_V1P6_CAMERA_POS
        self.scene.raycast_camera.offset.rot = GO2W_V1P6_CAMERA_ROT
        self.scene.raycast_camera.pattern_cfg = patterns.PinholeCameraPatternCfg.from_ros_camera_info(
            fx=GO2W_V1P6_CAMERA_FX,
            fy=GO2W_V1P6_CAMERA_FY,
            cx=GO2W_V1P6_CAMERA_CX,
            cy=GO2W_V1P6_CAMERA_CY,
            width=64,
            height=40,
            downsample_factor=1,
        )
        # Real-mask hole replay on the actor's depth (critic keeps `depth_image_prefect`).
        # The library is built by `scripts/build_depth_hole_masks.py` from the 2026-12-03 stairs
        # session (current mount) and the older door sessions (re-projected to the current mount).
        #
        # v1.7 (2026-12-04): `p_severe` 0.5 -> 0.0. The 147 current-mount stairs frames have a
        # median 14.8 % invalid pixels, only 4/147 frames reach 30 %, and those 4 are the two
        # seconds at the stair edge where the whole view collapses. Sampling the severe pool half
        # the time turned that into "50.9 % of episodes have >=30 % holes, 23.2 % have >=50 %",
        # and raised the hole rate over the 1-5 m obstacle band (rows 2-16) from the measured
        # 21.2 % to 44.3 % - a policy that learns "the middle of the depth image is unreliable"
        # and falls back to the path. At 0.0 the severity follows the recording (2.7 % >=30 %).
        self.observations.policy.depth_image.params["hole_augment"] = {
            "library_path": os.path.join(
                ISAACLAB_NAV_TASKS_ASSETS_DIR, "depth_masks", "hole_masks_64x40.npz"
            ),
            "p_active": 0.7,
            "p_stairs": 0.6,
            "p_severe": 0.0,
            "severe_threshold": 0.3,
            "max_advance": 3,
            "advance_every_steps": 5,
            "flip_prob": 0.5,
            "shift_px": 2,
        }
        # v1.6 long stairs: the deployment stairwell measures mostly 0.15-0.20 m steps, a ~0.30 m
        # tread, and has walls on both sides. The historical terrain is 5 x 0.2 m over a 2 m cell.
        # Widen the dedicated stairs sub-terrain to 10 steps x 0.3 m tread (3.0 m run), add the two
        # side walls and shrink the centre spawn patch so the staircase fits away from it.
        # 2026-12-04: the step height is **0.15-0.20 m**. Manual teleop with the rl_sar low-level
        # climbs 0.15 and 0.20 m cleanly and only struggles at 0.25 m, so the band is widened back
        # to the top of what the controller can actually do (it was briefly capped at 0.18 m while
        # the DreamWaQ low-level could not climb a 0.20 m step at any speed).
        import copy

        gen = copy.deepcopy(self.scene.terrain.terrain_generator)
        stairs_cfg = gen.sub_terrains.get("stairs")
        if stairs_cfg is not None:
            stairs_cfg.stair_num_steps = 10
            stairs_cfg.stair_cell_pixels = 30
            stairs_cfg.stair_step_height_min = 0.15
            stairs_cfg.stair_step_height_max = 0.20
            stairs_cfg.stair_side_walls = True
            stairs_cfg.stair_width_m = 1.35
            stairs_cfg.center_clear_half_cells = 0
            # v1.8 rev 6: manual stair-width staging (`GO2W_STAIR_WIDTH`). The 1.35 m corridor with
            # a 0.31 m path padding leaves only ~0.55 m of padded-free width, so the policy often
            # stalls at the stairs base instead of climbing; a wider staircase first lets it learn
            # a climbing gait, then the width is narrowed back to deployment by hand. Unset = 1.35.
            _stair_width = os.environ.get("GO2W_STAIR_WIDTH", "").strip()
            if _stair_width:
                stairs_cfg.stair_width_m = float(_stair_width)
            # v1.8 rev 7: manual stair-**height** staging (`GO2W_STAIR_STEP_MIN` / `_MAX`).
            # 0.15-0.20 m is the deployment geometry; training can start on a lower band (e.g.
            # 0.10-0.12 m) to find out whether the policy can learn a climbing gait at all before
            # the height is raised back by hand. Width stays at deployment (1.35 m) unless
            # `GO2W_STAIR_WIDTH` says otherwise. Unset = 0.15-0.20 m.
            _step_min = os.environ.get("GO2W_STAIR_STEP_MIN", "").strip()
            if _step_min:
                stairs_cfg.stair_step_height_min = float(_step_min)
            _step_max = os.environ.get("GO2W_STAIR_STEP_MAX", "").strip()
            if _step_max:
                stairs_cfg.stair_step_height_max = float(_step_max)
        # v1.6 narrow-door tile: one full-width wall with a ~1.1 m opening. The terrain stores the
        # door-centerline nodes and the PRM pairs them (it cannot thread 1.0-1.2 m by random
        # sampling alone). Rebalance proportions to stay at 1.0.
        gen.sub_terrains["doors"] = HfMazeTerrainCfg(
            proportion=0.1,
            open_probability=0.9,
            grid_size=(15, 15),
            cell_size=2.0,
            add_noise_to_flat=False,
            add_goal=True,
            randomize_wall=False,
            random_wall_ratio=1.0,
            non_maze_terrain=False,
            doors=True,
            door_width_m=1.1,
            door_wall_thickness_m=0.2,
        )
        gen.sub_terrains["stairs"].proportion = 0.25
        gen.sub_terrains["pits"].proportion = 0.15
        self.scene.terrain.terrain_generator = gen

        # v1.8 rev 4: the dwell bar is raised **by hand**. `GO2W_DWELL_STEPS=3` (or 4, 5, ...) sets
        # the training bar; unset keeps the deployment bar (8 steps = 1.5 s). Two measurements put
        # the decision back in our hands:
        #
        #  * automatic promotion is a price cut. `goal_dwell_progress` pays `bonus / required_steps`
        #    per new dwell step, so 3 -> 5 takes 8.33 -> 5.0 and 3 -> 8 takes 8.33 -> 3.125. At the
        #    1100th iteration of the resumed run that cut the income by 40 % and success fell 0.43 ->
        #    0.07 within ~200 iterations; starting straight at 8 took it to 0.005 in 15.
        #  * the promotion signal itself cannot be read under exploration noise. At sigma ~0.6 a
        #    stopped robot has a per-step survival probability around 0.46 against the 0.25 m/s
        #    gate, so an 8-step dwell completes in ~0.002 of sampled episodes - the EMA stays low no
        #    matter how good the mean policy is (deterministic inference: 0.530 at the 8-step bar).
        #
        # So: run a stage, judge it with a deterministic evaluation (`eval_policy.py`, Play and the
        # training config), and only then raise the bar. 3 -> 4 -> ... -> 8 in single steps, because
        # each step is a 20-25 % price cut rather than 40 %.
        _dwell_steps = os.environ.get("GO2W_DWELL_STEPS", "").strip()
        if _dwell_steps:
            self.commands.robot_goal.required_steps_at_goal = int(_dwell_steps)

        # v1.8 rev 2: the dwell curriculum stays OFF. It was added because the rl_sar low-level
        # tracks a low speed command linearly (0.4 m/s -> 0.33 m/s) instead of DreamWaQ's deadband
        # (0.4 -> 0.014), so "arrive and nearly stand still" stopped happening by accident and the
        # v1.7 run sat at 0.018 completions for 200+ iterations. The curriculum did not help and is
        # harmful:
        #
        #  * raising the bar is a cliff, not a step. Promotion 3 -> 5 at iteration 1100 dropped
        #    `goal_dwell_progress` income by 40 % (per step `bonus/bar`), successes fell 0.43 ->
        #    0.27 within 24 iterations and to 0.07 by 1336, and 800 iterations later the run was
        #    still in the give-up equilibrium (time_out 0.48, base_contact 0.39, mean reward -44).
        #  * the same cliff is what breaks the fixed 8-step bar: starting straight at 8 cut the
        #    credit to 3.125/step and the training loop's success fell to 0.005 inside 15 iterations.
        #
        # Rev 3 fixes the cause (the piecewise price above) rather than the bar, so training runs at
        # the deployment criterion from the first iteration and `Metrics/robot_goal/success_rate` is
        # directly comparable with the evaluation. The curriculum term stays in `mdp/curriculums.py`
        # (unit-tested) in case a future run wants it back.
        self.curriculum.dwell_steps_curriculum = None

        # 2026-12-21: forward-only vx parameterization `vx = v_max * max(tanh(a), 0)`.
        # The path-aware V1p6 reward set inherits B2W's `backward_movement_penalty` weight of -0.0,
        # and recent phase4/PPO/MDPO checkpoints learned to back away from blockers or staircase
        # entrances when they could not detour. ReLU on tanh(a_vx) makes every raw action <= 0 an
        # exact stop (no reverse blind zone, no residual bias creep). Setting
        # `GO2W_MIN_FORWARD_VELOCITY` to a negative value (e.g. -1.5) disables the non-negative
        # parameterization and restores the old reverse-capable action space for A/B runs.
        _min_forward_velocity = os.environ.get("GO2W_MIN_FORWARD_VELOCITY", "").strip()
        _min_vx = float(_min_forward_velocity) if _min_forward_velocity else 0.0
        self.actions.velocity_command.min_forward_velocity = _min_vx
        self.actions.velocity_command.nonnegative_vx = _min_vx >= 0.0

        # 2026-12-14, opt-in (`GO2W_ACTOR_LOCAL_ONLY=1`): actor sees only six non-uniform local
        # points (0.4-4.5 m) and no global path; the critic keeps the global path and loses the
        # observation noise on its local block. See `path_aware.apply_actor_local_only`.
        if actor_local_only_enabled():
            apply_actor_local_only(self)
        # 2026-12-14, opt-in (`GO2W_WORLD_PATH=1`, changes 2/3): the critic's path terms read the
        # privileged full H_world route; the reward terms switch to the same reference.
        if world_path_enabled():
            apply_world_path_observations(self)


def apply_stair_step_height_override(env_cfg, step_min=None, step_max=None):
    """Explicit Play/Eval override of the dedicated `stairs` sub-terrain step height.

    Play configs pin the deployment staircase (0.15-0.20 m) so a staged training shell cannot
    leak an easier staircase into evaluation. `play.py --stair_step_min/--stair_step_max` calls
    this to opt in explicitly, e.g. 0.10/0.12 m to view a policy trained on the low band.
    """
    terrain = getattr(getattr(env_cfg, "scene", None), "terrain", None)
    generator = getattr(terrain, "terrain_generator", None) if terrain is not None else None
    stairs = generator.sub_terrains.get("stairs") if generator is not None else None
    if stairs is None:
        raise ValueError(
            "stair step height override requires a terrain generator with a 'stairs' sub-terrain"
        )
    if step_min is not None:
        stairs.stair_step_height_min = float(step_min)
    if step_max is not None:
        stairs.stair_step_height_max = float(step_max)
    if stairs.stair_step_height_min > stairs.stair_step_height_max:
        raise ValueError(
            f"stair step height range is empty: min {stairs.stair_step_height_min} "
            f"> max {stairs.stair_step_height_max}"
        )
    return stairs


@configclass
class Go2WNavigationEnvCfg_PathAwareV1p6_PLAY(Go2WNavigationEnvCfg_PathAwareV1p6):
    """Playback counterpart of the v1.6 RealSense task.

    Uses the same 4x12 terrain grid as the B2W evaluation (so stairs/maze/pits are all present),
    20 environments, the 60 s protocol and no observation corruption or external pushes.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 20
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = EVAL_TERRAIN_ROWS
            self.scene.terrain.terrain_generator.num_cols = EVAL_TERRAIN_COLS

        self.observations.policy.enable_corruption = False
        self.observations.policy.depth_image.params.pop("hole_augment", None)
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.commands.robot_goal.debug_vis = True
        self.episode_length_s = 60.0
        # Playback and evaluation judge the 3-step bar (2026-12-07). Deployment hard-stops on the
        # localization estimate of "arrived", so the policy is no longer asked to hold an 8-step
        # (1.5 s) dwell; training runs the same 3 steps (`GO2W_DWELL_STEPS=3`). The assignment stays
        # explicit: a shell that still exports `GO2W_DWELL_STEPS` must not leak into an evaluation.
        # `--goal_dwell_steps` on `eval_policy.py` overrides it when an older bar is needed.
        self.commands.robot_goal.required_steps_at_goal = 3
        self.curriculum.dwell_steps_curriculum = None
        # A staged training shell must not leak an easier staircase into evaluation: width and step
        # height are pinned back to the deployment geometry.
        _play_stairs = self.scene.terrain.terrain_generator.sub_terrains.get("stairs")
        if _play_stairs is not None:
            _play_stairs.stair_width_m = 1.35
            _play_stairs.stair_step_height_min = 0.15
            _play_stairs.stair_step_height_max = 0.20


@configclass
class Go2WNavigationEnvCfg_PathAwareV1p6_VIEW(Go2WNavigationEnvCfg_PathAwareV1p6_PLAY):
    """Playback restricted to the three terrains under inspection: maze, long stairs, doors.

    Same clean Play protocol (no observation corruption, no real-mask hole replay, no pushes,
    60 s episodes), but the terrain generator keeps only ``maze`` / ``stairs`` / ``doors`` with
    equal proportions. The grid is deliberately tiny (1 row x 3 columns = 3 tiles) so terrain
    generation is fast and the three tiles are easy to find: column 0 is maze, column 1 is
    stairs, column 2 is doors, and the three environments each sit on one of them. The viewport
    camera is left to the user, exactly as in the normal Play task. ``descent_goal_prob=0.4`` adds
    episodes that start on the stair platform and drive down, so descending behaviour (absent from
    the ascent-only training distribution) can be inspected.
    """

    def __post_init__(self):
        super().__post_init__()
        gen = self.scene.terrain.terrain_generator
        keep = {"maze", "stairs", "doors"}
        missing = keep - set(gen.sub_terrains)
        if missing:
            raise ValueError(f"view terrain is missing sub-terrains: {sorted(missing)}")
        gen.sub_terrains = {k: v for k, v in gen.sub_terrains.items() if k in keep}
        for sub in gen.sub_terrains.values():
            sub.proportion = 1.0 / len(gen.sub_terrains)
        # The unified Go2W env runs the curriculum off (`Go2WNavigationEnvCfg_Paper`), which draws a
        # random sub-terrain *per tile*; then a 3-tile view can come up as two stairs and no door.
        # Turn it on here so the column -> type mapping is deterministic: 0 maze, 1 stairs, 2 doors.
        gen.curriculum = True
        # 1 row x 3 columns: one tile per sub-terrain, difficulty sampled inside the usual range.
        # `terrain_types = arange(num_envs) // (num_envs / num_cols)` gives env i column i.
        gen.num_rows = 1
        gen.num_cols = len(gen.sub_terrains)
        self.scene.num_envs = gen.num_cols
        # Viewing: a share of episodes starts on the stair platform and drives down, so descending
        # behaviour can be inspected (training itself stays ascent-only, `descent_goal_prob=0`).
        self.commands.robot_goal.descent_goal_prob = 0.4



# =============================================================================
# Phase 5: Fine-Grained Refinement on Full Complexity (vx=1.5 m/s)
# =============================================================================
@configclass
class Go2WNavigationEnvCfg_Phase5(Go2WNavigationEnvCfg):
    """Phase 5: Trajectory smoothing and fine refinement for real-world deployment."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.velocity_command.policy_scaling = _get_velocity_scale(1.5)
        self.scene.terrain.terrain_generator = apply_go2w_terrain_env_overrides(
            GO2W_PHASE5_TERRAIN_CFG, default_diff=(0.3, 0.8)
        )
        init_level = int(os.environ.get("GO2W_INIT_LEVEL", "0").strip())
        self.scene.terrain.max_init_terrain_level = init_level


# =============================================================================
# PureMaze & Development & Play
# =============================================================================

@configclass
class Go2WNavigationEnvCfg_PureMaze(Go2WNavigationEnvCfg):
    """100% paper-style pure maze corridors (SRU-Odin special refinement task)."""

    def __post_init__(self):
        super().__post_init__()
        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains
        for name in list(sub_terrains.keys()):
            sub_terrains[name].proportion = 1.0 if name == "maze" else 0.0
        if "maze" in sub_terrains:
            sub_terrains["maze"].randomize_wall = False
            sub_terrains["maze"].random_wall_ratio = 0.0
            sub_terrains["maze"].add_stairs_to_maze = True

        self.actions.velocity_command.policy_scaling = _get_velocity_scale(1.5)
        init_level = int(os.environ.get("GO2W_INIT_LEVEL", "0").strip())
        self.scene.terrain.max_init_terrain_level = init_level


@configclass
class Go2WNavigationEnvCfg_DEV(Go2WNavigationEnvCfg_Phase1):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 30
        self.scene.terrain.max_init_terrain_level = 0


@configclass
class Go2WNavigationEnvCfg_PLAY(Go2WNavigationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 20
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 2
            self.scene.terrain.terrain_generator.num_cols = 2

        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # Playback is for inspection: show goal/spawn markers and the planned A* path. Training
        # keeps the base config's `False` to avoid the per-step marker update cost.
        self.commands.robot_goal.debug_vis = True


@configclass
class Go2WNavigationEnvCfg_PathAwareNoCurriculum_PLAY(Go2WNavigationEnvCfg_PLAY):
    """Play counterpart of the paper-aligned Go2W task (same camera model)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.curriculum = False
        _apply_paper_depth_camera(self)


# Backward Compatibility Aliases
Go2WNavigationEnvCfg_Stage1 = Go2WNavigationEnvCfg_Phase1
Go2WNavigationEnvCfg_Stage2 = Go2WNavigationEnvCfg_Phase3
Go2WNavigationEnvCfg_Stage3 = Go2WNavigationEnvCfg_Phase4


@configclass
class Go2WLowObsNavigationEnvCfg(Go2WNavigationEnvCfg):
    """Go2W navigation env with real-aligned camera pose (body center +10cm, straight ahead) and 40-80cm obstacles."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab_nav_task.terrains import LOW_OBS_MAZE_TERRAIN_CFG

        # 1. Mount 40-80cm low obstacle terrain
        self.scene.terrain.terrain_generator = LOW_OBS_MAZE_TERRAIN_CFG

        # 2. Camera pose: body center +10cm (Z=+0.10m), straight ahead (Pitch=0 deg)
        self.scene.raycast_camera.offset.pos = (0.0, 0.0, 0.10)
        self.scene.raycast_camera.offset.rot = (1.0, 0.0, 0.0, 0.0)


@configclass
class Go2WLowObsNavigationEnvCfg_PLAY(Go2WNavigationEnvCfg_PLAY):
    """Play env for Go2W with 40-80cm obstacles and real-aligned camera pose."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab_nav_task.terrains import LOW_OBS_MAZE_TERRAIN_CFG

        self.scene.terrain.terrain_generator = LOW_OBS_MAZE_TERRAIN_CFG
        self.scene.raycast_camera.offset.pos = (0.0, 0.0, 0.10)
        self.scene.raycast_camera.offset.rot = (1.0, 0.0, 0.0, 0.0)


# =============================================================================
# Arrival Heading Control Fine-Tuning Environment Configs
# =============================================================================

@configclass
class Go2WHeadingRewardsCfg(Go2WRewardsCfg):
    """Reward terms for Go2W arrival heading control."""

    # 1. 到达目标点机身朝向对齐门控奖励 (d <= 1.0m 时平滑开启，d->0 时权重为 1.0)
    target_heading = RewTerm(
        func=mdp.target_heading_alignment,
        weight=1.0,
        params={"command_name": "robot_goal", "distance_threshold": 1.0},
    )

    # 2. 到达目标点制动解耦惩罚 (解耦线速度与角速度，允许未对准朝向时原地自转，对齐后施加角速度阻尼)
    velocity_at_goal = RewTerm(
        func=mdp.velocity_at_goal_heading_penalty,
        weight=-1.0,
        params={"command_name": "robot_goal", "distance_threshold": 0.5, "heading_tolerance": 0.1745},
    )

    # 3. 适度放宽侧移约束 (保留合理横移与原地踏步自由度，死区放宽至 0.10m/s，系数由 -0.5 降至 -0.1)
    lateral_movement = RewTerm(
        func=mdp.lateral_movement_l2,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot"), "deadzone": 0.10},
    )


from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab_nav_task.navigation.mdp.custom_noise import DeltaTransformationNoiseCfg
from isaaclab_nav_task.navigation.navigation_env_cfg import ObservationsCfg


@configclass
class PolicyHeadingCfg(ObsGroup):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel_delayed, noise=Unoise(n_min=-0.2, n_max=0.2))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel_delayed, noise=Unoise(n_min=-0.1, n_max=0.1))
    projected_gravity = ObsTerm(func=mdp.projected_gravity_delayed, noise=Unoise(n_min=-0.1, n_max=0.1))
    last_action = ObsTerm(func=mdp.last_action)
    target_position = ObsTerm(
        func=mdp.generated_commands_reshaped_delayed,
        params={"command_name": "robot_goal", "flatten": True},
        noise=DeltaTransformationNoiseCfg(rotation=0.1, translation=0.5, noise_prob=0.1, remove_dist=False),
    )
    target_heading = ObsTerm(func=mdp.target_heading_delayed, params={"command_name": "robot_goal"})
    depth_image = ObsTerm(func=mdp.depth_image_noisy_delayed, params={"sensor_cfg": SceneEntityCfg("raycast_camera")})

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class CriticHeadingCfg(ObsGroup):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    last_action = ObsTerm(func=mdp.last_action)
    target_position = ObsTerm(
        func=mdp.generated_commands_reshaped, params={"command_name": "robot_goal", "flatten": True}
    )
    target_heading = ObsTerm(func=mdp.target_heading, params={"command_name": "robot_goal"})
    time_normalized = ObsTerm(func=mdp.time_normalized, params={"command_name": "robot_goal"})
    height_scan_critic = ObsTerm(
        func=mdp.height_scan_feat, params={"sensor_cfg": SceneEntityCfg("height_scanner_critic")}
    )
    depth_image = ObsTerm(func=mdp.depth_image_prefect, params={"sensor_cfg": SceneEntityCfg("raycast_camera")})

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class MetricsHeadingCfg(ObsGroup):
    """Observations for heading-aware metrics tracking."""

    in_goal = ObsTerm(
        func=mdp.in_goal_with_heading,
        params={"distance_threshold": 0.4, "heading_threshold": 0.1745, "goal_cmd_name": "robot_goal"},
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class ObservationsHeadingCfg(ObservationsCfg):
    policy: PolicyHeadingCfg = PolicyHeadingCfg()
    critic: CriticHeadingCfg = CriticHeadingCfg()
    metrics: MetricsHeadingCfg = MetricsHeadingCfg()


@configclass
class Go2WNavigationEnvCfg_Heading(Go2WNavigationEnvCfg):
    """Go2W navigation environment for arrival heading control fine-tuning."""

    rewards: Go2WHeadingRewardsCfg = Go2WHeadingRewardsCfg()
    observations: ObservationsHeadingCfg = ObservationsHeadingCfg()

    def __post_init__(self):
        super().__post_init__()
        self.rewards = Go2WHeadingRewardsCfg()
        self.observations = ObservationsHeadingCfg()
        # CRITICAL: DreamWaQ requires 57-dim low-level observations (no base_lin_vel)
        self.observations.low_level_policy.base_lin_vel = None
        self.observations.low_level_policy.enable_corruption = False
        _set_fixed_stance_joint_reset(self)
        # Use heading-aware arrival termination (distance < 0.4m, heading error < 10 deg, settled)
        self.terminations.early_termination.func = mdp.at_goal_with_heading_navigation
        self.terminations.early_termination.params = {
            "distance_threshold": 0.4,
            "heading_threshold": 0.1745,  # ~10 degrees
            "goal_cmd_name": "robot_goal",
            "velocity_threshold": 0.50,
            "fixed_dwell_time": 5.0,
            "required_align_steps": 2,
        }
        # Use heading-aware timeout termination (record success only if heading aligned)
        self.terminations.time_out.func = mdp.time_out_with_heading_navigation
        self.terminations.time_out.params = {
            "distance_threshold": 0.4,
            "heading_threshold": 0.1745,  # ~10 degrees
            "goal_cmd_name": "robot_goal",
        }
        # Flat exploration terrain with sparse obstacles for smooth fine-tuning
        self.actions.velocity_command.policy_scaling = _get_velocity_scale(1.5)
        self.scene.terrain.terrain_generator = apply_go2w_terrain_env_overrides(
            GO2W_PHASE1_TERRAIN_CFG, default_diff=(0.0, 0.4)
        )
        init_level = int(os.environ.get("GO2W_INIT_LEVEL", "0").strip())
        self.scene.terrain.max_init_terrain_level = init_level

