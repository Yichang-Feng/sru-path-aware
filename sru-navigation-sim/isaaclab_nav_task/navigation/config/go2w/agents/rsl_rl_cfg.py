# Copyright (c) 2022-2026, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""RSL-RL agent configurations for Go2W navigation tasks (SRU-Odin 5-Phase Curriculum)."""

import math
import os

from isaaclab.utils import configclass

from isaaclab_nav_task.navigation.config.rl_cfg import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)
from isaaclab_nav_task.navigation.config.path_aware import (
    ACTOR_LOCAL_DISTANCES_M,
    actor_local_only_enabled,
)
from isaaclab_nav_task.navigation.config.b2w.agents.rsl_rl_cfg import (  # isort: skip
    B2WNavMDPORunnerCfg,
    B2WNavPPORunnerCfg,
)


@configclass
class Go2WNavMDPORunnerPathAwareV2Cfg(B2WNavMDPORunnerCfg):
    """Path-aware v2 MDPO runner: identical hyperparameters and schedules to B2W, Go2W naming.

    Inheriting from the B2W runner on purpose. `path_length=120` (30 waypoints), the cosine LR and
    entropy anneal and the moving `log_std` ceiling must not be re-derived per robot - that is how
    the two configurations drifted apart before. Only the seed, project and log directory differ.
    """

    seed = 42
    wandb_project = "isaaclab_nav_go2w"
    experiment_name = "go2w_navigation_mdpo_pathaware_v2"
    # The spec's target is 4000 iterations (~17 h at 1046 envs); `--max_iterations` can extend it.
    max_iterations = 4000

    def __post_init__(self):
        super().__post_init__()
        # v1.6's near/far image attention and path dropout are B2W experiments. Go2W keeps the
        # single-query module and the full path observation, but inherits the shared 2 m / 5 point
        # local-path layout (and therefore path_length=80) from B2W.
        self.policy.near_far_attention = False
        self.policy.local_path_points = 0
        self.algorithm.path_dropout_prob = 0.0
        # Keep Go2W's pre-v1.6 sigma schedule; the B2W sigma fix is specific to this experiment.
        self.algorithm.log_std_anneal_start = 600
        self.algorithm.log_std_max_initial = 0.1
        # The v1.6 4000→5500 low-noise tail is also B2W-only.
        self.algorithm.log_std_tail_start = 0
        self.algorithm.log_std_tail_end = 0
        self.algorithm.log_std_tail_max = 0.0


@configclass
class Go2WNavPPORunnerPathAwareV2Cfg(B2WNavPPORunnerCfg):
    """PPO ablation arm of the path-aware v2 task (same policy and observation configuration)."""

    seed = 42
    wandb_project = "isaaclab_nav_go2w"
    experiment_name = "go2w_navigation_ppo_pathaware_v2"
    max_iterations = 4000

    def __post_init__(self):
        super().__post_init__()
        self.policy.near_far_attention = False
        self.policy.local_path_points = 0
        self.algorithm.path_dropout_prob = 0.0
        # Keep Go2W's pre-v1.6 sigma schedule; the B2W sigma fix is specific to this experiment.
        self.algorithm.log_std_anneal_start = 600
        self.algorithm.log_std_max_initial = 0.1
        # The v1.6 4000→5500 low-noise tail is also B2W-only.
        self.algorithm.log_std_tail_start = 0
        self.algorithm.log_std_tail_end = 0
        self.algorithm.log_std_tail_max = 0.0


@configclass
class Go2WNavMDPORunnerPathAwareV1p6Cfg(B2WNavMDPORunnerCfg):
    """Go2W path-aware v1.6: the B2W v1.6 MDPO training recipe with path dropout turned off.

    Unlike the v2 runner, this one rolls no v1.6 feature back: near/far attention, the 5-point /
    2 m local path, the B2W sigma fix and the 4000→5500 low-noise tail, seed 60 and 16
    steps/env all come from :class:`B2WNavMDPORunnerCfg` unchanged. Only the experiment identity
    differs (path dropout is disabled here, see ``__post_init__``); the environment is
    ``Go2WNavigationEnvCfg_PathAwareV1p6``, whose depth-noise model is the RealSense D435
    deployment camera from ``~/sru-local``.
    """

    seed = 60
    wandb_project = "isaaclab_nav_go2w"
    experiment_name = "go2w_navigation_mdpo_pathaware_v1p6"
    max_iterations = 6000

    def __post_init__(self):
        super().__post_init__()
        # 2026-12-15: path dropout (B2W v1.6) is harmful for Go2W and off by default.
        # The dropped episodes see no real route (global zeroed, local replaced by fixed
        # straight-ahead anchors — and under GO2W_ACTOR_LOCAL_ONLY that is the actor's whole
        # path block) while reward still pays the hidden true path, so the policy learned
        # "no path -> stand still" (ablate_path SR 0.005, freeze 0.97) and ~20% of training
        # episodes became time-outs, a ~0.17-0.19 time_out floor in the logs. eval/Play never
        # apply dropout, so this only pollutes the training distribution and metrics.
        self.algorithm.path_dropout_prob = 0.0
        # v1.8 rev 5 (2026-12-06): low-noise arm for the stairs. v1.6's ceiling bottoms out at
        # sigma 0.25 (ln 0.25 = -1.3863) and holds there from iteration 5500. `GO2W_NOISE_STD_FLOOR`
        # lowers that floor — and `log_std_max_final`, which is the value a resumed run at an
        # iteration past `log_std_anneal_end` actually sees — to the given std, e.g. 0.15.
        #
        # Why: the action noise is added to all three velocity dimensions in pre-tanh units with
        # `policy_scaling = [1.5, 1.0, 1.0]`, so a sigma of 0.25-0.37 is 0.25-0.37 m/s of lateral
        # command and rad/s of yaw command per step. On the 1.35 m staircase the 1 N
        # `base_contact` termination (base + .*hip + .*thigh) fires on the first brush with a side
        # wall, so under the v1.6 schedule stair attempts are sampled almost only as failures and
        # the policy learns to avoid the staircase instead of learning to climb it. Unset = v1.6
        # exactly (no behavioural change for every existing run).
        _std_floor = os.environ.get("GO2W_NOISE_STD_FLOOR", "").strip()
        if _std_floor:
            _log_floor = math.log(max(float(_std_floor), 1e-6))
            self.policy.log_std_max = _log_floor  # the actor's first rollout, before update() moves the wall
            self.algorithm.log_std_max_final = _log_floor
            self.algorithm.log_std_tail_max = _log_floor
            self.algorithm.log_std_tail_start = 0  # tail disabled; the main schedule holds the floor

        # 2026-12-14, opt-in (`GO2W_ACTOR_LOCAL_ONLY=1`): the actor sees only six non-uniform local
        # points and no global path; the critic keeps the 15 global + 5 local block. Must match
        # `Go2WNavigationEnvCfg_PathAwareV1p6`, which applies the observation surgery under the same
        # env var, and `path_aware.ACTOR_LOCAL_DISTANCES_M`.
        if actor_local_only_enabled():
            self.policy.path_length = 4 * len(ACTOR_LOCAL_DISTANCES_M)  # 24 floats (6 points)
            self.policy.local_path_points = len(ACTOR_LOCAL_DISTANCES_M)  # 6 local-path tokens
            self.policy.local_path_horizon_m = float(max(ACTOR_LOCAL_DISTANCES_M))  # 4.5 m
            self.policy.local_path_distances_m = list(ACTOR_LOCAL_DISTANCES_M)
            self.policy.critic_path_length = 80  # 15 global + 5 local, unchanged
            # Optional near/far split of the local-path query tokens (default 0 = legacy single
            # near group, so existing checkpoints stay loadable). With 4, near tokens query the
            # 0.4/0.8/1.2/2.0 m points and far tokens query 3.0/4.5 m in a separate attention/pool.
            _raw_near = os.environ.get("GO2W_NEAR_QUERY_POINTS", "0").strip()
            try:
                _near_query_points = int(_raw_near) if _raw_near else 0
            except ValueError as exc:
                raise ValueError(
                    f"GO2W_NEAR_QUERY_POINTS must be an integer, got {_raw_near!r}."
                ) from exc
            if _near_query_points < 0:
                raise ValueError(
                    f"GO2W_NEAR_QUERY_POINTS must be >= 0, got {_near_query_points}."
                )
            if _near_query_points:
                if _near_query_points >= len(ACTOR_LOCAL_DISTANCES_M):
                    raise ValueError(
                        "GO2W_NEAR_QUERY_POINTS must be < number of local points "
                        f"({len(ACTOR_LOCAL_DISTANCES_M)}) to form a far group, got "
                        f"{_near_query_points}."
                    )
                self.policy.near_query_points = _near_query_points
        # 2026-12-17: opt-in path-context FiLM conditioning on the raw local-path geometry.
        # Probes on model_3998 / model_4000 show the path encoder represents stair z but the
        # shared MLP ignores it for action selection; the FiLM modules give path geometry a direct
        # multiplicative route into the visual feature and pre-MLP feature. Zero-initialised, so
        # it starts as the exact identity.
        if os.environ.get("GO2W_PATH_CONTEXT_GATE", "0").strip().lower() in {"1", "true", "yes", "on"}:
            if int(self.policy.local_path_points) <= 0:
                raise ValueError("GO2W_PATH_CONTEXT_GATE requires local_path_points > 0")
            self.policy.path_context_gate = True
        # 2026-12-18: explicit attention-layout override for warm starts that were converted
        # from a single-query policy (e.g. sru-local). Default keeps the inherited B2W value.
        _raw_nf = os.environ.get("GO2W_NEAR_FAR_ATTENTION", "").strip().lower()
        if _raw_nf:
            if _raw_nf in {"1", "true", "yes", "on"}:
                self.policy.near_far_attention = True
            elif _raw_nf in {"0", "false", "no", "off"}:
                self.policy.near_far_attention = False
            else:
                raise ValueError(
                    f"GO2W_NEAR_FAR_ATTENTION must be a boolean (0/1), got {_raw_nf!r}."
                )
        # Fine-tuning preset for a policy warm-started from sru-local (see
        # scripts/surgery_srulocal_path.py): single-query attention, low LR and a fixed,
        # moderate action-noise ceiling so the pretrained behaviour is not washed out.
        if os.environ.get("GO2W_SRULOCAL_FINETUNE", "0").strip().lower() in {"1", "true", "yes", "on"}:
            if int(self.policy.local_path_points) <= 0:
                raise ValueError("GO2W_SRULOCAL_FINETUNE requires local_path_points > 0")
            self.policy.near_far_attention = False
            self.algorithm.learning_rate = 2.0e-4
            self.algorithm.min_learning_rate = 2.0e-5
            self.policy.log_std_max = math.log(0.33)
            self.algorithm.log_std_schedule = "fixed"
            self.algorithm.log_std_tail_start = 0
            print(
                "[finetune] sru-local preset: near_far_attention=False, lr=2e-4->2e-5, "
                "log_std_max=ln(0.33) fixed",
                flush=True,
            )


@configclass
class Go2WNavPPORunnerPathAwareV1p6Cfg(Go2WNavMDPORunnerPathAwareV1p6Cfg):
    """Go2W path-aware v1.6 with PPO: the preferred single-policy training config (2026-12-18).

    The SRU paper's DML/MDPO was a regularizer for learning slow long-horizon spatial memory.
    The current task is local path following + short-horizon obstacle avoidance with the global
    route supplied externally as path tokens, and MDPO's two half-data critics + actor-only KL
    coupling dilute critic credit assignment. Future Go2W path-aware training defaults to PPO.

    Inherits the exact v1.6 environment/observation flags from the MDPO runner (local-only 6-point
    path, split near/far queries, path-context FiLM, sru-local fine-tune preset/freeze, path
    dropout off, seed 60) and replaces only the algorithm with a single policy on all envs.

    2026-12-21: the first PPO v1.6 run (2026-12-18, 6000 it) exposed two scheduling defects. The
    adaptive LR schedule hit PPO's hard-coded 1e-5 floor by ~iter 3000 (LR was already 1e-4 by
    iter 500), so the policy was effectively frozen for the second half while the blocker
    curriculum kept raising difficulty: completion peaked at 0.50 around iter 1400-2400 and
    decayed to 0.43. The static `log_std_max=-0.4` wall pinned sigma at 0.67 for all 6000 iters
    (high action-rate cost, worse no-blocker success). PPO now supports the same iteration-indexed
    schedules as MDPO.

    The first no-reverse PPO run with cosine LR 1e-3->1e-4, sigma 0.67 held to 1500 and fixed
    entropy 0.001 (2026-12-21 local run, stopped ~iter 790) learned quickly (success_rate 0.61,
    success_blocker peak ~0.22, stairs_up ~0.58 by iter 200-400) and then drifted progressively
    into slow/stalled behavior: stairs_up 0.58->0.11, success_blocker 0.24->0.10, time_out
    0.02->0.18, standstill_frac 0.02->0.07, base_contact flat ~0.36, stairs_down rising
    0.60->0.76. Environment/path/reward distributions were stable, so this was optimization
    drift under sustained high LR/Adam with no KL constraint and maximum exploration noise,
    not a reward or network failure. This runner therefore uses a more conservative PPO recipe,
    aligned with the proven MDPO v1.6 noise/entropy schedules:
      * LR cosine 2.5e-4 -> 2.5e-5 over `max_iterations` (canonical Adam PPO range; the
        2026-12-21 3e-4 run still had an early global collapse at iter ~140-200 while sigma was
        pinned at 0.67, after which no_blocker/stairs recovered but blocker success stayed ~0.10);
      * a lower/earlier log_std ceiling: sigma 0.55 held to 100, then 0.50 by 1800, 0.37 by
        3200 and 0.25 through the 4000->5500 tail (the 0.67 early plateau maximized policy
        stochasticity during the value-loss spike that triggered the conservative timeout basin);
      * entropy_coef 0.001 cosine-annealed to 0 (hold 400, decay span 2600).
    """

    experiment_name = "go2w_navigation_ppo_pathaware_v1p6"
    max_iterations = 6000
    # The runner only applies reward shifting for MDPO (`is_mdpo` guard); keep this honest.
    reward_shifting_value = 0.0
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=0.02,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # Same critic freedom as the v1.6 MDPO recipe: 0.2 caps the critic's movement at 0.2 per
        # iteration against returns of +25 / -50 (see B2WNavMDPORunnerCfg).
        value_clip_param=5.0,
        path_dropout_prob=0.2,  # overridden to 0.0 by the inherited Go2W __post_init__
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.5e-4,
        # Cosine decay to a 2.5e-5 floor (canonical PPO/Adam range). 1e-3 collapsed the 12-21 run;
        # 3e-4 still showed an early conservative collapse at 140-200, hence the tighter recipe.
        min_learning_rate=2.5e-5,
        schedule="cosine",
        desired_kl=0.01,
        # 2026-12-22: stop the remaining epochs of an update when the mini-batch approximate KL
        # exceeds 0.03, guarding against the recurring early global collapse (~iter 140-190).
        target_kl=0.03,
        gamma=0.999,
        lam=0.95,
        max_grad_norm=1.0,
        entropy_schedule="cosine",
        min_entropy_coef=0.0,
        entropy_hold_iters=400,
        entropy_decay_span=2600,
        log_std_schedule="cosine",
        log_std_anneal_start=100,
        log_std_anneal_mid=1800,
        log_std_anneal_end=3200,
        log_std_max_initial=-0.6,
        log_std_max_mid=-0.7,
        log_std_max_final=-1.0,
        log_std_tail_start=4000,
        log_std_tail_end=5500,
        log_std_tail_max=-1.3862943611198906,
    )

    def __post_init__(self):
        super().__post_init__()
        if os.environ.get("GO2W_SRULOCAL_FINETUNE", "0").strip().lower() in {"1", "true", "yes", "on"}:
            # PPO's adaptive LR can raise the LR back up to 1e-3 when KL is low; a warm-started
            # fine-tune must keep the low 2e-4 LR fixed.
            self.algorithm.schedule = "fixed"


@configclass
class Go2WNavMDPORunnerPathAwareV2DevCfg(Go2WNavMDPORunnerPathAwareV2Cfg):
    """Smoke-test variant of the path-aware v2 MDPO runner."""

    max_iterations = 300
    experiment_name = "go2w_navigation_mdpo_pathaware_v2_dev"
    logger = "tensorboard"


@configclass
class Go2WNavPPORunnerPathAwareV2DevCfg(Go2WNavPPORunnerPathAwareV2Cfg):
    """Smoke-test variant of the path-aware v2 PPO runner."""

    max_iterations = 300
    experiment_name = "go2w_navigation_ppo_pathaware_v2_dev"
    logger = "tensorboard"


@configclass
class Go2WNavMDPORunnerPaperCfg(B2WNavMDPORunnerCfg):
    """Identical to the paper-aligned B2W MDPO runner; only the experiment name differs."""

    experiment_name = "go2w_navigation_mdpo_paper"


@configclass
class Go2WNavMDPORunnerPaperDevCfg(Go2WNavMDPORunnerPaperCfg):
    """Smoke-test variant of the paper-aligned Go2W runner."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 300
        self.experiment_name = "go2w_navigation_mdpo_paper_dev"
        self.logger = "tensorboard"


# =============================================================================
# Base Runner Definitions
# =============================================================================

@configclass
class Go2WNavBaseRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24  # 4.8s 轨迹窗口，确保 MemorySRU 时序充分展开
    save_interval = 200
    logger = "tensorboard"
    seed = 42
    wandb_project = "isaaclab_nav_go2w"
    empirical_normalization = False
    reward_shifting_value = 0.05
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCriticSRU",
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        rnn_hidden_size=512,
        rnn_type="lstm_sru",
        rnn_num_layers=1,
        dropout=0.2,
        num_cameras=1,
        image_input_dims=(64, 5, 8),  # 64 channels * 5 * 8 = 2560
        height_input_dims=(64, 7, 7),  # 64 channels * 7 * 7 = 3136
        # Same bounds as the B2W runner (see `b2w/agents/rsl_rl_cfg.py`). The Go2W run of
        # 2026-11-23 trained without them and `Policy/mean_noise_std` went 0.92 -> 12.05 over
        # 4900 iterations, costing -16.6 per episode in `action_rate_l1` alone.
        log_std_min=-2.5,
        log_std_max=0.2,
    )


# =============================================================================
# MDPO 5-Phase Runners (Primary Algorithm, strictly aligned with SRU-Odin B2W MDPO)
# =============================================================================

@configclass
class Go2WNavMDPORunnerPhase1Cfg(Go2WNavBaseRunnerCfg):
    """Phase 1: Cold start exploration (0 -> 500 iters)."""
    max_iterations = 500
    save_interval = 250
    experiment_name = "go2w_navigation_mdpo_phase1"
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="MDPO",
        value_loss_coef=0.02,
        use_clipped_value_loss=True,
        clip_param=0.2,
        value_clip_param=0.2,
        entropy_coef=0.005,       # 维持充分的冷启动探索度
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="exponential",   # 标准指数平滑衰减
        gamma=0.995,              # 贴合 60s (300 步) 单回合的高效信用分配
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Go2WNavMDPORunnerPhase2Cfg(Go2WNavMDPORunnerPhase1Cfg):
    """Phase 2: Stabilization & precision stopping (500 -> 1,500 iters, +1000 iters; P1+P2=1500 total)."""
    max_iterations = 1000
    save_interval = 250
    experiment_name = "go2w_navigation_mdpo_phase2"
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.003


@configclass
class Go2WNavMDPORunnerPhase3Cfg(Go2WNavMDPORunnerPhase1Cfg):
    """Phase 3: Stairs (10-15cm) & moderate mazes (1,500 -> 3,000 iters, +1500 iters)."""
    max_iterations = 1500
    save_interval = 250
    experiment_name = "go2w_navigation_mdpo_phase3"
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.003


@configclass
class Go2WNavMDPORunnerPhase4Cfg(Go2WNavMDPORunnerPhase1Cfg):
    """Phase 4: Full 20cm stairs, pits, and dense mazes (3,000 -> 4,500 iters, +1500 iters)."""
    max_iterations = 1500
    save_interval = 250
    experiment_name = "go2w_navigation_mdpo_phase4"
    def __post_init__(self):
        super().__post_init__()
        # 1. 学习率平滑余弦衰减：从 1.0e-3 降至 1.0e-4
        self.algorithm.schedule = "cosine"
        self.algorithm.learning_rate = 1.0e-3
        self.algorithm.min_learning_rate = 1.0e-4

        # 2. 策略熵平滑衰减：前 200 轮预热保持 0.003 探索深坑/20cm台阶，随后余弦退火至 0.001 紧致收敛
        self.algorithm.entropy_coef = 0.003
        self.algorithm.min_entropy_coef = 0.001
        self.algorithm.entropy_hold_iters = 200
        self.algorithm.entropy_decay_span = 1300
        self.algorithm.entropy_schedule = "cosine"

        # 3. PPO Clip 参数平滑余弦衰减：从 0.20 降至 0.15，后期收紧信任域消除抖动
        self.algorithm.clip_param = 0.20
        self.algorithm.value_clip_param = 0.20
        self.algorithm.min_clip_param = 0.15
        self.algorithm.clip_schedule = "cosine"


@configclass
class Go2WNavMDPORunnerPhase5Cfg(Go2WNavMDPORunnerPhase1Cfg):
    """Phase 5: Trajectory smoothing & fine-grained refinement (4,500 -> 6,000 iters, +1500 iters; P4+P5=3000 total)."""
    max_iterations = 1500
    save_interval = 250
    experiment_name = "go2w_navigation_mdpo_phase5"
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.002  # 收紧探索，压制指令抖动
        self.algorithm.desired_kl = 0.01
        self.algorithm.clip_param = 0.15
        self.algorithm.value_clip_param = 0.15
        self.algorithm.learning_rate = 5.0e-4


@configclass
class Go2WNavMDPORunnerPureMazeCfg(Go2WNavMDPORunnerPhase5Cfg):
    """Pure-maze corridor refinement."""
    experiment_name = "go2w_navigation_mdpo_puremaze"


@configclass
class Go2WNavMDPORunnerDevCfg(Go2WNavMDPORunnerPhase1Cfg):
    """Development / smoke testing."""
    max_iterations = 300
    experiment_name = "go2w_navigation_mdpo_dev"


# =============================================================================
# PPO 5-Phase Runners (Baseline Algorithm)
# =============================================================================

@configclass
class Go2WNavPPORunnerPhase1Cfg(Go2WNavBaseRunnerCfg):
    """Phase 1: Cold start exploration (0 -> 500 iters)."""
    max_iterations = 500
    save_interval = 250
    experiment_name = "go2w_navigation_ppo_phase1"
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=0.02,
        use_clipped_value_loss=True,
        clip_param=0.15,
        value_clip_param=0.15,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.02,
        max_grad_norm=0.8,
    )


@configclass
class Go2WNavPPORunnerPhase2Cfg(Go2WNavPPORunnerPhase1Cfg):
    """Phase 2: Stabilization & precision stopping (500 -> 1,500 iters, +1000 iters; P1+P2=1500 total)."""
    max_iterations = 1000
    save_interval = 250
    experiment_name = "go2w_navigation_ppo_phase2"
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.003


@configclass
class Go2WNavPPORunnerPhase3Cfg(Go2WNavPPORunnerPhase1Cfg):
    """Phase 3: Stairs (10-15cm) & moderate mazes (1,500 -> 3,000 iters, +1500 iters)."""
    max_iterations = 1500
    save_interval = 250
    experiment_name = "go2w_navigation_ppo_phase3"
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.003


@configclass
class Go2WNavPPORunnerPhase4Cfg(Go2WNavPPORunnerPhase1Cfg):
    """Phase 4: Full 20cm stairs, pits, and dense mazes (3,000 -> 4,500 iters, +1500 iters)."""
    max_iterations = 1500
    save_interval = 250
    experiment_name = "go2w_navigation_ppo_phase4"
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.003


@configclass
class Go2WNavPPORunnerPhase5Cfg(Go2WNavPPORunnerPhase1Cfg):
    """Phase 5: Trajectory smoothing & fine-grained refinement (4,500 -> 6,000 iters, +1500 iters; P4+P5=3000 total)."""
    max_iterations = 1500
    save_interval = 250
    experiment_name = "go2w_navigation_ppo_phase5"
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.002
        self.algorithm.desired_kl = 0.015
        self.algorithm.clip_param = 0.12
        self.algorithm.value_clip_param = 0.12
        self.algorithm.learning_rate = 5.0e-4


@configclass
class Go2WNavPPORunnerPureMazeCfg(Go2WNavPPORunnerPhase5Cfg):
    """Pure-maze corridor refinement."""
    experiment_name = "go2w_navigation_ppo_puremaze"


@configclass
class Go2WNavPPORunnerDevCfg(Go2WNavPPORunnerPhase1Cfg):
    """Development / smoke testing."""
    max_iterations = 300
    experiment_name = "go2w_navigation_ppo_dev"


@configclass
class Go2WNavPPORunnerPathAwareNoCurriculumCfg(Go2WNavPPORunnerPhase1Cfg):
    """Paper-aligned single-stage PPO runner, matching the B2W baseline hyperparameters."""

    max_iterations = 15000
    save_interval = 500
    experiment_name = "go2w_navigation_ppo_pathaware_nocurriculum"

    def __post_init__(self):
        super().__post_init__()
        self.num_steps_per_env = 16
        self.algorithm.clip_param = 0.2
        self.algorithm.value_clip_param = 0.2
        self.algorithm.entropy_coef = 0.00375
        self.algorithm.desired_kl = 0.01
        self.algorithm.max_grad_norm = 1.0


# =============================================================================
# Warm-Start Fine-Tuning Runner (Strictly aligned with SRU-Odin Go2NavPPORunnerCfg)
# =============================================================================

@configclass
class Go2WNavPPOFineTuneRunnerCfg(Go2WNavBaseRunnerCfg):
    """PPO runner configuration for Go2W navigation, tuned for fine-tuning from a B2W checkpoint."""

    num_steps_per_env = 16
    max_iterations = 2500
    save_interval = 250
    logger = "tensorboard"
    seed = 42
    wandb_project = "isaaclab_nav_go2w"
    experiment_name = "go2w_navigation_ppo_ft_from_b2w"
    empirical_normalization = False
    reward_shifting_value = 0.05

    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCriticSRU",
        init_noise_std=0.5,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        rnn_hidden_size=512,
        rnn_type="lstm_sru",
        rnn_num_layers=1,
        dropout=0.2,
        num_cameras=1,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
    )

    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=0.05,
        use_clipped_value_loss=True,
        clip_param=0.1,
        value_clip_param=0.1,
        entropy_coef=0.001,
        num_learning_epochs=3,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.005,
        max_grad_norm=0.5,
    )


@configclass
class Go2WNavPPOLowObsRunnerCfg(Go2WNavPPOFineTuneRunnerCfg):
    """PPO runner for Go2W navigation low obstacle (40-80cm) fine-tuning from nav_policy.onnx."""
    max_iterations = 2000
    save_interval = 250
    experiment_name = "go2w_navigation_ppo_low_obs"

    def __post_init__(self):
        super().__post_init__()
        # Conservative fine-tuning parameters to preserve pre-trained navigation capabilities
        self.algorithm.learning_rate = 1.5e-4
        self.algorithm.clip_param = 0.10
        self.algorithm.value_clip_param = 0.10
        self.algorithm.desired_kl = 0.005
        self.policy.init_noise_std = 0.35


# =============================================================================
# Arrival Heading Control Fine-Tuning Runners (strictly aligned with SRU-Odin)
# =============================================================================

@configclass
class Go2WNavMDPOHeadingRunnerCfg(Go2WNavBaseRunnerCfg):
    """Conservative MDPO fine-tuning runner for arrival heading control from warmstart checkpoint."""
    max_iterations = 800
    save_interval = 100
    experiment_name = "go2w_navigation_mdpo_heading"

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.35
        self.algorithm = RslRlPpoAlgorithmCfg(
            class_name="MDPO",
            value_loss_coef=0.02,
            use_clipped_value_loss=True,
            clip_param=0.10,
            value_clip_param=0.10,
            entropy_coef=0.001,
            num_learning_epochs=3,
            num_mini_batches=4,
            learning_rate=1.5e-4,
            schedule="adaptive",
            gamma=0.995,
            lam=0.95,
            desired_kl=0.005,
            max_grad_norm=0.5,
        )


@configclass
class Go2WNavPPOHeadingRunnerCfg(Go2WNavBaseRunnerCfg):
    """Conservative PPO fine-tuning runner for arrival heading control from warmstart checkpoint."""
    max_iterations = 800
    save_interval = 100
    experiment_name = "go2w_navigation_ppo_heading"

    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.35
        self.algorithm = RslRlPpoAlgorithmCfg(
            class_name="PPO",
            value_loss_coef=0.05,
            use_clipped_value_loss=True,
            clip_param=0.10,
            value_clip_param=0.10,
            entropy_coef=0.001,
            num_learning_epochs=3,
            num_mini_batches=4,
            learning_rate=1.5e-4,
            schedule="adaptive",
            gamma=0.995,
            lam=0.95,
            desired_kl=0.005,
            max_grad_norm=0.5,
        )


# =============================================================================
# Backward Compatibility Aliases & Default Runners
# =============================================================================

Go2WNavMDPORunnerCfg = Go2WNavMDPORunnerPhase1Cfg
Go2WNavPPORunnerCfg = Go2WNavPPORunnerPhase1Cfg


