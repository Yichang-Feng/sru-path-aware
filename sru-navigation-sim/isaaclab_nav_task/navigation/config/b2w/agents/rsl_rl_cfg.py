# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""RSL-RL agent configurations for B2W navigation tasks."""

from isaaclab.utils import configclass

from isaaclab_nav_task.navigation.config.rl_cfg import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class B2WNavMDPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """MDPO runner configuration for B2W navigation."""

    num_steps_per_env = 16
    max_iterations = 15000
    save_interval = 500
    logger = "wandb"
    seed = 60
    wandb_project = "isaaclab_nav_b2w"
    experiment_name = "b2w_navigation_mdpo"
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
        image_input_dims=(64, 5, 8),  # depth image: 64 channels * 5 * 8 = 2560
        height_input_dims=(64, 7, 7),  # encoded height_scan_critic: 64*7*7 = 3136
        # 20 waypoints * 4 floats: 15 global path points + 5 local path points (2 m lookahead,
        # 0.4-2.0 m). The local points are also the near-query tokens of the image attention.
        path_length=80,
        near_far_attention=True,
        local_path_points=5,
        local_path_horizon_m=2.0,
        # Bound the exploration noise (std in [0.082, 0.67]). `log_std_max` is only the *initial*
        # ceiling here: the MDPO log_std schedule below starts at the same -0.4 and moves it down.
        # v1.6: was 0.1 (std 1.10), which let sigma climb to 0.93 from scratch and collapse success.
        log_std_min=-2.5,
        log_std_max=-0.4,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="MDPO",
        value_loss_coef=0.02,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # 5.0, effectively off. With the default 0.2, `value_clipped = target + clamp(V - target,
        # +-0.2)` and `torch.max` of the two squared errors means a sample whose value has moved
        # more than 0.2 from the rollout value contributes *zero* gradient - so the critic can move
        # at most 0.2 per iteration. Against returns of +25 / -50 that needs ~200 iterations before
        # the value means anything: v1p2's explained variance was 0.002 / 0.003 / 0.072 / 0.155 /
        # 0.303 / 0.534 / 0.722 at iterations 50 / 100 / 150 / 200 / 300 / 350 / 500, i.e. the
        # policy spent its first 300 iterations optimising advantages that were essentially raw,
        # uncentred returns. Not lowered alongside the other v1.3 fixes because they all land in the
        # same run; see docs/reports/v1p2_early_analysis_2026-11-27.md section 8.
        value_clip_param=5.0,
        # v1.6: 20% of episodes see no path (global + local zeroed, d_path zeroed, near queries
        # replaced by forward anchors). Forces the image branch to carry near-field geometry.
        path_dropout_prob=0.2,
        # Entropy bonus annealed to zero: it must not keep pushing log_std up for the whole run.
        entropy_coef=0.001,
        entropy_schedule="cosine",
        min_entropy_coef=0.0,
        entropy_hold_iters=400,
        entropy_decay_span=2600,
        num_learning_epochs=5,
        num_mini_batches=4,
        # Cosine decay to a 1e-4 floor. NOT "adaptive": MDPO does not implement it and the LR would
        # silently stay frozen at its initial value for the whole run.
        learning_rate=1.0e-3,
        min_learning_rate=1.0e-4,
        schedule="cosine",
        gamma=0.999,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # Moving ceiling on the action noise, compressed into the 4000 iterations this task actually
        # runs: 0.1 -> -0.6 (600-2200) -> -1.0 (2200-3600). With the previous 1000/5000/8000 schedule
        # the run never entered its low-noise phase (at iter 4000 sigma was still 0.61), which makes
        # both "learn to brake inside 0.5 m" and "learn to turn" harder than they need to be.
        log_std_schedule="cosine",
        # v1.6 sigma fix (2026-12-01). The from-scratch run reached sigma 0.93 by iteration ~650
        # with the old initial ceiling (+0.1, i.e. std 1.10) and anneal start 600 - the same sigma
        # as the B12 warm-start incident. Success peaked at 0.436 while sigma was ~0.60 and fell to
        # ~0.15 as sigma climbed to 0.93. Hold the ceiling at exp(-0.4) = 0.67 from the start and
        # begin the anneal at 300, so the policy stays near the low-sigma regime where it was best.
        # Go2W's PathAwareV2 runner overrides these back to the old values.
        log_std_anneal_start=300,
        log_std_anneal_mid=2200,
        log_std_anneal_end=3600,
        log_std_max_initial=-0.4,
        log_std_max_mid=-0.6,
        log_std_max_final=-1.0,
        # v1.6 4000→6000 resume: after the main schedule has held -1.0, lower the ceiling again to
        # std 0.25 (ln 0.25 = -1.3863) by iteration 5500, then keep it there. This keeps the
        # 0→3600 schedule that the run was trained with and only changes the tail.
        log_std_tail_start=4000,
        log_std_tail_end=5500,
        log_std_tail_max=-1.3862943611198906,
    )


@configclass
class B2WNavMDPORunnerDevCfg(B2WNavMDPORunnerCfg):
    """Development configuration for MDPO with reduced iterations."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 300
        self.experiment_name = "b2w_navigation_mdpo_dev"
        self.logger = "tensorboard"


@configclass
class B2WNavPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner configuration for B2W navigation."""

    num_steps_per_env = 16
    max_iterations = 15000
    save_interval = 500
    logger = "wandb"
    seed = 60
    wandb_project = "isaaclab_nav_b2w"
    experiment_name = "b2w_navigation_ppo"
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
        image_input_dims=(64, 5, 8),  # depth image: 64 channels * 5 * 8 = 2560
        height_input_dims=(64, 7, 7),  # encoded height_scan_critic: 64*7*7 = 3136
        path_length=80,  # 15 global + 5 local (2 m) path waypoints * 4 floats
        near_far_attention=True,
        local_path_points=5,
        local_path_horizon_m=2.0,
        # PPO has no moving-wall hook, so it keeps the static pre-v1.6 ceiling (std 1.10). This is
        # the ablation arm; the MDPO run uses -0.4 plus the v1.6 sigma fix above.
        log_std_min=-2.5,
        log_std_max=0.1,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=0.02,
        use_clipped_value_loss=True,
        clip_param=0.2,
        value_clip_param=0.2,
        path_dropout_prob=0.2,
        entropy_coef=0.00375,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class B2WNavPPORunnerDevCfg(B2WNavPPORunnerCfg):
    """Development configuration for PPO with reduced iterations."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 300
        self.experiment_name = "b2w_navigation_ppo_dev"
        self.logger = "tensorboard"
