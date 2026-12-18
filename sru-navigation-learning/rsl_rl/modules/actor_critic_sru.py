#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  Created by Fan Yang, Per Frivik, Robotic Systems Lab, ETH Zurich 2025
#  SPDX-License-Identifier: BSD-3-Clause

"""Actor-Critic module with SRU (Structured Recurrent Unit) memory and attention.

Architecture follows the paper: Self-attention → Cross-attention → SRU → MLP with TC-Dropout.
Attention is applied in batched mode (outside RNN loop) for efficiency.
"""

from __future__ import annotations

import math
import os
from typing import List, Optional

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.networks.sru_memory import (
    LSTM_SRU,
    CrossAttentionFuseModule,
    NearFarCrossAttentionFuseModule,
    NearFarPathGroupCrossAttentionFuseModule,
    PathContextFiLM,
    PathEncoder,
)
from rsl_rl.utils import unpad_trajectories


def goal_noise_scale_from_log_distance(log_distance, radius: float, ramp: float, min_scale: float):
    """Per-env action-noise scale from the goal log-distance carried in the actor observation.

    1.0 at/outside `ramp` metres, `min_scale` inside `radius` metres, linear in between. Motivation
    (2026-12-10): the dwell bar is 3 consecutive steps below 0.25 m/s, while the training action
    noise is ~0.37 in pre-tanh units x 1.5 m/s ~ 0.55 m/s per step - a 3-step slow streak is almost
    unsamplable, and the policy can learn a periodic mean to hedge against the noise. Suppressing
    the *exploration* noise near the goal lets the stop be learned; deterministic inference
    (`act_inference`) is untouched. The scale is a deterministic function of the stored observation,
    so the rollout and the PPO update rebuild the same distribution and the ratio stays consistent.
    """
    d = torch.expm1(log_distance)
    span = max(float(ramp) - float(radius), 1e-6)
    frac = ((d - float(radius)) / span).clamp(0.0, 1.0)
    return float(min_scale) + (1.0 - float(min_scale)) * frac


class ActorCriticSRU(nn.Module):
    """Actor-Critic network with SRU memory and cross-attention for image processing.

    This module is designed for visual navigation tasks where the actor receives
    image observations and the critic receives both image and height map observations.

    Args:
        num_actor_obs: Total dimension of actor observations.
        num_critic_obs: Total dimension of critic observations.
        num_actions: Number of action dimensions.
        actor_hidden_dims: List of hidden layer dimensions for actor MLP.
        critic_hidden_dims: List of hidden layer dimensions for critic MLP.
        activation: Activation function name.
        init_noise_std: Initial standard deviation for action noise.
        image_input_dims: Tuple of (C, H, W) for image input.
        height_input_dims: Tuple of (C, H, W) for height map input.
        rnn_type: Type of RNN (currently only 'lstm' supported).
        dropout: Dropout probability.
        rnn_hidden_size: Hidden size of the RNN.
        rnn_num_layers: Number of RNN layers.
        time_embed_dim: Dimension of time embedding for critic.
        num_cameras: Number of cameras (1 or 2).
        path_length: Flattened length of the path observation (num_waypoints * path_input_dim).
        path_embed_dim: Latent dimension produced by the path encoder.
        path_input_dim: Number of raw features per waypoint (e.g. x, y, z, distance).
    """

    is_recurrent = True

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        actor_hidden_dims: Optional[list[int]] = None,
        critic_hidden_dims: Optional[list[int]] = None,
        activation: str = "elu",
        init_noise_std: float = 1.0,
        image_input_dims: tuple[int, int, int] = (64, 5, 8),
        height_input_dims: tuple[int, int, int] = (64, 7, 7),
        rnn_type: str = "lstm_sru",
        dropout: float = 0.2,
        rnn_hidden_size: int = 256,
        rnn_num_layers: int = 1,
        time_embed_dim: int = 8,
        num_cameras: int = 1,
        path_length: int = 60,
        path_embed_dim: int = 32,
        path_input_dim: int = 4,
        near_far_attention: bool = False,
        local_path_points: int = 0,
        near_query_points: int = 0,
        actor_has_target_position: Optional[bool] = None,
        path_context_gate: bool = False,
        local_path_horizon_m: float = 2.0,
        local_path_distances_m: Optional[list[float]] = None,
        critic_path_length: Optional[int] = None,
        log_std_min: float = -2.5,
        log_std_max: float = 0.2,
        **kwargs,
    ):
        if kwargs:
            print(f"[ActorCriticSRU] Warning: got unexpected arguments, which will be ignored: {list(kwargs.keys())}")
        if rnn_type != "lstm_sru":
            print(f"[ActorCriticSRU] Warning: rnn_type='{rnn_type}' is ignored. ActorCriticSRU always uses LSTM_SRU.")
        super().__init__()

        # Handle mutable default arguments
        if actor_hidden_dims is None:
            actor_hidden_dims = [256, 256, 256]
        if critic_hidden_dims is None:
            critic_hidden_dims = [256, 256, 256]

        self.image_input_dims = image_input_dims
        self.height_input_dims = height_input_dims
        self.num_cameras = num_cameras

        # Compute the total number of features from image and height inputs.
        self.num_image_features = image_input_dims[0] * image_input_dims[1] * image_input_dims[2]
        self.num_height_features = height_input_dims[0] * height_input_dims[1] * height_input_dims[2]

        self.num_actor_obs = num_actor_obs
        self.num_critic_obs = num_critic_obs

        self.path_length = path_length
        self.path_input_dim = path_input_dim
        if path_length % path_input_dim != 0:
            raise ValueError(f"path_length ({path_length}) must be a multiple of path_input_dim ({path_input_dim})")
        self.num_waypoints = path_length // path_input_dim
        # 2026-12-14, actor-local-only layout: the actor path block can be smaller than the critic's
        # (six local points vs 15 global + 5 local). Keep both lengths explicit; `None` means the
        # shared pre-2026-12-14 layout.
        self.critic_path_length = int(critic_path_length) if critic_path_length is not None else int(path_length)
        if self.critic_path_length % path_input_dim != 0:
            raise ValueError(
                f"critic_path_length ({self.critic_path_length}) must be a multiple of "
                f"path_input_dim ({path_input_dim})"
            )
        self.critic_num_waypoints = self.critic_path_length // path_input_dim

        # v1.6 near/far image attention: the local path block feeds a set of near query tokens.
        # `local_path_points` is the number of trailing path waypoints that belong to the local path.
        self.near_far_attention = bool(near_far_attention)
        self.local_path_points = int(local_path_points)
        self.near_query_points = int(near_query_points)
        self.far_query_points = 0
        self.local_path_length = self.local_path_points * self.path_input_dim
        self.local_path_horizon_m = float(local_path_horizon_m)
        if self.near_far_attention:
            if self.local_path_points <= 0:
                raise ValueError("near_far_attention requires local_path_points > 0")
            if self.local_path_length > path_length:
                raise ValueError(
                    f"local path block ({self.local_path_length}) exceeds the path block ({path_length})"
                )
            if self.near_query_points < 0:
                raise ValueError("near_query_points must be >= 0")
            # 0 means the legacy layout: every local-path point belongs to the single near group.
            if self.near_query_points == 0:
                self.near_query_points = self.local_path_points
            if self.near_query_points > self.local_path_points:
                raise ValueError(
                    f"near_query_points ({self.near_query_points}) exceeds local_path_points "
                    f"({self.local_path_points})"
                )
            self.far_query_points = self.local_path_points - self.near_query_points

        # Optional path-context FiLM (2026-12-17): condition the fused visual feature and the
        # pre-MLP feature on the raw local-path geometry.  Probes show the path encoder carries the
        # stair z-profile but the shared MLP barely turns it into action changes; this gives path
        # geometry a direct multiplicative route into the decision.  Zero-initialised, so enabled
        # models start exactly at the un-gated function.
        self.path_context_gate = bool(path_context_gate)
        if self.path_context_gate:
            if self.local_path_points <= 0 or self.local_path_length <= 0:
                raise ValueError("path_context_gate requires local_path_points > 0")
            self.path_context_film_img = PathContextFiLM(
                context_dim=self.local_path_length,
                feature_dim=image_input_dims[0],
            )
            self.path_context_film_head = PathContextFiLM(
                context_dim=self.local_path_length,
                feature_dim=rnn_hidden_size + path_embed_dim,
            )
        else:
            self.path_context_film_img = None
            self.path_context_film_head = None

        # Fixed forward anchors used when path dropout removes the path (and its near tokens). The
        # arc lengths match `get_path_local(include_start=False)` (or the explicit `distances_m`),
        # so the fallback is in-distribution.
        self.local_path_distances_m = tuple(float(d) for d in local_path_distances_m) if local_path_distances_m else None
        if self.local_path_distances_m is not None and len(self.local_path_distances_m) != self.local_path_points:
            raise ValueError(
                f"local_path_distances_m has {len(self.local_path_distances_m)} entries but "
                f"local_path_points is {self.local_path_points}"
            )
        fallback = torch.zeros(self.local_path_points, self.path_input_dim)
        for point_index in range(self.local_path_points):
            if self.local_path_distances_m is not None:
                distance = self.local_path_distances_m[point_index]
            else:
                distance = (point_index + 1) * self.local_path_horizon_m / max(self.local_path_points, 1)
            fallback[point_index, 0] = 1.0
            fallback[point_index, 3] = math.log1p(distance)
        self.register_buffer("local_path_fallback", fallback.reshape(-1), persistent=False)

        # For actor: proprioceptive data + path data + image data
        # For critic: proprioceptive data + path data + height data + image data + time data
        self.actor_proprioceptive_input_dim = (
            num_actor_obs - self.num_image_features * self.num_cameras - path_length
        )
        self.critic_proprioceptive_input_dim = (
            num_critic_obs - self.num_height_features - self.num_image_features * self.num_cameras - 1 - self.critic_path_length
        )
        # Observation layout contract (2026-12-18): the actor proprioceptive block no longer
        # carries `target_position` (goal dir + log distance) - it is 12 dims
        # `[vel3, ang_vel3, gravity3, last_action3]`, while the critic keeps its 16 dims
        # (12 + target_position 4). When actor proprio is 16 (legacy layout / heading configs) the
        # last four slots are still the goal block. Infer this from the observation dimensions when
        # the caller does not pass it explicitly.
        if actor_has_target_position is None:
            actor_has_target_position = (
                self.actor_proprioceptive_input_dim == self.critic_proprioceptive_input_dim
            )
        self.actor_has_target_position = bool(actor_has_target_position)
        self.goal_block_width = 4
        if self.actor_has_target_position:
            self.near_info_prefix_dim = self.actor_proprioceptive_input_dim - self.goal_block_width
            assert self.actor_proprioceptive_input_dim == self.critic_proprioceptive_input_dim, (
                "Actor and Critic proprioceptive input dims must match when the actor keeps the goal block"
            )
        else:
            self.near_info_prefix_dim = self.actor_proprioceptive_input_dim
            if self.near_info_prefix_dim <= 0:
                raise ValueError(
                    f"actor proprioceptive dim ({self.actor_proprioceptive_input_dim}) leaves no "
                    "prefix for the path-query token"
                )
        # Every attention query token is `[prefix | local point 4]`; its width is what `info_proj`
        # and the cross-attention expect. With the goal block this equals the actor proprio dim;
        # without it the token is the full 12-dim proprio + the 4-dim path point.
        self.attn_info_dim = self.near_info_prefix_dim + self.path_input_dim
        self.goal_pad_width = 0 if self.actor_has_target_position else max(
            0, self.attn_info_dim - self.actor_proprioceptive_input_dim
        )
        if self.goal_pad_width == 0 and not self.actor_has_target_position:
            raise ValueError(
                "actor without target_position must have path_input_dim > 0 to build the query token"
            )

        # MLP input dimensions (after attention: image_features + proprioceptive)
        self.mlp_input_dim_actor = self.actor_proprioceptive_input_dim + image_input_dims[0]
        self.mlp_input_dim_critic = (
            self.critic_proprioceptive_input_dim + height_input_dims[0] + image_input_dims[0]
        )

        # Attention modules (applied in batch, outside RNN loop)
        # spatial_dims = (D, H, W) where D=num_cameras for image, D=1 for height
        if self.near_far_attention:
            if self.far_query_points > 0:
                self.attn_image_net = NearFarPathGroupCrossAttentionFuseModule(
                    image_dim=image_input_dims[0],
                    info_dim=self.attn_info_dim,
                    num_heads=4,
                    spatial_dims=(num_cameras, image_input_dims[1], image_input_dims[2]),
                    near_num_tokens=self.near_query_points,
                    far_num_tokens=self.far_query_points,
                )
            else:
                self.attn_image_net = NearFarCrossAttentionFuseModule(
                    image_dim=image_input_dims[0],
                    info_dim=self.attn_info_dim,
                    num_heads=4,
                    spatial_dims=(num_cameras, image_input_dims[1], image_input_dims[2]),
                    near_num_tokens=self.near_query_points,
                )
        else:
            self.attn_image_net = CrossAttentionFuseModule(
                image_dim=image_input_dims[0],
                info_dim=self.attn_info_dim,
                num_heads=4,
                spatial_dims=(num_cameras, image_input_dims[1], image_input_dims[2]),
            )
        self.attn_height_net = CrossAttentionFuseModule(
            image_dim=height_input_dims[0],
            info_dim=self.critic_proprioceptive_input_dim,
            num_heads=4,
            spatial_dims=(1, height_input_dims[1], height_input_dims[2]),
        )
        self.attn_critic_image_net = CrossAttentionFuseModule(
            image_dim=image_input_dims[0],
            info_dim=self.critic_proprioceptive_input_dim,
            num_heads=4,
            spatial_dims=(num_cameras, image_input_dims[1], image_input_dims[2]),
        )

        # Path encoders: encode the waypoint path into a latent, concatenated after the RNN.
        self.attn_path_net = PathEncoder(
            input_dim=path_input_dim,
            d_model=path_embed_dim,
            num_heads=4,
            max_len=self.num_waypoints,
        )
        self.attn_critic_path_net = PathEncoder(
            input_dim=path_input_dim,
            d_model=path_embed_dim,
            num_heads=4,
            max_len=self.critic_num_waypoints,
        )

        # RNN memory modules (plain LSTM_SRU without attention)
        self.memory_a = MemorySRU(
            input_size=self.mlp_input_dim_actor,
            num_layers=rnn_num_layers,
            hidden_size=rnn_hidden_size,
        )
        self.memory_c = MemorySRU(
            input_size=self.mlp_input_dim_critic,
            num_layers=rnn_num_layers,
            hidden_size=rnn_hidden_size,
        )

        # Time embedding layer for critic
        self.time_layer = nn.Linear(1, time_embed_dim)

        # Policy network (Actor)
        self.linear_dropout_actor = LinearConstDropout(
            rnn_hidden_size + path_embed_dim, actor_hidden_dims[0], dropout_p=dropout, activation_name=activation
        )
        actor_layers = []
        for layer_index in range(len(actor_hidden_dims)):
            if layer_index == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], actor_hidden_dims[layer_index + 1]))
                actor_layers.append(get_activation(activation))
        self.actor = nn.Sequential(*actor_layers)

        # Value network (Critic)
        self.linear_dropout_critic = LinearConstDropout(
            rnn_hidden_size + path_embed_dim + time_embed_dim,
            critic_hidden_dims[0],
            dropout_p=dropout,
            activation_name=activation,
        )
        critic_layers = []
        for layer_index in range(len(critic_hidden_dims)):
            if layer_index == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], critic_hidden_dims[layer_index + 1]))
                critic_layers.append(get_activation(activation))
        self.critic = nn.Sequential(*critic_layers)

        print(f"[ActorCriticSRU] Actor MLP: {self.actor}")
        print(f"[ActorCriticSRU] Critic MLP: {self.critic}")
        print(f"[ActorCriticSRU] Actor RNN: {self.memory_a}")
        print(f"[ActorCriticSRU] Critic RNN: {self.memory_c}")
        print(f"[ActorCriticSRU] Num cameras: {self.num_cameras}")
        print(f"[ActorCriticSRU] Path encoder: {self.attn_path_net}")
        # Action noise: using log_std parameter
        self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        # Bounds applied when the distribution is built (see `update_distribution`).
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.distribution = None
        # Goal-zone exploration-noise suppression (2026-12-10, rev16). OPT-IN since rev20: the
        # 500-iter A/B that motivated it (`docs/reports/go2w_goalnoise_500_2026-12-10.md`) started
        # from r3, where the stop was already learned; a from-scratch run with it on
        # (2026-12-11) reached the goal but settled at ~0.21 m/s against the 0.25 m/s dwell gate
        # (r3: ~0.17) and timed out at the goal in deterministic eval. Keep the code for resume
        # experiments (`GO2W_GOAL_NOISE_RADIUS=0.8`); the default is off, i.e. the r3 recipe.
        self.goal_noise_radius = float(os.environ.get("GO2W_GOAL_NOISE_RADIUS", "0") or 0.0)
        self.goal_noise_ramp = float(os.environ.get("GO2W_GOAL_NOISE_RAMP", "1.5") or 1.5)
        self.goal_noise_min = float(os.environ.get("GO2W_GOAL_NOISE_MIN", "0.05") or 0.05)
        # Optional fine-tuning guard (2026-12-18): freeze named actor modules so a
        # warm-started policy's pretrained perception/memory cannot drift while the new path
        # branch and MLP adapt. Comma-separated attribute names, e.g.
        # `GO2W_FREEZE_ACTOR_MODULES=attn_image_net,memory_a`.
        freeze_modules = os.environ.get("GO2W_FREEZE_ACTOR_MODULES", "").strip()
        if freeze_modules:
            frozen = []
            for module_name in (x.strip() for x in freeze_modules.split(",") if x.strip()):
                module = getattr(self, module_name, None)
                if module is None or not hasattr(module, "parameters"):
                    raise ValueError(
                        f"GO2W_FREEZE_ACTOR_MODULES: {module_name!r} is not a module of ActorCriticSRU"
                    )
                for param in module.parameters():
                    param.requires_grad_(False)
                frozen.append(module_name)
            n_frozen = sum(1 for p in self.parameters() if not p.requires_grad)
            print(f"[finetune] frozen actor modules: {frozen} ({n_frozen} parameter tensors)", flush=True)
        print(
            f"[noise] goal-zone action noise: radius={self.goal_noise_radius} "
            f"ramp={self.goal_noise_ramp} min={self.goal_noise_min}",
            flush=True,
        )
        Normal.set_default_validate_args(False)

    def get_actor_parameters(self):
        params = (
            list(self.attn_image_net.parameters())
            + list(self.attn_path_net.parameters())
            + list(self.linear_dropout_actor.parameters())
            + list(self.actor.parameters())
            + list(self.memory_a.parameters())
            + [self.log_std]
        )
        if self.path_context_film_img is not None:
            params += list(self.path_context_film_img.parameters())
        if self.path_context_film_head is not None:
            params += list(self.path_context_film_head.parameters())
        return params

    def get_critic_parameters(self):
        return (
            list(self.attn_height_net.parameters())
            + list(self.attn_critic_image_net.parameters())
            + list(self.attn_critic_path_net.parameters())
            + list(self.linear_dropout_critic.parameters())
            + list(self.time_layer.parameters())
            + list(self.critic.parameters())
            + list(self.memory_c.parameters())
        )

    @staticmethod
    def init_weights(sequential, scales):
        """Initialize all Linear layers in a sequential module using orthogonal initialization."""
        linear_modules = [module for module in sequential if isinstance(module, nn.Linear)]
        for idx, module in enumerate(linear_modules):
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])

    def reset(self, dones=None):
        """Reset the hidden states of both RNN memories."""
        self.memory_a.reset(dones)
        self.memory_c.reset(dones)

    def forward(self):
        raise NotImplementedError("Forward method not implemented.")

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def _extract_image_observations(self, observations: torch.Tensor) -> list[torch.Tensor]:
        """Extract and reshape image observations based on number of cameras.

        Args:
            observations: Input observations tensor.

        Returns:
            List of reshaped image tensors.
        """
        if self.num_cameras == 2:
            image_obs_front = observations[..., -self.num_image_features * 2 : -self.num_image_features]
            image_obs_back = observations[..., -self.num_image_features :]
            return [
                image_obs_front.reshape(-1, *self.image_input_dims),
                image_obs_back.reshape(-1, *self.image_input_dims),
            ]
        elif self.num_cameras == 1:
            image_obs_single = observations[..., -self.num_image_features :]
            return [image_obs_single.reshape(-1, *self.image_input_dims)]
        else:
            raise ValueError(f"Unsupported num_cameras: {self.num_cameras}")

    def _encode_path(self, path_net: PathEncoder, path_obs: torch.Tensor, batch_mode: bool, masks) -> torch.Tensor:
        """Encode a (possibly batched-over-time) path observation into a latent vector.

        Args:
            path_net: The PathEncoder instance to use (actor or critic).
            path_obs: Path observations, shape (B, path_length) or (L, B, path_length).
            batch_mode: Whether processing a padded trajectory batch.
            masks: Mask tensor for batch mode (None for inference).

        Returns:
            Path latent, shape (B, path_embed_dim) or unpadded (N, path_embed_dim).
        """
        leading_dims = path_obs.shape[:2]
        num_waypoints = path_obs.shape[-1] // self.path_input_dim
        flat_path = path_obs.reshape(-1, num_waypoints, self.path_input_dim)
        path_embed = path_net(flat_path)
        if batch_mode:
            path_embed = path_embed.view(*leading_dims, -1)
            path_embed = unpad_trajectories(path_embed, masks)
        return path_embed

    def process_actor_input(self, observations: torch.Tensor, masks, hidden_states) -> torch.Tensor:
        """Process actor observations through attention and RNN.

        Architecture: Self-attention → Cross-attention → SRU → MLP
        Attention is applied in batched mode (all timesteps at once) for efficiency.

        Args:
            observations: Actor observations tensor.
            masks: Mask tensor for batch mode (None for inference).
            hidden_states: Hidden states from previous step.

        Returns:
            Combined features after RNN processing.
        """
        batch_mode = masks is not None

        # Split observations into proprioceptive, path, and image parts
        # Layout: [proprioceptive, path, image(s)]
        other_obs = observations[..., : -self.num_image_features * self.num_cameras]
        image_list = self._extract_image_observations(observations)

        path_obs = other_obs[..., -self.path_length :]
        other_obs = other_obs[..., : -self.path_length]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)
        if self.actor_has_target_position:
            goal_info = other_obs
        else:
            # No target_position in the actor observation: the goal/state query branch gets the
            # path-query slot layout with the last 4 slots zeroed, so every query token has the
            # same `attn_info_dim` width and no goal-command info enters the actor.
            goal_pad = other_obs.new_zeros((other_obs.shape[0], self.goal_pad_width))
            goal_info = torch.cat([other_obs, goal_pad], dim=-1)
        local_context = None
        if self.path_context_film_img is not None or self.path_context_film_head is not None:
            local_context = path_obs.reshape(-1, self.path_length)[:, -self.local_path_length :].reshape(
                -1, self.local_path_length
            )

        # Stack images if multiple cameras, otherwise use single image
        if self.num_cameras == 2:
            image_input = image_list  # List of tensors for multi-camera
        else:
            image_input = image_list[0]  # Single tensor

        # Batched attention (process all timesteps at once)
        if self.near_far_attention:
            # Query tokens are slot-aligned with the goal query that `info_proj` was trained on:
            # [proprio before the goal | local point direction xyz | local log(1 + d)]. The goal
            # slots are replaced by the point, and the result is `actor_proprioceptive_input_dim`
            # wide - `prefix` is `proprio - 4`, never the whole proprio block.
            local_path = path_obs.reshape(-1, self.path_length)[:, -self.local_path_length :]
            local_path = local_path.reshape(-1, self.local_path_points, self.path_input_dim)
            prefix = other_obs[:, : self.near_info_prefix_dim]
            near_local = local_path[:, : self.near_query_points]
            near_info = torch.cat(
                [
                    prefix.unsqueeze(1).expand(-1, self.near_query_points, -1),
                    near_local,
                ],
                dim=-1,
            )
            if self.far_query_points > 0:
                far_local = local_path[:, self.near_query_points :]
                far_info = torch.cat(
                    [
                        prefix.unsqueeze(1).expand(-1, self.far_query_points, -1),
                        far_local,
                    ],
                    dim=-1,
                )
                image_features = self.attn_image_net(image_input, goal_info, near_info, far_info)
            else:
                image_features = self.attn_image_net(image_input, goal_info, near_info)
        else:
            image_features = self.attn_image_net(image_input, goal_info)

        if self.path_context_film_img is not None:
            image_features = self.path_context_film_img(image_features, local_context)

        # Reshape for batch mode
        if batch_mode:
            seq_len, batch_size, _ = observations.size()
            image_features = image_features.view(seq_len, batch_size, -1)
            other_obs = other_obs.view(seq_len, batch_size, -1)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing
        combined_features = self.memory_a(combined_features, masks, hidden_states)
        combined_features = combined_features.squeeze(0)

        # Path encoding bypasses the RNN and is concatenated onto its output
        path_embed = self._encode_path(self.attn_path_net, path_obs, batch_mode, masks)
        combined_features = torch.cat([combined_features, path_embed], dim=-1)

        if self.path_context_film_head is not None:
            if batch_mode:
                seq_len, batch_size, _ = observations.size()
                context = local_context.view(seq_len, batch_size, -1)
                context = unpad_trajectories(context, masks)
            else:
                context = local_context
            combined_features = self.path_context_film_head(combined_features, context)

        return combined_features

    def apply_path_dropout(self, observations: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Mask the path block of `observations` where `mask` is 1 (training-time path dropout).

        The mask is applied to the *observation* rather than inside attention: the rollout then
        stores the exact input the policy acted on, and PPO's recomputation needs no extra mask
        bookkeeping. The global path is zeroed; the local path is replaced by fixed forward
        anchors so the image near query stays in-distribution instead of collapsing into a
        body-only query; the proprioceptive block (including the goal command) is untouched.

        Args:
            observations: `(N, num_actor_obs)` policy observation.
            mask: `(N, 1)` or `(N,)` — 1 drops the path for that environment, 0 keeps it.

        Returns:
            The masked observation, same shape.
        """
        if mask is None or self.path_length <= 0:
            return observations

        image_features = self.num_image_features * self.num_cameras
        path_end = observations.shape[-1] - image_features
        path_start = path_end - self.path_length
        local_start = path_end - self.local_path_length

        masked = observations.clone()
        masked[..., path_start:local_start] = 0.0
        if self.local_path_length > 0:
            fallback = self.local_path_fallback.to(observations.device, observations.dtype)
            masked[..., local_start:path_end] = fallback

        drop = mask.reshape(-1, 1).to(device=observations.device, dtype=torch.bool)
        return torch.where(drop, masked, observations)

    def process_critic_input(self, observations: torch.Tensor, masks, hidden_states) -> torch.Tensor:
        """Process critic observations through attention and RNN.

        Architecture: Self-attention → Cross-attention → SRU → MLP
        Attention is applied in batched mode (all timesteps at once) for efficiency.

        Args:
            observations: Critic observations tensor.
            masks: Mask tensor for batch mode (None for inference).
            hidden_states: Hidden states from previous step.

        Returns:
            Combined features after RNN processing with time embedding.
        """
        batch_mode = masks is not None

        # Calculate offsets for observation slicing
        time_offset = self.num_height_features + self.num_image_features * self.num_cameras + 1
        height_start = self.num_image_features * self.num_cameras

        # Split observations into proprioceptive, path, time, height, and image parts
        # Layout: [proprioceptive, path, height, image(s), time]
        other_obs = observations[..., :-time_offset]
        time_obs = observations[..., -time_offset].unsqueeze(-1)
        height_obs = observations[..., -(height_start + self.num_height_features) : -height_start]
        image_list = self._extract_image_observations(observations)

        path_obs = other_obs[..., -self.critic_path_length :]
        other_obs = other_obs[..., : -self.critic_path_length]

        # Reshape tensors
        other_obs = other_obs.reshape(-1, self.critic_proprioceptive_input_dim)
        height_obs = height_obs.reshape(-1, *self.height_input_dims)

        # Stack images if multiple cameras, otherwise use single image
        if self.num_cameras == 2:
            image_input = image_list  # List of tensors for multi-camera
        else:
            image_input = image_list[0]  # Single tensor

        # Batched attention (process all timesteps at once)
        height_features = self.attn_height_net(height_obs, other_obs)
        image_features = self.attn_critic_image_net(image_input, other_obs)

        # Reshape for batch mode
        if batch_mode:
            seq_len, batch_size, _ = observations.size()
            height_features = height_features.view(seq_len, batch_size, -1)
            image_features = image_features.view(seq_len, batch_size, -1)
            other_obs = other_obs.view(seq_len, batch_size, -1)

        # Time embedding for the critic
        time_embed = self.time_layer(time_obs)

        # Concatenate height, image, and proprioceptive features
        combined_features = torch.cat([height_features, image_features, other_obs], dim=-1)

        # RNN processing
        combined_features = self.memory_c(combined_features, masks, hidden_states)
        combined_features = combined_features.squeeze(0)

        if batch_mode:
            time_embed = unpad_trajectories(time_embed, masks)

        # Path encoding bypasses the RNN and is concatenated onto its output
        path_embed = self._encode_path(self.attn_critic_path_net, path_obs, batch_mode, masks)

        # Concatenate path and time embeddings with combined features
        return torch.cat([combined_features, path_embed, time_embed], dim=-1)

    def update_distribution(self, combined_features, noise_scale=None):
        """Update the action distribution based on actor output.

        `noise_scale` is an optional per-env/per-step multiplier on the action std (goal-zone noise
        suppression). It is applied only to the exploration distribution; `act_inference` returns
        the mean and is unaffected. Because the scale is a deterministic function of the stored
        observation, the PPO update rebuilds the same distribution and the log-prob ratio stays
        consistent.

        `log_std` is clamped before exponentiation. Unbounded, it has no restoring force: the
        entropy bonus keeps pushing it up and the advantage term does not pull it back once the
        task reward is dense enough to survive the noise. On the B2W navigation run of
        2026-11-23 it ran from 0.71 to 8.49 over 3000 iterations, which saturates `tanh` (the
        policy emits bang-bang velocity commands) and makes `action_rate_l1` the largest single
        cost (-12.9 per episode). The clamp bounds the behaviour only; the parameter itself stays
        free so the optimiser state remains consistent.
        """
        mean = self.actor(combined_features)
        log_std = torch.clamp(self.log_std, min=self.log_std_min, max=self.log_std_max)
        std = log_std.exp().expand_as(mean)
        if noise_scale is not None:
            std = std * noise_scale.unsqueeze(-1)
        self.distribution = Normal(mean, std)

    def _goal_noise_scale(self, observations, masks=None):
        """Noise multiplier from the goal log-distance (last proprioceptive slot); None if disabled.

        In the PPO update `observations` are padded `[T, B, D]` and the mean is the *unpadded*
        `[N_valid, A]`, so the scale must go through the same `unpad_trajectories` as the path
        embedding; otherwise `std * scale` has a padded batch dimension (measured: 130 vs 144).
        """
        if self.goal_noise_radius <= 0.0 or not self.actor_has_target_position:
            # Without target_position in the actor observation there is no goal log-distance.
            return None
        log_distance = observations[..., self.actor_proprioceptive_input_dim - 1]
        scale = goal_noise_scale_from_log_distance(
            log_distance, self.goal_noise_radius, self.goal_noise_ramp, self.goal_noise_min
        )
        if masks is not None:
            if scale.dim() == 2:  # [T, B] -> [T, B, 1]
                scale = scale.unsqueeze(-1)
            scale = unpad_trajectories(scale, masks).squeeze(-1)
        return scale

    def act(self, observations, masks=None, hidden_states=None, dropout_masks=None):
        """Sample actions from the policy."""
        combined_features = self.process_actor_input(observations, masks, hidden_states)
        combined_features = self.linear_dropout_actor(combined_features, dropout_masks)
        self.update_distribution(combined_features, noise_scale=self._goal_noise_scale(observations, masks))
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        """Get log probability of actions under current distribution."""
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations, masks=None, hidden_states=None, dropout_masks=None):
        """Get deterministic actions for inference."""
        combined_features = self.process_actor_input(observations, masks, hidden_states)
        combined_features = self.linear_dropout_actor(combined_features, dropout_masks)
        actions_mean = self.actor(combined_features)
        return actions_mean

    def evaluate(self, critic_observations, masks=None, hidden_states=None, dropout_masks=None):
        """Evaluate state values."""
        combined_features = self.process_critic_input(critic_observations, masks, hidden_states)
        combined_features = self.linear_dropout_critic(combined_features, dropout_masks)
        value = self.critic(combined_features)
        return value

    def get_hidden_states(self):
        """Get current hidden states from actor and critic memories."""
        return self.memory_a.hidden_states, self.memory_c.hidden_states

    def get_dropout_masks(self):
        """Get current dropout masks."""
        return self.linear_dropout_actor.get_dropout_mask(), self.linear_dropout_critic.get_dropout_mask()

    def reset_dropout_masks(self):
        """Reset dropout masks for new episode."""
        self.linear_dropout_actor.reset_dropout_mask()
        self.linear_dropout_critic.reset_dropout_mask()

    def export_jit(self, path: str, filename: str = "policy.pt", normalizer=None):
        """Export policy as a JIT-scripted module for inference.

        The exported module includes the complete actor pipeline:
        CrossAttention → MemorySRU → LinearDropout → Actor MLP

        Uses specialized exporters for single vs dual camera configurations
        to avoid runtime branching and .item() calls for optimal performance.

        Args:
            path: Directory path to save the exported model.
            filename: Name of the exported file. Defaults to "policy.pt".
            normalizer: Optional normalizer module for observations.
        """
        import os

        # Select optimized exporter based on camera count
        if self.num_cameras == 2:
            exporter = _ActorCriticSRUExporterDualCam(
                attn_image_net=self.attn_image_net,
                attn_path_net=self.attn_path_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                path_length=self.path_length,
                num_waypoints=self.num_waypoints,
                path_input_dim=self.path_input_dim,
                near_far_attention=self.near_far_attention,
                local_path_points=self.local_path_points,
                near_query_points=self.near_query_points,
                actor_has_target_position=self.actor_has_target_position,
                path_context_film_img=self.path_context_film_img,
                path_context_film_head=self.path_context_film_head,
                normalizer=normalizer,
            )
        else:
            exporter = _ActorCriticSRUExporterSingleCam(
                attn_image_net=self.attn_image_net,
                attn_path_net=self.attn_path_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                path_length=self.path_length,
                num_waypoints=self.num_waypoints,
                path_input_dim=self.path_input_dim,
                near_far_attention=self.near_far_attention,
                local_path_points=self.local_path_points,
                near_query_points=self.near_query_points,
                actor_has_target_position=self.actor_has_target_position,
                path_context_film_img=self.path_context_film_img,
                path_context_film_head=self.path_context_film_head,
                normalizer=normalizer,
            )

        exporter.eval()
        exporter.to("cpu")

        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, filename)
        scripted = torch.jit.script(exporter)
        scripted.save(filepath)
        print(f"[ActorCriticSRU] Exported JIT policy ({self.num_cameras} camera) to: {filepath}")

    def export_onnx(self, path: str, filename: str = "policy.onnx", normalizer=None):
        """Export policy as an ONNX model for inference.

        The exported module includes the complete actor pipeline:
        CrossAttention → MemorySRU → LinearDropout → Actor MLP

        For recurrent networks, hidden states are exposed as explicit inputs and outputs
        since ONNX doesn't support stateful ops.

        Uses specialized exporters for single vs dual camera configurations.

        The ONNX model has the following interface:
            Inputs:
                - obs: Observation tensor of shape (1, num_actor_obs)
                - h_in: Hidden state tensor of shape (num_layers, 1, hidden_size)
                - c_in: Cell state tensor of shape (num_layers, 1, hidden_size)
            Outputs:
                - actions: Action tensor of shape (1, num_actions)
                - h_out: Updated hidden state
                - c_out: Updated cell state

        Args:
            path: Directory path to save the exported model.
            filename: Name of the exported file. Defaults to "policy.onnx".
            normalizer: Optional normalizer module for observations.
        """
        import os

        rnn = self.memory_a.rnn

        # Select optimized exporter based on camera count
        if self.num_cameras == 2:
            exporter = _ActorCriticSRUONNXExporterDualCam(
                attn_image_net=self.attn_image_net,
                attn_path_net=self.attn_path_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                path_length=self.path_length,
                num_waypoints=self.num_waypoints,
                path_input_dim=self.path_input_dim,
                near_far_attention=self.near_far_attention,
                local_path_points=self.local_path_points,
                near_query_points=self.near_query_points,
                actor_has_target_position=self.actor_has_target_position,
                path_context_film_img=self.path_context_film_img,
                path_context_film_head=self.path_context_film_head,
                normalizer=normalizer,
            )
        else:
            exporter = _ActorCriticSRUONNXExporterSingleCam(
                attn_image_net=self.attn_image_net,
                attn_path_net=self.attn_path_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                path_length=self.path_length,
                num_waypoints=self.num_waypoints,
                path_input_dim=self.path_input_dim,
                near_far_attention=self.near_far_attention,
                local_path_points=self.local_path_points,
                near_query_points=self.near_query_points,
                actor_has_target_position=self.actor_has_target_position,
                path_context_film_img=self.path_context_film_img,
                path_context_film_head=self.path_context_film_head,
                normalizer=normalizer,
            )

        exporter.eval()
        exporter.to("cpu")

        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, filename)

        # Create dummy inputs
        dummy_obs = torch.zeros(1, self.num_actor_obs)
        dummy_hidden = torch.zeros(rnn.num_layers, 1, rnn.hidden_size)
        dummy_cell = torch.zeros(rnn.num_layers, 1, rnn.hidden_size)
        dummy_inputs = (dummy_obs, dummy_hidden, dummy_cell)

        input_names = ["obs", "h_in", "c_in"]
        output_names = ["actions", "h_out", "c_out"]
        dynamic_axes = {
            "obs": {0: "batch_size"},
            "h_in": {1: "batch_size"},
            "c_in": {1: "batch_size"},
            "actions": {0: "batch_size"},
            "h_out": {1: "batch_size"},
            "c_out": {1: "batch_size"},
        }

        # Export to ONNX
        torch.onnx.export(
            exporter,
            dummy_inputs,
            filepath,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
        )
        print(f"[ActorCriticSRU] Exported ONNX policy ({self.num_cameras} camera) to: {filepath}")
        print(f"  - Input 'obs': shape (1, {self.num_actor_obs})")
        print(f"  - Input 'h_in': shape ({rnn.num_layers}, 1, {rnn.hidden_size})")
        print(f"  - Input 'c_in': shape ({rnn.num_layers}, 1, {rnn.hidden_size})")
        print(f"  - Output 'actions', 'h_out', 'c_out'")
        print(f"  - Note: Initialize h_in/c_in to zeros at episode start")


class _ActorCriticSRUExporterSingleCam(nn.Module):
    """JIT-exportable wrapper for ActorCriticSRU with single camera (optimized)."""

    __constants__ = [
        'num_image_features', 'actor_proprioceptive_input_dim', 'image_c', 'image_h', 'image_w',
        'path_length', 'num_waypoints', 'path_input_dim', 'near_far_attention', 'local_path_length',
        'local_path_points', 'near_query_points', 'far_query_points',
        'actor_has_target_position', 'near_info_prefix_dim', 'goal_pad_width',
    ]

    def __init__(
        self,
        attn_image_net,
        attn_path_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        path_length: int,
        num_waypoints: int,
        path_input_dim: int,
        near_far_attention: bool = False,
        local_path_points: int = 0,
        near_query_points: int = 0,
        actor_has_target_position: bool = True,
        path_context_film_img=None,
        path_context_film_head=None,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.attn_path_net = copy.deepcopy(attn_path_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()
        self.path_context_film_img = (
            copy.deepcopy(path_context_film_img) if path_context_film_img is not None else None
        )
        self.path_context_film_head = (
            copy.deepcopy(path_context_film_head) if path_context_film_head is not None else None
        )

        # Store dimensions as constants (declared in __constants__ for JIT)
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]
        self.path_length = path_length
        self.num_waypoints = num_waypoints
        self.path_input_dim = path_input_dim
        self.near_far_attention = near_far_attention
        self.local_path_points = local_path_points
        self.near_query_points = int(near_query_points) if int(near_query_points) > 0 else local_path_points
        self.far_query_points = local_path_points - self.near_query_points
        self.local_path_length = local_path_points * path_input_dim
        self.actor_has_target_position = bool(actor_has_target_position)
        self.near_info_prefix_dim = (
            actor_proprioceptive_input_dim - 4
            if self.actor_has_target_position
            else actor_proprioceptive_input_dim
        )
        self.goal_pad_width = 0 if self.actor_has_target_position else path_input_dim

        # Register hidden state buffers for LSTM_SRU
        self.register_buffer(
            "hidden_state",
            torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
        )
        self.register_buffer(
            "cell_state",
            torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
        )

    def forward(self, observations: torch.Tensor, reset: bool = False) -> torch.Tensor:
        # Reset hidden states if requested (new episode)
        if reset:
            self.hidden_state.zero_()
            self.cell_state.zero_()

        observations = self.normalizer(observations)

        # Split observations into proprioceptive, path, and image parts
        other_obs = observations[..., :-self.num_image_features]
        path_obs = other_obs[..., -self.path_length:]
        other_obs = other_obs[..., :-self.path_length]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)
        if self.actor_has_target_position:
            goal_info = other_obs
        else:
            goal_info = torch.cat(
                [other_obs, torch.zeros_like(other_obs[:, : self.goal_pad_width])], dim=-1
            )
        local_context = None
        if self.path_context_film_img is not None or self.path_context_film_head is not None:
            local_context = path_obs.reshape(-1, self.path_length)[:, -self.local_path_length :].reshape(
                -1, self.local_path_length
            )

        # Extract and reshape single camera image
        image_obs = observations[..., -self.num_image_features:]
        image_obs = image_obs.reshape(-1, self.image_c, self.image_h, self.image_w)

        # Attention processing
        if self.near_far_attention:
            local_path = path_obs.reshape(-1, self.path_length)[:, -self.local_path_length :]
            local_path = local_path.reshape(-1, self.local_path_points, self.path_input_dim)
            # Query token = [proprio before the goal block | this local point]; the token must stay
            # `actor_proprioceptive_input_dim` wide (it shares `info_proj` with the goal query).
            prefix = other_obs[:, : self.near_info_prefix_dim]
            near_local = local_path[:, : self.near_query_points]
            near_info = torch.cat(
                [
                    prefix.unsqueeze(1).expand(-1, self.near_query_points, -1),
                    near_local,
                ],
                dim=-1,
            )
            if self.far_query_points > 0:
                far_local = local_path[:, self.near_query_points :]
                far_info = torch.cat(
                    [
                        prefix.unsqueeze(1).expand(-1, self.far_query_points, -1),
                        far_local,
                    ],
                    dim=-1,
                )
                image_features = self.attn_image_net(image_obs, goal_info, near_info, far_info)
            else:
                image_features = self.attn_image_net(image_obs, goal_info, near_info)
        else:
            image_features = self.attn_image_net(image_obs, goal_info)

        if self.path_context_film_img is not None:
            image_features = self.path_context_film_img(image_features, local_context)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing
        combined_features, (h, c) = self.rnn(
            combined_features.unsqueeze(0),
            (self.hidden_state, self.cell_state)
        )
        self.hidden_state[:] = h
        self.cell_state[:] = c

        combined_features = combined_features.squeeze(0)

        # Path encoding, concatenated onto the RNN output
        path_obs = path_obs.reshape(-1, self.num_waypoints, self.path_input_dim)
        path_embed = self.attn_path_net(path_obs)
        combined_features = torch.cat([combined_features, path_embed], dim=-1)
        if self.path_context_film_head is not None:
            combined_features = self.path_context_film_head(combined_features, local_context)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        return self.actor(combined_features)

    @torch.jit.export
    def reset(self):
        """Reset hidden states for new episode."""
        self.hidden_state.zero_()
        self.cell_state.zero_()


class _ActorCriticSRUExporterDualCam(nn.Module):
    """JIT-exportable wrapper for ActorCriticSRU with dual cameras (optimized)."""

    __constants__ = [
        'num_image_features', 'actor_proprioceptive_input_dim', 'image_c', 'image_h', 'image_w',
        'path_length', 'num_waypoints', 'path_input_dim', 'near_far_attention', 'local_path_length',
        'local_path_points', 'near_query_points', 'far_query_points',
        'actor_has_target_position', 'near_info_prefix_dim', 'goal_pad_width',
    ]

    def __init__(
        self,
        attn_image_net,
        attn_path_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        path_length: int,
        num_waypoints: int,
        path_input_dim: int,
        near_far_attention: bool = False,
        local_path_points: int = 0,
        near_query_points: int = 0,
        actor_has_target_position: bool = True,
        path_context_film_img=None,
        path_context_film_head=None,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.attn_path_net = copy.deepcopy(attn_path_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()
        self.path_context_film_img = (
            copy.deepcopy(path_context_film_img) if path_context_film_img is not None else None
        )
        self.path_context_film_head = (
            copy.deepcopy(path_context_film_head) if path_context_film_head is not None else None
        )

        # Store dimensions as constants (declared in __constants__ for JIT)
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]
        self.path_length = path_length
        self.num_waypoints = num_waypoints
        self.path_input_dim = path_input_dim
        self.near_far_attention = near_far_attention
        self.local_path_points = local_path_points
        self.near_query_points = int(near_query_points) if int(near_query_points) > 0 else local_path_points
        self.far_query_points = local_path_points - self.near_query_points
        self.local_path_length = local_path_points * path_input_dim
        self.actor_has_target_position = bool(actor_has_target_position)
        self.near_info_prefix_dim = (
            actor_proprioceptive_input_dim - 4
            if self.actor_has_target_position
            else actor_proprioceptive_input_dim
        )
        self.goal_pad_width = 0 if self.actor_has_target_position else path_input_dim

        # Register hidden state buffers for LSTM_SRU
        self.register_buffer(
            "hidden_state",
            torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
        )
        self.register_buffer(
            "cell_state",
            torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
        )

    def forward(self, observations: torch.Tensor, reset: bool = False) -> torch.Tensor:
        # Reset hidden states if requested (new episode)
        if reset:
            self.hidden_state.zero_()
            self.cell_state.zero_()

        observations = self.normalizer(observations)

        # Split observations into proprioceptive, path, and image parts (2 cameras)
        other_obs = observations[..., :-self.num_image_features * 2]
        path_obs = other_obs[..., -self.path_length:]
        other_obs = other_obs[..., :-self.path_length]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)
        if self.actor_has_target_position:
            goal_info = other_obs
        else:
            goal_info = torch.cat(
                [other_obs, torch.zeros_like(other_obs[:, : self.goal_pad_width])], dim=-1
            )
        local_context = None
        if self.path_context_film_img is not None or self.path_context_film_head is not None:
            local_context = path_obs.reshape(-1, self.path_length)[:, -self.local_path_length :].reshape(
                -1, self.local_path_length
            )

        # Extract and reshape dual camera images
        image_obs_front = observations[..., -self.num_image_features * 2: -self.num_image_features]
        image_obs_back = observations[..., -self.num_image_features:]
        image_list: List[torch.Tensor] = [
            image_obs_front.reshape(-1, self.image_c, self.image_h, self.image_w),
            image_obs_back.reshape(-1, self.image_c, self.image_h, self.image_w),
        ]

        # Attention processing
        if self.near_far_attention:
            local_path = path_obs.reshape(-1, self.path_length)[:, -self.local_path_length :]
            local_path = local_path.reshape(-1, self.local_path_points, self.path_input_dim)
            # Query token = [proprio before the goal block | this local point]; the token must stay
            # `actor_proprioceptive_input_dim` wide (it shares `info_proj` with the goal query).
            prefix = other_obs[:, : self.near_info_prefix_dim]
            near_local = local_path[:, : self.near_query_points]
            near_info = torch.cat(
                [
                    prefix.unsqueeze(1).expand(-1, self.near_query_points, -1),
                    near_local,
                ],
                dim=-1,
            )
            if self.far_query_points > 0:
                far_local = local_path[:, self.near_query_points :]
                far_info = torch.cat(
                    [
                        prefix.unsqueeze(1).expand(-1, self.far_query_points, -1),
                        far_local,
                    ],
                    dim=-1,
                )
                image_features = self.attn_image_net(image_list, goal_info, near_info, far_info)
            else:
                image_features = self.attn_image_net(image_list, goal_info, near_info)
        else:
            image_features = self.attn_image_net(image_list, goal_info)

        if self.path_context_film_img is not None:
            image_features = self.path_context_film_img(image_features, local_context)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing
        combined_features, (h, c) = self.rnn(
            combined_features.unsqueeze(0),
            (self.hidden_state, self.cell_state)
        )
        self.hidden_state[:] = h
        self.cell_state[:] = c

        combined_features = combined_features.squeeze(0)

        # Path encoding, concatenated onto the RNN output
        path_obs = path_obs.reshape(-1, self.num_waypoints, self.path_input_dim)
        path_embed = self.attn_path_net(path_obs)
        combined_features = torch.cat([combined_features, path_embed], dim=-1)
        if self.path_context_film_head is not None:
            combined_features = self.path_context_film_head(combined_features, local_context)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        return self.actor(combined_features)

    @torch.jit.export
    def reset(self):
        """Reset hidden states for new episode."""
        self.hidden_state.zero_()
        self.cell_state.zero_()


def get_activation(act_name: str) -> nn.Module:
    """Get activation function by name."""
    if act_name == "elu":
        return nn.ELU(inplace=True)
    elif act_name == "celu":
        return nn.CELU(inplace=True)
    elif act_name == "selu":
        return nn.SELU(inplace=True)
    elif act_name == "relu":
        return nn.ReLU(inplace=True)
    elif act_name == "lrelu":
        return nn.LeakyReLU(inplace=True)
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        raise ValueError(f"Invalid activation function: {act_name}")


class MemorySRU(torch.nn.Module):
    """Memory module using plain LSTM_SRU (without attention).

    Attention is applied externally in batched mode for efficiency.

    Args:
        input_size: Size of input features (after attention + proprioceptive).
        num_layers: Number of RNN layers.
        hidden_size: Hidden state size.
    """

    def __init__(self, input_size: int, num_layers: int = 1, hidden_size: int = 256):
        super().__init__()
        print(f"[MemorySRU] Init: input_size={input_size}, num_layers={num_layers}, hidden_size={hidden_size}")

        self.rnn = LSTM_SRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
        )
        self.hidden_states = None

    def forward(self, input_features, masks=None, hidden_states=None):
        """Forward pass through the memory module.

        Args:
            input_features: Combined features tensor (after attention).
            masks: Mask tensor for batch mode (None for inference).
            hidden_states: Hidden states from previous step.

        Returns:
            RNN output tensor.
        """
        batch_mode = masks is not None
        if batch_mode:
            # In batch mode, hidden states must be provided.
            if hidden_states is None:
                raise ValueError("Hidden states not passed to memory module during policy update")
            out, _ = self.rnn(input_features, hidden_states)
            out = unpad_trajectories(out, masks)
        else:
            # In inference mode, use (or initialize) the module's hidden state.
            out, self.hidden_states = self.rnn(input_features.unsqueeze(0), self.hidden_states)
        return out

    def reset(self, dones, use_random_init=True):
        """Reset hidden states for terminated episodes.

        Memory-optimized: only operates on terminated environments instead of
        cloning the entire hidden state tensor.
        """
        if self.hidden_states is None:
            return

        done_mask = dones == 1
        if not done_mask.any():
            return

        done_indices = done_mask.nonzero(as_tuple=True)[0]
        num_done = done_indices.size(0)
        batch_size = dones.size(0)

        for hidden_state in self.hidden_states:
            if use_random_init:
                # Sample random indices from entire batch (preserves original semantics)
                random_indices = torch.randint(0, batch_size, (num_done,), device=hidden_state.device)
                # Clone only the selected states to avoid in-place modification issues
                hidden_state[..., done_indices, :] = hidden_state[..., random_indices, :].clone()
            else:
                # Use zero initialization
                hidden_state[..., done_indices, :] = 0.0


class SimpleConsistentDropout(nn.Module):
    """Dropout that maintains consistent masks across a trajectory."""

    def __init__(self, p: float):
        super().__init__()
        self.p = p
        self.scale_factor = 1.0 / (1.0 - p)

    def forward(self, x, dropout_masks=None):
        if self.training:
            if dropout_masks is None:
                # Pre-scale the mask to avoid chained multiplications
                dropout_masks = torch.empty_like(x).bernoulli_(1 - self.p).mul_(self.scale_factor)
            out = x * dropout_masks
            return out, dropout_masks
        else:
            return x, None


class LinearConstDropout(nn.Module):
    """Linear layer with activation and consistent dropout.

    Combines a Linear layer, an activation, and consistent dropout that
    maintains the same mask across a trajectory.
    """

    def __init__(self, in_features: int, out_features: int, dropout_p: float, activation_name: str):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.activation = get_activation(activation_name)
        self.dropout = SimpleConsistentDropout(p=dropout_p)
        self.dropout_masks = None

    def forward(self, x, dropout_masks=None):
        x = self.linear(x)
        x = self.activation(x)
        if dropout_masks is None:
            x, self.dropout_masks = self.dropout(x, dropout_masks=self.dropout_masks)
        else:
            x, _ = self.dropout(x, dropout_masks)
        return x

    def get_dropout_mask(self):
        return self.dropout_masks

    def reset_dropout_mask(self):
        self.dropout_masks = None


class _ActorCriticSRUONNXExporterSingleCam(nn.Module):
    """ONNX-exportable wrapper for ActorCriticSRU with single camera.

    Hidden states are explicit inputs/outputs since ONNX doesn't support stateful ops.
    Positional encodings are lazily cached on first forward pass.
    """

    def __init__(
        self,
        attn_image_net,
        attn_path_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        path_length: int,
        num_waypoints: int,
        path_input_dim: int,
        near_far_attention: bool = False,
        local_path_points: int = 0,
        near_query_points: int = 0,
        actor_has_target_position: bool = True,
        path_context_film_img=None,
        path_context_film_head=None,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.attn_path_net = copy.deepcopy(attn_path_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()
        self.path_context_film_img = (
            copy.deepcopy(path_context_film_img) if path_context_film_img is not None else None
        )
        self.path_context_film_head = (
            copy.deepcopy(path_context_film_head) if path_context_film_head is not None else None
        )

        # Store dimensions
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]
        self.path_length = path_length
        self.num_waypoints = num_waypoints
        self.path_input_dim = path_input_dim
        self.near_far_attention = near_far_attention
        self.local_path_points = local_path_points
        self.near_query_points = int(near_query_points) if int(near_query_points) > 0 else local_path_points
        self.far_query_points = local_path_points - self.near_query_points
        self.local_path_length = local_path_points * path_input_dim
        self.actor_has_target_position = bool(actor_has_target_position)
        self.near_info_prefix_dim = (
            actor_proprioceptive_input_dim - 4
            if self.actor_has_target_position
            else actor_proprioceptive_input_dim
        )
        self.goal_pad_width = 0 if self.actor_has_target_position else path_input_dim

    def forward(
        self, observations: torch.Tensor, hidden_state: torch.Tensor, cell_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with explicit hidden state I/O."""
        observations = self.normalizer(observations)

        # Split observations into proprioceptive, path, and image parts
        other_obs = observations[..., :-self.num_image_features]
        path_obs = other_obs[..., -self.path_length:]
        other_obs = other_obs[..., :-self.path_length]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)
        if self.actor_has_target_position:
            goal_info = other_obs
        else:
            goal_info = torch.cat(
                [other_obs, torch.zeros_like(other_obs[:, : self.goal_pad_width])], dim=-1
            )
        local_context = None
        if self.path_context_film_img is not None or self.path_context_film_head is not None:
            local_context = path_obs.reshape(-1, self.path_length)[:, -self.local_path_length :].reshape(
                -1, self.local_path_length
            )

        # Extract and reshape single camera image, add depth dimension
        image_obs = observations[..., -self.num_image_features:]
        image_obs = image_obs.reshape(-1, self.image_c, self.image_h, self.image_w)
        image_obs = image_obs.unsqueeze(2)  # (B, C, 1, H, W)

        # Attention processing (positional encoding cached on first call)
        if self.near_far_attention:
            local_path = path_obs.reshape(-1, self.path_length)[:, -self.local_path_length :]
            local_path = local_path.reshape(-1, self.local_path_points, self.path_input_dim)
            # Query token = [proprio before the goal block | this local point]; the token must stay
            # `actor_proprioceptive_input_dim` wide (it shares `info_proj` with the goal query).
            prefix = other_obs[:, : self.near_info_prefix_dim]
            near_local = local_path[:, : self.near_query_points]
            near_info = torch.cat(
                [
                    prefix.unsqueeze(1).expand(-1, self.near_query_points, -1),
                    near_local,
                ],
                dim=-1,
            )
            if self.far_query_points > 0:
                far_local = local_path[:, self.near_query_points :]
                far_info = torch.cat(
                    [
                        prefix.unsqueeze(1).expand(-1, self.far_query_points, -1),
                        far_local,
                    ],
                    dim=-1,
                )
                image_features = self.attn_image_net(image_obs, goal_info, near_info, far_info)
            else:
                image_features = self.attn_image_net(image_obs, goal_info, near_info)
        else:
            image_features = self.attn_image_net(image_obs, goal_info)

        if self.path_context_film_img is not None:
            image_features = self.path_context_film_img(image_features, local_context)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing with explicit state I/O
        combined_features, (h_out, c_out) = self.rnn(
            combined_features.unsqueeze(0),
            (hidden_state, cell_state)
        )
        combined_features = combined_features.squeeze(0)

        # Path encoding, concatenated onto the RNN output
        path_obs = path_obs.reshape(-1, self.num_waypoints, self.path_input_dim)
        path_embed = self.attn_path_net(path_obs)
        combined_features = torch.cat([combined_features, path_embed], dim=-1)
        if self.path_context_film_head is not None:
            combined_features = self.path_context_film_head(combined_features, local_context)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        actions = self.actor(combined_features)
        return actions, h_out, c_out


class _ActorCriticSRUONNXExporterDualCam(nn.Module):
    """ONNX-exportable wrapper for ActorCriticSRU with dual cameras.

    Hidden states are explicit inputs/outputs since ONNX doesn't support stateful ops.
    Positional encodings are lazily cached on first forward pass.
    """

    def __init__(
        self,
        attn_image_net,
        attn_path_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        path_length: int,
        num_waypoints: int,
        path_input_dim: int,
        near_far_attention: bool = False,
        local_path_points: int = 0,
        near_query_points: int = 0,
        actor_has_target_position: bool = True,
        path_context_film_img=None,
        path_context_film_head=None,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.attn_path_net = copy.deepcopy(attn_path_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()
        self.path_context_film_img = (
            copy.deepcopy(path_context_film_img) if path_context_film_img is not None else None
        )
        self.path_context_film_head = (
            copy.deepcopy(path_context_film_head) if path_context_film_head is not None else None
        )

        # Store dimensions
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]
        self.path_length = path_length
        self.num_waypoints = num_waypoints
        self.path_input_dim = path_input_dim
        self.near_far_attention = near_far_attention
        self.local_path_points = local_path_points
        self.near_query_points = int(near_query_points) if int(near_query_points) > 0 else local_path_points
        self.far_query_points = local_path_points - self.near_query_points
        self.local_path_length = local_path_points * path_input_dim
        self.actor_has_target_position = bool(actor_has_target_position)
        self.near_info_prefix_dim = (
            actor_proprioceptive_input_dim - 4
            if self.actor_has_target_position
            else actor_proprioceptive_input_dim
        )
        self.goal_pad_width = 0 if self.actor_has_target_position else path_input_dim

    def forward(
        self, observations: torch.Tensor, hidden_state: torch.Tensor, cell_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with explicit hidden state I/O."""
        observations = self.normalizer(observations)

        # Split observations into proprioceptive, path, and image parts (2 cameras)
        other_obs = observations[..., :-self.num_image_features * 2]
        path_obs = other_obs[..., -self.path_length:]
        other_obs = other_obs[..., :-self.path_length]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)
        if self.actor_has_target_position:
            goal_info = other_obs
        else:
            goal_info = torch.cat(
                [other_obs, torch.zeros_like(other_obs[:, : self.goal_pad_width])], dim=-1
            )
        local_context = None
        if self.path_context_film_img is not None or self.path_context_film_head is not None:
            local_context = path_obs.reshape(-1, self.path_length)[:, -self.local_path_length :].reshape(
                -1, self.local_path_length
            )

        # Extract and reshape dual camera images, then stack along depth dimension
        image_obs_front = observations[..., -self.num_image_features * 2: -self.num_image_features]
        image_obs_back = observations[..., -self.num_image_features:]
        image_front = image_obs_front.reshape(-1, self.image_c, self.image_h, self.image_w)
        image_back = image_obs_back.reshape(-1, self.image_c, self.image_h, self.image_w)
        # Stack along depth dimension: (B, C, 2, H, W)
        image_stacked = torch.stack([image_front, image_back], dim=2)

        # Attention processing (positional encoding cached on first call)
        if self.near_far_attention:
            local_path = path_obs.reshape(-1, self.path_length)[:, -self.local_path_length :]
            local_path = local_path.reshape(-1, self.local_path_points, self.path_input_dim)
            # Query token = [proprio before the goal block | this local point]; the token must stay
            # `actor_proprioceptive_input_dim` wide (it shares `info_proj` with the goal query).
            prefix = other_obs[:, : self.near_info_prefix_dim]
            near_local = local_path[:, : self.near_query_points]
            near_info = torch.cat(
                [
                    prefix.unsqueeze(1).expand(-1, self.near_query_points, -1),
                    near_local,
                ],
                dim=-1,
            )
            if self.far_query_points > 0:
                far_local = local_path[:, self.near_query_points :]
                far_info = torch.cat(
                    [
                        prefix.unsqueeze(1).expand(-1, self.far_query_points, -1),
                        far_local,
                    ],
                    dim=-1,
                )
                image_features = self.attn_image_net(image_stacked, goal_info, near_info, far_info)
            else:
                image_features = self.attn_image_net(image_stacked, goal_info, near_info)
        else:
            image_features = self.attn_image_net(image_stacked, goal_info)

        if self.path_context_film_img is not None:
            image_features = self.path_context_film_img(image_features, local_context)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing with explicit state I/O
        combined_features, (h_out, c_out) = self.rnn(
            combined_features.unsqueeze(0),
            (hidden_state, cell_state)
        )
        combined_features = combined_features.squeeze(0)

        # Path encoding, concatenated onto the RNN output
        path_obs = path_obs.reshape(-1, self.num_waypoints, self.path_input_dim)
        path_embed = self.attn_path_net(path_obs)
        combined_features = torch.cat([combined_features, path_embed], dim=-1)
        if self.path_context_film_head is not None:
            combined_features = self.path_context_film_head(combined_features, local_context)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        actions = self.actor(combined_features)
        return actions, h_out, c_out
