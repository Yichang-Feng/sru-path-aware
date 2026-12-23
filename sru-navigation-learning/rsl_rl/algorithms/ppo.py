#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  Modified by Fan Yang, ETH Zurich 2025
#  SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage

EPSILON = 1e-7

class PPO:
    actor_critic: ActorCritic

    def __init__(
        self,
        actor_critic,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        value_clip_param=0.5,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        path_dropout_prob=0.0,
        min_learning_rate=1e-7,
        target_kl=0.0,
        min_entropy_coef=0.0,
        entropy_hold_iters=0,
        entropy_decay_span=0,
        entropy_schedule="fixed",
        log_std_schedule="fixed",
        log_std_anneal_start=1000,
        log_std_anneal_mid=5000,
        log_std_anneal_end=8000,
        log_std_max_initial=0.1,
        log_std_max_mid=-0.6,
        log_std_max_final=-1.0,
        log_std_tail_start=0,
        log_std_tail_end=0,
        log_std_tail_max=0.0,
        device="cpu",
        **kwargs,
    ):
        self.device = device

        self.desired_kl = desired_kl
        self.target_kl = float(target_kl)
        self.last_kl_divergence = None
        self.last_clip_fraction = None
        self.last_update_count = 0
        self.last_early_stopped = False
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.max_learning_rate = learning_rate
        self.min_learning_rate = min_learning_rate
        self.path_dropout_prob = path_dropout_prob
        self._path_dropout_mask = None

        # 2026-12-21: the iteration-indexed schedules below used to exist only on MDPO; PPO took
        # its `schedule` field from config and silently ignored everything except `adaptive`,
        # whose hard-coded 1e-5 LR floor froze the 2026-12-18 v1.6 PPO run after ~3000 iterations
        # while the static log_std ceiling pinned sigma at 0.67 for the whole run.
        self.initial_entropy_coef = entropy_coef
        self.min_entropy_coef = min_entropy_coef
        self.entropy_hold_iters = entropy_hold_iters
        self.entropy_decay_span = entropy_decay_span
        self.entropy_schedule = entropy_schedule
        self.log_std_schedule = log_std_schedule
        self.log_std_anneal_start = int(log_std_anneal_start)
        self.log_std_anneal_mid = int(log_std_anneal_mid)
        self.log_std_anneal_end = int(log_std_anneal_end)
        self.log_std_max_initial = float(log_std_max_initial)
        self.log_std_max_mid = float(log_std_max_mid)
        self.log_std_max_final = float(log_std_max_final)
        self.log_std_tail_start = int(log_std_tail_start)
        self.log_std_tail_end = int(log_std_tail_end)
        self.log_std_tail_max = float(log_std_tail_max)
        self.current_log_std_max = float(getattr(actor_critic, "log_std_max", log_std_max_initial))

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None  # initialized later
        self.optimizer = optim.Adam([p for p in self.actor_critic.parameters() if p.requires_grad], lr=learning_rate)
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.value_clip_param = value_clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        self.storage = RolloutStorage(
            num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device
        )

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs):
        obs = self._apply_path_dropout(obs)
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        # Compute the actions and values
        # print("obs", obs)
        # print("obs shape", obs.shape)
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # Bootstrapping on time outs
        if "time_outs" in infos:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
            )

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)
        self._resample_path_dropout(dones)

    def _apply_path_dropout(self, obs: torch.Tensor) -> torch.Tensor:
        """Mask the path block before the actor sees it (training-time path dropout).

        The masked observation is the one stored in the rollout, so the update recomputes the
        action from exactly the input the policy acted on - no extra mask bookkeeping in storage.
        """
        if self.path_dropout_prob <= 0.0:
            return obs
        if self._path_dropout_mask is None or self._path_dropout_mask.shape[0] != obs.shape[0]:
            self._path_dropout_mask = (
                torch.rand(obs.shape[0], 1, device=obs.device) < self.path_dropout_prob
            ).to(obs.dtype)
        return self.actor_critic.apply_path_dropout(obs, self._path_dropout_mask)

    def _resample_path_dropout(self, dones: torch.Tensor) -> None:
        """Resample the dropout mask for environments that just started a new episode."""
        if self.path_dropout_prob <= 0.0 or self._path_dropout_mask is None:
            return
        done = dones.reshape(-1, 1) > 0
        fresh = (torch.rand_like(self._path_dropout_mask) < self.path_dropout_prob).to(
            self._path_dropout_mask.dtype
        )
        self._path_dropout_mask = torch.where(done, fresh, self._path_dropout_mask)

    def compute_returns(self, last_critic_obs):
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)
        
    def update_dropout_masks(self):
        # update the dropout masks
        self.storage.saved_dropout_masks_a, self.storage.saved_dropout_masks_c = self.actor_critic.get_dropout_masks()
        
    def reset_dropout_masks(self):
        self.actor_critic.reset_dropout_masks()

    def _update_learning_rate(self, iteration: int, max_iterations: int):
        """Apply the non-adaptive learning-rate schedules (same semantics as MDPO).

        `adaptive` is handled per mini-batch inside `update()`; `fixed` leaves the LR alone.
        """
        if self.schedule in ("fixed", "adaptive"):
            return
        elif self.schedule == "linear":
            progress = iteration / max(max_iterations * 0.33, 1)
            if progress < 1.0:
                self.learning_rate = self.max_learning_rate - progress * (
                    self.max_learning_rate - self.min_learning_rate
                )
            else:
                self.learning_rate = self.min_learning_rate
        elif self.schedule == "cosine":
            progress = iteration / max(max_iterations, 1)
            self.learning_rate = self.min_learning_rate + 0.5 * (
                self.max_learning_rate - self.min_learning_rate
            ) * (1.0 + math.cos(math.pi * progress))
        elif self.schedule == "exponential":
            progress = iteration / max(max_iterations, 1)
            self.learning_rate = self.min_learning_rate + (
                self.max_learning_rate - self.min_learning_rate
            ) * math.exp(-5.0 * progress)
        else:
            raise ValueError(f"Unknown LR schedule {self.schedule!r}")

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

    def _update_entropy_coef(self, iteration: int, max_iterations: int):
        """Hold `entropy_coef`, then anneal it towards `min_entropy_coef` (as MDPO)."""
        if self.entropy_schedule == "fixed" or self.initial_entropy_coef <= 0.0:
            return

        if iteration <= self.entropy_hold_iters:
            self.entropy_coef = self.initial_entropy_coef
            return

        if self.entropy_decay_span > 0:
            progress = min((iteration - self.entropy_hold_iters) / self.entropy_decay_span, 1.0)
        else:
            remaining = max(max_iterations - self.entropy_hold_iters, 1)
            progress = min((iteration - self.entropy_hold_iters) / remaining, 1.0)

        start, end = self.initial_entropy_coef, self.min_entropy_coef
        if self.entropy_schedule == "linear":
            self.entropy_coef = end + (start - end) * (1.0 - progress)
        elif self.entropy_schedule == "exponential":
            self.entropy_coef = end + (start - end) * math.exp(-3.0 * progress)
        elif self.entropy_schedule == "cosine":
            self.entropy_coef = end + (start - end) * 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            raise ValueError(f"Unknown entropy schedule {self.entropy_schedule!r}")

    def _update_log_std_bounds(self, iteration: int):
        """Move the `log_std` clamp ceiling along the same piecewise-cosine schedule as MDPO."""
        if self.log_std_schedule == "fixed":
            return
        if self.log_std_schedule != "cosine":
            raise ValueError(f"Unknown log_std schedule {self.log_std_schedule!r}")

        start, mid, end = self.log_std_anneal_start, self.log_std_anneal_mid, self.log_std_anneal_end
        v0, v1, v2 = self.log_std_max_initial, self.log_std_max_mid, self.log_std_max_final

        def main_value(it: int) -> float:
            if it <= start:
                return v0
            if it <= mid:
                p = (it - start) / max(mid - start, 1)
                return v0 + (v1 - v0) * 0.5 * (1.0 - math.cos(math.pi * p))
            if it <= end:
                p = (it - mid) / max(end - mid, 1)
                return v1 + (v2 - v1) * 0.5 * (1.0 - math.cos(math.pi * p))
            return v2

        value = main_value(iteration)
        if self.log_std_tail_start > 0 and iteration > self.log_std_tail_start:
            tail_end = max(self.log_std_tail_end, self.log_std_tail_start + 1)
            base = main_value(self.log_std_tail_start)
            if iteration >= tail_end:
                value = self.log_std_tail_max
            else:
                p = (iteration - self.log_std_tail_start) / (tail_end - self.log_std_tail_start)
                value = base + (self.log_std_tail_max - base) * 0.5 * (1.0 - math.cos(math.pi * p))

        self.current_log_std_max = value
        if hasattr(self.actor_critic, "log_std_max"):
            self.actor_critic.log_std_max = value

    @staticmethod
    def approx_kl_and_clip(ratio: torch.Tensor, log_ratio: torch.Tensor, clip_param: float):
        """Return (mean approximate KL, clipped-sample fraction) for PPO logging/early stop.

        `approx_kl = E[ratio - 1 - log(ratio)]` is the standard non-negative estimator of
        KL(old || new) using the importance ratios already computed for the surrogate loss.
        """
        approx_kl = torch.mean(ratio - 1.0 - log_ratio)
        clip_fraction = torch.mean((torch.abs(ratio - 1.0) > clip_param).float())
        return approx_kl, clip_fraction

    def update(self, iter, max_iters):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        kl_values = []
        clip_values = []
        updates_done = 0
        early_stopped = False
        if self.schedule != "adaptive":
            self._update_learning_rate(iter, max_iters)
        self._update_entropy_coef(iter, max_iters)
        self._update_log_std_bounds(iter)
        if self.actor_critic.is_recurrent:
            generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
            dropout_masks_a,
            dropout_masks_c,
        ) in generator:
            self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0], dropout_masks=dropout_masks_a)
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
            value_batch = self.actor_critic.evaluate(
                critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1],
                dropout_masks=dropout_masks_c
            )
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            # KL
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / (old_sigma_batch + EPSILON) + EPSILON)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        dim=-1,
                    )
                    kl_mean = torch.mean(kl)

                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-3, self.learning_rate * 1.5)

                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate
                        
            # normalize advantages
            with torch.no_grad():
                advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + EPSILON)

            # Surrogate loss + approximate KL / clip fraction (for logging and target_kl early stop)
            log_ratio = actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
            ratio = torch.exp(log_ratio)
            with torch.no_grad():
                approx_kl, clip_fraction = self.approx_kl_and_clip(ratio, log_ratio, self.clip_param)
                kl_values.append(float(approx_kl.item()))
                clip_values.append(float(clip_fraction.item()))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
            # print("PPO max ratio: ", ratio.max().item())

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.value_clip_param, self.value_clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean() * 0.5
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean() * 0.5

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            # Gradient step
            self.optimizer.zero_grad()
            loss.backward()
            
            # Clip the gradients for actor and critic separately
            nn.utils.clip_grad_norm_(self.actor_critic.get_actor_parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.actor_critic.get_critic_parameters(), self.max_grad_norm)
            
            self.optimizer.step()
            updates_done += 1
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()

            if self.target_kl > 0.0 and float(approx_kl.item()) > self.target_kl:
                early_stopped = True
                break

        num_updates = max(updates_done, 1)
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_kl_divergence = sum(kl_values) / num_updates if kl_values else 0.0
        self.last_kl_divergence = mean_kl_divergence
        self.last_clip_fraction = sum(clip_values) / num_updates if clip_values else 0.0
        self.last_update_count = updates_done
        self.last_early_stopped = early_stopped
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss, mean_kl_divergence
