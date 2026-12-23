#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  Modified by Fan Yang, ETH Zurich 2025
#  SPDX-License-Identifier: BSD-3-Clause

"""On-policy runner for PPO, SPO, and MDPO algorithms."""

from __future__ import annotations

import os
import statistics
import time
from collections import deque

import torch
from torch.utils.tensorboard import SummaryWriter as TensorboardSummaryWriter

import rsl_rl
from rsl_rl.algorithms import MDPO, PPO, SPO
from rsl_rl.env import VecEnv
from rsl_rl.modules import ActorCritic, ActorCriticRecurrent, ActorCriticSRU, EmpiricalNormalization
from rsl_rl.utils import store_code_state, VideoRecorder


class OnPolicyRunner:
    """On-policy runner for training and evaluation.

    Supports PPO, SPO, and MDPO algorithms. Automatically detects the algorithm
    type and adapts behavior accordingly (e.g., MDPO uses two actor-critics).
    """

    def __init__(self, env: VecEnv, train_cfg, log_dir=None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        # Video recording (initialized lazily, enabled via set_video_recording)
        self.video_recorder: VideoRecorder | None = None

        obs_result = self.env.get_observations()
        if isinstance(obs_result, tuple):
            obs, extras = obs_result
        elif hasattr(obs_result, "keys"):
            obs = obs_result["policy"]
            extras = {"observations": obs_result}
        else:
            obs = obs_result
            extras = {"observations": {}}
        num_obs = obs.shape[1]
        if "critic" in extras["observations"]:
            num_critic_obs = extras["observations"]["critic"].shape[1]
        else:
            num_critic_obs = num_obs
        actor_critic_class = eval(self.policy_cfg.pop("class_name"))
        print("num obs", num_obs)
        print("num critic obs", num_critic_obs)

        alg_class = eval(self.alg_cfg.pop("class_name"))

        # Determine if this is MDPO (Multi-Distillation Policy Optimization)
        self.is_mdpo = alg_class == MDPO

        if self.is_mdpo:
            # MDPO uses two actor-critics
            actor_critic_1: ActorCritic | ActorCriticRecurrent | ActorCriticSRU = actor_critic_class(
                num_obs, num_critic_obs, self.env.num_actions, **self.policy_cfg
            ).to(self.device)
            actor_critic_2: ActorCritic | ActorCriticRecurrent | ActorCriticSRU = actor_critic_class(
                num_obs, num_critic_obs, self.env.num_actions, **self.policy_cfg
            ).to(self.device)
            self.alg = alg_class(actor_critic_1, actor_critic_2, device=self.device, **self.alg_cfg)
        else:
            # Standard algorithms use one actor-critic
            actor_critic: ActorCritic | ActorCriticRecurrent | ActorCriticSRU = actor_critic_class(
                num_obs, num_critic_obs, self.env.num_actions, **self.policy_cfg
            ).to(self.device)
            self.alg = alg_class(actor_critic, device=self.device, **self.alg_cfg)

        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.empirical_normalization = self.cfg["empirical_normalization"]
        if self.empirical_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(self.device)
            self.critic_obs_normalizer = EmpiricalNormalization(shape=[num_critic_obs], until=1.0e8).to(self.device)
        else:
            self.obs_normalizer = torch.nn.Identity()
            self.critic_obs_normalizer = torch.nn.Identity()

        # init storage and model
        self.alg.init_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_critic_obs],
            [self.env.num_actions],
        )

        # Log
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        """Run the training loop.

        Args:
            num_learning_iterations: Number of training iterations.
            init_at_random_ep_len: If True, randomize initial episode lengths.
        """
        # initialize writer
        if self.log_dir is not None and self.writer is None:
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                self.writer = TensorboardSummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise AssertionError("logger type not found")

        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        obs_result = self.env.get_observations()
        if isinstance(obs_result, tuple):
            obs, extras = obs_result
        elif hasattr(obs_result, "keys"):
            obs = obs_result["policy"]
            extras = {"observations": obs_result}
        else:
            obs = obs_result
            extras = {"observations": {}}
        critic_obs = extras["observations"].get("critic", obs)
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        self.train_mode()

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Get reward shifting value for MDPO
        reward_shifting_value = self.cfg.get("reward_shifting_value", 0.0)

        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations

        for it in range(start_iter, tot_iter):
            start = time.time()

            # Check if we should start recording video this iteration
            if self.video_recorder:
                # Debug: print every 100 iterations to track progress
                if it % 100 == 0:
                    print(f"[DEBUG VideoRecorder] Iteration {it}, checking should_record...")
                if self.video_recorder.should_record(it):
                    self.video_recorder.start_recording()

            # Rollout
            with torch.no_grad():
                for i in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    obs, rewards, dones, infos = self.env.step(actions)
                    if hasattr(obs, "keys"):
                        if "observations" not in infos:
                            infos["observations"] = obs
                        obs = obs["policy"]

                    # Capture video frame if recording
                    # Continue capturing until video_length is reached
                    if self.video_recorder and self.video_recorder.is_recording:
                        self.video_recorder.capture_frame()

                    # Apply reward shifting for MDPO
                    if self.is_mdpo and reward_shifting_value != 0.0:
                        rewards = rewards + reward_shifting_value

                    obs = self.obs_normalizer(obs)
                    if "observations" in infos and "critic" in infos["observations"]:
                        critic_obs = self.critic_obs_normalizer(infos["observations"]["critic"])
                    else:
                        critic_obs = obs
                    obs, critic_obs, rewards, dones = (
                        obs.to(self.device),
                        critic_obs.to(self.device),
                        rewards.to(self.device),
                        dones.to(self.device),
                    )
                    self.alg.process_env_step(rewards, dones, infos)

                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])

                        # Shift rewards back for logging
                        log_rewards = rewards
                        if self.is_mdpo and reward_shifting_value != 0.0:
                            log_rewards = rewards - reward_shifting_value

                        cur_reward_sum += log_rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop
                self.alg.compute_returns(critic_obs)

                # update dropout masks
                self.alg.update_dropout_masks()

            # Update returns different values based on algorithm type
            update_result = self.alg.update(it, tot_iter)
            if len(update_result) == 3:
                mean_value_loss, mean_surrogate_loss, mean_kl_divergence = update_result
            else:
                mean_value_loss, mean_surrogate_loss = update_result
                mean_kl_divergence = None

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            # Explained variance of the (pre-update) value function, averaged over both storages.
            # It is the single cheapest signal that separates "the critic cannot keep up" from
            # "the policy is not improving", which otherwise look identical in the reward curve.
            explained_variance = self._compute_explained_variance()

            # reset dropout masks
            self.alg.reset_dropout_masks()

            if self.log_dir is not None:
                self.log(locals())

                # Log video only if recording is complete (reached video_length frames)
                if self.video_recorder and self.video_recorder.is_recording and self.video_recorder.is_complete():
                    self.video_recorder.log_video(self.writer, it, self.logger_type)

            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
            ep_infos.clear()
            if it == start_iter:
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def _compute_explained_variance(self) -> float | None:
        """`1 - Var(returns - values) / Var(returns)`, averaged over the storages of this iteration.

        Uses the pre-update `values`/`returns` still held by the rollout storages, so it says how well
        the critic *being trained* explained the returns it was trained on. Returns None when the
        storages do not carry both tensors (non-recurrent variants may not).
        """
        variances = []
        storages = [self.alg.storage_1, self.alg.storage_2] if self.is_mdpo else [self.alg.storage]
        for storage in storages:
            values = getattr(storage, "values", None)
            returns = getattr(storage, "returns", None)
            if values is None or returns is None:
                continue
            values = values.flatten().float()
            returns = returns.flatten().float()
            if values.numel() < 2:
                continue
            var_returns = torch.var(returns, unbiased=False)
            if var_returns < 1e-8:
                continue
            var_residual = torch.var(returns - values, unbiased=False)
            variances.append((1.0 - var_residual / var_returns).item())
        if not variances:
            return None
        return float(sum(variances) / len(variances))

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        """Log training statistics."""
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        # Get action std from appropriate actor-critic
        if self.is_mdpo:
            mean_std = self.alg.actor_critic_1.action_std.mean()
        else:
            mean_std = self.alg.actor_critic.action_std.mean()

        fps = int(self.num_steps_per_env * self.env.num_envs / (locs["collection_time"] + locs["learn_time"]))

        self.writer.add_scalar("Loss/value_function", locs["mean_value_loss"], locs["it"])
        self.writer.add_scalar("Loss/surrogate", locs["mean_surrogate_loss"], locs["it"])
        if locs["mean_kl_divergence"] is not None:
            self.writer.add_scalar("Loss/kl_divergence", locs["mean_kl_divergence"], locs["it"])
        if getattr(self.alg, "last_clip_fraction", None) is not None:
            self.writer.add_scalar("Loss/clip_fraction", self.alg.last_clip_fraction, locs["it"])
        if getattr(self.alg, "last_update_count", None) is not None:
            self.writer.add_scalar("Loss/ppo_update_count", self.alg.last_update_count, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        # Annealed coefficients, so a run can be checked against what its agent.yaml asks for
        # instead of trusting that the configuration took effect.
        if hasattr(self.alg, "entropy_coef"):
            self.writer.add_scalar("Loss/entropy_coef", self.alg.entropy_coef, locs["it"])
        if hasattr(self.alg, "clip_param"):
            self.writer.add_scalar("Loss/clip_param", self.alg.clip_param, locs["it"])
        if locs.get("explained_variance") is not None:
            self.writer.add_scalar("Loss/explained_variance", locs["explained_variance"], locs["it"])
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])
        # Raw `log_std` (before the clamp) next to the clamped std, and the clamp ceiling itself.
        # `mean_noise_std` alone cannot show that the parameter is sitting on the wall - which it did
        # for ~5000 iterations on the 2026-11-24 B2W run.
        actor_critic_for_std = self.alg.actor_critic_1 if self.is_mdpo else self.alg.actor_critic
        if getattr(actor_critic_for_std, "log_std", None) is not None:
            self.writer.add_scalar("Policy/raw_log_std_mean", actor_critic_for_std.log_std.mean().item(), locs["it"])
            log_std_max = getattr(actor_critic_for_std, "log_std_max", None)
            if log_std_max is not None:
                self.writer.add_scalar("Policy/log_std_max", float(log_std_max), locs["it"])
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])
        if len(locs["rewbuffer"]) > 0:
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        log_str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{log_str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs['collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
            )
            if locs["mean_kl_divergence"] is not None:
                log_string += f"""{'KL divergence:':>{pad}} {locs['mean_kl_divergence']:.4f}\n"""
            log_string += (
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
                f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
            )
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{log_str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs['collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
            f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] + 1) * (locs['num_learning_iterations'] - locs['it']):.1f}s\n"""
        )
        print(log_string)

    def save(self, path, infos=None):
        """Save the model checkpoint."""
        if self.is_mdpo:
            saved_dict = {
                "model_state_dict": self.alg.actor_critic_1.state_dict(),
                "optimizer_state_dict": self.alg.optimizer_1.state_dict(),
                "iter": self.current_learning_iteration,
                "infos": infos,
            }
        else:
            saved_dict = {
                "model_state_dict": self.alg.actor_critic.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "iter": self.current_learning_iteration,
                "infos": infos,
            }
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["critic_obs_norm_state_dict"] = self.critic_obs_normalizer.state_dict()
        torch.save(saved_dict, path)

        if self.logger_type in ["neptune", "wandb"]:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path, load_optimizer=True):
        """Load a model checkpoint.

        The model weights are loaded strictly: an architecture change requires a surgery script
        (`scripts/surgery_v1p6.py`) that produces a matching state dict, and silently ignoring a
        shape mismatch would train a half-random network. The optimizer state is different - a
        surgery renames/splits attention parameters, so its Adam state is incompatible; that is
        expected and we continue with a fresh optimizer instead of failing the run.
        """
        loaded_dict = torch.load(path, weights_only=True)
        optimizer_state = loaded_dict.get("optimizer_state_dict")
        if self.is_mdpo:
            self.alg.actor_critic_1.load_state_dict(loaded_dict["model_state_dict"], strict=True)
            self.alg.actor_critic_2.load_state_dict(loaded_dict["model_state_dict"], strict=True)
            if load_optimizer and optimizer_state is not None:
                try:
                    self.alg.optimizer_1.load_state_dict(optimizer_state)
                except (ValueError, KeyError, RuntimeError) as exc:
                    print(
                        f"[OnPolicyRunner] Optimizer state is incompatible with the current parameter "
                        f"layout ({exc}); continuing with a fresh optimizer."
                    )
        else:
            self.alg.actor_critic.load_state_dict(loaded_dict["model_state_dict"], strict=True)
            if load_optimizer and optimizer_state is not None:
                try:
                    self.alg.optimizer.load_state_dict(optimizer_state)
                except (ValueError, KeyError, RuntimeError) as exc:
                    print(
                        f"[OnPolicyRunner] Optimizer state is incompatible with the current parameter "
                        f"layout ({exc}); continuing with a fresh optimizer."
                    )
        if self.empirical_normalization:
            self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
            self.critic_obs_normalizer.load_state_dict(loaded_dict["critic_obs_norm_state_dict"])
        self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None, policy_index: int = 1):
        """Get the inference policy function.

        `policy_index` picks which of the two MDPO actors is used (1 or 2). Training logs mix both
        policies, so a single play episode with the default (1) does not necessarily reflect what the
        curves describe - compare 1 vs 2 when a behaviour looks inconsistent with the metrics.
        """
        self.eval_mode()
        if self.is_mdpo:
            actor_critic = self.alg.actor_critic_2 if policy_index == 2 else self.alg.actor_critic_1
        else:
            actor_critic = self.alg.actor_critic

        if device is not None:
            actor_critic.to(device)
        policy = actor_critic.act_inference
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x: actor_critic.act_inference(self.obs_normalizer(x))  # noqa: E731
        return policy

    def get_policy_reset(self, device=None):
        """Get the policy reset function."""
        self.eval_mode()
        if self.is_mdpo:
            actor_critic = self.alg.actor_critic_1
        else:
            actor_critic = self.alg.actor_critic

        if device is not None:
            actor_critic.to(device)
        return actor_critic.reset

    def train_mode(self):
        """Switch to training mode."""
        if self.is_mdpo:
            self.alg.train_mode()
        else:
            self.alg.actor_critic.train()
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.critic_obs_normalizer.train()

    def eval_mode(self):
        """Switch to evaluation mode."""
        if self.is_mdpo:
            self.alg.test_mode()
        else:
            self.alg.actor_critic.eval()
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.critic_obs_normalizer.eval()

    def add_git_repo_to_log(self, repo_file_path):
        """Add a git repository to track for logging."""
        self.git_status_repos.append(repo_file_path)

    def set_video_recording(
        self, enable: bool, video_length: int = 200, video_interval: int = 2000, fps: int = 30, save_local: bool = True
    ):
        """Configure video recording during training.

        Video recording can upload to WandB and/or save locally as MP4 files.

        Requirements:
        1. Environment with render_mode="rgb_array"
        2. For WandB upload: logger="wandb" in agent config
        3. For local save: imageio package installed

        Args:
            enable: Whether to enable video recording.
            video_length: Number of environment steps per video. Defaults to 200.
            video_interval: Number of training iterations between video recordings. Defaults to 2000.
            fps: Frames per second for the recorded video. Defaults to 30.
            save_local: Whether to save videos locally as MP4 files. Defaults to True.
        """
        if enable:
            self.video_recorder = VideoRecorder(
                env=self.env,
                video_length=video_length,
                video_interval=video_interval,
                fps=fps,
                save_local=save_local,
                log_dir=self.log_dir,
            )
            self.video_recorder.enable()
        else:
            if self.video_recorder:
                self.video_recorder.disable()
            self.video_recorder = None
