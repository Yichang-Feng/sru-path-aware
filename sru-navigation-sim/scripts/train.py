#!/usr/bin/env python3
# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Train a navigation policy using RSL-RL (PPO/MDPO algorithms).

Usage:
    python scripts/train.py --task <task_name> --num_envs <num> [options]

Arguments:
    --task               Task name (required)
    --num_envs           Number of parallel environments
    --seed               Random seed
    --max_iterations     Training iterations
    --run_name           Custom run name for logging
    --video              Enable video recording
    --video_length       Video length in steps (default: 200)
    --video_interval     Recording interval in steps (default: 2000)
    --resume             Resume from a checkpoint instead of starting from scratch
    --load_run           (resume) regex of the run dir under logs/rsl_rl/<experiment_name>/
    --load_checkpoint    (resume) regex of the checkpoint file, e.g. 'model_750\.pt'
    --resume_same_log_dir
                         (resume) log into the loaded run dir so TensorBoard keeps one curve

Examples:
    python scripts/train.py --task Isaac-Navigation-B2W-v0 --num_envs 2048
    python scripts/train.py --task Isaac-Navigation-B2W-v0 --video --seed 42
    python scripts/train.py --task Isaac-Nav-MDPO-Go2W-v0 --resume \
        --load_run '.*go2w_mdpo_sigma_bounded' --load_checkpoint 'model_750\.pt' \
        --max_iterations 15000 --resume_same_log_dir

Note on resuming: ``--max_iterations`` is the *absolute* target for the whole run (e.g. still
15000 when resuming from model_750.pt); the remaining iterations are computed from the
checkpoint's iteration. That keeps the LR / entropy / clip schedules on their original curve.

Logs saved to: logs/rsl_rl/<experiment_name>/<timestamp>/
"""

from __future__ import annotations

import argparse
import sys

# Add the parent directory to the path so we can import from the extension
from isaaclab.app import AppLauncher

# Add argparse arguments
parser = argparse.ArgumentParser(description="Train a navigation policy with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--run_name", type=str, default=None, help="Name of the wandb run (appended to log directory).")
parser.add_argument(
    "--no_debug_vis",
    action="store_true",
    default=False,
    help=(
        "Disable command-term debug markers. They spawn one cuboid per path segment per environment "
        "(15k instances at 1046 envs) and their prototype USDs are fetched from the Nucleus server, "
        "so headless training is both faster and able to start without network access."
    ),
)
parser.add_argument(
    "--resume",
    action="store_true",
    default=False,
    help="Resume a run: load the weights *and* continue the schedule from the checkpoint's iteration.",
)
parser.add_argument(
    "--warm_start",
    action="store_true",
    default=False,
    help=(
        "(resume) Load the weights but restart the iteration counter, so the LR / entropy / "
        "log_std schedules start over. Use it when the task distribution changed and the old "
        "schedule has already annealed to its floor."
    ),
)
parser.add_argument("--load_run", type=str, default=None, help="(resume) Regex of the run directory to load.")
parser.add_argument(
    "--load_checkpoint", type=str, default=None, help="(resume) Regex of the checkpoint file to load."
)
parser.add_argument(
    "--resume_same_log_dir",
    action="store_true",
    default=False,
    help="(resume) Write into the loaded run's directory so TensorBoard continues one curve.",
)

# Append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# Launch simulation
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Import after launching simulation
import gymnasium as gym
import os
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner

# Import Isaac Lab extensions
import isaaclab_tasks  # noqa: F401
import isaaclab_nav_task  # noqa: F401

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_pickle, dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

# Set torch backends for better performance
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main():
    """Train navigation policy with RSL-RL."""
    # Load the configurations from the registry
    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    agent_cfg: RslRlOnPolicyRunnerCfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    # Override config from command line
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.no_debug_vis:
        for term_name, term_cfg in env_cfg.commands.__dict__.items():
            if getattr(term_cfg, "debug_vis", False):
                term_cfg.debug_vis = False
    if args_cli.resume or args_cli.warm_start:
        agent_cfg.resume = True
    if args_cli.load_run is not None:
        agent_cfg.load_run = args_cli.load_run
    if args_cli.load_checkpoint is not None:
        agent_cfg.load_checkpoint = args_cli.load_checkpoint

    # Create the environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # Wrap the environment
    env = RslRlVecEnvWrapper(env)

    # Specify log directory
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # Resolve the checkpoint *before* the runner is created: with `--resume_same_log_dir` the
    # runner has to be constructed already pointing at the original run directory.
    resume_path = None
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO] Resuming from checkpoint: {resume_path}")
    # Specify run directory based on timestamp
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    if resume_path is not None and args_cli.resume_same_log_dir:
        log_dir = os.path.dirname(resume_path)
        print(f"[INFO] Resuming into the existing run directory: {log_dir}")

    # Create runner
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # Write git state to log
    runner.add_git_repo_to_log(__file__)
    # Also record the sim extension that is *actually imported at runtime*. When training is
    # launched from the official meta-repo (`sru-path-aware-official/sru-navigation-sim/scripts/
    # train.py`), `__file__` resolves to a copy of sru-navigation-sim that is not the executed one
    # - the pip-installed editable `isaaclab_nav_task` wins. Without this line the run snapshot
    # records reward/MDP edits that never ran, and omits the ones that did.
    # (store_code_state dedupes by repo name, so a same-repo `__file__` is harmless.)
    runner.add_git_repo_to_log(isaaclab_nav_task.__file__)
    # Save configuration
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # Run training
    num_learning_iterations = agent_cfg.max_iterations
    if resume_path is not None:
        runner.load(resume_path)
        if args_cli.warm_start:
            # Weights (and optimizer state) are loaded, but the counter restarts so every schedule -
            # LR, entropy and the `log_std` ceiling - is evaluated from 0 again. `--max_iterations`
            # then means "N more iterations", which is what a warm start after a distribution
            # change needs: on v1p4 the `log_std` ceiling had already annealed to its floor.
            print(
                f"[INFO] Warm start: weights from iteration {runner.current_learning_iteration}, "
                "schedules restart at 0."
            )
            runner.current_learning_iteration = 0
        # `learn()` runs `num_learning_iterations` *additional* iterations on top of the loaded
        # iteration, and the LR / entropy / clip schedules are evaluated against
        # `current + additional`. Treating `--max_iterations` as the absolute target of the whole
        # run keeps a resumed schedule on the original curve; passing it as "extra iterations"
        # silently trains past the target (15000 + 750 in the obvious mistake).
        num_learning_iterations = max(0, agent_cfg.max_iterations - runner.current_learning_iteration)
        print(
            f"[INFO] Resumed at iteration {runner.current_learning_iteration}: "
            f"running {num_learning_iterations} more iteration(s), target {agent_cfg.max_iterations}."
        )
    runner.learn(num_learning_iterations=num_learning_iterations, init_at_random_ep_len=True)

    # Close the environment
    env.close()


if __name__ == "__main__":
    # Run the main function
    main()
    # Close simulation
    simulation_app.close()
