#!/usr/bin/env python3
# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Play a trained navigation policy (PPO/MDPO) with automatic checkpoint loading.

Usage:
    python scripts/play.py --task <task_name> [options]

Arguments:
    --task                   Task name (required, typically *-Play-v0 variant)
    --checkpoint             Path to model checkpoint (.pt file)
    --use_last_checkpoint    Use latest checkpoint from logs (default behavior)
    --num_envs              Number of parallel environments
    --video                 Enable video recording
    --video_length          Video length in steps (default: 200)

Examples:
    python scripts/play.py --task Isaac-Navigation-B2W-Play-v0
    python scripts/play.py --task Isaac-Navigation-B2W-Play-v0 --checkpoint path/to/model.pt
    python scripts/play.py --task Isaac-Navigation-B2W-Play-v0 --video --num_envs 16

Note: Automatically finds latest checkpoint if --checkpoint not specified.
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

# Add argparse arguments
parser = argparse.ArgumentParser(description="Play a trained navigation policy with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_path", type=str, default="", help="Output mp4 path (default: <repo>/videos/<task>_<checkpoint>.mp4).")
parser.add_argument("--video_fps", type=int, default=5, help="Frames per second of the recorded video (control step is 5 Hz).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--use_last_checkpoint", action="store_true", help="Use last checkpoint from logs.")
parser.add_argument("--export_jit", action="store_true", default=False, help="Export policy as JIT module.")
parser.add_argument("--export_onnx", action="store_true", default=False, help="Export policy as ONNX model.")
parser.add_argument("--max_steps", type=int, default=None, help="Maximum simulation steps to run before exiting.")
parser.add_argument(
    "--policy_idx",
    type=int,
    default=1,
    choices=(1, 2),
    help="Which MDPO actor to run (training mixes both; play used to always use actor 1).",
)
parser.add_argument(
    "--ablate_path",
    action="store_true",
    default=False,
    help="Zero the target_path observation and report how much the action changes (path counterfactual).",
)
parser.add_argument(
    "--stair_step_min",
    type=float,
    default=None,
    help=(
        "Override the dedicated Go2W stairs step height minimum. Play pins the deployment "
        "0.15-0.20 m staircase by default; pass 0.10 with --stair_step_max 0.12 to match a "
        "low-band training run."
    ),
)
parser.add_argument(
    "--stair_step_max",
    type=float,
    default=None,
    help="Override the dedicated Go2W stairs step height maximum (see --stair_step_min).",
)

# Append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# Cameras/RTX rendering are needed only for video recording (the depth sensor itself is a
# ray-caster and does not require them). Forcing this on breaks headless runs without a display.
if args_cli.video:
    args_cli.enable_cameras = True

# Launch simulation
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Import after launching simulation
import gymnasium as gym
import os
import re
import torch

from rsl_rl.runners import OnPolicyRunner

# Import Isaac Lab extensions
import isaaclab_tasks  # noqa: F401
import isaaclab_nav_task  # noqa: F401

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_onnx


def find_latest_checkpoint(log_path: str, checkpoint_pattern: str = "model_.*.pt") -> str:
    """Find the latest checkpoint file in the log directory.

    Args:
        log_path: Base log directory path
        checkpoint_pattern: Regex pattern for checkpoint files

    Returns:
        Path to the latest checkpoint file
    """
    # Find all run directories
    if not os.path.exists(log_path):
        raise ValueError(f"Log path does not exist: {log_path}")

    run_dirs = []
    for entry in os.scandir(log_path):
        if entry.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", entry.name):
            run_dirs.append(entry.name)

    if not run_dirs:
        raise ValueError(f"No run directories found in: {log_path}")

    # Sort to get latest run
    run_dirs.sort()
    latest_run = run_dirs[-1]
    run_path = os.path.join(log_path, latest_run)

    # Find checkpoint files
    checkpoint_files = []
    for f in os.listdir(run_path):
        if re.match(checkpoint_pattern, f):
            checkpoint_files.append(f)

    if not checkpoint_files:
        raise ValueError(f"No checkpoint files matching '{checkpoint_pattern}' found in: {run_path}")

    # Sort to get latest checkpoint
    checkpoint_files.sort(key=lambda m: f"{m:0>15}")
    latest_checkpoint = checkpoint_files[-1]

    return os.path.join(run_path, latest_checkpoint)


def load_checkpoint_with_fallback(runner: OnPolicyRunner, checkpoint_path: str, load_optimizer: bool = True):
    """Load checkpoint with fallback for PyTorch compatibility issues.

    Args:
        runner: RSL-RL runner instance
        checkpoint_path: Path to checkpoint file
        load_optimizer: Whether to load optimizer state
    """
    print(f"[INFO] Loading checkpoint from: {checkpoint_path}", flush=True)

    # Load checkpoint to CPU first for compatibility
    loaded_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    # Load model state - handle both standard algorithms (PPO) and MDPO
    if runner.is_mdpo:
        # MDPO uses two actor-critics, load same state into both
        runner.alg.actor_critic_1.load_state_dict(loaded_dict["model_state_dict"], strict=True)
        runner.alg.actor_critic_2.load_state_dict(loaded_dict["model_state_dict"], strict=True)
    else:
        # Standard algorithms use one actor-critic
        runner.alg.actor_critic.load_state_dict(loaded_dict["model_state_dict"], strict=True)

    # Load normalizers if using empirical normalization
    if runner.empirical_normalization:
        runner.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
        runner.critic_obs_normalizer.load_state_dict(loaded_dict["critic_obs_norm_state_dict"])

    # Load optimizer if requested
    if load_optimizer:
        try:
            if runner.is_mdpo:
                runner.alg.optimizer_1.load_state_dict(loaded_dict["optimizer_state_dict"])
            else:
                runner.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
        except (ValueError, KeyError, RuntimeError) as e:
            print(f"[WARN] Could not load optimizer state ({e}); continuing without optimizer (not needed for inference).")

    runner.current_learning_iteration = loaded_dict["iter"]
    print(f"[INFO] Loaded checkpoint from iteration {loaded_dict['iter']}", flush=True)


def export_policy_jit(runner: OnPolicyRunner, checkpoint_path: str):
    """Export policy as JIT module to an 'export' folder next to the checkpoint.

    Args:
        runner: RSL-RL runner instance with loaded policy
        checkpoint_path: Path to the checkpoint file (used to determine export location)
    """
    # Determine export directory (create 'export' folder in the same directory as checkpoint)
    checkpoint_dir = os.path.dirname(checkpoint_path)
    export_dir = os.path.join(checkpoint_dir, "export")

    # Get the actor-critic module
    if runner.is_mdpo:
        actor_critic = runner.alg.actor_critic_1
    else:
        actor_critic = runner.alg.actor_critic

    # Get normalizer if using empirical normalization
    normalizer = runner.obs_normalizer if runner.empirical_normalization else None

    # Export using the module's export_jit method
    print(f"[INFO] Exporting JIT policy to: {export_dir}")
    actor_critic.export_jit(path=export_dir, filename="policy.pt", normalizer=normalizer)
    print(f"[INFO] JIT export complete!")


def export_policy_onnx(runner: OnPolicyRunner, checkpoint_path: str):
    """Export policy as ONNX model to an 'export' folder next to the checkpoint.

    Args:
        runner: RSL-RL runner instance with loaded policy
        checkpoint_path: Path to the checkpoint file (used to determine export location)
    """
    # Determine export directory (create 'export' folder in the same directory as checkpoint)
    checkpoint_dir = os.path.dirname(checkpoint_path)
    export_dir = os.path.join(checkpoint_dir, "export")

    # Get the actor-critic module
    if runner.is_mdpo:
        actor_critic = runner.alg.actor_critic_1
    else:
        actor_critic = runner.alg.actor_critic

    # Get normalizer if using empirical normalization
    normalizer = runner.obs_normalizer if runner.empirical_normalization else None

    # Check if the module has export_onnx method
    if not hasattr(actor_critic, "export_onnx"):
        raise NotImplementedError(
            f"ONNX export not implemented for {type(actor_critic).__name__}. "
            "Please add an export_onnx method to this module."
        )

    # Export using the module's export_onnx method
    print(f"[INFO] Exporting ONNX policy to: {export_dir}")
    actor_critic.export_onnx(path=export_dir, filename="policy.onnx", normalizer=normalizer)
    print(f"[INFO] ONNX export complete!")


def main():
    """Play navigation policy with RSL-RL."""
    # Parse command-line arguments
    spec = gym.spec(args_cli.task)
    env_cfg_class = spec.kwargs.get("env_cfg_entry_point")
    agent_cfg_class = spec.kwargs.get("rsl_rl_cfg_entry_point")

    # Instantiate the configs
    env_cfg: ManagerBasedRLEnvCfg = env_cfg_class()
    agent_cfg: RslRlOnPolicyRunnerCfg = agent_cfg_class()

    # Optional explicit stair-height override (Play pins the deployment 0.15-0.20 m staircase
    # even when GO2W_STAIR_STEP_* is exported, so a staged training shell cannot leak in).
    if args_cli.stair_step_min is not None or args_cli.stair_step_max is not None:
        from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
            apply_stair_step_height_override,
        )

        apply_stair_step_height_override(
            env_cfg, step_min=args_cli.stair_step_min, step_max=args_cli.stair_step_max
        )
    _terrain = getattr(getattr(env_cfg, "scene", None), "terrain", None)
    _gen = getattr(_terrain, "terrain_generator", None)
    _stairs = _gen.sub_terrains.get("stairs") if _gen is not None else None
    if _stairs is not None:
        print(
            f"[play] stairs step height: [{_stairs.stair_step_height_min}, "
            f"{_stairs.stair_step_height_max}] m, width {_stairs.stair_width_m} m",
            flush=True,
        )

    # Override config from command line
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.video:
        # Follow env 0's robot from a third-person view so a single-env recording is readable.
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.eye = (2.5, 2.5, 2.0)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.2)
        env_cfg.viewer.resolution = (960, 540)

    # Create the environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    gym_env = env.unwrapped if hasattr(env, "unwrapped") else env
    # Wrap the environment
    env = RslRlVecEnvWrapper(env)

    # Get checkpoint path
    if args_cli.checkpoint:
        resume_path = args_cli.checkpoint
    else:
        # Get last checkpoint from log directory
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        resume_path = find_latest_checkpoint(log_root_path, checkpoint_pattern="model_.*.pt")

    # Create runner
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)

    # Load checkpoint with compatibility handling (optimizer not needed for inference)
    load_checkpoint_with_fallback(runner, resume_path, load_optimizer=False)

    video_writer = None
    video_output = None
    if args_cli.video:
        import imageio.v2 as imageio
        from pathlib import Path

        if args_cli.video_path:
            video_output = args_cli.video_path
        else:
            repo_root = Path(__file__).resolve().parents[2]
            video_output = str(repo_root / "videos" / f"{args_cli.task}_{Path(resume_path).stem}.mp4")
        Path(video_output).parent.mkdir(parents=True, exist_ok=True)
        video_writer = imageio.get_writer(video_output, fps=args_cli.video_fps, macro_block_size=None)
        print(f"[INFO] Recording video to {video_output} ({args_cli.video_length} steps @ {args_cli.video_fps} fps)", flush=True)

    # Export JIT if requested
    if args_cli.export_jit:
        export_policy_jit(runner, resume_path)

    # Export ONNX if requested
    if args_cli.export_onnx:
        export_policy_onnx(runner, resume_path)

    # Obtain policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device, policy_index=args_cli.policy_idx)
    print(f"[INFO] Using MDPO actor {args_cli.policy_idx} for playback.", flush=True)

    # Reset environment
    obs = env.get_observations()
    if isinstance(obs, tuple):
        obs = obs[0]
    if hasattr(obs, "keys"):
        obs = obs["policy"]

    # Path counterfactual: the path block sits immediately before the image block in the actor
    # observation (`[proprio, path, image]`), so it can be sliced out positionally.
    path_slice = None
    if args_cli.ablate_path:
        image_dim = int(torch.tensor(agent_cfg.policy.image_input_dims).prod().item())
        path_len = int(getattr(agent_cfg.policy, "path_length", 60))
        start = obs.shape[1] - image_dim - path_len
        path_slice = slice(start, start + path_len)
        print(f"[INFO] Path ablation: zeroing observation slice {path_slice}", flush=True)

    # Simulate environment
    step_count = 0
    ablate_effect = 0.0
    try:
        while simulation_app.is_running():
            if args_cli.max_steps is not None and step_count >= args_cli.max_steps:
                print(f"[INFO] Reached max_steps ({args_cli.max_steps}). Simulation playback finished successfully.", flush=True)
                if path_slice is not None and step_count > 0:
                    print(f"[INFO] Mean |Δaction| when the path is zeroed: {ablate_effect / step_count:.4f}", flush=True)
                break
            if video_writer is not None and step_count >= args_cli.video_length:
                print(f"[INFO] Recorded {step_count} frames to {video_output}", flush=True)
                break
            # Run policy
            with torch.inference_mode():
                actions = policy(obs)
                if path_slice is not None:
                    ablated = obs.clone()
                    ablated[:, path_slice] = 0.0
                    ablate_effect += float(torch.norm(policy(ablated) - actions, dim=-1).mean().item())
            # Step environment
            obs, _, _, _ = env.step(actions)
            if isinstance(obs, tuple):
                obs = obs[0]
            if hasattr(obs, "keys"):
                obs = obs["policy"]
            step_count += 1
            if video_writer is not None:
                frame = gym_env.render()
                if frame is not None and frame.size > 0:
                    video_writer.append_data(frame)
    finally:
        if video_writer is not None:
            video_writer.close()

    # Close the environment
    env.close()


if __name__ == "__main__":
    # Run the main function
    main()
    # Close simulation
    simulation_app.close()
