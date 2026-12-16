#!/usr/bin/env python3
"""Record one-env episode trajectories (world-frame) without RTX rendering.

Used to visualise a policy's behaviour on a machine where RTX camera rendering is unavailable:
runs the standard Play environment headlessly (the same way `eval_policy.py` does) and dumps
robot/goal/path/blocker coordinates per step to a `.npz` for offline plotting.
"""

from __future__ import annotations

import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Trace episode trajectories to a npz file.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--episodes", type=int, default=2)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--policy_idx", type=int, default=1, choices=(1, 2))
parser.add_argument("--terrain_only", type=str, default="maze")
parser.add_argument("--terrain_seed", type=int, default=7)
parser.add_argument("--episode_length_s", type=float, default=90.0)
parser.add_argument("--max_steps", type=int, default=1200)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--no_debug_vis", action="store_true", default=True)

AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = False
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
import isaaclab_nav_task  # noqa: F401,E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402


def load_checkpoint(runner: OnPolicyRunner, checkpoint_path: str):
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if runner.is_mdpo:
        runner.alg.actor_critic_1.load_state_dict(loaded["model_state_dict"], strict=True)
        runner.alg.actor_critic_2.load_state_dict(loaded["model_state_dict"], strict=True)
    else:
        runner.alg.actor_critic.load_state_dict(loaded["model_state_dict"], strict=True)
    runner.current_learning_iteration = loaded["iter"]


def yaw_from_quat(q):
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def main():
    spec = gym.spec(args_cli.task)
    env_cfg = spec.kwargs.get("env_cfg_entry_point")()
    agent_cfg = spec.kwargs.get("rsl_rl_cfg_entry_point")()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = args_cli.episode_length_s
    if env_cfg.scene.terrain.terrain_generator is not None:
        env_cfg.scene.terrain.terrain_generator.seed = args_cli.terrain_seed
        np.random.seed(args_cli.terrain_seed)
        torch.manual_seed(args_cli.terrain_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args_cli.terrain_seed)
        if args_cli.terrain_only:
            gen = env_cfg.scene.terrain.terrain_generator
            keep = args_cli.terrain_only
            if keep not in gen.sub_terrains:
                raise SystemExit(f"--terrain_only={keep!r}: available {sorted(gen.sub_terrains)}")
            gen.sub_terrains = {keep: gen.sub_terrains[keep]}
            gen.sub_terrains[keep].proportion = 1.0
    if args_cli.no_debug_vis:
        for term_cfg in env_cfg.commands.__dict__.values():
            if getattr(term_cfg, "debug_vis", False):
                term_cfg.debug_vis = False

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    load_checkpoint(runner, args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device, policy_index=args_cli.policy_idx)

    unwrapped = env.unwrapped
    cmd = unwrapped.command_manager.get_term("robot_goal")
    robot = unwrapped.scene["robot"]
    from isaaclab_nav_task.navigation.mdp.navigation.detour_reward import (
        blocker_asset_name,
        blocker_size_classes,
    )

    blocker_assets = []
    scene_keys = unwrapped.scene.keys()
    for k in range(len(blocker_size_classes())):
        name = blocker_asset_name(k)
        if name in scene_keys:
            blocker_assets.append(unwrapped.scene[name])
    if "episode_blocker" in scene_keys:
        blocker_assets.append(unwrapped.scene["episode_blocker"])

    obs = env.get_observations()
    if isinstance(obs, tuple):
        obs = obs[0]
    if hasattr(obs, "keys"):
        obs = obs["policy"]

    episodes = []
    current = None
    completed = 0
    prev_len = int(unwrapped.episode_length_buf[0].item())
    for _ in range(args_cli.max_steps):
        if not simulation_app.is_running() or completed >= args_cli.episodes:
            break
        with torch.inference_mode():
            actions = policy(obs)
        obs, _, _, _ = env.step(actions)
        if isinstance(obs, tuple):
            obs = obs[0]
        if hasattr(obs, "keys"):
            obs = obs["policy"]

        length = int(unwrapped.episode_length_buf[0].item())
        reset_happened = length <= 1 and prev_len > 1
        prev_len = length
        if reset_happened and current is not None:
            episodes.append(current)
            completed += 1
            current = None
            if completed >= args_cli.episodes:
                break
        if current is None:
            # New episode (WorldPathTracker is not reset here; the env resets it first).
            path_w = cmd.paths_manager.paths_w[0, :15, :2].detach().cpu().numpy()
            world_paths = getattr(cmd, "world_paths", None)
            wp = None
            wp_active = False
            if world_paths is not None and bool(world_paths.active[0]):
                wp_active = True
                count = int(world_paths.mask[0].sum().item())
                wp = world_paths.points_w[0, :count, :2].detach().cpu().numpy()
            blocker = None
            for blocker_asset in blocker_assets:
                bpos = blocker_asset.data.root_pos_w[0].detach().cpu().numpy()
                if float(bpos[2]) > -10.0:
                    blocker = bpos[:2].copy()
                    break
            current = {
                "goal": cmd.goal_position_world[0, :2].detach().cpu().numpy().copy(),
                "path": path_w.copy(),
                "world_path": None if wp is None else wp.copy(),
                "world_active": wp_active,
                "blocker": None if blocker is None else blocker.copy(),
                "xy": [], "yaw": [],
            }
        if current is not None:
            pos = robot.data.root_pos_w[0].detach().cpu().numpy()
            quat = robot.data.root_quat_w[0].detach().cpu().numpy()
            current["xy"].append(pos[:2].copy())
            current["yaw"].append(yaw_from_quat(quat))
    if current is not None and len(current["xy"]) > 0:
        episodes.append(current)

    serializable = []
    for i, ep in enumerate(episodes):
        serializable.append({
            "goal": ep["goal"],
            "path": ep["path"],
            "world_path": ep["world_path"],
            "world_active": ep["world_active"],
            "blocker": ep["blocker"],
            "xy": np.asarray(ep["xy"], dtype=np.float32),
            "yaw": np.asarray(ep["yaw"], dtype=np.float32),
        })
    np.save(args_cli.out, np.array(serializable, dtype=object), allow_pickle=True)
    print(f"[trace] wrote {len(serializable)} episode(s) to {args_cli.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
