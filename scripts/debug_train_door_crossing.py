"""Check door-crossing placement on the *training* env (curriculum=False tile mapping).

The View task builds its terrain with ``curriculum=True`` (column-major tile order); the training
task runs with ``curriculum=False`` (row-major, random tile per column), so the tile -> door-point
lookup uses the other branch of ``_get_terrain_indices``. This script resets the training task a few
times, finds the environments standing on a door tile, and checks that their spawn and goal are on
opposite sides of that tile's door.

Usage (from the workspace root):
    CONDA_ENV_DIR=... ./IsaacLab/isaaclab.sh -p scripts/debug_train_door_crossing.py --headless
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = False
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
import isaaclab_nav_task  # noqa: F401,E402
from isaaclab_nav_task.navigation.config import go2w  # noqa: F401,E402  (registers the tasks)

TASK = "Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0"
cfg = gym.spec(TASK).kwargs["env_cfg_entry_point"]()
cfg.scene.num_envs = 48  # one env per tile of the 4x12 grid
env = gym.make(TASK, cfg=cfg)
cmd = env.unwrapped.command_manager.get_term("robot_goal")
terrain = env.unwrapped.scene.terrain

crossings = checks = 0
for trial in range(3):
    env.reset()  # initialises the command term's sampling (and `_door_has`) on the first reset
    if trial == 0:
        print(
            f"[train] curriculum={terrain.cfg.terrain_generator.curriculum} "
            f"grid={terrain.cfg.terrain_generator.num_rows}x{terrain.cfg.terrain_generator.num_cols} "
            f"tiles={int(terrain._height_field_door_points.shape[0])} "
            f"door_tiles={int(cmd._door_has.sum())}",
            flush=True,
        )
    idx = cmd._get_terrain_indices(torch.arange(48, device=cmd.device))
    if trial == 0:
        print(f"[train] envs on a door tile: {int(cmd._door_has[idx].sum())}/48", flush=True)
    for e in torch.nonzero(cmd._door_has[idx], as_tuple=False).flatten().tolist():
        level = int(terrain.terrain_levels[e])
        ttype = int(terrain.terrain_types[e])
        ox = float(terrain.terrain_origins[level, ttype, 0])
        sx = float(cmd.spawn_position_world[e, 0]) - ox
        gx = float(cmd.goal_position_world[e, 0]) - ox
        dx = float(cmd._door_centers[int(idx[e]), 0])
        crosses = (sx - dx > 0.0) != (gx - dx > 0.0)
        checks += 1
        crossings += int(crosses)
        if checks <= 12 or not crosses:
            print(
                f"[train] trial {trial} env {e}: tile={int(idx[e])} door_x={dx:+.2f} "
                f"spawn_x={sx:+.2f} goal_x={gx:+.2f} -> {'crosses' if crosses else 'SAME SIDE'}",
                flush=True,
            )

print(f"[train] crossings {crossings}/{checks}", flush=True)
env.close()
app.close()
