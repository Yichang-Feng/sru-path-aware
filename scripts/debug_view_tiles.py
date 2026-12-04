"""Dump the View task's three tiles: wall fraction, platform fraction, door nodes, env->tile map.

Headless, no policy. Used to confirm that the 1x3 View terrain really contains one maze, one
long-stair and one narrow-door tile, and that the columns map to the expected sub-terrains.

Usage (from the workspace root):
    CONDA_ENV_DIR=... ./IsaacLab/isaaclab.sh -p scripts/debug_view_tiles.py --headless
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

TASK = "Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-View-v0"
print("[dump] app ready", flush=True)
spec = gym.spec(TASK)
print("[dump] spec ok", flush=True)
cfg = spec.kwargs["env_cfg_entry_point"]()
print("[dump] cfg ok", flush=True)
env = gym.make(TASK, cfg=cfg)
print("[dump] env ok", flush=True)

import json  # noqa: E402
import traceback  # noqa: E402

report = {}
try:
    terrain = env.unwrapped.scene.terrain
    vis = terrain._height_field_visual
    platform = terrain._height_field_platform_mask
    doors = getattr(terrain, "_height_field_door_points", None)
    report["num_tiles"] = int(vis.shape[0])
    report["num_envs"] = int(env.unwrapped.num_envs)
    report["terrain_types"] = terrain.terrain_types.tolist()
    report["terrain_levels"] = terrain.terrain_levels.tolist()
    gen = env.unwrapped.cfg.scene.terrain.terrain_generator
    report["sub_terrains"] = {
        k: {
            "proportion": float(v.proportion),
            "doors": bool(getattr(v, "doors", False)),
            "stairs": bool(getattr(v, "stairs", False)),
            "dynamic_obstacles": bool(getattr(v, "dynamic_obstacles", False)),
            "non_maze_terrain": bool(getattr(v, "non_maze_terrain", False)),
            "stair_num_steps": int(getattr(v, "stair_num_steps", -1)),
        }
        for k, v in gen.sub_terrains.items()
    }
    tiles = []
    for i in range(vis.shape[0]):
        h = vis[i].float()
        tiles.append(
            {
                "wall_frac": float((h > 10).float().mean()),
                "platform_frac": float(platform[i].float().mean()) if platform is not None else None,
                "max_h_m": float(h.max()) * 0.005,
                "door": doors[i].reshape(-1).tolist() if doors is not None else None,
            }
        )
    report["tiles"] = tiles
except BaseException:
    report["error"] = traceback.format_exc()

with open("logs/debug_view_tiles.json", "w") as f:
    json.dump(report, f, indent=2)
print("[dump] report:", json.dumps(report), flush=True)

try:
    env.close()
except BaseException:
    pass
try:
    app.close()
except BaseException:
    pass
