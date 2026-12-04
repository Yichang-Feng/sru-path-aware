"""Check that the View task really produces descent episodes (spawn on the stair platform).

Creates the 3-tile View env, then resets it 20 times and reports, for the stairs column (env 1),
the spawn height and the goal height. Descent episodes (``descent_goal_prob=0.4``) start on the
platform, so their spawn z is 1.5-2.5 m instead of ~0.05 m.

Usage (from the workspace root):
    CONDA_ENV_DIR=... ./IsaacLab/isaaclab.sh -p scripts/debug_view_descent.py --headless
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

import isaaclab_tasks  # noqa: F401,E402
import isaaclab_nav_task  # noqa: F401,E402
from isaaclab_nav_task.navigation.config import go2w  # noqa: F401,E402  (registers the tasks)

TASK = "Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-View-v0"
env = gym.make(TASK, cfg=gym.spec(TASK).kwargs["env_cfg_entry_point"]())
cmd = env.unwrapped.command_manager.get_term("robot_goal")

stairs_env = 1  # column 1 is the stairs tile
ascents = descents = 0
for trial in range(20):
    env.reset()
    spawn_z = float(cmd.spawn_position_world[stairs_env, 2])
    goal_z = float(cmd.goal_position_world[stairs_env, 2])
    kind = "descent" if spawn_z > 1.0 else "ascent/other"
    if spawn_z > 1.0:
        descents += 1
    else:
        ascents += 1
    print(f"[descent] trial {trial}: spawn_z={spawn_z:.2f} goal_z={goal_z:.2f} -> {kind}", flush=True)

print(f"[descent] spawn on platform {descents}/20, other {ascents}/20 (expected ~40% with p=0.4)", flush=True)

env.close()
app.close()
