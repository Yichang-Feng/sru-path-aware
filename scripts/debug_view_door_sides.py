"""Check that every door-tile episode now crosses the wall through the opening (v1.6-D).

The door tile is one full-width wall with a 1.1 m opening. Before v1.6-D, random sampling put the
endpoints on opposite sides only about half the time (17/30), so the door was often scenery. With
``door_cross_prob=1.0`` every door-tile episode must cross, and the layout should cover the four
scenarios (straight / turn before / turn after / Z). This script resets the View env 40 times and
reports, for the door column (env 2), the door centre in local metres, which side each endpoint is
on, and the layout implied by the lateral offsets.

Usage (from the workspace root):
    CONDA_ENV_DIR=... ./IsaacLab/isaaclab.sh -p scripts/debug_view_door_sides.py --headless
"""

from __future__ import annotations

import argparse
from collections import Counter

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
terrain = env.unwrapped.scene.terrain

DOOR_ENV = 2  # column 2 is the door tile
pm = cmd.paths_manager
crossings = 0
layouts = Counter()
gate_ys = []
path_ratios = []
for trial in range(40):
    env.reset()
    level = int(terrain.terrain_levels[DOOR_ENV])
    ttype = int(terrain.terrain_types[DOOR_ENV])
    origin_x = float(terrain.terrain_origins[level, ttype, 0])
    origin_y = float(terrain.terrain_origins[level, ttype, 1])
    spawn_x = float(cmd.spawn_position_world[DOOR_ENV, 0]) - origin_x
    spawn_y = float(cmd.spawn_position_world[DOOR_ENV, 1]) - origin_y
    goal_x = float(cmd.goal_position_world[DOOR_ENV, 0]) - origin_x
    goal_y = float(cmd.goal_position_world[DOOR_ENV, 1]) - origin_y
    crosses = (spawn_x > 0.0) != (goal_x > 0.0)
    crossings += int(crosses)
    # The View tile's door sits at the tile centre; classify the layout from the lateral offsets
    # (on-axis is within ~0.1 m of the centre, an offset is at least 3 m).
    spawn_off = abs(spawn_y) > 0.5
    goal_off = abs(goal_y) > 0.5
    if spawn_off and goal_off:
        layout = "Z"
    elif spawn_off:
        layout = "turn-before"
    elif goal_off:
        layout = "turn-after"
    else:
        layout = "straight"
    layouts[layout] += 1
    # The planned path must cross the wall plane through the opening, not elsewhere: interpolate
    # y at x = 0 on the dense path and compare with the 1.1 m opening (|y| <= 0.55).
    path = pm.paths_dense_w[DOOR_ENV, :, :2].detach().cpu().clone()
    path[:, 0] -= origin_x
    path[:, 1] -= origin_y
    gate_y = None
    for i in range(1, path.shape[0]):
        x0, x1 = float(path[i - 1, 0]), float(path[i, 0])
        if (x0 > 0.0) != (x1 > 0.0) and abs(x1 - x0) > 1e-6:
            t = x0 / (x0 - x1)
            gate_y = float(path[i - 1, 1] + t * (path[i, 1] - path[i - 1, 1]))
            break
    if gate_y is not None:
        gate_ys.append(abs(gate_y))
    straight = ((goal_x - spawn_x) ** 2 + (goal_y - spawn_y) ** 2) ** 0.5
    path_len = float(pm.cum_dense[DOOR_ENV, -1])
    path_ratios.append(path_len / max(straight, 1e-6))
    print(
        f"[door] trial {trial}: spawn=({spawn_x:+.2f},{spawn_y:+.2f}) "
        f"goal=({goal_x:+.2f},{goal_y:+.2f}) -> {'crosses' if crosses else 'SAME SIDE'} / {layout}"
        f" | gate_y={gate_y if gate_y is None else f'{gate_y:+.2f}'}"
        f" | path {path_len:.1f} m vs {straight:.1f} m straight"
        f"{' | ASTAR FAILED' if bool(pm.a_star_failed[DOOR_ENV]) else ''}",
        flush=True,
    )

print(f"[door] crossings {crossings}/40 (expected 40 with door_cross_prob=1.0)", flush=True)
print(f"[door] layouts {dict(layouts)}", flush=True)
if gate_ys:
    print(
        f"[door] path crosses the wall plane on {len(gate_ys)}/40 paths, "
        f"max |y| at the crossing {max(gate_ys):.2f} m (opening half-width 0.55 m)",
        flush=True,
    )
if path_ratios:
    print(
        f"[door] planned length / straight line: min {min(path_ratios):.2f}, "
        f"mean {sum(path_ratios) / len(path_ratios):.2f}, max {max(path_ratios):.2f}",
        flush=True,
    )

env.close()
app.close()
