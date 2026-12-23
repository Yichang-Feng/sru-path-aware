#!/usr/bin/env python3
"""Quick diagnostic: PRM roadmap connectivity vs grid clearance per terrain tile."""
from __future__ import annotations

import argparse
import os
from collections import Counter, deque

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Nav-PPO-Go2W-PathAware-V1p6-Play-v0")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--terrain_seed", type=int, default=7)
parser.add_argument("--threshold", type=float, default=0.36)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = False

for _k, _v in {
    "GO2W_ACTOR_LOCAL_ONLY": "1",
    "GO2W_WORLD_PATH": "1",
    "GO2W_BLOCKER_MODE": "episode_prop",
    "GO2W_BLOCKER_PROB_START": "0",
    "GO2W_BLOCKER_PROB_END": "0",
    "GO2W_BLOCKER_CURRICULUM_ITERS": "1",
    "GO2W_DETOUR_REWARD": "1",
    "GO2W_ASTAR_MODE": "grid_fallback",
}.items():
    os.environ.setdefault(_k, _v)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import label  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import isaaclab_nav_task  # noqa: E402,F401


def classify_tile(terrain, tid):
    door = getattr(terrain, "_height_field_door_points", None)
    if door is not None and float(door[tid, 0, 0]) >= 0:
        return "doors"
    plat = getattr(terrain, "_height_field_platform_mask", None)
    if plat is not None and float(plat[tid].float().mean()) >= 0.01:
        return "stairs"
    h = terrain._height_field_visual[tid].cpu().numpy()
    if float((h < 0).mean()) >= 0.01:
        return "pits"
    if float((h > 10).mean()) >= 0.12:
        return "maze"
    return "non_maze"


def prm_components(prm):
    nodes = prm.free_nodes
    node_set = set(int(i) for i in nodes)
    seen = set()
    sizes = []
    for start in node_set:
        if start in seen:
            continue
        q = deque([start])
        seen.add(start)
        size = 0
        while q:
            cur = q.popleft()
            size += 1
            for nb in prm.roadmap.get(cur, []):
                nb = int(nb)
                if nb in node_set and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        sizes.append(size)
    sizes.sort(reverse=True)
    return len(sizes), (sizes[0] / max(sum(sizes), 1) if sizes else 0.0), sizes[:5]


def main():
    spec = gym.spec(args_cli.task)
    env_cfg = spec.kwargs.get("env_cfg_entry_point")()
    env_cfg.scene.num_envs = args_cli.num_envs
    gen = env_cfg.scene.terrain.terrain_generator
    gen.seed = args_cli.terrain_seed
    np.random.seed(args_cli.terrain_seed)
    torch.manual_seed(args_cli.terrain_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args_cli.terrain_seed)
    for term_cfg in env_cfg.commands.__dict__.values():
        if getattr(term_cfg, "debug_vis", False):
            term_cfg.debug_vis = False
    env = gym.make(args_cli.task, cfg=env_cfg)
    uw = env.unwrapped
    cmd = uw.command_manager.get_term("robot_goal")
    cmd._initialize_position_sampling()
    terrain = uw.scene.terrain
    th = float(args_cli.threshold)
    print(f"[probe] threshold={th} tiles={len(uw.prm_manager.prms)}", flush=True)
    rows = []
    for tid, prm in enumerate(uw.prm_manager.prms):
        label_name = classify_tile(terrain, tid)
        free = prm._world_free_np
        clear = prm._world_clearance_np
        allowed = free & (clear >= th)
        lab, ncomp = label(allowed, structure=np.ones((3, 3), dtype=bool))
        counts = np.bincount(lab.ravel())[1:]
        grid_largest = float(counts.max() / max(counts.sum(), 1)) if counts.size else 0.0
        n_comp, prm_largest, top = prm_components(prm)
        rows.append((label_name, tid, len(prm.free_nodes), n_comp, prm_largest, grid_largest, int(counts.max()) if counts.size else 0))
    rows.sort(key=lambda x: (x[4], x[2]))
    print("terrain  tile  free_nodes  prm_comps  prm_largest_frac  grid_largest_frac  grid_largest_cells")
    for r in rows[:30]:
        print(f"{r[0]:8s} {r[1]:4d} {r[2]:10d} {r[3]:10d} {r[4]:17.3f} {r[5]:17.3f} {r[6]:18d}", flush=True)
    summary = {}
    for r in rows:
        summary.setdefault(r[0], []).append(r)
    print("\nby terrain: min/median prm_largest_frac, tiles with largest<0.5, grid_largest<0.5")
    for k, v in sorted(summary.items()):
        pr = [x[4] for x in v]
        gr = [x[5] for x in v]
        print(
            k, len(v), f"prm_min={min(pr):.2f} prm_med={float(np.median(pr)):.2f} "
            f"prm<0.5={sum(x<0.5 for x in pr)} grid_min={min(gr):.2f} grid<0.5={sum(x<0.5 for x in gr)}",
            flush=True,
        )
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
