#!/usr/bin/env python3
"""Probe A for the v1.4 obstacle plan: how wide are the corridors this terrain actually makes?

`docs/archive/v1p4_static_obstacles_plan.md` §6.2.2 assumes an obstacle can be placed in a
"medium-width corridor" with `W >= w_obs + 1.15 m` and `W in [1.5, 3.0]`. The maze is configured with
`cell_size = 2.0 m`, but nothing in the repo has measured the resulting free-space width
distribution, and `randomize_wall` / stairs / pits can narrow it.

This script generates the real maze height fields (the same `maze_terrain` the training env calls),
takes the distance transform of the free mask, and reports the corridor net width `W = 2 * D`:
the distribution, how much of it is usable, and the largest obstacle that fits at each cell.

No Isaac: `isaaclab_nav_task/__init__.py` applies terrain patches that import `pxr`, so the packages
are pre-registered as namespace stubs and `height_field_to_mesh` is replaced with the identity
decorator (we call the terrain function directly, not through its decorator).

Usage:
    python sru-navigation-sim/scripts/probe_v1p4_corridor_width.py [--tiles 20] [--seed 0]
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import types

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "isaaclab_nav_task")

# --- import the terrain module without booting Isaac Sim -------------------------------------------
for name, rel in [("isaaclab_nav_task", ""), ("isaaclab_nav_task.terrains", "terrains")]:
    module = types.ModuleType(name)
    module.__path__ = [os.path.join(PKG, rel)]
    sys.modules[name] = module

for name in ("isaaclab", "isaaclab.terrains", "isaaclab.terrains.height_field"):
    module = types.ModuleType(name)
    module.__path__ = []
    sys.modules[name] = module

_hf_utils = types.ModuleType("isaaclab.terrains.height_field.utils")
_hf_utils.height_field_to_mesh = lambda func: func  # call the undecorated terrain function
sys.modules["isaaclab.terrains.height_field.utils"] = _hf_utils
sys.path.insert(0, ROOT)

_maze = importlib.import_module("isaaclab_nav_task.terrains.hf_terrains_maze")

H_SCALE = 0.1
V_SCALE = 0.005
INNER_M = 29.9  # what the mesh wrapper hands the terrain function (30 m tile minus a 1-cell border)
FREE_TOP = 205  # PLATFORM_MAX, height units
# Placement contract from the plan (§6.2.2)
MIN_CLEARANCE_M = 1.15  # residual width needed beside an obstacle
MAX_OBSTACLE_M = 1.4  # w/2 must stay inside the 0.8 m payment gate
CORRIDOR_RANGE_M = (1.5, 3.0)

SUB_TERRAINS = {
    "maze": dict(
        open_probability=0.9, randomize_wall=True, random_wall_ratio=0.5,
        non_maze_terrain=False, stairs=False, add_stairs_to_maze=True, dynamic_obstacles=False,
    ),
    "non_maze": dict(
        open_probability=0.9, randomize_wall=True, random_wall_ratio=1.0,
        non_maze_terrain=True, stairs=False, add_stairs_to_maze=False, dynamic_obstacles=False,
    ),
    "stairs": dict(
        open_probability=0.9, randomize_wall=False, random_wall_ratio=1.0,
        non_maze_terrain=False, stairs=True, add_stairs_to_maze=False, dynamic_obstacles=False,
    ),
    "pits": dict(
        open_probability=0.9, randomize_wall=True, random_wall_ratio=1.0,
        non_maze_terrain=True, stairs=False, add_stairs_to_maze=False, dynamic_obstacles=True,
    ),
}


def make_cfg(kind: str, seed: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        size=(INNER_M, INNER_M),
        horizontal_scale=H_SCALE,
        vertical_scale=V_SCALE,
        border_width=0.0,
        cell_size=2.0,
        grid_size=(15, 15),
        wall_height=1.5,
        add_goal=True,
        add_noise_to_flat=False,
        maze=True,
        rng=np.random.default_rng(seed),
        height_field_visual=None,
        height_field_valid_mask=None,
        height_field_platform_mask=None,
        height_field_spawn_mask=None,
        **SUB_TERRAINS[kind],
    )


def generate(kind: str, seed: int, difficulty: float) -> np.ndarray:
    cfg = make_cfg(kind, seed)
    _maze.maze_terrain(difficulty, cfg)
    heights = cfg.height_field_visual
    return heights.squeeze(0).numpy() if hasattr(heights, "squeeze") else np.asarray(heights)


def width_map(heights: np.ndarray, ridge_window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Corridor width measured **on the centreline**.

    `2 * D` at an arbitrary free cell is only the local distance to the nearer wall - near a wall it
    reads ~0 even in a wide corridor. The corridor's net width is `2 * D` at the ridge (a local
    maximum of the distance transform), so placement decisions must be made there, and the obstacle
    is then offset from the ridge toward one side.
    """
    free = (heights >= 0) & (heights <= FREE_TOP)
    d_cells = distance_transform_edt(free)
    ridge = free & (d_cells == maximum_filter(d_cells, size=ridge_window, mode="nearest"))
    return 2.0 * d_cells * H_SCALE, ridge


def usable_obstacle(width_m: float) -> float:
    """Largest obstacle the placement contract allows at a cell of this net width."""
    if not (CORRIDOR_RANGE_M[0] <= width_m <= CORRIDOR_RANGE_M[1]):
        return 0.0
    return max(0.0, min(width_m - MIN_CLEARANCE_M, MAX_OBSTACLE_M))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles", type=int, default=20, help="tiles per sub-terrain type")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print(f"inner tile {INNER_M} m -> {int(INNER_M / H_SCALE)} cells; "
          f"contract: W in {CORRIDOR_RANGE_M}, residual >= {MIN_CLEARANCE_M} m, w <= {MAX_OBSTACLE_M} m")
    print()

    all_widths: list[np.ndarray] = []
    per_tile_best: dict[str, list[float]] = {}

    for kind in ("maze", "non_maze", "stairs", "pits"):
        widths, best = [], []
        for i in range(args.tiles):
            difficulty = float(np.random.default_rng(args.seed + i).uniform(0.5, 1.0))
            try:
                heights = generate(kind, args.seed + i, difficulty)
            except Exception as exc:  # noqa: BLE001
                print(f"  {kind}: generation failed ({exc})")
                break
            w, ridge = width_map(heights)
            widths.append(w[ridge])
            best.append(max((usable_obstacle(v) for v in w[ridge]), default=0.0))
        if not widths:
            continue
        flat = np.concatenate(widths)
        per_tile_best[kind] = best
        all_widths.append(flat)

        too_narrow = float(np.mean(flat < CORRIDOR_RANGE_M[0]))
        corridor = float(np.mean((flat >= CORRIDOR_RANGE_M[0]) & (flat <= CORRIDOR_RANGE_M[1])))
        open_field = float(np.mean(flat > CORRIDOR_RANGE_M[1]))
        print(f"{kind:9s} tiles={len(widths):3d}  centreline cells={flat.size:6d}")
        print(f"  W quantiles (m): p10 {np.percentile(flat, 10):.2f}  p50 {np.percentile(flat, 50):.2f}  "
              f"p90 {np.percentile(flat, 90):.2f}  max {flat.max():.2f}")
        print(f"  < 1.5 m: {too_narrow:5.1%}   1.5-3.0 m: {corridor:5.1%}   > 3.0 m: {open_field:5.1%}")
        print(f"  best obstacle per tile: min {min(best):.2f}  median {np.median(best):.2f}  "
              f"max {max(best):.2f}  |  tiles with w >= 0.3: {np.mean(np.array(best) >= 0.3):.0%}"
              f"  >= 0.5: {np.mean(np.array(best) >= 0.5):.0%}")
        print()

    flat = np.concatenate(all_widths)
    print("=== all tiles, centreline cells only (maze + non_maze are the legal targets) ===")
    print(f"  centreline cells: {flat.size}")
    print(f"  W in [1.5, 3.0] : {np.mean((flat >= 1.5) & (flat <= 3.0)):.1%}")
    for w in (0.3, 0.5, 0.8, 1.0):
        ok = np.mean([usable_obstacle(v) >= w for v in flat])
        print(f"  cells allowing w={w:.1f} m obstacle: {ok:.1%}")
    print()
    print("=== per tile, share of tiles that can host an obstacle of each width ===")
    for kind in ("maze", "non_maze"):
        best = np.array(per_tile_best.get(kind, []))
        if best.size == 0:
            continue
        row = "  ".join(f"w>={w}: {np.mean(best >= w):.0%}" for w in (0.3, 0.5, 0.8))
        print(f"  {kind:9s} {row}")


if __name__ == "__main__":
    main()
