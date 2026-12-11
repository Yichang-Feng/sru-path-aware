# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Configuration for maze height field terrains."""

from dataclasses import MISSING
from typing import Any, Optional

import numpy as np
import torch

from isaaclab.utils import configclass
from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg

from . import hf_terrains_maze


@configclass
class HfMazeTerrainCfg(HfTerrainBaseCfg):
    """Configuration for a maze height field terrain.

    This terrain generates a procedural maze with configurable wall structures,
    obstacles, and optional stairs. The maze can be used for navigation tasks
    with various difficulty levels.

    Height Field Data (set during terrain generation):
        - height_field_visual: Heights for Z-lookup (num_terrains, W, H)
        - height_field_valid_mask: Valid goal positions with safety padding
        - height_field_platform_mask: Platform positions for curriculum
        - height_field_spawn_mask: Valid spawn positions with larger padding
    """

    function = hf_terrains_maze.maze_terrain

    # =========================================================================
    # Height Field Storage (populated during terrain generation)
    # =========================================================================

    height_field_visual: torch.Tensor = None
    """Height field for Z-lookup (actual terrain heights)."""

    height_field_plan: torch.Tensor = None
    """Clean height field used only by PRM/A*, excluding unseen blocker cells."""

    height_field_unmapped_blocker_mask: torch.Tensor = None
    """Cells occupied by unseen blockers that exist in physics/depth but not in H_plan."""

    height_field_blocker_eligible: torch.Tensor = None
    """Per-tile scalar: this sub-terrain may host unseen blockers."""

    height_field_valid_mask: torch.Tensor = None
    """Boolean mask of valid goal positions (padded with GOAL_PADDING)."""

    height_field_platform_mask: torch.Tensor = None
    """Boolean mask of platform positions for curriculum learning."""

    height_field_stair_mask: torch.Tensor = None
    """Boolean mask of walkable stair treads (side walls excluded).

    Consumed by the contact termination: scraping the belly on a step edge is unavoidable for the
    current locomotion, so the base is exempted there; hip/thigh contacts (the bodies that actually
    reach the 1.35 m stairwell walls) still terminate.
    """

    height_field_spawn_mask: torch.Tensor = None
    """Boolean mask of valid spawn positions (larger padding for robot body)."""

    height_field_obstacle_mask: torch.Tensor = None
    """Boolean mask of obstacle cells, snapshotted before any safety padding.

    The planner's free space must be built from this, not from a height range: obstacle heights
    are 0.75-2.25 m and the walkable height band is 0-1.025 m, so a third of the pillars are
    indistinguishable from a stair tread by height alone (v1.5).
    """

    height_field_focus_mask: torch.Tensor = None
    """Boolean mask of goal regions that force a specific behaviour to reach.

    Today that is the stair platform: a goal sampled there can only be reached by climbing the
    staircase. The goal sampler draws from it for a configured share of episodes (v1.5-F).
    """

    # =========================================================================
    # Maze Generation Parameters
    # =========================================================================

    maze: bool = True
    """Flag indicating this is a maze terrain."""

    open_probability: float = None
    """Probability of a cell being open in the maze."""

    grid_size: tuple[int, int] = (15, 15)
    """Size of the maze grid (number of cells in width and height)."""

    cell_size: float = 2.0
    """Size of each cell in the maze grid (in meters)."""

    wall_height: float = 1.5
    """Height of the walls (in meters). Defaults to 1.5."""

    # =========================================================================
    # Terrain Features
    # =========================================================================

    add_goal: Any = MISSING
    """Enable goal sampling data generation."""

    add_noise_to_flat: Any = MISSING
    """Add noise to flat areas of the maze."""

    randomize_wall: Any = MISSING
    """Use randomized obstacle shapes instead of full walls."""

    random_wall_ratio: float = 0.5
    """Mix ratio between randomized and standard walls. Defaults to 0.5."""

    non_maze_terrain: bool = False
    """Use non-maze terrain with random obstacles. Defaults to False."""

    stairs: bool = False
    """Add stairs to empty map. Defaults to False."""

    add_stairs_to_maze: bool = False
    """Add stairs to the maze. Defaults to False."""

    stair_num_steps: int = 5
    """Number of steps per staircase cell (v1.6: the unified Go2W task uses 10)."""

    stair_cell_pixels: int = 20
    """Pixel length of one staircase cell in the height field (2.0 m at horizontal_scale 0.1).

    Must be divisible by `stair_num_steps`. Ten steps over 30 px is a 0.3 m tread - the measured
    deployment tread - and a 1.5-2.5 m rise over a 3.0 m run.
    """

    stair_step_height_min: float = 0.2
    """Lower bound of the per-tile step height in metres (default keeps the historical 0.2 m).

    The v1.6 task uses 0.15 m; 80% of tiles draw from [min, 0.20] and 20% from [0.20, max].
    """

    stair_step_height_max: float = 0.2
    """Upper bound of the per-tile step height in metres (v1.6 uses 0.25 m)."""

    stair_side_walls: bool = False
    """Add walls along both sides of every staircase (the deployment stairwell has them).

    The walls use `wall_height` (or the platform top if higher) and are marked invalid so the
    planner treats them as obstacles.
    """

    stair_width_m: float = 0.0
    """Clear width between the side walls in metres (0 = the full stair cell width).

    The deployment long staircase is 1.30-1.40 m wide; the v1.6 task uses 1.35 m. The walls fill
    the remaining side strips of the 3.0 m stair cell.
    """

    center_clear_half_cells: int = 1
    """Half-width, in maze cells, of the flat spawn patch cleared at the tile centre.

    The default 1 gives the historical 3x3-cell (6x6 m) patch. Long staircases occupy most of the
    15-cell grid, so the v1.6 task sets 0 (1 cell) and places the staircase away from the centre.
    """

    dynamic_obstacles: bool = False
    """Enable pit/trough obstacles. Defaults to False."""

    doors: bool = False
    """Generate a narrow-door tile: a full-width wall with one door opening (v1.6).

    The deployment doorway is 1.00-1.10 m. The current PRM cannot thread 1.0-1.2 m doors by pure
    random node sampling (docs/archive/2026-12-07/v1p5_obstacle_plan.md section 0.5), so the generator also
    stores the two door-centerline node positions in `height_field_door_points`; the PRM adds them
    and connects them through the opening.
    """

    door_width_m: float = 1.1
    """Clear door opening in metres (v1.6: 1.00-1.10 m is enough)."""

    door_wall_thickness_m: float = 0.2
    """Thickness of the door wall in metres."""

    height_field_door_points: torch.Tensor = None
    """Door-centerline node positions, `[num_doors, 4]` (x, y, 0, 0) in height-map cells.

    Stored by the door generator and collected by `terrains/patches.py`; the PRM inserts these
    nodes so a 1.1 m opening is reachable without changing the global node density.
    """

    # =========================================================================
    # Unmapped blockers (planning/world mismatch, Phase 2)
    # =========================================================================

    unmapped_blocker_probability: float = 0.0
    """Probability of adding at least one unseen blocker on eligible flat tiles."""

    unmapped_blocker_count_min: int = 1
    unmapped_blocker_count_max: int = 3
    """Maximum/minimum number of blockers attempted per eligible tile."""

    unmapped_blocker_width_m: tuple[float, float] = (0.4, 0.8)
    unmapped_blocker_length_m: tuple[float, float] = (0.4, 0.8)
    unmapped_blocker_height_m: tuple[float, float] = (0.6, 1.0)
    """Rectangular blocker dimensions; defaults model a person/small box."""

    unmapped_blocker_center_exclusion_m: float = 2.5
    """Keep blockers this far from the tile centre, the nominal spawn patch."""

    unmapped_blocker_side_clearance_m: float = 1.2
    """Require at least this much continuous free space on one side of a blocker."""

    # =========================================================================
    # Random Number Generator
    # =========================================================================

    rng: Optional[np.random.Generator] = None
    """Random number generator for reproducible terrain generation.

    Set by the terrain generator (patches.py) before calling the terrain function.
    If None, will create a new unseeded generator (non-reproducible).
    """


