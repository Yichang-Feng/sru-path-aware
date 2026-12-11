# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Maze terrain generation for navigation tasks.

This module generates terrain height fields with explicit valid position masks.
The key simplification is that terrain generation directly outputs:
- `heights`: Actual terrain heights for rendering/physics
- `valid_mask`: Boolean mask of valid goal/spawn positions

This eliminates the need for complex height-based classification in goal sampling.

The terrain data is stored on the config during generation, then picked up by
the patches system and stored on TerrainImporter for access via:
- self.env.scene.terrain._height_field_visual
- self.env.scene.terrain._height_field_valid_mask
- self.env.scene.terrain._height_field_platform_mask
"""

from __future__ import annotations

from collections import deque

import numpy as np
from dataclasses import dataclass, field
from scipy.ndimage import binary_dilation, distance_transform_edt, rotate, shift
from typing import TYPE_CHECKING, Tuple

import torch

from isaaclab.terrains.height_field.utils import height_field_to_mesh

from .terrain_constants import HEIGHTS, PADDING, STAIRS, OBSTACLES, ObstacleType

if TYPE_CHECKING:
    from . import hf_terrains_maze_cfg


# =============================================================================
# Terrain Data Container
# =============================================================================

@dataclass
class TerrainData:
    """Container for terrain height field and valid position mask.

    Attributes:
        heights: Height field for rendering/physics (actual terrain heights).
        valid_mask: Boolean mask where True = valid for goals/spawns.
        platform_mask: Boolean mask where True = elevated platform (for curriculum).
        stair_mask: Boolean mask where True = walkable stair tread (between the side walls).
    """
    heights: np.ndarray
    plan_heights: np.ndarray
    valid_mask: np.ndarray
    platform_mask: np.ndarray = field(default_factory=lambda: np.array([]))
    stair_mask: np.ndarray = field(default_factory=lambda: np.array([]))
    unmapped_blocker_mask: np.ndarray = field(default_factory=lambda: np.array([]))

    @classmethod
    def create(cls, width: int, height: int) -> "TerrainData":
        """Create empty terrain data with ground-level heights."""
        heights = np.zeros((width, height), dtype=np.int16)
        return cls(
            heights=heights,
            plan_heights=heights.copy(),
            valid_mask=np.ones((width, height), dtype=bool),  # Start all valid
            platform_mask=np.zeros((width, height), dtype=bool),
            stair_mask=np.zeros((width, height), dtype=bool),
            unmapped_blocker_mask=np.zeros((width, height), dtype=bool),
        )

    def set_obstacle(
        self,
        x_start: int, x_end: int,
        y_start: int, y_end: int,
        height_value: int
    ):
        """Set a region as an obstacle (invalid for goals)."""
        self.heights[x_start:x_end, y_start:y_end] = height_value
        self.valid_mask[x_start:x_end, y_start:y_end] = False

    def set_platform(
        self,
        x_start: int, x_end: int,
        y_start: int, y_end: int,
        height_value: int
    ):
        """Set a region as a platform (valid for goals, elevated)."""
        self.heights[x_start:x_end, y_start:y_end] = height_value
        self.valid_mask[x_start:x_end, y_start:y_end] = True
        self.platform_mask[x_start:x_end, y_start:y_end] = True

    def set_ground(self, x_start: int, x_end: int, y_start: int, y_end: int):
        """Set a region as flat ground (valid for goals)."""
        self.heights[x_start:x_end, y_start:y_end] = HEIGHTS.GROUND
        self.valid_mask[x_start:x_end, y_start:y_end] = True
        self.platform_mask[x_start:x_end, y_start:y_end] = False

    def apply_padding(self, padding_cells: int):
        """Dilate invalid regions by padding cells for safety margin."""
        obstacles = ~self.valid_mask
        kernel = np.ones((2 * padding_cells + 1, 2 * padding_cells + 1), dtype=bool)
        dilated = binary_dilation(obstacles, structure=kernel)
        self.valid_mask = ~dilated

    def create_spawn_mask(self, spawn_padding_cells: int) -> np.ndarray:
        """Create a mask for spawn positions with larger padding than goals."""
        extra_padding = spawn_padding_cells - PADDING.GOAL_PADDING
        if extra_padding > 0:
            obstacles = ~self.valid_mask
            kernel = np.ones((2 * extra_padding + 1, 2 * extra_padding + 1), dtype=bool)
            dilated = binary_dilation(obstacles, structure=kernel)
            return ~dilated
        return self.valid_mask.copy()

    def exclude_borders(self, border_cells: int = 2):
        """Mark terrain borders as invalid."""
        self.valid_mask[:border_cells, :] = False
        self.valid_mask[-border_cells:, :] = False
        self.valid_mask[:, :border_cells] = False
        self.valid_mask[:, -border_cells:] = False

    def apply_height_transition_padding(self, height_threshold: int, padding_cells: int):
        """Mark cells near height transitions as invalid."""
        grad_x = np.abs(np.diff(self.heights, axis=0, prepend=self.heights[:1, :]))
        grad_y = np.abs(np.diff(self.heights, axis=1, prepend=self.heights[:, :1]))
        grad_x_back = np.abs(np.diff(self.heights, axis=0, append=self.heights[-1:, :]))
        grad_y_back = np.abs(np.diff(self.heights, axis=1, append=self.heights[:, -1:]))

        max_grad = np.maximum.reduce([grad_x, grad_y, grad_x_back, grad_y_back])
        transition_mask = (max_grad >= height_threshold).astype(bool)

        if padding_cells > 0:
            kernel = np.ones((2 * padding_cells + 1, 2 * padding_cells + 1), dtype=bool)
            transition_mask = binary_dilation(transition_mask, structure=kernel).astype(bool)

        self.valid_mask = self.valid_mask & ~transition_mask


def get_cell_bounds(
    cell_x: int, cell_y: int, cell_pixels: int, max_x: int, max_y: int
) -> Tuple[int, int, int, int]:
    """Get pixel bounds for a maze cell with clamping.

    Returns:
        Tuple of (x_start, x_end, y_start, y_end).
    """
    return (
        max(0, cell_x * cell_pixels),
        min(max_x, (cell_x + 1) * cell_pixels),
        max(0, cell_y * cell_pixels),
        min(max_y, (cell_y + 1) * cell_pixels),
    )


# =============================================================================
# Maze Generation
# =============================================================================

def generate_maze(
    rng: np.random.Generator,
    width: int,
    height: int,
    open_prob: float
) -> np.ndarray:
    """Generate maze using DFS with random openings.

    Args:
        rng: Random number generator for reproducibility.
        width: Maze width in cells.
        height: Maze height in cells.
        open_prob: Probability of random wall removal.

    Returns:
        2D array where 1=wall, 0=path.
    """
    maze = np.ones((width, height), dtype=np.uint8)
    stack = [(0, 0)]
    maze[0, 0] = 0

    while stack:
        x, y = stack[-1]
        neighbors = []
        for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and maze[nx, ny] == 1:
                neighbors.append((nx, ny))

        if neighbors:
            idx = rng.integers(len(neighbors))
            nx, ny = neighbors[idx]
            maze[(x + nx) // 2, (y + ny) // 2] = 0
            maze[nx, ny] = 0
            stack.append((nx, ny))
        else:
            stack.pop()

    # Random openings
    maze[rng.random((width, height)) < open_prob] = 0
    return maze


def clear_center(maze: np.ndarray, terrain: TerrainData, cell_pixels: int, half_cells: int = 1):
    """Clear the center area for spawning.

    `half_cells=1` is the historical 3x3-cell (6x6 m) patch. Long staircases occupy most of the
    15-cell grid, so the v1.6 task uses `half_cells=0` (one cell at the tile centre) and places
    the staircase away from it.
    """
    cx, cy = maze.shape[0] // 2, maze.shape[1] // 2
    half = max(0, int(half_cells))

    for dx in range(-half, half + 1):
        for dy in range(-half, half + 1):
            if abs(dx) + abs(dy) <= half:  # plus shape
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < maze.shape[0] and 0 <= ny < maze.shape[1]:
                    maze[nx, ny] = 0

    x_start = (cx - half) * cell_pixels
    x_end = (cx + half + 1) * cell_pixels
    y_start = (cy - half) * cell_pixels
    y_end = (cy + half + 1) * cell_pixels
    terrain.set_ground(x_start, x_end, y_start, y_end)


# =============================================================================
# Obstacle Generators
# =============================================================================

def make_pillar(
    _rng: np.random.Generator,
    size: int,
    wall_height: int,
    scale: float,
    is_pit: bool,
    thickness: int
) -> np.ndarray:
    """Generate a centered pillar obstacle."""
    grid = np.zeros((size, size), dtype=np.int16)
    h = int(wall_height * scale) * (-1 if is_pit else 1)
    grid[thickness:size-thickness, thickness:size-thickness] = h
    return grid


def make_bar(
    rng: np.random.Generator,
    size: int,
    wall_height: int,
    scale: float,
    is_pit: bool,
    thickness: int
) -> np.ndarray:
    """Generate a rotated bar obstacle."""
    grid = np.zeros((size, size), dtype=np.int16)
    center = size // 2
    h = int(wall_height * scale)
    grid[center - thickness//2:center + thickness//2, :] = h

    angle = rng.uniform(-180, 180)
    grid = rotate(grid, angle, reshape=False, order=1).astype(np.int16)

    if is_pit:
        grid = -grid
    return grid


def make_cross(
    rng: np.random.Generator,
    size: int,
    wall_height: int,
    scale: float,
    is_pit: bool,
    thickness: int
) -> np.ndarray:
    """Generate a cross-shaped obstacle."""
    grid = np.zeros((size, size), dtype=np.int16)
    center = size // 2
    h = int(wall_height * scale)
    grid[center - thickness//2:center + thickness//2, :] = h
    grid[:, center - thickness//2:center + thickness//2] = h

    angle = rng.uniform(-180, 180)
    grid = rotate(grid, angle, reshape=False, order=1).astype(np.int16)

    if is_pit:
        grid = -grid
    return grid


def make_shifted_block(
    rng: np.random.Generator,
    size: int,
    wall_height: int,
    scale: float,
    is_pit: bool,
    thickness: int
) -> np.ndarray:
    """Generate a randomly shifted block."""
    grid = np.zeros((size, size), dtype=np.int16)
    h = int(wall_height * scale)
    grid[thickness:size-thickness, thickness:size-thickness] = h

    room = size // 2 - thickness
    shift_amt = (
        rng.integers(-room, room + 1),
        rng.integers(-room, room + 1)
    )
    grid = shift(grid, shift=shift_amt, cval=0).astype(np.int16)

    if is_pit:
        grid = -grid
    return grid


# Obstacle generator lookup table
_OBSTACLE_GENERATORS = {
    ObstacleType.PILLAR: make_pillar,
    ObstacleType.BAR: make_bar,
    ObstacleType.CROSS: make_cross,
    ObstacleType.SHIFTED_BLOCK: make_shifted_block,
}


def make_random_obstacle(
    rng: np.random.Generator,
    size: int,
    wall_height: int,
    is_pit: bool | None = None,
    pillar_weight: float | None = None
) -> np.ndarray:
    """Generate a random obstacle type.

    Args:
        rng: Random number generator.
        size: Size of the obstacle grid in pixels.
        wall_height: Height of walls in terrain units.
        is_pit: Force pit (True) or wall (False). None = random.
        pillar_weight: Weight for pillars (0-1). None = uniform distribution.
    """
    scale = rng.uniform(OBSTACLES.SCALE_MIN, OBSTACLES.SCALE_MAX)
    if is_pit is None:
        is_pit = rng.random() < OBSTACLES.DEFAULT_PIT_PROB
    thickness = rng.integers(OBSTACLES.THICKNESS_MIN, OBSTACLES.THICKNESS_MAX)

    # Select obstacle type (with optional pillar weighting)
    if pillar_weight is not None and pillar_weight > 0:
        # Weighted selection: pillar_weight for pillars, rest split evenly
        other_weight = (1.0 - pillar_weight) / (ObstacleType.NUM_TYPES - 1)
        weights = [other_weight] * ObstacleType.NUM_TYPES
        weights[ObstacleType.PILLAR] = pillar_weight
        obstacle_type = rng.choice(ObstacleType.NUM_TYPES, p=weights)
    else:
        # Uniform selection
        obstacle_type = rng.integers(ObstacleType.NUM_TYPES)

    generator = _OBSTACLE_GENERATORS[obstacle_type]
    return generator(rng, size, wall_height, scale, is_pit, thickness)


# =============================================================================
# Stair/Platform Generator
# =============================================================================

class StairGenerator:
    """Generates stair structures with platforms."""

    LAYOUTS = [
        {"platforms": [(1, 0), (1, 1), (1, 2), (0, 1), (2, 1)],
         "stairs": [(0, 0, "n"), (2, 2, "s"), (0, 2, "s"), (2, 0, "w")]},
        {"platforms": [(0, 1), (1, 1), (2, 1)],
         "stairs": [(0, 0, "n"), (2, 2, "s"), (0, 2, "s"), (2, 0, "n")]},
        {"platforms": [(0, 1), (1, 1), (2, 1), (1, 0), (1, 2)],
         "stairs": [(0, 0, "n"), (2, 2, "s"), (0, 2, "s"), (2, 0, "n")]},
    ]

    def __init__(
        self,
        wall_height: float,
        vertical_scale: float,
        num_steps: int = STAIRS.NUM_STEPS,
        cell_pixels: int = STAIRS.SINGLE_CELL_PIXELS,
        step_height: float = STAIRS.STEP_HEIGHT_METERS,
        side_walls: bool = False,
        stair_width_m: float = 0.0,
        horizontal_scale: float = 0.1,
    ):
        self.wall_height = wall_height
        self.vertical_scale = vertical_scale
        self.horizontal_scale = float(horizontal_scale)
        self.num_steps = int(num_steps)
        self.cell_pixels = int(cell_pixels)
        self.step_height = float(step_height)
        self.side_walls = bool(side_walls)
        self.stair_width_m = float(stair_width_m)
        if self.num_steps <= 0 or self.cell_pixels % self.num_steps != 0:
            raise ValueError(
                f"stair_cell_pixels ({self.cell_pixels}) must be divisible by "
                f"stair_num_steps ({self.num_steps})"
            )
        self.step_res = self.cell_pixels // self.num_steps
        # Top of the staircase; the adjacent platform uses the same height. The old
        # `wall_height - 0.5 / vertical_scale` was 1.0 m, which equals 5 x 0.2 m; deriving it from
        # the step count keeps the platform aligned when the staircase is lengthened (v1.6).
        self.platform_height = int(round(self.num_steps * self.step_height / self.vertical_scale))
        self._make_stair_templates()
        if self.side_walls:
            self._make_wall_templates()

    def _make_stair_templates(self):
        """Create stair templates for each direction."""
        cell_px = self.cell_pixels
        step_res = self.step_res

        east = np.zeros((cell_px, cell_px), dtype=np.float32)
        for i in range(self.num_steps):
            h = self.step_height * (i + 1) / self.vertical_scale
            east[i * step_res:(i + 1) * step_res, :] = h

        self.templates = {
            "e": east,
            "n": rotate(east, 90),
            "w": rotate(east, 180),
            "s": rotate(east, 270),
        }

    def _make_wall_templates(self):
        """Two side walls along the run of each staircase (the deployment stairwell has them)."""
        cell_px = self.cell_pixels
        if self.stair_width_m > 0:
            width_px = max(1, int(round(self.stair_width_m / self.horizontal_scale)))
            self.wall_thickness = max(1, (cell_px - width_px) // 2)
        else:
            self.wall_thickness = max(1, cell_px // 15)
        thickness = self.wall_thickness
        east = np.zeros((cell_px, cell_px), dtype=bool)
        east[:, :thickness] = True
        east[:, -thickness:] = True
        self.wall_templates = {
            "e": east,
            "n": rotate(east, 90),
            "w": rotate(east, 180),
            "s": rotate(east, 270),
        }
        # Keep the walls at least as tall as the platform top, so the staircase sits in a well.
        self.wall_top = max(int(self.wall_height), int(self.platform_height))

    def generate(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate a 3x3 stair/platform structure.

        Args:
            rng: Random number generator.

        Returns:
            Tuple of (heights, valid_mask, platform_mask, stair_mask). `stair_mask` marks the
            walkable stair treads only (the side walls are excluded); it is the geometry the
            contact termination exempts the base from, because the locomotion cannot avoid
            scraping its belly on the step edges.
        """
        layout = self.LAYOUTS[rng.integers(len(self.LAYOUTS))]
        self.last_layout = layout
        cell_px = self.cell_pixels
        size = STAIRS.STAIR_GRID_SIZE * cell_px

        heights = np.zeros((size, size), dtype=np.float32)
        # v1.5: the stair **treads** are walkable, so they must not end up in the obstacle mask
        # (which is `~valid_mask` snapshotted before the safety padding). They used to start as
        # invalid, which only affected goal sampling; now it would also tell the planner that the
        # staircase is a wall and make every platform goal unreachable.
        valid_mask = np.ones((size, size), dtype=bool)
        platform_mask = np.zeros((size, size), dtype=bool)
        stair_mask = np.zeros((size, size), dtype=bool)

        for gx, gy in layout["platforms"]:
            xs, xe = gx * cell_px, (gx + 1) * cell_px
            ys, ye = gy * cell_px, (gy + 1) * cell_px
            heights[xs:xe, ys:ye] = self.platform_height
            valid_mask[xs:xe, ys:ye] = True
            platform_mask[xs:xe, ys:ye] = True

        for gx, gy, direction in layout["stairs"]:
            xs, xe = gx * cell_px, (gx + 1) * cell_px
            ys, ye = gy * cell_px, (gy + 1) * cell_px
            heights[xs:xe, ys:ye] = self.templates[direction]
            stair_mask[xs:xe, ys:ye] = True

        if self.side_walls:
            # Two walls along the lateral edges of each staircase run (deployment stairwell).
            for gx, gy, direction in layout["stairs"]:
                xs, xe = gx * cell_px, (gx + 1) * cell_px
                ys, ye = gy * cell_px, (gy + 1) * cell_px
                walls = self.wall_templates[direction]
                block = heights[xs:xe, ys:ye]
                block[walls] = self.wall_top
                valid = valid_mask[xs:xe, ys:ye]
                valid[walls] = False
                platform = platform_mask[xs:xe, ys:ye]
                platform[walls] = False
                treads = stair_mask[xs:xe, ys:ye]
                treads[walls] = False
                heights[xs:xe, ys:ye] = block
                valid_mask[xs:xe, ys:ye] = valid
                platform_mask[xs:xe, ys:ye] = platform
                stair_mask[xs:xe, ys:ye] = treads

        return heights, valid_mask, platform_mask, stair_mask


# =============================================================================
# Main Terrain Generation
# =============================================================================


def _sample_stair_step_height(rng: np.random.Generator, cfg) -> float:
    """Per-tile stair step height: 80% in [min, 0.20] m, 20% in [0.20, max] m.

    The deployment stairwell measured mostly 0.15-0.20 m steps with a 0.25 m maximum. The defaults
    (`min == max == 0.2`) reproduce the historical fixed 0.2 m step. When the whole range sits at or
    below 0.20 m (e.g. the Go2W v1.6 0.15-0.18 m setting) the split is skipped and the tile samples
    uniformly from [min, max], because the "steep" band would otherwise be an empty interval.
    """
    lo = float(cfg.stair_step_height_min)
    hi = float(cfg.stair_step_height_max)
    if hi <= lo:
        return lo
    if hi <= 0.20 or rng.random() < 0.8:
        return float(rng.uniform(lo, min(0.20, hi)))
    return float(rng.uniform(0.20, hi))

def _get_rng(cfg: "hf_terrains_maze_cfg.HfMazeTerrainCfg") -> np.random.Generator:
    """Get RNG from config or create a new one."""
    if cfg.rng is not None:
        return cfg.rng
    # Fallback: create unseeded RNG (non-reproducible)
    return np.random.default_rng()


def _add_doors(
    rng: np.random.Generator,
    terrain: TerrainData,
    cfg,
    wall_height: int,
    cell_pixels: int,
) -> np.ndarray:
    """One full-width wall with one narrow door opening through the tile centre.

    Returns the two door-centerline node positions (x, y, 0, 0) in height-map cells; the PRM
    inserts and pairs them so the opening is reachable.
    """
    rows, cols = terrain.heights.shape
    h_scale = cfg.horizontal_scale
    thickness = max(1, int(round(cfg.door_wall_thickness_m / h_scale)))
    door_px = max(3, int(round(cfg.door_width_m / h_scale)))

    x0 = rows // 2 - thickness // 2
    x1 = x0 + thickness
    y0 = cols // 2 - door_px // 2
    y1 = y0 + door_px

    # Wall across the full tile, then punch the opening back to ground.
    terrain.heights[x0:x1, :] = wall_height
    terrain.valid_mask[x0:x1, :] = False
    terrain.heights[x0:x1, y0:y1] = HEIGHTS.GROUND
    terrain.valid_mask[x0:x1, y0:y1] = True

    # Centerline nodes 0.5 m clear of each wall face (outside the PRM's 0.4 m padding).
    off = int(round(thickness / 2 + 0.5 / h_scale))
    xc = (x0 + x1) // 2
    yc = (y0 + y1) // 2
    return np.array(
        [[xc - off, yc, 0.0, 0.0], [xc + off, yc, 0.0, 0.0]], dtype=np.float32
    )


def _add_unmapped_blockers(
    rng: np.random.Generator,
    terrain: TerrainData,
    cfg: "hf_terrains_maze_cfg.HfMazeTerrainCfg",
) -> np.ndarray:
    """Write unseen static blockers into H_world while leaving H_plan clean.

    Only flat maze/non-maze tiles are eligible. Dedicated stairs, doors and pits keep zero blockers.
    A maze tile with an embedded staircase may receive blockers on other flat cells, but a blocker
    footprint is rejected whenever it overlaps `stair_mask`.
    """
    rows, cols = terrain.heights.shape
    blockers = np.zeros_like(terrain.valid_mask, dtype=bool)
    probability = float(getattr(cfg, "unmapped_blocker_probability", 0.0))
    excluded = (
        probability <= 0.0
        or bool(getattr(cfg, "stairs", False))
        or bool(getattr(cfg, "doors", False))
        or bool(getattr(cfg, "dynamic_obstacles", False))
    )
    if excluded or rng.random() >= probability:
        terrain.unmapped_blocker_mask = blockers
        return blockers

    h_scale = float(cfg.horizontal_scale)
    v_scale = float(cfg.vertical_scale)
    floor = (terrain.plan_heights == HEIGHTS.GROUND) & terrain.valid_mask
    candidates = np.argwhere(floor)
    if candidates.size == 0:
        terrain.unmapped_blocker_mask = blockers
        return blockers

    count_min = max(int(getattr(cfg, "unmapped_blocker_count_min", 1)), 1)
    count_max = max(int(getattr(cfg, "unmapped_blocker_count_max", count_min)), count_min)
    target_count = int(rng.integers(count_min, count_max + 1))
    center = np.array([rows / 2.0, cols / 2.0])
    center_radius = float(getattr(cfg, "unmapped_blocker_center_exclusion_m", 2.5)) / h_scale
    side_clearance_cells = int(
        np.ceil(float(getattr(cfg, "unmapped_blocker_side_clearance_m", 1.2)) / h_scale)
    )

    for _ in range(target_count):
        placed = False
        for _attempt in range(120):
            x, y = candidates[int(rng.integers(len(candidates)))]
            if np.linalg.norm(np.array([x, y], dtype=float) - center) < center_radius:
                continue

            width_m = rng.uniform(*tuple(getattr(cfg, "unmapped_blocker_width_m", (0.4, 0.8))))
            length_m = rng.uniform(*tuple(getattr(cfg, "unmapped_blocker_length_m", (0.4, 0.8))))
            width = max(1, int(round(width_m / h_scale)))
            length = max(1, int(round(length_m / h_scale)))
            x0 = int(x) - width // 2
            x1 = x0 + width
            y0 = int(y) - length // 2
            y1 = y0 + length
            if x0 <= 0 or y0 <= 0 or x1 >= rows - 1 or y1 >= cols - 1:
                continue
            region = np.s_[x0:x1, y0:y1]
            if not floor[region].all() or blockers[region].any():
                continue
            stair_mask = getattr(terrain, "stair_mask", None)
            if stair_mask is not None and stair_mask.size and stair_mask[region].any():
                continue

            # Keep one continuous side open for a 1-2 m detour.
            mid_x = min(max(int(x), x0), x1 - 1)
            left = 0
            yy = y0 - 1
            while yy >= 0 and floor[mid_x, yy] and not blockers[mid_x, yy]:
                left += 1
                yy -= 1
            right = 0
            yy = y1
            while yy < cols and floor[mid_x, yy] and not blockers[mid_x, yy]:
                right += 1
                yy += 1
            if max(left, right) < side_clearance_cells:
                continue

            height_m = rng.uniform(*tuple(getattr(cfg, "unmapped_blocker_height_m", (0.6, 1.0))))
            height_units = int(round(height_m / v_scale))
            terrain.heights[region] = height_units
            terrain.valid_mask[region] = False
            blockers[region] = True
            placed = True
            break
        if not placed and target_count == 1:
            break

    terrain.unmapped_blocker_mask = blockers
    return blockers


@height_field_to_mesh
def maze_terrain(difficulty: float, cfg: "hf_terrains_maze_cfg.HfMazeTerrainCfg") -> np.ndarray:
    """Generate maze terrain with obstacles and valid position mask.

    Args:
        difficulty: Terrain difficulty (0-1).
        cfg: Terrain configuration.

    Returns:
        Height field for mesh generation.
    """
    rng = _get_rng(cfg)

    # Setup dimensions
    cell_pixels = int(cfg.cell_size / cfg.horizontal_scale)
    wall_height = int(cfg.wall_height / cfg.vertical_scale)
    terrain_w = int(cfg.size[0] / cfg.horizontal_scale)
    terrain_h = int(cfg.size[1] / cfg.horizontal_scale)

    terrain = TerrainData.create(terrain_w, terrain_h)
    stair_gen = StairGenerator(
        wall_height,
        cfg.vertical_scale,
        cfg.stair_num_steps,
        cfg.stair_cell_pixels,
        _sample_stair_step_height(rng, cfg),
        cfg.stair_side_walls,
        cfg.stair_width_m,
        cfg.horizontal_scale,
    )

    door_points = None
    if getattr(cfg, "doors", False):
        door_points = _add_doors(rng, terrain, cfg, wall_height, cell_pixels)
    else:
        # Generate base pattern
        if cfg.non_maze_terrain:
            maze = np.zeros(cfg.grid_size, dtype=np.uint8)
            obstacle_prob = difficulty * OBSTACLES.NON_MAZE_DENSITY
            maze[rng.random(cfg.grid_size) < obstacle_prob] = 1
        else:
            maze = generate_maze(rng, cfg.grid_size[0], cfg.grid_size[1], 1 - difficulty)

        clear_center(maze, terrain, cell_pixels, cfg.center_clear_half_cells)

        # Generate terrain features based on type
        if cfg.dynamic_obstacles:
            _add_pits(rng, terrain, cfg, difficulty, wall_height, cell_pixels)
        elif cfg.stairs:
            _add_stairs(rng, terrain, cfg, difficulty, wall_height, cell_pixels, stair_gen)
        else:
            _add_walls(rng, maze, terrain, cfg, wall_height, cell_pixels)

        clear_center(maze, terrain, cell_pixels, cfg.center_clear_half_cells)

    # v1.8-rev13: a staircase must open into the tile. Open the stair exits (done at placement) and
    # connect any platform still isolated by the surrounding obstacles to the main free component.
    # Runs before the obstacle-mask snapshot so the planner sees the carved corridor as free.
    if cfg.stairs:
        _connect_stair_platforms(terrain, cfg)

    # v1.5-F: goal regions that force a behaviour to reach. Today that is the stair platform (the
    # path has to climb). v1.6 adds the narrow-door tile; its goal/spawn are sampled on opposite
    # sides by chance, and the PRM's stored door-centerline nodes make the 1.0-1.1 m opening
    # reachable (pure random sampling cannot thread it: docs/archive/2026-12-07/v1p5_obstacle_plan.md section 0.5).
    focus_mask = terrain.platform_mask.copy()

    # v1.5: snapshot the generator's own obstacle mask *before* any height-transition or safety
    # padding. This is the "what is a wall" answer the planner needs; it cannot be recovered from
    # heights, because a 0.75 m pillar and a 0.8 m stair tread are both inside the walkable band.
    obstacle_mask = (~terrain.valid_mask).copy()
    # Phase 2 planning/world split: known map content is copied first; unseen blockers are then
    # written only to H_world and the world safety masks.
    terrain.plan_heights = terrain.heights.copy()
    _add_unmapped_blockers(rng, terrain, cfg)

    # Apply height transition padding for stair terrain
    if cfg.stairs:
        terrain.apply_height_transition_padding(
            height_threshold=PADDING.HEIGHT_TRANSITION_THRESHOLD,
            padding_cells=PADDING.HEIGHT_TRANSITION_PADDING
        )

    # Apply safety padding and border exclusion
    terrain.apply_padding(PADDING.GOAL_PADDING)
    terrain.exclude_borders(PADDING.BORDER_CELLS)

    # Create spawn mask with larger padding
    spawn_mask = terrain.create_spawn_mask(PADDING.SPAWN_PADDING)
    spawn_mask[:PADDING.BORDER_CELLS, :] = False
    spawn_mask[-PADDING.BORDER_CELLS:, :] = False
    spawn_mask[:, :PADDING.BORDER_CELLS] = False
    spawn_mask[:, -PADDING.BORDER_CELLS:] = False

    # Store data on cfg for patches to pick up
    if cfg.add_goal:
        cfg.height_field_visual = torch.from_numpy(terrain.heights.copy()).unsqueeze(0)
        cfg.height_field_plan = torch.from_numpy(terrain.plan_heights.copy()).unsqueeze(0)
        cfg.height_field_unmapped_blocker_mask = torch.from_numpy(
            terrain.unmapped_blocker_mask.copy()
        ).unsqueeze(0)
        blocker_eligible = not (
            bool(getattr(cfg, "stairs", False))
            or bool(getattr(cfg, "doors", False))
            or bool(getattr(cfg, "dynamic_obstacles", False))
        )
        cfg.height_field_blocker_eligible = torch.tensor(
            [[blocker_eligible]], dtype=torch.bool
        )
        cfg.height_field_valid_mask = torch.from_numpy(terrain.valid_mask.copy()).unsqueeze(0)
        cfg.height_field_platform_mask = torch.from_numpy(terrain.platform_mask.copy()).unsqueeze(0)
        cfg.height_field_stair_mask = torch.from_numpy(terrain.stair_mask.copy()).unsqueeze(0)
        cfg.height_field_spawn_mask = torch.from_numpy(spawn_mask.copy()).unsqueeze(0)
        cfg.height_field_obstacle_mask = torch.from_numpy(obstacle_mask).unsqueeze(0)
        cfg.height_field_focus_mask = torch.from_numpy(focus_mask).unsqueeze(0)
        if door_points is None:
            door_points = np.full((2, 4), -1.0, dtype=np.float32)
        cfg.height_field_door_points = torch.from_numpy(
            np.asarray(door_points, dtype=np.float32)
        ).unsqueeze(0)

    return terrain.heights


# =============================================================================
# Terrain Type Generators
# =============================================================================

def _add_walls(
    rng: np.random.Generator,
    maze: np.ndarray,
    terrain: TerrainData,
    cfg,
    wall_height: int,
    cell_pixels: int
):
    """Add wall obstacles to terrain based on maze pattern."""
    # Use pillar weighting for non-maze terrain (more thin pillars)
    pillar_weight = OBSTACLES.NON_MAZE_PILLAR_WEIGHT if cfg.non_maze_terrain else None

    for x in range(cfg.grid_size[0]):
        for y in range(cfg.grid_size[1]):
            if maze[x, y] != 1:
                continue

            xs, xe, ys, ye = get_cell_bounds(
                x, y, cell_pixels, terrain.heights.shape[0], terrain.heights.shape[1]
            )

            if cfg.randomize_wall and rng.random() < cfg.random_wall_ratio:
                obs = make_random_obstacle(rng, cell_pixels, wall_height, pillar_weight=pillar_weight)
                terrain.heights[xs:xe, ys:ye] = obs[:xe - xs, :ye - ys]
                terrain.valid_mask[xs:xe, ys:ye] = False
            else:
                h = int(wall_height * rng.uniform(OBSTACLES.SCALE_MIN, OBSTACLES.SCALE_MAX))
                terrain.set_obstacle(xs, xe, ys, ye, h)


def _open_stair_exits(
    terrain: TerrainData,
    xs: int,
    ys: int,
    stair_gen: "StairGenerator",
    layout: dict,
    cell_pixels: int,
    max_cells: int = 3,
) -> set[tuple[int, int]]:
    """Carve each staircase's low-end exit through the cells outside the platform block.

    The 3x3 platform/stair structure descends to its own boundary, and the cells just outside are
    ordinary maze/obstacle cells placed independently (before or after the structure). They can
    seal the exit, leaving the whole platform reachable only by walking into a wall. Clear a
    corridor of the stair width outward until it reaches open floor, and return the maze cells it
    touches so the caller can reserve them from later obstacle placement.
    """
    cell_px = stair_gen.cell_pixels
    corridor_px = (
        int(round(stair_gen.stair_width_m / stair_gen.horizontal_scale))
        if stair_gen.stair_width_m > 0
        else cell_px
    )
    half = max(1, corridor_px // 2)
    rows, cols = terrain.heights.shape
    n_grid = STAIRS.STAIR_GRID_SIZE
    touched: set[tuple[int, int]] = set()

    for gx, gy, direction in layout["stairs"]:
        # Only a staircase whose low end is on the structure boundary can be opened outward.
        if direction == "e" and gx == 0:  # low at the west edge
            edge = xs + gx * cell_px
            axis, sign = 0, -1
            lo, hi = ys + gy * cell_px + cell_px // 2 - half, ys + gy * cell_px + cell_px // 2 + half + 1
        elif direction == "w" and gx == n_grid - 1:  # low at the east edge
            edge = xs + (gx + 1) * cell_px
            axis, sign = 0, 1
            lo, hi = ys + gy * cell_px + cell_px // 2 - half, ys + gy * cell_px + cell_px // 2 + half + 1
        elif direction == "n" and gy == 0:  # low at the south edge
            edge = ys + gy * cell_px
            axis, sign = 1, -1
            lo, hi = xs + gx * cell_px + cell_px // 2 - half, xs + gx * cell_px + cell_px // 2 + half + 1
        elif direction == "s" and gy == n_grid - 1:  # low at the north edge
            edge = ys + (gy + 1) * cell_px
            axis, sign = 1, 1
            lo, hi = xs + gx * cell_px + cell_px // 2 - half, xs + gx * cell_px + cell_px // 2 + half + 1
        else:
            continue

        for k in range(max_cells):
            if axis == 0:
                x0, x1 = sorted((edge + sign * k * cell_pixels, edge + sign * (k + 1) * cell_pixels))
                y0, y1 = lo, hi
            else:
                y0, y1 = sorted((edge + sign * k * cell_pixels, edge + sign * (k + 1) * cell_pixels))
                x0, x1 = lo, hi
            x0, x1 = max(0, x0), min(rows, x1)
            y0, y1 = max(0, y0), min(cols, y1)
            if x0 >= x1 or y0 >= y1:
                break
            open_floor = bool(np.all(terrain.heights[x0:x1, y0:y1] == 0)) and bool(
                terrain.valid_mask[x0:x1, y0:y1].all()
            )
            if not open_floor:
                terrain.heights[x0:x1, y0:y1] = 0
                terrain.valid_mask[x0:x1, y0:y1] = True
            for mx in range(x0 // cell_pixels, (x1 - 1) // cell_pixels + 1):
                for my in range(y0 // cell_pixels, (y1 - 1) // cell_pixels + 1):
                    touched.add((mx, my))
            if open_floor:
                break
    return touched


def _connect_stair_platforms(terrain: TerrainData, cfg) -> None:
    """Ensure every platform is walkable from the tile's largest free component.

    Opening the stair exits is not enough: the exit cell itself can be a pocket enclosed by
    independently placed obstacles. Flood-fill the walkable grid (4-neighbour, height step <=
    0.25 m); for every platform component that is not the largest, carve a floor corridor from its
    closest non-structure cell to the nearest cell of the largest component.
    """
    from scipy.ndimage import distance_transform_edt

    heights = terrain.heights
    valid = terrain.valid_mask
    platform = terrain.platform_mask
    if not platform.any():
        return
    max_dh = int(round(0.25 / cfg.vertical_scale))
    rows, cols = heights.shape
    comp = np.full((rows, cols), -1, dtype=np.int32)
    sizes: list[int] = []
    for x in range(rows):
        for y in range(cols):
            if not valid[x, y] or comp[x, y] >= 0:
                continue
            cid = len(sizes)
            comp[x, y] = cid
            queue = deque([(x, y)])
            n = 0
            while queue:
                cx, cy = queue.popleft()
                n += 1
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = cx + dx, cy + dy
                    if (
                        0 <= nx < rows
                        and 0 <= ny < cols
                        and valid[nx, ny]
                        and comp[nx, ny] < 0
                        and abs(int(heights[nx, ny]) - int(heights[cx, cy])) <= max_dh
                    ):
                        comp[nx, ny] = cid
                        queue.append((nx, ny))
            sizes.append(n)
    if len(sizes) <= 1:
        return
    main = int(np.argmax(sizes))
    main_mask = comp == main
    dist_main, nearest = distance_transform_edt(~main_mask, return_indices=True)
    structure = platform | terrain.stair_mask

    for cid in sorted(set(comp[platform].tolist()) - {-1, main}):
        cells = np.argwhere(comp == cid)
        # Prefer the component's floor/exit cells (not platform/stairs) as the corridor start.
        floor_cells = cells[~structure[cells[:, 0], cells[:, 1]]]
        pool = floor_cells if floor_cells.size else cells
        k = int(np.argmin(dist_main[pool[:, 0], pool[:, 1]]))
        src = tuple(int(v) for v in pool[k])
        tgt = (int(nearest[0, src[0], src[1]]), int(nearest[1, src[0], src[1]]))
        # Carve a straight corridor (Bresenham-ish DDA) with a 1.2 m wide band.
        steps = max(abs(tgt[0] - src[0]), abs(tgt[1] - src[1]))
        width = max(1, int(round(0.6 / cfg.horizontal_scale)))
        for s in range(steps + 1):
            t = s / max(1, steps)
            px = int(round(src[0] + (tgt[0] - src[0]) * t))
            py = int(round(src[1] + (tgt[1] - src[1]) * t))
            x0, x1 = max(0, px - width), min(rows, px + width + 1)
            y0, y1 = max(0, py - width), min(cols, py + width + 1)
            band = ~structure[x0:x1, y0:y1]
            heights[x0:x1, y0:y1][band] = 0
            valid[x0:x1, y0:y1][band] = True


def _add_stairs(
    rng: np.random.Generator,
    terrain: TerrainData,
    cfg,
    difficulty: float,
    wall_height: int,
    cell_pixels: int,
    stair_gen: StairGenerator
):
    """Add stair/platform structures to terrain."""
    grid_w, grid_h = cfg.grid_size
    half = max(0, int(cfg.center_clear_half_cells))
    cx, cy = grid_w // 2, grid_h // 2
    center_x = set(range(cx - half, cx + half + 1))
    center_y = set(range(cy - half, cy + half + 1))

    # A staircase structure is `STAIR_GRID_SIZE` cells of `stair_gen.cell_pixels`; when that is
    # longer than one maze cell it spans several maze cells. Only place it where it does not cover
    # the flat spawn patch cleared at the tile centre.
    stair_size = STAIRS.STAIR_GRID_SIZE * stair_gen.cell_pixels
    span = int(np.ceil(stair_size / cell_pixels))
    max_x = grid_w - span
    max_y = grid_h - span
    x_locs = {a for a in range(0, max_x + 1) if not (set(range(a, a + span)) & center_x)}
    y_locs = {a for a in range(0, max_y + 1) if not (set(range(a, a + span)) & center_y)}
    if not x_locs:
        x_locs = {0}
    if not y_locs:
        y_locs = {0}

    processed = set()
    stair_prob = difficulty * OBSTACLES.STAIRS_PLACEMENT_PROB
    obstacle_prob = difficulty * OBSTACLES.STAIRS_OBSTACLE_DENSITY

    for x in range(grid_w):
        for y in range(grid_h):
            if (x, y) in processed:
                continue

            # Try placing stair structure at valid locations
            if x in x_locs and y in y_locs and rng.random() < stair_prob:
                heights, valid, platform, stairs = stair_gen.generate(rng)

                xs = x * cell_pixels
                xe = min(terrain.heights.shape[0], xs + stair_size)
                ys = y * cell_pixels
                ye = min(terrain.heights.shape[1], ys + stair_size)

                sx, sy = xe - xs, ye - ys
                terrain.heights[xs:xe, ys:ye] = heights[:sx, :sy]
                terrain.valid_mask[xs:xe, ys:ye] = valid[:sx, :sy]
                terrain.platform_mask[xs:xe, ys:ye] = platform[:sx, :sy]
                terrain.stair_mask[xs:xe, ys:ye] = stairs[:sx, :sy]

                # Mark the whole structure area as processed (it may span several maze cells).
                for dx in range(span):
                    for dy in range(span):
                        processed.add((x + dx, y + dy))
                # Open the stair exits outward and reserve their cells: the cells just outside the
                # structure are ordinary obstacle candidates and would otherwise seal the stairs.
                layout = getattr(stair_gen, "last_layout", None)
                if layout is not None:
                    processed |= _open_stair_exits(
                        terrain, xs, ys, stair_gen, layout, cell_pixels
                    )

            elif rng.random() < obstacle_prob:
                xs, xe, ys, ye = get_cell_bounds(
                    x, y, cell_pixels, terrain.heights.shape[0], terrain.heights.shape[1]
                )
                # Check if area is clear before placing
                if terrain.valid_mask[xs + 1:xe - 1, ys + 1:ye - 1].all():
                    # v1.8: stairs tiles carry walls/pillars only. `is_pit=False` is explicit because
                    # `make_random_obstacle` otherwise picks a pit 15 % of the time
                    # (`OBSTACLES.DEFAULT_PIT_PROB`), which put a 0.75-2.25 m deep hole into a tile
                    # whose point is the staircase - measured 20/20 tiles, one pit 0.1 m from the
                    # platform edge (2026-12-07). Pits belong to the `pits` sub-terrain.
                    obs = make_random_obstacle(rng, cell_pixels, wall_height, is_pit=False)
                    terrain.heights[xs:xe, ys:ye] = obs[:xe - xs, :ye - ys]
                    terrain.valid_mask[xs:xe, ys:ye] = False


def _add_pits(
    rng: np.random.Generator,
    terrain: TerrainData,
    cfg,
    difficulty: float,
    wall_height: int,
    cell_pixels: int
):
    """Add pit/trough obstacles to terrain.

    Layout:
    - Two horizontal pit trenches with random bridges for crossing
    - Random obstacles (mostly pits) scattered in the middle area
    """
    grid_w, grid_h = cfg.grid_size

    # Pit trench rows (near top and bottom)
    trench_offset = OBSTACLES.PITS_TRENCH_ROW_OFFSET
    pit_rows = {trench_offset, grid_h - trench_offset - 1}

    # Generate bridge positions for crossing pit trenches
    bridges = _generate_bridges(rng, grid_w)

    # Add pit trenches (negative height = troughs)
    for pit_y in pit_rows:
        for x in range(grid_w):
            if x in bridges:
                continue
            xs, xe, ys, ye = get_cell_bounds(
                x, pit_y, cell_pixels, terrain.heights.shape[0], terrain.heights.shape[1]
            )
            terrain.set_obstacle(xs, xe, ys, ye, -wall_height)

    # Add random obstacles in middle area (between pit trenches)
    _add_middle_obstacles(rng, terrain, cfg, difficulty, wall_height, cell_pixels, pit_rows)


def _generate_bridges(rng: np.random.Generator, grid_width: int) -> set:
    """Generate bridge positions across pit rows.

    Returns set of x-coordinates where bridges (gaps in pits) are placed.
    Bridges are 2 cells wide for easier robot crossing.
    """
    num_bridges = rng.integers(OBSTACLES.BRIDGE_COUNT_MIN, OBSTACLES.BRIDGE_COUNT_MAX)
    margin = OBSTACLES.PITS_EDGE_MARGIN
    available = list(range(margin, grid_width - margin))
    rng.shuffle(available)

    bridges = set()
    for i in range(min(num_bridges, len(available))):
        pos = available[i]
        bridges.add(pos)
        # Make bridges 2 cells wide
        if pos + 1 < grid_width - margin:
            bridges.add(pos + 1)

    return bridges


def _add_middle_obstacles(
    rng: np.random.Generator,
    terrain: TerrainData,
    cfg,
    difficulty: float,
    wall_height: int,
    cell_pixels: int,
    pit_rows: set
):
    """Add random obstacles in the middle area between pit rows."""
    grid_w, grid_h = cfg.grid_size
    obstacle_prob = difficulty * OBSTACLES.PITS_DENSITY

    # Compute valid placement bounds (avoid edges and pit rows)
    margin = OBSTACLES.PITS_EDGE_MARGIN
    trench_offset = OBSTACLES.PITS_TRENCH_ROW_OFFSET

    x_range = range(margin, grid_w - margin)
    # Middle area: between the two pit trenches, with 1 cell buffer
    y_range = range(trench_offset + 1, grid_h - trench_offset - 1)

    # Iterate only over valid cells (more efficient)
    for x in x_range:
        for y in y_range:
            if y in pit_rows:
                continue

            if rng.random() < obstacle_prob:
                xs, xe, ys, ye = get_cell_bounds(
                    x, y, cell_pixels, terrain.heights.shape[0], terrain.heights.shape[1]
                )
                obs = _generate_pit_obstacle(rng, cell_pixels, wall_height)
                terrain.heights[xs:xe, ys:ye] = obs[:xe - xs, :ye - ys]
                terrain.valid_mask[xs:xe, ys:ye] = False


def _generate_pit_obstacle(
    rng: np.random.Generator,
    cell_pixels: int,
    wall_height: int
) -> np.ndarray:
    """Generate an obstacle for pit terrain with high pit probability.

    Distribution:
    - 60% bars (75% negative/pits) -> 45% pit bars
    - 40% random shapes (50% negative/pits) -> 20% pit shapes
    - Total: ~65% negative obstacles
    """
    if rng.random() < OBSTACLES.PITS_BAR_RATIO:
        # Bar obstacle with high pit probability
        is_pit = rng.random() < OBSTACLES.PITS_BAR_PIT_PROB
        scale = rng.uniform(OBSTACLES.SCALE_MIN, OBSTACLES.SCALE_MAX)
        thickness = rng.integers(OBSTACLES.THICKNESS_MIN, OBSTACLES.THICKNESS_MAX)
        return make_bar(rng, cell_pixels, wall_height, scale, is_pit, thickness)
    else:
        # Random obstacle type (pillar, cross, block) with moderate pit probability
        is_pit = rng.random() < OBSTACLES.PITS_RANDOM_PIT_PROB
        return make_random_obstacle(rng, cell_pixels, wall_height, is_pit=is_pit)
