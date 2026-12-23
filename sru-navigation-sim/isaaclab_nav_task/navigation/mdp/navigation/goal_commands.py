# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Goal command generator for robot navigation tasks.

Simplified architecture:
1. Terrain generation creates `valid_mask` (boolean mask of valid positions with safety padding)
2. This module samples goal/spawn positions uniformly from valid positions
3. Z-height is looked up from the visual height field

The terrain module handles:
- Height field generation
- Obstacle detection
- Safety padding (dilation)
- Border exclusion
"""

from __future__ import annotations

import math
import os
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING, Tuple, Optional

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import (
    CUBOID_MARKER_CFG,
    GREEN_ARROW_X_MARKER_CFG,
    RED_ARROW_X_MARKER_CFG,
)
from isaaclab.utils.math import subtract_frame_transforms, transform_points, yaw_quat

from isaaclab_nav_task.navigation.mdp.math_utils import vec_to_quat
from isaaclab_nav_task.terrains.terrain_constants import VERTICAL_SCALE

from .path_generator import (
    A_STAR_MODE_PRM_ONLY,
    MultiPath,
    WorldPathTracker,
    astar_mode,
    set_path_curriculum_iteration,
    blocker_probability,
)
from .detour_reward import (
    blocker_asset_name,
    blocker_height_m,
    blocker_placement_attempts,
    blocker_size_classes,
    episode_blocker_prop_enabled,
    world_path_enabled,
)
from .prm import MultiPRM

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from .goal_commands_cfg import RobotNavigationGoalCommandCfg


GOAL_DWELL_TIME_S: float = 1.5
"""Consecutive seconds inside the goal radius required to count as a successful arrival.

The previous rule latched "ever touched the radius" (`time_at_goal > 0`) and kept counting after the
robot left, so brushing past the goal at speed counted as success after 4 s. Success now requires
staying inside the radius for this long, with the counter reset on exit.
"""

A_STAR_RESAMPLE_TRIES: int = 3
"""How many times a reset re-draws the goal when A* cannot connect it to the spawn.

The terrain generator can seal part of a tile's free space (a stair platform behind walls, a ground
pocket between structures and the tile border, a pit region without a bridge), and the position
masks encode obstacle clearance only - not connectivity. An episode whose endpoints land in two
different components is unplannable by construction: it gets the straight fallback path and pays no
progress (see `path_generator._v2_path_metrics`), so it teaches nothing and only wastes rollouts.
Measured 2026-12-07 under difficulty 0.5-1.0: 6.3 % of stairs and 10.5 % of pits episodes were like
this.

A retry re-draws **only the goal** and keeps the spawn (and the robot's pose), so an awkward but
reachable spawn position stays in the distribution - removing it would train the policy away from
exactly the tight spots it needs to handle. Episodes whose *spawn* is sealed in a pocket cannot be
fixed this way; they keep the straight fallback and are reported as
`Metrics/robot_goal/a_star_unplannable_frac` (1.0 per such episode) so the terrain problem stays
visible. Re-drawing is cheap: the PRM is shared per tile.
"""

A_STAR_PRM_ONLY_RESAMPLE_TRIES: int = 32
"""Retry budget when `GO2W_ASTAR_MODE=prm_only`.

PRM-only training must not start an episode whose spawn and goal are graph-disconnected. Unlike the
historical retry, every attempt re-draws both endpoints because a sealed spawn can never be fixed by
re-drawing the goal alone. If no pair succeeds within this budget the reset fails loudly instead of
silently injecting a straight fallback into the rollout.
"""

DWELL_EMA_WINDOW_EPISODES: float = 2000.0
"""Approximate number of finished episodes the dwell-curriculum EMA averages over (v1.8).

Only affects how fast `RobotNavigationGoalCommand.dwell_run_ema` follows the data, i.e. how quickly
`mdp/curriculums.py:dwell_steps_curriculum` can react to the policy becoming able to hold the goal.
"""

BUCKET_SUCCESS_WINDOW_EPISODES: int = 200
"""Rolling window (in finished episodes) for the per-terrain / per-blocker success metrics.

Training episodes end at ~60-80/iteration at 1046 envs, so 200 episodes is roughly the last
2-3 iterations: responsive enough for a 1000-iteration review yet much less noisy than the
per-env 10-episode `success_rate`. The companion `n_*` metrics report how many finished episodes
are currently in each bucket window (0 means the bucket is empty, not "0 % success").
"""

STAIR_DZ_THRESHOLD_M: float = 0.3
"""|goal z - spawn z| threshold (m) used to split stairs episodes into up / down / flat.

Matches the evaluation scoreboard (`summarize_eval_battery.py::UP_DZ`): `paths_w[-1, 2] -
paths_w[0, 2]` is the planned route's net elevation change, so a flat path across a stairs tile
lands in `stairs_flat` rather than `stairs_up`.
"""

BLOCKER_NEAR_M: float = 2.0
"""Distance threshold (m) for the near-blocked training bucket.

Same rule as the C1 scoreboard: an episode's path contains a blocker segment (`world_blocker_mask`)
AND the robot spent at least one step in the relaxed/blocked neighbourhood (`blocked_steps > 0`)
AND came within this distance of the blocker (`dist_block_min < 2 m`).
"""


# =============================================================================
# Position Sampler (Simplified)
# =============================================================================

class PositionSampler:
    """Samples positions uniformly from valid terrain cells.

    Uses pre-computed valid_mask from terrain generation (already has safety padding).
    For spawn positions, uses spawn_mask with larger padding to account for robot body.

    Coordinate System:
    - The height field has shape (num_cells_x, num_cells_y), e.g., (299, 299)
    - Each cell is horizontal_scale meters (e.g., 0.1m)
    - The mesh is generated with a border: border_pixels = int(border_width / horizontal_scale) + 1
    - Our valid_mask corresponds to the inner terrain (no border)
    - Local coordinates are centered: (-terrain_size/2, -terrain_size/2) to (+terrain_size/2, +terrain_size/2)
    - Border pixel offset is computed dynamically from terrain config (not hardcoded)
    """

    def __init__(
        self,
        heights: torch.Tensor,
        valid_mask: torch.Tensor,
        platform_mask: torch.Tensor,
        terrain_size: float,
        horizontal_scale: float,
        device: torch.device,
        platform_repeat_count: int = 10,
        spawn_mask: torch.Tensor = None,
        border_width: float = 0.0,
        focus_mask: torch.Tensor = None,
    ):
        """Initialize the sampler.

        Args:
            heights: Height field (num_terrains, width, height) for Z-lookup.
            valid_mask: Boolean mask of valid goal positions (num_terrains, width, height).
            platform_mask: Boolean mask of platform positions for curriculum.
            terrain_size: Size of each terrain in meters (full mesh size).
            horizontal_scale: Resolution of height field in meters per cell.
            device: Torch device.
            platform_repeat_count: Repetition count for platform positions.
            spawn_mask: Boolean mask of valid spawn positions with larger padding.
                        If None, defaults to valid_mask.
            border_width: Border width around terrain in meters (from terrain config).
            focus_mask: Boolean mask of goal regions that force a behaviour to reach (stair
                platforms, gate pockets). Optional; empty if not provided.
        """
        self.device = device
        self.terrain_size = terrain_size
        self.horizontal_scale = horizontal_scale
        self.heights = heights
        self.valid_mask = valid_mask
        self.platform_mask = platform_mask
        # Use spawn_mask if provided, otherwise fall back to valid_mask
        self.spawn_mask = spawn_mask if spawn_mask is not None else valid_mask
        self.focus_mask = (
            focus_mask if focus_mask is not None else torch.zeros_like(valid_mask)
        )

        # Use horizontal_scale as cell size (correct resolution)
        self.cell_size = horizontal_scale

        # Compute border pixel offset dynamically based on terrain configuration
        # Formula matches patches.py: border_pixels = int(border_width / horizontal_scale) + 1
        # This ensures valid_mask indices map correctly to mesh coordinates
        self.border_pixels = int(border_width / horizontal_scale) + 1

        # Mesh center offset (mesh is centered at origin after transform)
        self.mesh_center = terrain_size / 2  # e.g., 30 / 2 = 15m

        # Build position tables for both goal and spawn sampling
        self._build_position_tables(platform_repeat_count)

    def _build_position_tables(self, platform_repeat_count: int):
        """Build pre-computed position tensors for efficient sampling.

        Creates two sets of position tables:
        - Goal positions: from valid_mask with platform repetition for curriculum
        - Spawn positions: from spawn_mask (larger padding for robot body clearance)
        """
        num_terrains = self.valid_mask.shape[0]

        # =========================
        # Build GOAL position table (from valid_mask with platform repetition)
        # =========================
        valid_indices = self.valid_mask.nonzero(as_tuple=False)

        # Build enhanced indices with platform repetition
        enhanced_indices = []
        for terrain_idx in range(num_terrains):
            terrain_valid = valid_indices[valid_indices[:, 0] == terrain_idx]

            if len(terrain_valid) == 0:
                enhanced_indices.append(terrain_valid)
                continue

            # Find platform positions
            terrain_platform = self.platform_mask[terrain_idx]
            platform_positions = terrain_platform.nonzero(as_tuple=False)

            if len(platform_positions) > 0:
                # Check which valid positions are platforms (vectorized)
                valid_xy = terrain_valid[:, 1:]  # (num_valid, 2)
                plat_xy = platform_positions  # (num_platforms, 2)

                # Broadcast compare: (num_valid, 1, 2) vs (1, num_platforms, 2)
                matches = (valid_xy.unsqueeze(1) == plat_xy.unsqueeze(0)).all(dim=2)
                is_platform = matches.any(dim=1)

                # Repeat platform positions
                platform_valid = terrain_valid[is_platform]
                if len(platform_valid) > 0:
                    repeated = platform_valid.repeat(platform_repeat_count, 1)
                    terrain_valid = torch.cat([terrain_valid, repeated], dim=0)

            enhanced_indices.append(terrain_valid)

        # Count positions per terrain for goals
        self.count_per_terrain = torch.zeros(num_terrains, dtype=torch.long, device=self.device)
        for terrain_idx in range(num_terrains):
            self.count_per_terrain[terrain_idx] = len(enhanced_indices[terrain_idx])

        # Create padded tensor for goal positions
        max_count = max(1, self.count_per_terrain.max().item())
        self.positions = torch.full(
            (num_terrains, max_count, 3), -1, dtype=torch.long, device=self.device
        )

        # Fill goal position tables
        for terrain_idx in range(num_terrains):
            terrain_positions = enhanced_indices[terrain_idx]
            num_pos = terrain_positions.shape[0]
            if num_pos > 0:
                self.positions[terrain_idx, :num_pos] = terrain_positions

        # =========================
        # Build SPAWN position table (from spawn_mask, no platform repetition)
        # =========================
        spawn_indices = self.spawn_mask.nonzero(as_tuple=False)

        # Count spawn positions per terrain
        self.spawn_count_per_terrain = torch.zeros(num_terrains, dtype=torch.long, device=self.device)
        spawn_positions_list = []
        for terrain_idx in range(num_terrains):
            terrain_spawn = spawn_indices[spawn_indices[:, 0] == terrain_idx]
            self.spawn_count_per_terrain[terrain_idx] = len(terrain_spawn)
            spawn_positions_list.append(terrain_spawn)

        # Create padded tensor for spawn positions
        max_spawn_count = max(1, self.spawn_count_per_terrain.max().item())
        self.spawn_positions = torch.full(
            (num_terrains, max_spawn_count, 3), -1, dtype=torch.long, device=self.device
        )

        # Fill spawn position tables
        for terrain_idx in range(num_terrains):
            terrain_positions = spawn_positions_list[terrain_idx]
            num_pos = terrain_positions.shape[0]
            if num_pos > 0:
                self.spawn_positions[terrain_idx, :num_pos] = terrain_positions

        # =========================
        # Focus tables (v1.5-F)
        # =========================
        # Goals that can only be reached by climbing a staircase or squeezing through the gate
        # opening, plus spawns that are guaranteed to start *outside* that region. Drawn only for
        # the episodes the command term marks as focus episodes (`focus_goal_prob`), so the rest of
        # the distribution is unchanged.
        self.focus_positions, self.focus_count_per_terrain = self._table_from_mask(
            self.focus_mask & self.valid_mask
        )
        self.spawn_outside_focus_positions, self.spawn_outside_focus_count = self._table_from_mask(
            self.spawn_mask & ~self.focus_mask
        )
        # Descent episodes (`descent_goal_prob`) start *on* the focus region. Use the wider spawn
        # padding, not the goal padding, so the robot does not spawn on a platform edge and fall.
        self.spawn_on_focus_positions, self.spawn_on_focus_count = self._table_from_mask(
            self.spawn_mask & self.focus_mask
        )

    @staticmethod
    def _table_from_mask(mask: torch.Tensor):
        """`(table, counts)` in the same layout `_sample_from_table` expects: `(t, x, y)`, -1 padded."""
        num_terrains = mask.shape[0]
        indices = mask.nonzero(as_tuple=False)
        per_terrain = [indices[indices[:, 0] == t] for t in range(num_terrains)]
        counts = torch.tensor(
            [len(p) for p in per_terrain], dtype=torch.long, device=mask.device
        )
        max_count = max(1, int(counts.max().item()) if len(counts) else 1)
        table = torch.full((num_terrains, max_count, 3), -1, dtype=torch.long, device=mask.device)
        for t, sel in enumerate(per_terrain):
            if len(sel):
                table[t, : len(sel)] = sel
        return table, counts

    def sample(self, terrain_indices: torch.Tensor, focus: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample GOAL positions for given terrain indices.

        Uses valid_mask with platform repetition for curriculum learning.

        Args:
            terrain_indices: Tensor of terrain indices to sample from.
            focus: Optional per-sample boolean. Where true (and the tile has focus cells), the
                goal comes from the focus table instead - a stair platform or the gate pocket.

        Returns:
            Tuple of (x, y, z) local coordinates in meters.
        """
        base = self._sample_from_table(
            terrain_indices,
            self.positions,
            self.count_per_terrain,
        )
        return self._maybe_focus(
            base, terrain_indices, focus, self.focus_positions, self.focus_count_per_terrain
        )

    def sample_spawn(
        self, terrain_indices: torch.Tensor, focus: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample SPAWN positions, optionally outside the focus region (see `sample`)."""
        base = self._sample_from_table(
            terrain_indices,
            self.spawn_positions,
            self.spawn_count_per_terrain,
        )
        return self._maybe_focus(
            base,
            terrain_indices,
            focus,
            self.spawn_outside_focus_positions,
            self.spawn_outside_focus_count,
        )

    def _maybe_focus(self, base, terrain_indices, focus, table, counts):
        """Replace rows where `focus` is set (and the tile has cells) with a draw from `table`."""
        if focus is None or not bool(focus.any()):
            return base
        alt = self._sample_from_table(terrain_indices, table, counts)
        usable = focus.bool() & (counts[terrain_indices] > 0)
        return tuple(torch.where(usable, a, b) for a, b in zip(alt, base))

    def sample_outside_focus(self, terrain_indices: torch.Tensor, mask: torch.Tensor):
        """GOAL drawn outside the focus region (the descent episodes' goal side)."""
        base = self._sample_from_table(terrain_indices, self.positions, self.count_per_terrain)
        return self._maybe_focus(
            base,
            terrain_indices,
            mask,
            self.spawn_outside_focus_positions,
            self.spawn_outside_focus_count,
        )

    def sample_on_focus(self, terrain_indices: torch.Tensor, mask: torch.Tensor):
        """SPAWN drawn on the focus region (the descent episodes' start on the platform)."""
        base = self._sample_from_table(
            terrain_indices, self.spawn_positions, self.spawn_count_per_terrain
        )
        return self._maybe_focus(
            base,
            terrain_indices,
            mask,
            self.spawn_on_focus_positions,
            self.spawn_on_focus_count,
        )

    def _sample_from_table(
        self,
        terrain_indices: torch.Tensor,
        positions_table: torch.Tensor,
        count_per_terrain: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Internal method to sample from a position table.

        Args:
            terrain_indices: Tensor of terrain indices to sample from.
            positions_table: Pre-computed position table (num_terrains, max_count, 3).
            count_per_terrain: Number of valid positions per terrain.

        Returns:
            Tuple of (x, y, z) local coordinates in meters.
        """
        num_samples = terrain_indices.shape[0]

        # Random indices within valid range
        valid_counts = count_per_terrain[terrain_indices].float().clamp(min=1)
        random_indices = (torch.rand(num_samples, device=self.device) * valid_counts).long()

        # Lookup positions
        selected = positions_table[terrain_indices, random_indices]  # (n, 3)
        is_valid = selected[:, 0] >= 0

        local_x = torch.zeros(num_samples, device=self.device)
        local_y = torch.zeros(num_samples, device=self.device)
        local_z = torch.zeros(num_samples, device=self.device)

        if is_valid.any():
            valid_selected = selected[is_valid]
            x_idx = valid_selected[:, 1]
            y_idx = valid_selected[:, 2]

            # Convert to meters (accounting for border pixel offset)
            # The mesh is generated with @height_field_to_mesh which adds a border
            # border_pixels = int(border_width / horizontal_scale) + 1 (computed dynamically)
            # Mesh vertex at (i, j) has position: (i * h_scale - terrain_size/2, j * h_scale - terrain_size/2)
            # Our valid_mask[i, j] corresponds to mesh heights[i + border_pixels, j + border_pixels]
            # So the world position for valid_mask[i, j] is:
            #   x = (i + border_pixels) * h_scale - terrain_size/2
            #   y = (j + border_pixels) * h_scale - terrain_size/2
            local_x[is_valid] = (x_idx.float() + self.border_pixels) * self.cell_size - self.mesh_center
            local_y[is_valid] = (y_idx.float() + self.border_pixels) * self.cell_size - self.mesh_center

            # Lookup Z from heights (our heights tensor matches valid_mask dimensions, no border offset needed)
            height_values = self.heights[valid_selected[:, 0], x_idx, y_idx]
            local_z[is_valid] = height_values.float() * VERTICAL_SCALE

        return local_x, local_y, local_z


# =============================================================================
# Success Rate Tracker
# =============================================================================

class SuccessRateTracker:
    """Tracks navigation success rates using a rolling buffer."""

    def __init__(self, num_envs: int, device: torch.device, buffer_size: int = 10):
        self.device = device
        self.buffer_size = buffer_size
        self.buffer = torch.full((num_envs, buffer_size), -1.0, device=device)
        self.write_index = torch.zeros(num_envs, dtype=torch.long, device=device)

    def record_result(self, success: torch.Tensor, env_ids: torch.Tensor):
        indices = self.write_index[env_ids] % self.buffer_size
        self.buffer[env_ids, indices] = success[env_ids].float()
        self.write_index[env_ids] += 1

    def add(self, results: torch.Tensor, env_ids: torch.Tensor):
        """Legacy alias."""
        self.record_result(results, env_ids)

    def clear(self, env_ids: torch.Tensor):
        self.buffer[env_ids] = -1.0
        self.write_index[env_ids] = 0

    def get_success_rate(self) -> torch.Tensor:
        filled_count = (self.buffer >= 0).sum(dim=1).clamp(min=1)
        success_count = (self.buffer > 0).sum(dim=1)
        return success_count.float() / filled_count.float()


# =============================================================================
# Main Navigation Goal Command Generator
# =============================================================================

def window_displacement(
    pos_xy: torch.Tensor, yaw: torch.Tensor, ref_xy: torch.Tensor, ref_yaw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Net translation and net yaw change since a window opened (v1.5-F3c).

    Integrated over a window, the zero-mean dither of the sampled actions cancels and what is left
    is what the *mean* policy actually did - the same quantity the evaluation's `freeze_frac`
    measures. An instantaneous speed gate cannot see that: the actions are velocity commands scaled
    by 1.5 m/s, so at the warm start's exploration noise the robot is never momentarily still.
    """
    displacement = torch.norm(pos_xy - ref_xy, dim=1)
    dyaw = torch.remainder(yaw - ref_yaw + math.pi, 2.0 * math.pi) - math.pi
    return displacement, torch.abs(dyaw)


EPISODE_BLOCKER_CLEARANCE_M = 0.31
"""Body-half-width + 0.05 m margin used by the episode-prop placement checks.

The world clearance map is quantised at the 0.1 m height-map cell, so this value effectively asks
for the 0.4 m clearance bin (measured 2026-12-14: 0.31 keeps 80.9 % of placed props fully
re-routable, 0.28/0.26/0.22 keep 89-90 %).
"""

EPISODE_BLOCKER_LOCAL_TUBE_M = 2.0
"""Max lateral distance (m) the H_world reference may leave the nominal path.

2026-12-16: the reference used to be a fresh full spawn->goal H_world cell A*; on maze tiles that
A* often chose a completely different corridor (trace: nominal 30.5 m loop vs 18.4 m shortcut 9.9 m
away from the prop), so the detour reward/critic pointed at a route the actor cannot see. Both
case A and case B now use `Prm.local_world_reference_path`: the nominal prefix/suffix is kept and
only the blocked segments are replaced by a cell-A* bypass inside this tube around the nominal
polyline. If no bypass exists inside the tube the prop is not placed / the teacher is skipped.
"""


def _blocker_footprint_mask(prm, x: int, y: int, blocker_size_m: float) -> np.ndarray:
    """Axis-aligned footprint cell mask for a square blocker centred on height-map cell (x, y)."""
    rows, cols = prm._world_free_np.shape
    half_cells = int(np.ceil(0.5 * float(blocker_size_m) / float(prm.h_scale)))
    mask = np.zeros((rows, cols), dtype=bool)
    x0, x1 = max(0, x - half_cells), min(rows, x + half_cells + 1)
    y0, y1 = max(0, y - half_cells), min(cols, y + half_cells + 1)
    mask[x0:x1, y0:y1] = True
    return mask


def select_episode_blocker_vertex(
    gp, path_h, path_w, blocker_size_m: float = 0.6, with_alternative: bool = False
) -> tuple[int, np.ndarray] | tuple[int, np.ndarray, np.ndarray | None] | None:
    """Choose a path vertex whose prop has a free footprint, a ≥1.2 m side detour, and a local
    H_world reference bypass.

    Both checks are performed on H_world. Existing mapped/unmapped blockers participate through
    `world_free_mask`; the candidate footprint is then added and `local_world_reference_path` must
    find a detour inside `EPISODE_BLOCKER_LOCAL_TUBE_M` of the nominal polyline that rejoins the
    nominal route (it also patches any other invalid nominal segment locally, so the whole
    reference is H_world-passable without replacing the nominal route). A prop is only placed when
    such a local reference exists; a far-away global reroute is no longer accepted.

    Returns `(vertex_index, world_path_h)` where `world_path_h` is the H_world reference
    (`(M, 3)` height-map points) used by the critic/reward path, or `None`. With
    `with_alternative=True` returns `(vertex_index, primary, alternative)` where `alternative` is
    the mirrored side detour when both sides are passable, else `None`.
    """
    prm = gp.prm
    n = len(path_h)
    if n < 7:
        return None
    path_len = float(np.linalg.norm(np.diff(path_w[:, :2], axis=0), axis=1).sum())
    if path_len < 6.0:
        return None
    cumulative = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path_w[:, :2], axis=0), axis=1))])
    h_scale = float(prm.h_scale)
    half_side_m = 0.5 * float(blocker_size_m)
    footprint_radius_cells = int(np.ceil((half_side_m + 0.05) / h_scale))
    side_required_cells = int(np.ceil(1.2 / h_scale))
    rows, cols = prm._world_free_np.shape

    candidates = list(range(3, n - 3))
    candidates.sort(key=lambda idx: abs(idx - n / 2))
    for idx in candidates:
        if cumulative[idx] < 2.5 or path_len - cumulative[idx] < 2.5:
            continue
        point = path_h[idx]
        if not prm.in_bounds(point):
            continue
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        if int(prm._height_np[x, y]) != 0 or int(prm._world_height_np[x, y]) != 0:
            continue

        footprint = _blocker_footprint_mask(prm, x, y, blocker_size_m)
        if prm._padding_np[footprint].any() or not prm._world_free_np[footprint].all():
            continue

        tangent = path_h[min(idx + 1, n - 1), :2] - path_h[max(idx - 1, 0), :2]
        norm = float(np.linalg.norm(tangent))
        if norm < 1e-6:
            continue
        normal = np.array([-tangent[1], tangent[0]]) / norm
        side_counts = []
        for sign in (-1.0, 1.0):
            count = 0
            for step in range(footprint_radius_cells, max(rows, cols)):
                px = int(round(x + sign * normal[0] * step))
                py = int(round(y + sign * normal[1] * step))
                if px < 0 or py < 0 or px >= rows or py >= cols or not prm._world_free_np[px, py]:
                    break
                count += 1
            side_counts.append(count)
        if max(side_counts) < side_required_cells:
            continue

        if with_alternative and hasattr(prm, "local_world_reference_paths"):
            routes = prm.local_world_reference_paths(
                path_h,
                extra_obstacle_mask=footprint,
                clearance_m=EPISODE_BLOCKER_CLEARANCE_M,
                tube_radius_m=EPISODE_BLOCKER_LOCAL_TUBE_M,
                both_sides=True,
            )
            if routes:
                alt = routes[1] if len(routes) > 1 else None
                return idx, routes[0], alt
            continue
        world_path = prm.local_world_reference_path(
            path_h,
            extra_obstacle_mask=footprint,
            clearance_m=EPISODE_BLOCKER_CLEARANCE_M,
            tube_radius_m=EPISODE_BLOCKER_LOCAL_TUBE_M,
        )
        if world_path is not None:
            if with_alternative:
                return idx, world_path, None
            return idx, world_path
    return None


class BucketSuccessTracker:
    """Rolling per-bucket success rates for training diagnostics.

    Buckets are conditioned on the episode's environment at reset (terrain label / path elevation /
    blocker placement), while the outcome is the actual termination success (1 = goal dwell
    completed, 0 = timeout / fall / flip / dwell failure). Each bucket keeps its own fixed-size
    window so changing sample counts (e.g. blocker probability curriculum) do not bias the rates.
    """

    BUCKETS = (
        "stairs",
        "stairs_up",
        "stairs_down",
        "stairs_flat",
        "blocker",
        "blocker_near",
        "no_blocker",
        "invalid_path",
    )

    def __init__(self, window_episodes: int = BUCKET_SUCCESS_WINDOW_EPISODES):
        self.window = max(1, int(window_episodes))
        self.buffers = {bucket: deque(maxlen=self.window) for bucket in self.BUCKETS}

    def record(self, bucket: str, success: bool) -> None:
        if bucket in self.buffers:
            self.buffers[bucket].append(1.0 if success else 0.0)

    def rate(self, bucket: str) -> float:
        values = self.buffers.get(bucket)
        if not values:
            return 0.0
        return float(sum(values) / len(values))

    def count(self, bucket: str) -> int:
        values = self.buffers.get(bucket)
        return len(values) if values is not None else 0


def classify_terrain_tiles(terrain) -> list[str]:
    """Classify each terrain tile as doors / stairs / pits / maze / non_maze.

    Mirrors `eval_policy.py::classify_tiles` so the training-side bucket names and the deterministic
    evaluation's per-tile buckets mean the same thing. The terrain generator records the door and
    stair platform masks explicitly; only the remaining tiles use the height-field heuristic
    (pits below ground, maze by wall density).
    """
    heights = getattr(terrain, "_height_field_visual", None)
    if heights is None:
        return ["all"]
    platform_mask = getattr(terrain, "_height_field_platform_mask", None)
    door_points = getattr(terrain, "_height_field_door_points", None)
    labels: list[str] = []
    for i, tile in enumerate(heights):
        if door_points is not None and float(door_points[i, 0, 0]) >= 0:
            labels.append("doors")
            continue
        if platform_mask is not None and float(platform_mask[i].float().mean()) >= 0.01:
            labels.append("stairs")
            continue
        h = tile.detach().cpu().numpy() if hasattr(tile, "detach") else np.asarray(tile)
        pit_frac = float((h < 0).mean())
        wall_frac = float((h > 10).mean())
        if pit_frac >= 0.01:
            labels.append("pits")
        elif wall_frac >= 0.12:
            labels.append("maze")
        else:
            labels.append("non_maze")
    return labels


class RobotNavigationGoalCommand(CommandTerm):
    """Command generator for robot navigation goal positions.

    Samples goal and spawn positions from terrain-provided valid_mask.
    """
    cfg: RobotNavigationGoalCommandCfg

    def __init__(self, cfg: RobotNavigationGoalCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.env = env
        self.robot: Articulation = env.scene[cfg.asset_name]

        # Terrain configuration
        terrain_cfg = env.scene.terrain.cfg.terrain_generator
        self.num_terrain_rows = terrain_cfg.num_rows
        self.num_terrain_cols = terrain_cfg.num_cols
        self.terrain_size = terrain_cfg.size[0]
        self.terrain_size_y = terrain_cfg.size[1]

        # Initialize buffers
        self._init_command_buffers()
        self._init_tracking_buffers()
        self._init_standstill_buffers()
        self._init_detour_diagnostics()
        self._init_metrics()
        self._init_success_buckets()

        # Position sampling (lazy initialization)
        self._sampling_initialized = False
        self._position_sampler: Optional[PositionSampler] = None
        self.paths_manager: Optional[MultiPath] = None
        self._blocker_assets = []
        self._blocker_sizes = []
        if episode_blocker_prop_enabled():
            scene_keys = self.env.scene.keys()
            for k, side in enumerate(blocker_size_classes()):
                name = blocker_asset_name(k)
                if name in scene_keys:
                    self._blocker_assets.append(self.env.scene[name])
                    self._blocker_sizes.append(float(side))
            if not self._blocker_assets and "episode_blocker" in scene_keys:
                # Legacy single fixed-size blocker (tests / old scene configs).
                self._blocker_assets.append(self.env.scene["episode_blocker"])
                self._blocker_sizes.append(0.6)
        self._episode_blocker_enabled = episode_blocker_prop_enabled() and bool(self._blocker_assets)

    def _init_command_buffers(self):
        """Initialize command state buffers."""
        # Goal in body frame: [direction_x, direction_y, direction_z, log_distance]
        self.goal_command_body = torch.zeros(self.num_envs, 4, device=self.device)
        self.goal_command_body_unscaled = torch.ones(self.num_envs, 3, device=self.device)

        # World frame positions
        self.goal_position_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.goal_position_world[:, 2] = 0.5

        self.spawn_position_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.spawn_position_world[:, 2] = 0.5
        self.spawn_position_world[:, :2] = self.env.scene.env_origins[:, :2]

        self.spawn_heading_world = torch.zeros(self.num_envs, device=self.device)

    def _init_tracking_buffers(self):
        """Initialize goal tracking buffers."""
        # Consecutive steps inside the goal radius. Reset to 0 the moment the robot leaves the radius,
        # so "success" means actually stopping at the goal, not clipping its edge (see
        # `terminations.at_goal_navigation`).
        self.steps_at_goal = torch.zeros(self.num_envs, device=self.device)
        self.time_at_goal = torch.zeros(self.num_envs, device=self.device)
        self.required_steps_at_goal = int(round(GOAL_DWELL_TIME_S / self.env.step_dt))
        # v1.8 rev 4: manual bar override (`GO2W_DWELL_STEPS` -> cfg.required_steps_at_goal). The
        # dwell bar is raised by hand between training runs, so each stage can be judged by a
        # deterministic evaluation before the next one cuts `goal_dwell_progress`'s per-step price.
        if getattr(self.cfg, "required_steps_at_goal", None) is not None:
            self.required_steps_at_goal = max(int(self.cfg.required_steps_at_goal), 1)
        # v1.8 dwell curriculum state (`mdp/curriculums.py:dwell_steps_curriculum`). `None` means the
        # curriculum is off and `required_steps_at_goal` keeps its fixed value above - which is what
        # every Play/eval task and the B2W task need. Only the Go2W v1.8 training config registers the
        # term that takes this over.
        self.dwell_stage_idx: Optional[int] = None
        self.dwell_stage_episodes = 0
        self.dwell_run_episodes = 0
        # Exponential mean of `dwell_run_max / required_steps_at_goal` over finished episodes: the
        # fraction of the current bar an episode actually reached. This is the curriculum's promotion
        # signal, and it is comparable across stages because it is normalised by the bar.
        self.dwell_run_ema = 0.0
        # Single-step pulse on the step the dwell requirement is met. `goal_dwell_progress` reads
        # `steps_at_goal` instead (it pays partial credit); this pulse is kept for statistics only.
        self.goal_dwell_completed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Fraction of episodes whose clock ran out while the robot happened to be inside the radius.
        # Not a success under the v1.1 rule (a completion always ends the episode first), but a direct
        # measure of goal-hotel behaviour - reported as `Metrics/robot_goal/in_goal_at_timeout`.
        self.was_in_goal_at_timeout = torch.zeros(self.num_envs, device=self.device)

        self.initial_distance_to_goal = torch.zeros(self.num_envs, device=self.device)
        self.distance_to_goal = torch.zeros(self.num_envs, device=self.device)
        self.closest_distance_to_goal = torch.zeros(self.num_envs, device=self.device)

        self.total_distance_traveled = torch.zeros(self.num_envs, device=self.device)
        self.previous_position = torch.zeros(self.num_envs, 3, device=self.device)

        self.goal_reach_count = torch.zeros(self.num_envs, device=self.device)
        self.success_tracker = SuccessRateTracker(self.num_envs, self.device, buffer_size=10)
        self.success_rate_buffer = torch.full((self.num_envs, 10), -1.0, device=self.device)

        # One cached copy of `MultiPath.get_all_path_metrics()`, produced exactly once per step in
        # `_update_command` (the call is stateful - see its docstring) and shared by every consumer.
        self._cached_path_dist: Optional[torch.Tensor] = None
        self._cached_path_progress: Optional[torch.Tensor] = None

    def _init_standstill_buffers(self):
        """Windowed standstill state (v1.5-F3c), consumed by `rewards.standstill_penalty`."""
        self._standstill_ref_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self._standstill_ref_yaw = torch.zeros(self.num_envs, device=self.device)
        # 1.0 while the last closed window elapsed without net motion; the reward term reads this
        # every step, so a standstill that spans several windows is penalised on each of them.
        self.standstill_active = torch.zeros(self.num_envs, device=self.device)
        # What the last window decided on - logged so the thresholds can be set from data.
        self._standstill_disp = torch.zeros(self.num_envs, device=self.device)
        self._standstill_dyaw = torch.zeros(self.num_envs, device=self.device)
        # Steps of the current episode spent under an active standstill (for `standstill_frac`).
        self._standstill_steps = torch.zeros(self.num_envs, device=self.device)

    def _init_detour_diagnostics(self):
        """Initialize observation-only counters for the autonomous-detour baseline."""
        self._diag_paid_m_valid = torch.zeros(self.num_envs, device=self.device)
        self._diag_paid_m_invalid = torch.zeros(self.num_envs, device=self.device)
        self._diag_blocked_steps = torch.zeros(self.num_envs, device=self.device)
        self._diag_invalid_nearest_steps = torch.zeros(self.num_envs, device=self.device)
        self._diag_valid_nearest_steps = torch.zeros(self.num_envs, device=self.device)
        self._diag_blocked_standstill_steps = torch.zeros(self.num_envs, device=self.device)
        self._diag_detour_distance = torch.zeros(self.num_envs, device=self.device)
        self._diag_block_dist_min = torch.full((self.num_envs,), float("inf"), device=self.device)
        self._diag_blocked_seen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._diag_rejoined = torch.zeros(self.num_envs, device=self.device)
        self._diag_jump_steps = torch.zeros(self.num_envs, device=self.device)
        self._diag_jump_paid_m = torch.zeros(self.num_envs, device=self.device)
        self._diag_unpaid_disp_m = torch.zeros(self.num_envs, device=self.device)

    def _reset_detour_diagnostics(self, env_ids: Sequence[int]):
        """Reset the Phase 0 counters for environments starting a new episode."""
        self._diag_paid_m_valid[env_ids] = 0.0
        self._diag_paid_m_invalid[env_ids] = 0.0
        self._diag_blocked_steps[env_ids] = 0.0
        self._diag_invalid_nearest_steps[env_ids] = 0.0
        self._diag_valid_nearest_steps[env_ids] = 0.0
        self._diag_blocked_standstill_steps[env_ids] = 0.0
        self._diag_detour_distance[env_ids] = 0.0
        self._diag_block_dist_min[env_ids] = float("inf")
        self._diag_blocked_seen[env_ids] = False
        self._diag_rejoined[env_ids] = 0.0
        self._diag_jump_steps[env_ids] = 0.0
        self._diag_jump_paid_m[env_ids] = 0.0
        self._diag_unpaid_disp_m[env_ids] = 0.0

    def _update_detour_diagnostics(self):
        """Accumulate blocked/payment/rejoin diagnostics without changing any control state."""
        pm = self.paths_manager
        if pm is None:
            return

        paid_valid, paid_invalid = pm.get_last_paid_breakdown()
        jump_over_invalid, jump_paid, unpaid_disp = pm.get_last_settlement_diagnostics()
        self._diag_jump_steps += jump_over_invalid.float()
        self._diag_jump_paid_m += torch.clamp(jump_paid, min=0.0)
        self._diag_unpaid_disp_m = torch.maximum(self._diag_unpaid_disp_m, unpaid_disp)
        nearest_passable = pm.get_nearest_passable()
        # Use the same `relax_at_nearest` flag that the Phase 1 heading/standstill gates will use.
        # `seg_passable` alone is too narrow: the two-sided relax dilation also covers the valid
        # neighbour where a 1-2 m detour starts. The paid valid/invalid split remains tied to the
        # physically passable nearest segment.
        blocked = pm.get_relax_at_nearest()
        self._diag_paid_m_valid += torch.clamp(paid_valid, min=0.0)
        self._diag_paid_m_invalid += torch.clamp(paid_invalid, min=0.0)
        self._diag_invalid_nearest_steps += (~nearest_passable).float()
        self._diag_valid_nearest_steps += nearest_passable.float()
        self._diag_blocked_steps += blocked.float()
        self._diag_blocked_standstill_steps += (blocked & self.standstill_active.gt(0.0)).float()
        self._diag_block_dist_min = torch.minimum(self._diag_block_dist_min, pm.get_block_distance())

        distance = self._cached_path_dist
        if distance is not None:
            self._diag_detour_distance = torch.maximum(
                self._diag_detour_distance,
                torch.where(blocked, distance, torch.zeros_like(distance)),
            )

        # A rejoin is the first transition from the relaxed neighbourhood back to the strict path in
        # this episode. It is a binary episode metric; repeated blocked events still count once.
        self._diag_rejoined = torch.maximum(
            self._diag_rejoined,
            (self._diag_blocked_seen & ~blocked).float(),
        )
        self._diag_blocked_seen = blocked.clone()

    def _sync_detour_metrics(self):
        """Mirror the Phase 0 counters into the standard metrics tensor dictionary."""
        total_paid = self._diag_paid_m_valid + self._diag_paid_m_invalid
        steps = torch.clamp(self.env.episode_length_buf.float(), min=1.0)
        blocked_steps = torch.clamp(self._diag_blocked_steps, min=1.0)
        # Copy rather than alias: `reset()` reads these metrics and then zeros the target tensors.
        # Aliasing the counters would zero the episode totals before `extras` could report them.
        self.metrics["paid_m_valid"].copy_(self._diag_paid_m_valid)
        self.metrics["paid_m_invalid"].copy_(self._diag_paid_m_invalid)
        self.metrics["invalid_nearest_step_frac"].copy_(self._diag_invalid_nearest_steps / steps)
        self.metrics["paid_m_invalid_per_step"].copy_(
            self._diag_paid_m_invalid
            / torch.clamp(self._diag_invalid_nearest_steps, min=1.0)
        )
        self.metrics["paid_m_valid_per_step"].copy_(
            self._diag_paid_m_valid / torch.clamp(self._diag_valid_nearest_steps, min=1.0)
        )
        self.metrics["invalid_payment_share"].copy_(
            torch.where(
                total_paid > 0.0,
                self._diag_paid_m_invalid / torch.clamp(total_paid, min=1e-6),
                torch.zeros_like(total_paid),
            )
        )
        self.metrics["blocked_step_frac"].copy_(self._diag_blocked_steps / steps)
        self.metrics["blocked_standstill_frac"].copy_(
            torch.where(
                self._diag_blocked_steps > 0.0,
                self._diag_blocked_standstill_steps / blocked_steps,
                torch.zeros_like(self._diag_blocked_steps),
            )
        )
        self.metrics["detour_distance"].copy_(self._diag_detour_distance)
        self.metrics["rejoin"].copy_(self._diag_rejoined)
        self.metrics["dist_block_min"].copy_(
            torch.where(
                torch.isfinite(self._diag_block_dist_min),
                self._diag_block_dist_min,
                torch.full_like(self._diag_block_dist_min, -1.0),
            )
        )
        self.metrics["jump_over_invalid_frac"].copy_(self._diag_jump_steps / steps)
        self.metrics["jump_paid_m"].copy_(self._diag_jump_paid_m)
        self.metrics["unpaid_disp_m"].copy_(self._diag_unpaid_disp_m)

    def _init_metrics(self):
        """Initialize performance metrics."""
        self.metrics["velocity_toward_goal"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["velocity_magnitude"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["success_rate"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["distance_to_path"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["path_progress"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["standstill_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["standstill_disp_m"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["standstill_dyaw_rad"] = torch.zeros(self.num_envs, device=self.device)
        # v1.8: longest dwell-eligible streak this episode. Saturates at `required_steps_at_goal`
        # because the success termination ends the episode the moment the streak reaches it; the
        # headroom *above* the bar is only measurable on the evaluation side, with
        # `eval_policy.py --no_dwell_termination`.
        self.metrics["dwell_run_max"] = torch.zeros(self.num_envs, device=self.device)
        # 1 for an episode that was still unplannable after `A_STAR_RESAMPLE_TRIES` re-draws, i.e.
        # whose goal or spawn sits in a part of the tile's free space no path reaches. Kept separate
        # from `a_star_failed_frac` (which reflects the *final* rebuild and is 0 after a successful
        # retry) so the terrain problem stays visible while it stops costing rollouts.
        self.metrics["a_star_unplannable_frac"] = torch.zeros(self.num_envs, device=self.device)
        # 1 when the final path came from the cell-grid fallback rather than a PRM search. This must
        # remain exactly 0 in `GO2W_ASTAR_MODE=prm_only`.
        self.metrics["a_star_grid_fallback_frac"] = torch.zeros(self.num_envs, device=self.device)
        # Phase 0 autonomous-detour instrumentation. `blocked_episode` (defined in `_update_metrics`)
        # says the planned path contains a pushed segment; these metrics describe what happened when
        # the robot projected into its relaxed neighbourhood.
        self.metrics["paid_m_valid"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["paid_m_invalid"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["invalid_nearest_step_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["paid_m_invalid_per_step"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["paid_m_valid_per_step"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["invalid_payment_share"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["blocked_step_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["blocked_standstill_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["detour_distance"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["rejoin"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["path_through_blocker_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["dist_block_min"] = torch.full((self.num_envs,), -1.0, device=self.device)
        self.metrics["jump_over_invalid_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["jump_paid_m"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["unpaid_disp_m"] = torch.zeros(self.num_envs, device=self.device)
        # Rolling per-bucket success rates (logged every reset; refreshed from the persistent
        # tracker in `_update_metrics` so the reset-time zeroing does not wipe them mid-episode).
        for bucket in BucketSuccessTracker.BUCKETS:
            self.metrics[f"success_{bucket}"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics[f"n_{bucket}"] = torch.zeros(self.num_envs, device=self.device)
        # World-path teacher diagnostics (case A = prop blocker route, case B = clean route for
        # invalid/noisy nominal paths, both training-only privileged references).
        self.metrics["world_path_teacher_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["case_b_teacher_frac"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["invalid_path_episode"] = torch.zeros(self.num_envs, device=self.device)
        # Sampled blocker footprint side (m) of this episode; 0 when no blocker was placed.
        self._episode_blocker_size = torch.zeros(self.num_envs, device=self.device)
        self.metrics["blocker_size"] = torch.zeros(self.num_envs, device=self.device)

    def _init_success_buckets(self):
        """Initialize per-episode terrain/blocker bucket state and rolling success tracker."""
        self._success_buckets = BucketSuccessTracker(BUCKET_SUCCESS_WINDOW_EPISODES)
        self._terrain_class_labels: Optional[list[str]] = None
        self._episode_is_stairs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._episode_stairs_dir = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._episode_has_blocker = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._episode_has_invalid_path = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._episode_case_b_teacher = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _get_terrain_labels(self) -> list[str]:
        if getattr(self, "_terrain_class_labels", None) is None:
            try:
                self._terrain_class_labels = classify_terrain_tiles(self.env.scene.terrain)
            except Exception:
                self._terrain_class_labels = ["all"]
        return self._terrain_class_labels

    def _assign_success_buckets(self, env_ids: torch.Tensor, terrain_indices: torch.Tensor) -> None:
        """Record the new episode's terrain / stair direction / blocker buckets.

        Called at the end of `_sample_and_place` after the path and any episode blockers are rebuilt,
        so a placement retry overwrites the attempt that failed the A* check.
        """
        if not hasattr(self, "_episode_is_stairs"):
            return
        labels = self._get_terrain_labels()
        n = len(env_ids)
        is_stairs = torch.zeros((n,), dtype=torch.bool, device=self.device)
        for j, tile in enumerate(terrain_indices.tolist()):
            if 0 <= int(tile) < len(labels) and labels[int(tile)] == "stairs":
                is_stairs[j] = True
        self._episode_is_stairs[env_ids] = is_stairs

        dirs = torch.zeros((n,), dtype=torch.long, device=self.device)
        paths_w = getattr(self.paths_manager, "paths_w", None)
        if paths_w is not None and n > 0:
            dz = paths_w[env_ids, -1, 2] - paths_w[env_ids, 0, 2]
            dirs = torch.where(
                dz > STAIR_DZ_THRESHOLD_M,
                torch.ones_like(dirs),
                torch.where(dz < -STAIR_DZ_THRESHOLD_M, torch.full_like(dirs, 2), dirs),
            )
        self._episode_stairs_dir[env_ids] = dirs

        mask = getattr(self.paths_manager, "world_blocker_mask", None)
        if mask is not None:
            self._episode_has_blocker[env_ids] = mask[env_ids].any(dim=1)
        else:
            self._episode_has_blocker[env_ids] = False

        seg_passable = getattr(self.paths_manager, "seg_passable", None)
        if seg_passable is not None:
            invalid = ~seg_passable[env_ids]
            if mask is not None:
                invalid = invalid & ~mask[env_ids]
            self._episode_has_invalid_path[env_ids] = invalid.any(dim=1)
        else:
            self._episode_has_invalid_path[env_ids] = False
        self._episode_case_b_teacher[env_ids] = False

    def _seed_case_b_world_paths(self, env_ids_tensor: torch.Tensor) -> None:
        """Seed the privileged teacher route for case B (invalid/noisy nominal paths).

        Case A (episode_prop) stores the local H_world reference in `_place_episode_blocker`.
        Case B has no local valid path: the nominal path clips a wall / noise and `seg_passable` is
        False without a blocker event. A clean H_world reference is built by
        `Prm.local_world_reference_path`: it repairs only the invalid segments with a local cell-A*
        bypass inside `EPISODE_BLOCKER_LOCAL_TUBE_M` of the nominal polyline and keeps the nominal
        prefix/suffix, so the teacher stays where the actor is actually looking (the old full
        spawn->goal A* could jump to a different corridor). The actor still sees only the nominal
        local path + depth; this does not add any privileged input to the deployed policy.
        """
        world_paths = getattr(self, "world_paths", None)
        if not hasattr(self, "_episode_case_b_teacher"):
            return
        self._episode_case_b_teacher[env_ids_tensor] = False
        if world_paths is None or self.paths_manager is None:
            return
        for env_id in env_ids_tensor.tolist():
            if bool(world_paths.active[env_id]):
                continue
            if not bool(self._episode_has_invalid_path[env_id]):
                continue
            gp = self.paths_manager.paths[int(env_id)]
            path_h = np.asarray(gp.path, dtype=np.float64)
            if path_h.ndim != 2 or path_h.shape[0] < 2:
                continue
            clean_h = gp.prm.local_world_reference_path(
                path_h,
                extra_obstacle_mask=None,
                clearance_m=EPISODE_BLOCKER_CLEARANCE_M,
                tube_radius_m=EPISODE_BLOCKER_LOCAL_TUBE_M,
            )
            if clean_h is None or len(clean_h) < 2:
                continue
            world_pts = gp.prm.rescale_points_to_world(
                torch.as_tensor(clean_h, dtype=torch.float32, device=self.device)
            )
            if world_pts.shape[0] > world_paths.max_points:
                continue
            world_paths.set(int(env_id), world_pts)
            self._episode_case_b_teacher[env_id] = True

    def _refresh_bucket_metrics(self) -> None:
        tracker = getattr(self, "_success_buckets", None)
        if tracker is None:
            return
        for bucket in BucketSuccessTracker.BUCKETS:
            rate_key = f"success_{bucket}"
            count_key = f"n_{bucket}"
            if rate_key in self.metrics:
                self.metrics[rate_key].fill_(tracker.rate(bucket))
            if count_key in self.metrics:
                self.metrics[count_key].fill_(float(tracker.count(bucket)))

    def _record_success_buckets(self, env_ids: Sequence[int] | torch.Tensor | slice) -> None:
        """Fold finished episodes' outcomes into the per-terrain / per-blocker rolling windows.

        Runs in `reset()` before `_resample` clears the old episode's diagnostics. The outcome is
        read from `SuccessRateTracker` (the termination-time 1/0 written by `goal_reached_buffer`),
        not the reset-step `in_goal` observation, so it matches `early_termination`'s success rule.
        Startup `env.reset()` (episode_length_buf == 0) is not counted.
        """
        tracker = getattr(self, "_success_buckets", None)
        if tracker is None:
            return
        if isinstance(env_ids, torch.Tensor):
            ids = env_ids.to(device=self.device, dtype=torch.long)
        elif isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        finished = self.env.episode_length_buf[ids] > 0
        if not bool(finished.any()):
            return
        ids = ids[finished]
        buf = self.success_tracker.buffer
        buf_size = int(buf.shape[1])
        write_idx = self.success_tracker.write_index[ids]
        has_result = write_idx > 0
        last = (write_idx - 1).clamp(min=0) % max(buf_size, 1)
        success = buf[ids, last] > 0

        is_stairs = self._episode_is_stairs[ids]
        stairs_dir = self._episode_stairs_dir[ids]
        has_blocker = self._episode_has_blocker[ids]
        blocked_steps = self._diag_blocked_steps[ids]
        dist_min = self._diag_block_dist_min[ids]
        near = (
            has_blocker
            & (blocked_steps > 0)
            & torch.isfinite(dist_min)
            & (dist_min >= 0)
            & (dist_min < BLOCKER_NEAR_M)
        )
        for j, env_id in enumerate(ids.tolist()):
            if not bool(has_result[j]):
                continue
            ok = bool(success[j])
            if bool(is_stairs[j]):
                tracker.record("stairs", ok)
                d = int(stairs_dir[j].item())
                tracker.record("stairs_up" if d == 1 else ("stairs_down" if d == 2 else "stairs_flat"), ok)
            if bool(has_blocker[j]):
                tracker.record("blocker", ok)
                if bool(near[j]):
                    tracker.record("blocker_near", ok)
            else:
                tracker.record("no_blocker", ok)
            if bool(self._episode_has_invalid_path[ids[j]]):
                tracker.record("invalid_path", ok)
        self._refresh_bucket_metrics()

    # =========================================================================
    # Command Interface
    # =========================================================================

    def __str__(self) -> str:
        return f"NavigationGoalCommand:\n\tCommand dimension: {tuple(self.command.shape[1:])}\n"

    @property
    def command(self) -> torch.Tensor:
        return self.goal_command_body

    def _get_unscaled_command(self) -> torch.Tensor:
        return self.goal_command_body_unscaled

    def _require_paths_manager(self) -> Optional[MultiPath]:
        """Return the path manager, initializing it lazily if observations are read before the first reset."""
        if self.paths_manager is None:
            try:
                self._initialize_position_sampling()
            except Exception:
                pass
        return self.paths_manager

    def get_path(self) -> torch.Tensor:
        """The current global path for every env, in body frame: `(num_envs, num_smooth_points, 4)`
        = `(direction_xyz, log_distance)` per waypoint."""
        pm = self._require_paths_manager()
        if pm is not None:
            return pm.get_all_tensors()
        num_pts = getattr(self.cfg.path_cfg, "num_smooth_points", 15)
        return torch.zeros((self.num_envs, num_pts, 4), dtype=torch.float32, device=self.device)

    def get_path_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Distance to path and progress-along-path, both `(num_envs,)`.

        Returns the value cached by the single `MultiPath.get_all_path_metrics()` call made in
        `_update_command` this step. `MultiPath.get_all_path_metrics` consumes its own state and is
        therefore *not* safe to call twice; every consumer (rewards, observations, logging) goes
        through this cached accessor instead. If nothing has been cached yet (the very first step),
        it computes once and keeps the result.
        """
        if self._cached_path_dist is None:
            self._refresh_path_metrics()
        return self._cached_path_dist, self._cached_path_progress

    # ------------------------------------------------------------------
    # 2026-12-14 (changes 2/3): reward reference on the privileged world path.
    # The actor never sees these values; on prop episodes the reward pays progress along the full
    # H_world route, so the detour has a dense positive signal. Inactive envs fall back to the
    # nominal path, which keeps every non-prop episode bit-for-bit unchanged.
    # ------------------------------------------------------------------

    def get_reward_path_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        dist, progress = self.get_path_metrics()
        world_paths = getattr(self, "world_paths", None)
        if world_paths is None:
            return dist, progress
        active = world_paths.active
        return (
            torch.where(active, world_paths.distance, dist),
            torch.where(active, world_paths.progress, progress),
        )

    def get_reward_path_local(
        self,
        horizon_m: float,
        num_points: int | None,
        include_start: bool,
        raw_log_distance: bool,
    ) -> torch.Tensor:
        if num_points is None:
            num_points = self.get_path().shape[1]
        nominal = self.get_path_local(horizon_m, num_points, include_start, raw_log_distance)
        world_paths = getattr(self, "world_paths", None)
        if world_paths is None:
            return nominal
        world = world_paths.encode_local(horizon_m, num_points, include_start, raw_log_distance)
        return torch.where(world_paths.active[:, None, None], world, nominal)

    def get_reward_path_tensor(self) -> torch.Tensor:
        nominal = self.get_path()
        world_paths = getattr(self, "world_paths", None)
        if world_paths is None:
            return nominal
        world = world_paths.encode_global(num_points=nominal.shape[1])
        return torch.where(world_paths.active[:, None, None], world, nominal)

    def get_reward_relax_at_nearest(self) -> torch.Tensor:
        relax = self.get_relax_at_nearest()
        world_paths = getattr(self, "world_paths", None)
        if world_paths is None:
            return relax
        return relax & ~world_paths.active

    def world_path_active(self) -> torch.Tensor:
        world_paths = getattr(self, "world_paths", None)
        if world_paths is None:
            num_envs = getattr(self, "num_envs", 1)
            device = getattr(self, "device", "cpu")
            return torch.zeros(num_envs, dtype=torch.bool, device=device)
        return world_paths.active

    def _refresh_path_metrics(self):
        """The single per-step `get_all_path_metrics()` call (see `get_path_metrics`).

        Timing note: `ManagerBasedRLEnv.step()` computes rewards *before* commands, so the value
        cached here is what the rewards read on the **next** step - a one-step lag on a dense shaping
        term. That is deliberate: computing the metrics inside a reward term instead would make them
        advance twice per step (once for the reward, once for the observation), and the metric is
        stateful.
        """
        pm = self._require_paths_manager()
        if pm is None:
            zeros = torch.zeros(self.num_envs, device=self.device)
            self._cached_path_dist, self._cached_path_progress = zeros, zeros.clone()
        else:
            self._cached_path_dist, self._cached_path_progress = pm.get_all_path_metrics()

    def get_path_local(
        self,
        horizon_m: float = 6.0,
        num_points: int | None = None,
        include_start: bool = True,
        raw_log_distance: bool = False,
        distances_m: list[float] | None = None,
    ) -> torch.Tensor:
        """Local body-frame path from the tracker forward `horizon_m` metres, `(num_envs, N, 4)`.

        `distances_m` samples explicit arc-length offsets instead of the uniform horizon; it is how
        the actor-local-only layout asks for 0.4-4.5 m in six points.
        """
        pm = self._require_paths_manager()
        if pm is None:
            num_pts = num_points or (len(distances_m) if distances_m else getattr(self.cfg.path_cfg, "num_smooth_points", 15))
            return torch.zeros((self.num_envs, num_pts, 4), dtype=torch.float32, device=self.device)
        return pm.get_path_local(horizon_m, num_points, include_start, raw_log_distance, distances_m)

    def get_relax_at_nearest(self) -> torch.Tensor:
        """Whether each env's nearest path segment is relaxed (post-obstacle) - see `MultiPath`."""
        pm = self._require_paths_manager()
        if pm is None:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return pm.get_relax_at_nearest()

    # =========================================================================
    # Position Sampling
    # =========================================================================

    def _initialize_position_sampling(self):
        """Initialize position sampling from terrain-provided masks."""
        if self._sampling_initialized:
            return

        # Get terrain data from scene.terrain (stored by patches system)
        terrain = self.env.scene.terrain

        # Check for height field data
        heights_raw = getattr(terrain, '_height_field_visual', None)
        valid_mask_raw = getattr(terrain, '_height_field_valid_mask', None)
        platform_mask_raw = getattr(terrain, '_height_field_platform_mask', None)
        spawn_mask_raw = getattr(terrain, '_height_field_spawn_mask', None)
        focus_mask_raw = getattr(terrain, '_height_field_focus_mask', None)

        if heights_raw is None or valid_mask_raw is None:
            raise ValueError(
                "No height field data found on terrain. "
                "Ensure add_goal=True is set in terrain configuration and patches are applied."
            )

        # Move to device
        heights = heights_raw.to(self.device)
        valid_mask = valid_mask_raw.to(self.device)

        # Platform mask defaults to empty if not provided
        if platform_mask_raw is not None:
            platform_mask = platform_mask_raw.to(self.device)
        else:
            platform_mask = torch.zeros_like(valid_mask)

        # Spawn mask defaults to valid_mask if not provided
        if spawn_mask_raw is not None:
            spawn_mask = spawn_mask_raw.to(self.device)
        else:
            spawn_mask = valid_mask  # Fall back to goal mask

        # Focus regions (v1.5-F); empty when the terrain has none
        if focus_mask_raw is not None:
            focus_mask = focus_mask_raw.to(self.device).bool()
        else:
            focus_mask = torch.zeros_like(valid_mask)

        # Get terrain configuration parameters
        terrain_cfg = self.env.scene.terrain.cfg.terrain_generator
        horizontal_scale = terrain_cfg.horizontal_scale
        # Note: border_width for height_field_to_mesh comes from sub-terrain config (HfTerrainBaseCfg),
        # NOT from TerrainGeneratorCfg. Sub-terrain configs default to border_width=0.0.
        # TerrainGeneratorCfg.border_width (e.g., 30.0) is for the outer grid border, not per-tile.
        sub_terrain_border_width = 0.0  # Default from HfTerrainBaseCfg

        # Create sampler with both goal (valid_mask) and spawn (spawn_mask) masks
        self._position_sampler = PositionSampler(
            heights=heights,
            valid_mask=valid_mask,
            platform_mask=platform_mask,
            terrain_size=self.terrain_size,
            horizontal_scale=horizontal_scale,
            device=self.device,
            spawn_mask=spawn_mask,
            border_width=sub_terrain_border_width,
            focus_mask=focus_mask,
        )

        self._sampling_initialized = True

        # v1.6-D: narrow-door tiles. `_height_field_door_points` holds, for every tile, the two
        # centerline nodes of its door in height-map cells (-1 rows where the tile has no door).
        # Store each door's centre in local tile metres, the frame `_resample_command` places
        # points in (the same frame the mask tables use).
        door_raw = getattr(terrain, "_height_field_door_points", None)
        num_terrains = int(heights.shape[0])
        self._door_centers = torch.zeros(num_terrains, 2, device=self.device)
        self._door_has = torch.zeros(num_terrains, dtype=torch.bool, device=self.device)
        if door_raw is not None and int(door_raw.shape[0]) == num_terrains:
            door = door_raw.to(self.device).float()
            center_cells = 0.5 * (door[:, 0, :2] + door[:, 1, :2])  # (num_terrains, 2)
            # The mesh adds at least one border vertex, so raw cell i sits at mesh vertex
            # i + border_pixels - the same offset `PositionSampler` applies to its mask indices.
            # Using the raw cell -> metre formula here instead put every door one cell (0.1 m) off
            # the opening (measured: on-axis endpoints read y = -0.10 relative to the door centre).
            border = float(getattr(self._position_sampler, "border_pixels", 0))
            self._door_centers[:, 0] = (
                (center_cells[:, 0] + border) * horizontal_scale - self.terrain_size / 2.0
            )
            self._door_centers[:, 1] = (
                (center_cells[:, 1] + border) * horizontal_scale - self.terrain_size_y / 2.0
            )
            self._door_has = (door[:, 0, 0] >= 0) & (door[:, 1, 0] >= 0)

        # Lazily build the PRM roadmap - one per terrain tile, shared by every env on that tile.
        # Guarded so a second RobotNavigationGoalCommand instance (there should only ever be one)
        # doesn't rebuild it.
        if not hasattr(self.env, "prm_manager"):
            setattr(self.env, "prm_manager", MultiPRM(self.cfg.prm_cfg, self.env))
        self.paths_manager = MultiPath(self.num_envs, self.cfg.path_cfg, self.env.prm_manager, self.device)
        # 2026-12-14 (changes 2/3): privileged full spawn->goal H_world reference path recorded at
        # prop placement. Off by default; only used by the critic path observation and the reward
        # reference, never by the actor.
        self.world_paths = (
            WorldPathTracker(
                self.num_envs,
                max_points=512,
                device=self.device,
                gate_m=float(getattr(self.cfg.path_cfg, "gate_world_path_m", self.cfg.path_cfg.gate_normal_m)),
            )
            if world_path_enabled()
            else None
        )
        if self.world_paths is not None:
            print("[world-path] privileged H_world reference ENABLED", flush=True)

    def _resolve_blocker_pool(self):
        """Return `(assets, sizes)` for the size-class pool (legacy single-asset fallback)."""
        assets = getattr(self, "_blocker_assets", None)
        sizes = getattr(self, "_blocker_sizes", None)
        if assets is not None and sizes is not None and len(assets) == len(sizes) and len(assets) > 0:
            return list(assets), list(sizes)
        try:
            asset = self.env.scene["episode_blocker"]
        except Exception:
            return [], []
        if asset is None:
            return [], []
        return [asset], [0.6]

    def _place_episode_blocker(self, env_ids_tensor: torch.Tensor, terrain_indices: torch.Tensor) -> None:
        """Place one randomised-size kinematic blocker per eligible path.

        Each reset attempt samples one size class from `GO2W_BLOCKER_SIZES` (default spans 0.2-2.0 m
        footprint side; height = side * 4/3) per environment. The chosen class's pre-spawned cuboid
        is teleported onto the path; all other classes are parked at z=-20. A path vertex is
        accepted only when its footprint fits the size class, has a >=1.2 m free side margin, and
        admits a local H_world reference detour inside the nominal tube.
        """
        world_paths = getattr(self, "world_paths", None)
        if world_paths is not None:
            # Every placement attempt starts from the nominal path; a retry that does not place
            # a blocker must not inherit the previous attempt's H_world route.
            world_paths.reset(env_ids_tensor)
        if hasattr(self, "_episode_blocker_size"):
            self._episode_blocker_size[env_ids_tensor] = 0.0
        if hasattr(self, "metrics") and "blocker_size" in self.metrics:
            self.metrics["blocker_size"][env_ids_tensor] = 0.0
        if not self._episode_blocker_enabled:
            return
        assets, sizes = self._resolve_blocker_pool()
        if not assets:
            return

        n = len(env_ids_tensor)
        place_probability = blocker_probability(self.cfg.path_cfg)
        place_mask = torch.rand((n,), device=self.device) < place_probability
        class_idx = torch.randint(0, len(sizes), (n,), device=self.device)
        attempts = min(max(1, blocker_placement_attempts()), len(sizes))
        if attempts > 1:
            # Primary class is still the uniform draw above; fallbacks are the next classes in
            # cyclic order, so every env gets `attempts` distinct classes and each class remains
            # equally likely at every position.
            class_candidates = torch.stack(
                [(class_idx + j) % len(sizes) for j in range(attempts)], dim=1
            )
        else:
            class_candidates = class_idx.unsqueeze(1)
        active_poses = torch.zeros((n, 7), device=self.device)
        active_poses[:, 2] = -20.0
        active_poses[:, 3] = 1.0
        chosen_class = torch.full((n,), -1, dtype=torch.long, device=self.device)
        chosen_size = torch.zeros((n,), dtype=torch.float32, device=self.device)
        vertices: list[int | None] = [None] * n
        terrain = self.env.scene.terrain
        door_points = getattr(terrain, "_height_field_door_points", None)
        stair_mask = getattr(terrain, "_height_field_stair_mask", None)
        blocker_eligible = getattr(terrain, "_height_field_blocker_eligible", None)

        for i, (env_id, tile_id) in enumerate(
            zip(env_ids_tensor.tolist(), terrain_indices.tolist(), strict=False)
        ):
            if not bool(place_mask[i]):
                continue
            if door_points is not None and float(door_points[tile_id, 0, 0]) >= 0:
                continue
            if stair_mask is not None and bool(stair_mask[tile_id].any()):
                continue
            if blocker_eligible is not None and not bool(blocker_eligible[tile_id].any()):
                continue

            gp = self.paths_manager.paths[int(env_id)]
            path_h = np.asarray(gp.path, dtype=np.float64)
            path_w = self.paths_manager.paths_w[int(env_id), : len(path_h)].cpu().numpy()
            for attempt in range(attempts):
                cls = int(class_candidates[i, attempt].item())
                size = float(sizes[cls])
                selected = select_episode_blocker_vertex(
                    gp, path_h, path_w, blocker_size_m=size, with_alternative=True
                )
                if selected is None:
                    continue
                if len(selected) == 3:
                    selected, world_path_h, alt_world_path_h = selected
                else:
                    selected, world_path_h = selected
                    alt_world_path_h = None
                if getattr(self, "world_paths", None) is not None:
                    world_pts = gp.prm.rescale_points_to_world(
                        torch.as_tensor(world_path_h, dtype=torch.float32, device=self.device)
                    )
                    if alt_world_path_h is not None:
                        alt_pts = gp.prm.rescale_points_to_world(
                            torch.as_tensor(alt_world_path_h, dtype=torch.float32, device=self.device)
                        )
                        if alt_pts.shape[0] <= self.world_paths.max_points:
                            self.world_paths.set_pair(int(env_id), world_pts, alt_pts)
                        else:
                            self.world_paths.set(int(env_id), world_pts)
                    else:
                        self.world_paths.set(int(env_id), world_pts)

                point = path_h[selected]
                x = int(round(float(point[0])))
                y = int(round(float(point[1])))
                ground_z = float(gp.prm.height_map[x, y].item()) * float(gp.prm.v_scale)
                active_poses[i, :2] = self.paths_manager.paths_w[int(env_id), selected, :2]
                active_poses[i, 2] = ground_z + 0.5 * blocker_height_m(size) + 0.01
                chosen_class[i] = cls
                chosen_size[i] = size
                vertices[i] = selected
                break

        placed = torch.tensor([v is not None for v in vertices], device=self.device)
        # Park inactive classes per environment, not at the world origin: writing thousands of
        # kinematic cuboids to the same point overflows PhysX broadphase found-lost pairs.
        try:
            origins = self.env.scene.env_origins[env_ids_tensor, :2].to(self.device)
        except Exception:
            origins = torch.zeros((n, 2), device=self.device)
        for k, asset in enumerate(assets):
            poses_k = torch.zeros((n, 7), device=self.device)
            poses_k[:, :2] = origins
            poses_k[:, 2] = -20.0 - 2.0 * float(k)
            poses_k[:, 3] = 1.0
            mine = placed & (chosen_class == k)
            if bool(mine.any()):
                poses_k[mine] = active_poses[mine]
            asset.write_root_pose_to_sim(poses_k, env_ids=env_ids_tensor)
            asset.write_root_velocity_to_sim(
                torch.zeros((n, 6), device=self.device), env_ids=env_ids_tensor
            )
        if hasattr(self, "_episode_blocker_size"):
            self._episode_blocker_size[env_ids_tensor] = chosen_size
        if hasattr(self, "metrics") and "blocker_size" in self.metrics:
            self.metrics["blocker_size"][env_ids_tensor] = chosen_size
        blocker_xy_world = [
            (float(active_poses[i, 0]), float(active_poses[i, 1]))
            if vertices[i] is not None
            else None
            for i in range(n)
        ]
        self.paths_manager.mark_episode_blocker(
            env_ids_tensor,
            vertices,
            blocker_xy_world,
            self.cfg.path_cfg,
            blocker_sizes_m=chosen_size.tolist(),
        )

    def _get_terrain_indices(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Get terrain indices for given environment IDs.

        The terrain index formula depends on the generation order:
        - curriculum=True:  column-major (row + col * num_rows)
        - curriculum=False: row-major (row * num_cols + col)

        Note: terrain_levels corresponds to row, terrain_types to column.
        """
        terrain = self.env.scene.terrain
        levels = terrain.terrain_levels[env_ids]  # row
        types = terrain.terrain_types[env_ids]    # col

        # Check if curriculum mode
        terrain_cfg = self.env.scene.terrain.cfg.terrain_generator
        if terrain_cfg.curriculum:
            # Column-major order (curriculum mode iterates: for col: for row:)
            return levels + types * self.num_terrain_rows
        else:
            # Row-major order (random mode uses np.unravel_index with (num_rows, num_cols))
            return levels * self.num_terrain_cols + types

    # =========================================================================
    # Command Sampling and Update
    # =========================================================================

    def sample_door_crossing(self, terrain_indices: torch.Tensor):
        """GOAL and SPAWN on opposite sides of a door tile's wall, one of four scenarios (v1.6-D).

        The wall runs along y at the tile centre with a single opening at `_door_centers`; both
        endpoints sit `door_cross_axial_m` from the wall plane on opposite sides, so the only way
        across is the opening. One of four layouts is drawn uniformly per row:

            0 straight      spawn (near, on axis)      -> goal (far, on axis)
            1 turn before    spawn (near, off axis)     -> goal (far, on axis)
            2 turn after     spawn (near, on axis)      -> goal (far, off axis)
            3 Z              spawn (near, +lateral)     -> goal (far, -lateral)

        Crossing direction and turn side are each drawn per row, so left and right turns and both
        approaches occur. The door tile is flat ground apart from the wall, so z is 0 everywhere;
        `_resample_command` adds the usual goal height and spawn clearance on top.

        Returns:
            ``(goal_x, goal_y, goal_z, spawn_x, spawn_y, spawn_z)`` in local tile metres.
        """
        n = terrain_indices.shape[0]
        centers = self._door_centers[terrain_indices]  # (n, 2), metres

        lo_a, hi_a = self.cfg.door_cross_axial_m
        lo_l, hi_l = self.cfg.door_cross_lateral_m
        axial = torch.empty(n, device=self.device).uniform_(lo_a, hi_a)
        lateral = torch.empty(n, device=self.device).uniform_(lo_l, hi_l)

        # Which side the spawn starts on (+1 / -1), and which side an off-axis endpoint takes.
        side = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        turn = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        scenario = torch.randint(0, 4, (n,), device=self.device)

        spawn_x = centers[:, 0] - side * axial
        goal_x = centers[:, 0] + side * axial
        spawn_y = centers[:, 1].clone()
        goal_y = centers[:, 1].clone()

        # Scenario 1 and 3 turn before the opening; 2 and 3 carry a lateral offset.
        spawn_y = torch.where((scenario == 1) | (scenario == 3), centers[:, 1] + turn * lateral, spawn_y)
        goal_y = torch.where(scenario == 2, centers[:, 1] + turn * lateral, goal_y)
        goal_y = torch.where(scenario == 3, centers[:, 1] - turn * lateral, goal_y)

        zeros = torch.zeros(n, device=self.device)
        return goal_x, goal_y, zeros, spawn_x, spawn_y, zeros

    def _resample_command(self, env_ids: Sequence[int]):
        """Sample new goal and spawn positions, re-drawing the ones A* cannot connect.

        Goal positions use valid_mask (smaller padding, robot just needs to reach).
        Spawn positions use spawn_mask (larger padding for robot body clearance).

        A* runs on the tile's roadmap, so it can only connect endpoints that lie in the same
        connected component of that roadmap - and the masks encode obstacle clearance, not
        connectivity. The historical mode re-draws only the goal up to `A_STAR_RESAMPLE_TRIES`
        attempts, with the spawn kept (see `_sample_and_place`).

        `GO2W_ASTAR_MODE=prm_only` is the strict ablation: each retry re-draws both endpoints and the
        reset never admits an episode whose PRM search failed. Exhausting the retry budget raises an
        error rather than silently starting a straight-fallback episode; such an episode would still
        enter the actor/critic rollout even when its progress reward was disabled.
        """
        self._initialize_position_sampling()
        strict_prm_only = astar_mode() == A_STAR_MODE_PRM_ONLY
        if strict_prm_only:
            raw_tries = os.environ.get(
                "GO2W_ASTAR_PRM_ONLY_RESAMPLE_TRIES", str(A_STAR_PRM_ONLY_RESAMPLE_TRIES)
            )
            try:
                resample_tries = int(raw_tries)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid GO2W_ASTAR_PRM_ONLY_RESAMPLE_TRIES={raw_tries!r}; expected an integer."
                ) from exc
            if resample_tries < 1:
                raise ValueError(
                    "GO2W_ASTAR_PRM_ONLY_RESAMPLE_TRIES must be at least 1."
                )
        else:
            resample_tries = A_STAR_RESAMPLE_TRIES

        if isinstance(env_ids, torch.Tensor):
            env_ids_tensor = env_ids.clone().to(device=self.device, dtype=torch.long)
        else:
            env_ids_tensor = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        # Reset tracking once for the whole reset; a retry only re-places the robot, it must not
        # re-open the episode's tracking state. `world_paths` is cleared per placement attempt in
        # `_place_episode_blocker` so a failed attempt cannot leave a stale route active.
        self._reset_tracking_state(env_ids)

        remaining = env_ids_tensor
        for attempt in range(resample_tries):
            # Historical mode keeps the first spawn and only redraws the goal. PRM-only mode redraws
            # the complete endpoint pair on every attempt: a spawn in a disconnected component is
            # invariant to any number of goal-only retries.
            remaining = remaining[
                self._sample_and_place(
                    remaining, resample_spawn=(strict_prm_only or attempt == 0)
                )
            ]
            if remaining.numel() == 0:
                break

        self.metrics["a_star_unplannable_frac"][env_ids_tensor] = 0.0
        if remaining.numel() > 0:
            self.metrics["a_star_unplannable_frac"][remaining] = 1.0
            if strict_prm_only:
                raise RuntimeError(
                    f"PRM-only A* could not connect {remaining.numel()} environment(s) after "
                    f"{resample_tries} paired redraws: env_ids={remaining.tolist()}. "
                    "Refusing to start straight-fallback episodes in the training rollout."
                )

    def _sample_and_place(
        self, env_ids_tensor: torch.Tensor, resample_spawn: bool = True
    ) -> torch.Tensor:
        """Draw a goal (and optionally a spawn) for these envs, teleport, rebuild their paths.

        `resample_spawn=False` keeps the spawn placed by the previous attempt and only draws a new
        goal. That is what an A*-failure retry does: a spawn in a narrow gap between a structure and
        the tile border is hard, but it is exactly the kind of place the policy should learn to get
        out of, so it stays in the distribution; a goal inside a sealed-off pocket is replaced.

        Returns a boolean mask over `env_ids_tensor`: True where A* could not connect the spawn to
        the goal (the path is the straight fallback).

        One exception: a door episode is *defined* by the two endpoints being on opposite sides of
        the wall. A goal-only retry therefore mirrors the new goal across the wall from the kept
        spawn instead of re-drawing the pair (`sample_door_crossing`), which would move the spawn.
        """
        # Tensor-indexing alias: every buffer write below must hit exactly these envs.
        env_ids = env_ids_tensor

        # Get terrain indices
        terrain_indices = self._get_terrain_indices(env_ids_tensor)

        # Terrain frame of each env's tile (world = tile origin + local metres).
        terrain = self.env.scene.terrain
        levels = terrain.terrain_levels[env_ids]
        types = terrain.terrain_types[env_ids]
        terrain_origins = terrain.terrain_origins[levels, types]

        # v1.5-F: a share of episodes draws its goal from the focus region (stair platform or gate
        # pocket) and its spawn from outside it, so the path *must* climb a staircase or squeeze
        # through a 1 m opening. The rest of the distribution is unchanged.
        focus_prob = float(getattr(self.cfg, "focus_goal_prob", 0.0))
        if focus_prob > 0.0:
            focus = torch.rand(len(env_ids_tensor), device=self.device) < focus_prob
        else:
            focus = None

        # Diagnostics/viewing: the mirror episodes start on the stair platform and drive *down*.
        # Default 0.0; the training distribution stays ascent-only.
        descent_prob = float(getattr(self.cfg, "descent_goal_prob", 0.0))
        if descent_prob > 0.0:
            descent = torch.rand(len(env_ids_tensor), device=self.device) < descent_prob
            if focus is not None:
                focus = focus & ~descent
        else:
            descent = None

        # Sample goal positions (from valid_mask with smaller padding). On a goal-only retry this
        # is the only thing that moves.
        goal_x, goal_y, goal_z = self._position_sampler.sample(terrain_indices, focus)
        if descent is not None and bool(descent.any()):
            # Reverse the two sides: goal outside the platform, spawn on it.
            goal_x, goal_y, goal_z = self._position_sampler.sample_outside_focus(
                terrain_indices, descent
            )

        # Sample spawn positions (from spawn_mask with larger padding for robot body). Skipped on a
        # goal-only retry: the robot is already standing at this episode's spawn.
        if resample_spawn:
            spawn_x, spawn_y, spawn_z = self._position_sampler.sample_spawn(terrain_indices, focus)
            if descent is not None and bool(descent.any()):
                spawn_x, spawn_y, spawn_z = self._position_sampler.sample_on_focus(
                    terrain_indices, descent
                )

        # v1.6-D: narrow-door episodes. Random sampling put the endpoints on opposite sides of the
        # wall only ~half the time (17/30 measured), so in the rest the door was scenery and the
        # episode a straight line. These episodes place them there by construction, with a mix of
        # straight and right-angle approaches (see `sample_door_crossing`).
        door_prob = float(getattr(self.cfg, "door_cross_prob", 0.0))
        if door_prob > 0.0:
            door_env = (torch.rand(len(env_ids_tensor), device=self.device) < door_prob) & (
                self._door_has[terrain_indices]
            )
            if bool(door_env.any()):
                d_goal_x, d_goal_y, d_goal_z, d_spawn_x, d_spawn_y, d_spawn_z = (
                    self.sample_door_crossing(terrain_indices)
                )
                goal_x = torch.where(door_env, d_goal_x, goal_x)
                goal_y = torch.where(door_env, d_goal_y, goal_y)
                goal_z = torch.where(door_env, d_goal_z, goal_z)
                if resample_spawn:
                    spawn_x = torch.where(door_env, d_spawn_x, spawn_x)
                    spawn_y = torch.where(door_env, d_spawn_y, spawn_y)
                    spawn_z = torch.where(door_env, d_spawn_z, spawn_z)
                else:
                    # Keep the spawn, so mirror the goal across the wall (the kept spawn's own side
                    # is already drawn): the episode still crosses, on the opposite side.
                    wall_x = self._door_centers[terrain_indices, 0]
                    kept_local_x = self.spawn_position_world[env_ids, 0] - terrain_origins[:, 0]
                    goal_x = torch.where(door_env, 2.0 * wall_x - kept_local_x, goal_x)

        # Update goal position
        self.goal_position_world[env_ids, 0] = terrain_origins[:, 0] + goal_x
        self.goal_position_world[env_ids, 1] = terrain_origins[:, 1] + goal_y
        height_offset = torch.rand(len(env_ids), device=self.device) * 0.6 + 0.2
        self.goal_position_world[env_ids, 2] = goal_z + height_offset

        # Everything below is about the spawn, so a goal-only retry leaves it untouched: the robot
        # stays where the episode placed it (same env origin, same yaw, same reference start).
        if resample_spawn:
            # Small spawn height offset to prevent clipping into terrain
            # Note: The robot's default_root_state already includes standing height (~0.5m)
            spawn_offset = 0.05

            # Update spawn/env origin
            terrain.env_origins[env_ids, 0] = terrain_origins[:, 0] + spawn_x
            terrain.env_origins[env_ids, 1] = terrain_origins[:, 1] + spawn_y
            terrain.env_origins[env_ids, 2] = spawn_z + spawn_offset

            # Track spawn position
            self.spawn_position_world[env_ids, 0] = terrain_origins[:, 0] + spawn_x
            self.spawn_position_world[env_ids, 1] = terrain_origins[:, 1] + spawn_y
            self.spawn_position_world[env_ids, 2] = spawn_z + spawn_offset

            # Reset events run before the command manager in ManagerBasedRLEnv._reset_idx, so the
            # robot was teleported to the *previous* episode's spawn above. Re-apply the root pose
            # now that this episode's spawn is known; otherwise the reference path (which starts
            # here) does not match where the robot actually is for this episode.
            default_root_state = self.robot.data.default_root_state[env_ids_tensor]
            root_pose = default_root_state[:, :7].clone()
            root_pose[:, :3] = default_root_state[:, :3] + terrain.env_origins[env_ids_tensor]
            yaw = (torch.rand((len(env_ids_tensor),), device=self.device) * 2.0 - 1.0) * math.pi
            yaw_delta = math_utils.quat_from_euler_xyz(
                torch.zeros_like(yaw), torch.zeros_like(yaw), yaw
            )
            root_pose[:, 3:7] = math_utils.quat_mul(default_root_state[:, 3:7], yaw_delta)
            self.robot.write_root_pose_to_sim(root_pose, env_ids=env_ids_tensor)
            self.robot.write_root_velocity_to_sim(
                torch.zeros((len(env_ids_tensor), 6), device=self.device), env_ids=env_ids_tensor
            )
            self.previous_position[env_ids_tensor] = self.spawn_position_world[env_ids_tensor]

        # Rebuild the global path for these environments: spawn -> goal, on their terrain tile's PRM.
        # Indexing with env_ids_tensor (not the raw env_ids parameter) since MultiPath.rebuild needs
        # a real, enumerable tensor of indices (env_ids here may be a slice, e.g. slice(None) on a
        # full reset).
        self.paths_manager.rebuild(
            self.cfg.path_cfg,
            starts=self.spawn_position_world[env_ids_tensor, :2],
            goals=self.goal_position_world[env_ids_tensor, :2],
            tile_ids=terrain_indices,
            env_ids=env_ids_tensor,
        )
        self._place_episode_blocker(env_ids_tensor, terrain_indices)
        self._assign_success_buckets(env_ids_tensor, terrain_indices)
        self._seed_case_b_world_paths(env_ids_tensor)
        # Refresh only the body-frame transform on the reset step, so the first critic observation
        # after reset is encoded with the new spawn pose. This must NOT call `update`: that is the
        # stateful per-step progress bookkeeping, and `_update_command` already runs it later in
        # the same step. Calling it here advanced the projection and ratcheted `s_reward`, then
        # `_update_command` saw zero movement and overwrote the progress with 0 for every active
        # env on every step that reset at least one env.
        if getattr(self, "world_paths", None) is not None:
            inv_pos, inv_rot = subtract_frame_transforms(
                self.robot.data.root_pos_w, self.robot.data.root_quat_w
            )
            self.world_paths.refresh_frame(inv_pos, inv_rot)

        # Initialize distance metrics (from the spawn the robot was just placed at)
        self.initial_distance_to_goal[env_ids] = torch.norm(
            self.spawn_position_world[env_ids] - self.goal_position_world[env_ids], dim=1
        )
        self.closest_distance_to_goal[env_ids] = self.initial_distance_to_goal[env_ids]

        return self.paths_manager.a_star_failed[env_ids_tensor].clone()

    def _reset_tracking_state(self, env_ids: Sequence[int]):
        """Reset tracking state for specified environments."""
        self.steps_at_goal[env_ids] = 0
        self.time_at_goal[env_ids] = 0
        self.goal_dwell_completed[env_ids] = False
        self.total_distance_traveled[env_ids] = 0.0
        self.previous_position[env_ids] = self.robot.data.root_pos_w[env_ids].clone()
        # A new episode opens a new standstill window (v1.5-F3c). The window's anchor position is
        # taken in `_update_standstill_state` on the reset step, i.e. after the robot has been
        # teleported to this episode's spawn (this hook runs before that teleport).
        self.standstill_active[env_ids] = 0.0
        self._standstill_steps[env_ids] = 0.0
        self._standstill_disp[env_ids] = 0.0
        self._standstill_dyaw[env_ids] = 0.0
        self._reset_detour_diagnostics(env_ids)

    def _update_command(self):
        """Update command in body frame."""
        # Path curricula (e.g. the blocking-event ramp) key off the training iteration, approximated
        # from the environment's global step counter. 16 = `num_steps_per_env` of both B2W runner
        # configurations; the ramp is coarse (2000 iterations), so this approximation is harmless.
        set_path_curriculum_iteration(int(getattr(self.env, "common_step_counter", 0)) // 16)

        # Transform goal to body frame
        inverse_pos, inverse_rot = subtract_frame_transforms(
            self.robot.data.root_pos_w,
            self.robot.data.root_quat_w
        )
        goal_in_body = transform_points(
            self.goal_position_world.unsqueeze(1),
            inverse_pos,
            inverse_rot
        ).squeeze(1)

        self.goal_command_body_unscaled = goal_in_body.clone()

        # Normalized direction and log distance
        distance = torch.norm(goal_in_body, dim=-1, keepdim=True)
        direction = goal_in_body / torch.clamp(distance, min=1e-6)
        log_distance = torch.log(distance + 1.0)

        self.goal_command_body[:, :3] = direction
        self.goal_command_body[:, 3:] = log_distance

        # Update the global path into the current body frame (runs every step; the path itself is
        # only rebuilt on episode reset, in _resample_command).
        self.paths_manager.update(
            inverse_pos, inverse_rot, self.robot.data.root_pos_w, self.robot.data.root_quat_w
        )
        if getattr(self, "world_paths", None) is not None:
            self.world_paths.update(inverse_pos, inverse_rot, self.robot.data.root_pos_w)

        # The one and only stateful metrics call for this step - see `get_path_metrics`.
        self._refresh_path_metrics()

        self._update_distance_tracking()
        self._update_standstill_state()
        self._update_detour_diagnostics()

    def _update_standstill_state(self):
        """Close a motion window every `standstill_window_s` and flag the ones that went nowhere.

        The window opens on the reset step (`episode_length_buf == 0`, set in `_reset_idx` before the
        command manager runs) and closes every `window` steps, so each environment is judged against
        its own anchor: no leakage across episodes and no partial window at the start of one.
        """
        window = max(1, int(round(self.cfg.standstill_window_s / self.env.step_dt)))
        step = self.env.episode_length_buf
        pos_xy = self.robot.data.root_pos_w[:, :2]
        yaw = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w)[2]

        self._standstill_steps += self.standstill_active

        anchor = step <= 0
        close = (step % window == 0) & (step > 0)
        if bool(anchor.any()):
            self._standstill_ref_xy[anchor] = pos_xy[anchor]
            self._standstill_ref_yaw[anchor] = yaw[anchor]
            self.standstill_active[anchor] = 0.0
        if not bool(close.any()):
            return

        disp, dyaw = window_displacement(pos_xy, yaw, self._standstill_ref_xy, self._standstill_ref_yaw)
        stalled = (
            (disp < self.cfg.standstill_displacement_m)
            & (dyaw < self.cfg.standstill_yaw_rad)
            & (self.distance_to_goal > self.cfg.standstill_goal_radius_m)
        )
        self._standstill_disp = torch.where(close, disp, self._standstill_disp)
        self._standstill_dyaw = torch.where(close, dyaw, self._standstill_dyaw)
        self.standstill_active = torch.where(close, stalled.float(), self.standstill_active)
        self._standstill_ref_xy = torch.where(close.unsqueeze(1), pos_xy, self._standstill_ref_xy)
        self._standstill_ref_yaw = torch.where(close, yaw, self._standstill_ref_yaw)

    def _update_distance_tracking(self):
        """Update distance metrics."""
        self.distance_to_goal = torch.norm(
            self.robot.data.root_pos_w - self.goal_position_world, dim=1
        )
        self.closest_distance_to_goal = torch.min(
            self.closest_distance_to_goal, self.distance_to_goal
        )

        step_distance = torch.norm(
            self.robot.data.root_pos_w - self.previous_position, dim=1
        )
        self.total_distance_traveled += step_distance
        self.previous_position = self.robot.data.root_pos_w.clone()

    def _resample_spawn_positions(self, env_ids: Sequence[int]):
        """Update spawn position tracking."""
        self.spawn_position_world[env_ids, :2] = self.env.scene.env_origins[env_ids, :2]

    # =========================================================================
    # Metrics and Reset
    # =========================================================================

    def _update_metrics(self):
        """Update performance metrics."""
        position_error = self.goal_position_world - self.robot.data.root_pos_w[:, :3]
        position_error_2d = position_error[:, :2]
        velocity_2d = self.robot.data.root_state_w[:, 7:9]

        self.metrics["velocity_magnitude"] = torch.norm(velocity_2d, dim=1)
        self.metrics["in_goal_at_timeout"] = self.was_in_goal_at_timeout

        direction_to_goal = position_error_2d / torch.clamp(torch.norm(position_error_2d, dim=1, keepdim=True), min=1e-6)
        self.metrics["velocity_toward_goal"] = (velocity_2d * direction_to_goal).sum(dim=1)
        self.metrics["success_rate"] = self.success_tracker.get_success_rate()
        self._refresh_bucket_metrics()
        world_paths = getattr(self, "world_paths", None)
        if world_paths is not None:
            self.metrics["world_path_teacher_frac"] = world_paths.active.float()
        else:
            self.metrics["world_path_teacher_frac"].zero_()
        self.metrics["case_b_teacher_frac"] = self._episode_case_b_teacher.float()
        self.metrics["invalid_path_episode"] = self._episode_has_invalid_path.float()
        if hasattr(self, "_episode_blocker_size"):
            self.metrics["blocker_size"] = self._episode_blocker_size.clone()

        # Path tracking diagnostics (from the cache filled in `_update_command`).
        if self._cached_path_dist is not None:
            self.metrics["distance_to_path"] = self._cached_path_dist
            self.metrics["path_progress"] = self._cached_path_progress

        # v1.5-F3c: is the robot actually going anywhere? `standstill_frac` is the training-side
        # analogue of the evaluation's `freeze_frac`; the other two are what the last closed window
        # was judged on, so the thresholds can be calibrated from these numbers instead of guessed.
        self.metrics["standstill_frac"] = self._standstill_steps / torch.clamp(
            self.env.episode_length_buf.float(), min=1.0
        )
        self.metrics["standstill_disp_m"] = self._standstill_disp
        self.metrics["standstill_dyaw_rad"] = self._standstill_dyaw
        # v1.8: running maximum of the consecutive dwell streak (written by
        # `terminations.at_goal_navigation` through `steps_at_goal`). Reported per episode at reset.
        self.metrics["dwell_run_max"] = torch.maximum(self.metrics["dwell_run_max"], self.steps_at_goal)
        self._sync_detour_metrics()

        # Path *quality* diagnostics, straight off the per-episode segment masks. `invalid_seg_frac`
        # is the assertion on path quality (dilation does not change it); `relax_frac` is the part of
        # the path the robot is deliberately allowed to cut. Mixing the two would hide real regressions.
        pm = self.paths_manager
        if pm is not None:
            self.metrics["invalid_seg_frac"] = (~pm.seg_passable).float().mean(dim=1)
            self.metrics["relax_frac"] = pm.relax_mask.float().mean(dim=1)
            self.metrics["pinch_frac"] = pm.pinch_mask.float().mean(dim=1)
            self.metrics["blocked_episode"] = pm.world_blocker_mask.any(dim=1).float()
            self.metrics["path_through_blocker_frac"] = pm.world_blocker_mask.float().mean(dim=1)
            # Share of episodes whose path is a straight spawn->goal fallback because A* could not
            # connect start to goal on that tile's roadmap. Such a path runs through walls, so the
            # episode teaches nothing about following a route - keep this near zero.
            self.metrics["a_star_failed_frac"] = pm.a_star_failed.float()
            self.metrics["a_star_grid_fallback_frac"] = pm.a_star_grid_fallback.float()

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        """Reset command generator and compute episode metrics."""
        metrics_obs = self.env.observation_manager.compute_group(group_name="metrics")
        success = metrics_obs["in_goal"][env_ids].squeeze(-1)
        failed = ~success

        # Update legacy success rate buffer
        self.success_rate_buffer[env_ids] = torch.roll(
            self.success_rate_buffer[env_ids], 1, dims=1
        )
        rate = success.float() - failed.float()
        rate[rate == 0] = -1
        self.success_rate_buffer[env_ids, 0] = rate

        # Reset command state
        if env_ids is None:
            env_ids = slice(None)

        # v1.8: the episode's final dwell streak, folded into the curriculum EMA (consumed by
        # `mdp/curriculums.py:dwell_steps_curriculum`). Two things matter here:
        #  * it must run BEFORE `_resample`, which zeroes `steps_at_goal`; and
        #  * it takes the max with the live `steps_at_goal` instead of trusting the metric alone.
        #    `at_goal_navigation` has already advanced the counter on this step (terminations run
        #    before `command_manager.compute`, which is where `Metrics/robot_goal/dwell_run_max` is
        #    refreshed), so the metric is one step short. Trusting it recorded a completing episode as
        #    `bar - 1`, capping the promotion fraction at `(bar-1)/bar`: measured 0.37 at a 3-step bar
        #    while `early_termination` reported 48 % of episodes completing, so the curriculum could
        #    never promote.
        self.metrics["dwell_run_max"] = torch.maximum(self.metrics["dwell_run_max"], self.steps_at_goal)
        run = self.metrics["dwell_run_max"][env_ids]
        # The startup `env.reset()` reaches here with `episode_length_buf == 0` for every env; those
        # are not finished episodes and must not count toward `min_episodes`.
        run = run[self.env.episode_length_buf[env_ids] > 0]
        if run.numel() > 0:
            bar = max(int(self.required_steps_at_goal), 1)
            batch = float((run / float(bar)).mean())
            alpha = min(0.5, run.numel() / DWELL_EMA_WINDOW_EPISODES)
            self.dwell_run_ema = (1.0 - alpha) * self.dwell_run_ema + alpha * batch
            self.dwell_run_episodes += int(run.numel())
            self.dwell_stage_episodes += int(run.numel())

        self.command_counter[env_ids] = 0
        self._record_success_buckets(env_ids)
        self._resample(env_ids)
        self._refresh_bucket_metrics()

        # Return mean metrics
        extras = {}
        for name, value in self.metrics.items():
            extras[name] = torch.mean(value[env_ids]).item()
            value[env_ids] = 0.0

        return extras

    # =========================================================================
    # Success/Failure Tracking
    # =========================================================================

    def update_success(self, at_goal: torch.Tensor):
        self.goal_reach_count += at_goal.int()

    def update_failures(self, failed: torch.Tensor):
        self.goal_reach_count -= failed.int()

    # =========================================================================
    # Visualization
    # =========================================================================

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            self._setup_visualizers()
        else:
            self._hide_visualizers()

    def _setup_visualizers(self):
        """Create visualization markers."""
        if not hasattr(self, "goal_marker"):
            cfg = CUBOID_MARKER_CFG.copy()
            cfg.prim_path = "/Visuals/Command/goal_position"
            cfg.markers["cuboid"].size = (0.2, 0.2, 0.2)
            cfg.markers["cuboid"].visual_material.diffuse_color = (0.0, 0.0, 1.0)
            self.goal_marker = VisualizationMarkers(cfg)

        if not hasattr(self, "spawn_marker"):
            cfg = CUBOID_MARKER_CFG.copy()
            cfg.prim_path = "/Visuals/Command/spawn_position"
            cfg.markers["cuboid"].size = (0.2, 0.2, 0.2)
            cfg.markers["cuboid"].visual_material.diffuse_color = (1.0, 0.5, 0.0)
            self.spawn_marker = VisualizationMarkers(cfg)

        if not hasattr(self, "desired_velocity_marker"):
            cfg = GREEN_ARROW_X_MARKER_CFG.copy()
            cfg.prim_path = "/Visuals/Command/desired_velocity"
            cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
            self.desired_velocity_marker = VisualizationMarkers(cfg)

        if not hasattr(self, "current_velocity_marker"):
            cfg = RED_ARROW_X_MARKER_CFG.copy()
            cfg.prim_path = "/Visuals/Command/current_velocity"
            cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
            self.current_velocity_marker = VisualizationMarkers(cfg)

        # One thin cuboid per path segment (x-length is scaled per segment in the callback), so the
        # complete planned path (A* + smoothing, resampled) is drawn as a polyline. Cyan keeps it
        # distinguishable from the blue goal and orange spawn cubes.
        if not hasattr(self, "path_marker"):
            cfg = CUBOID_MARKER_CFG.copy()
            cfg.prim_path = "/Visuals/Command/planned_path"
            cfg.markers["cuboid"].size = (1.0, 0.04, 0.04)
            cfg.markers["cuboid"].visual_material.diffuse_color = (0.0, 1.0, 1.0)
            self.path_marker = VisualizationMarkers(cfg)

        self.goal_marker.set_visibility(True)
        self.spawn_marker.set_visibility(True)
        self.desired_velocity_marker.set_visibility(True)
        self.current_velocity_marker.set_visibility(True)
        self.path_marker.set_visibility(True)

    def _hide_visualizers(self):
        for name in ["goal_marker", "spawn_marker", "desired_velocity_marker", "current_velocity_marker", "path_marker"]:
            if hasattr(self, name):
                getattr(self, name).set_visibility(False)

    def _debug_vis_callback(self, event):
        """Update visualization markers."""
        self.goal_marker.visualize(self.goal_position_world)
        self.spawn_marker.visualize(self.spawn_position_world)
        self._update_path_marker()

        arrow_position = self.robot.data.root_pos_w.clone()
        arrow_position[:, 2] += 0.5

        desired_scale, desired_quat = self._compute_velocity_arrow(
            self.command[:, :3], is_goal_direction=True
        )
        self.desired_velocity_marker.visualize(arrow_position, desired_quat, desired_scale)

        current_scale, current_quat = self._compute_velocity_arrow(
            self.robot.data.root_lin_vel_b, is_goal_direction=False
        )
        self.current_velocity_marker.visualize(arrow_position, current_quat, current_scale)

    def _update_path_marker(self):
        """Draw every env's planned global path in world frame as connected line segments.

        Uses `MultiPath.paths_dense_w` (falling back to `paths_w`): the dense terrain-following
        polyline is what the local path observation tracks, and drawing it avoids the sparse
        15-point chords visually cutting through stair flights/platforms.
        """
        if self.paths_manager is None:
            return

        path_w = getattr(self.paths_manager, "paths_dense_w", None)
        if path_w is None:
            path_w = self.paths_manager.paths_w
        # (num_envs, num_points, 3), world frame
        starts = path_w[:, :-1, :]
        ends = path_w[:, 1:, :]
        seg_vecs = ends - starts
        seg_lens = torch.norm(seg_vecs, dim=-1)  # (num_envs, num_points - 1)
        midpoints = 0.5 * (starts + ends)

        # Full 3D orientation: align the cuboid's local +x with the segment (including its z
        # slope), otherwise stairs segments are drawn horizontally at the segment midpoint z and
        # appear to cut through / disappear inside the step geometry.
        quats = vec_to_quat(seg_vecs)

        # Degenerate segments (e.g. a not-yet-rebuilt path, or repeated resample points) get a
        # near-zero length instead of exactly zero, which the point instancer renders as nothing.
        scales = torch.stack(
            (torch.clamp(seg_lens, min=1e-3), torch.ones_like(seg_lens), torch.ones_like(seg_lens)),
            dim=-1,
        )

        self.path_marker.visualize(
            midpoints.reshape(-1, 3),
            quats.reshape(-1, 4),
            scales.reshape(-1, 3),
        )

    def _compute_velocity_arrow(
        self,
        velocity: torch.Tensor,
        is_goal_direction: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute arrow visualization parameters."""
        base_scale = torch.tensor(
            self.desired_velocity_marker.cfg.markers["arrow"].scale,
            device=self.device
        ).repeat(velocity.shape[0], 1)

        if not is_goal_direction:
            velocity = velocity.clone()
            velocity[:, 2] = 0.0

        base_scale[:, 0] *= torch.norm(velocity, dim=1) * 3.0
        quat = vec_to_quat(velocity)

        if is_goal_direction:
            quat = math_utils.quat_mul(self.robot.data.root_quat_w, quat)
        else:
            quat = math_utils.quat_mul(yaw_quat(self.robot.data.root_quat_w), quat)

        return base_scale, quat

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def _is_position_in_bounds(self, position: torch.Tensor) -> torch.Tensor:
        half_side = math.ceil(self.num_envs ** 0.5) * self.env.cfg.scene.env_spacing / 2
        return (position[:, :2].abs() < half_side).all(dim=1)

    def _clamp_to_bounds(self, position: torch.Tensor) -> torch.Tensor:
        origins = self.env.scene.terrain.terrain_origins.view(-1, 3)
        bounds_max = origins.max(dim=0)[0][:2]
        bounds_min = origins.min(dim=0)[0][:2]
        position[:, 0] = position[:, 0].clamp(bounds_min[0], bounds_max[0])
        position[:, 1] = position[:, 1].clamp(bounds_min[1], bounds_max[1])
        return position


# =============================================================================
# Legacy Aliases
# =============================================================================

RobotNavigationGoalCommand.pos_command_b = property(lambda self: self.goal_command_body)
RobotNavigationGoalCommand.pos_command_w = property(lambda self: self.goal_position_world)
RobotNavigationGoalCommand.pos_spawn_w = property(lambda self: self.spawn_position_world)
RobotNavigationGoalCommand.closes_distance_to_goal = property(
    lambda self: self.closest_distance_to_goal
)
RobotNavigationGoalCommand.time_at_goal_in_steps = property(lambda self: self.steps_at_goal)
RobotNavigationGoalCommand.required_time_at_goal_in_steps = property(
    lambda self: self.required_steps_at_goal
)
RobotNavigationGoalCommand.goal_reached_buffer = property(lambda self: self.success_tracker)
RobotNavigationGoalCommand.goal_reached_counter = property(lambda self: self.goal_reach_count)
RobotNavigationGoalCommand.distance_traveled = property(lambda self: self.total_distance_traveled)
RobotNavigationGoalCommand.previous_pos_3d = property(lambda self: self.previous_position)
