# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Global path generation: A* search over a :class:`Prm` roadmap, line-of-sight smoothing, and
path-category sampling (optimal / mildly non-optimal / highly non-optimal / infeasible).

:class:`MultiPath` owns one :class:`GlobalPath` per environment and is rebuilt whenever an
environment's goal/spawn is resampled - see
:class:`isaaclab_nav_task.navigation.mdp.navigation.goal_commands.RobotNavigationGoalCommand`.
"""

from __future__ import annotations

import math
import os
import random
from typing import Optional, Sequence

import numpy as np
import torch

from isaaclab.utils.math import transform_points

from .detour_reward import detour_reward_enabled
from .prm import MultiPRM, Prm


# Training iteration used to ramp the blocking-event probability (v2 pipeline). The goal command
# updates this once per step; a module global keeps `GlobalPath` free of an env reference (it is
# constructed from a `MultiPRM` and a `GlobalPathConfig` only, and is also used offline).
_PATH_CURRICULUM_ITERATION: int = 0


def set_path_curriculum_iteration(iteration: int) -> None:
    """Set the (approximate) training iteration the path pipeline ramps its curricula on."""
    global _PATH_CURRICULUM_ITERATION
    _PATH_CURRICULUM_ITERATION = int(iteration)


def path_curriculum_iteration() -> int:
    """Return the approximate training iteration shared by path-distribution curricula."""
    return _PATH_CURRICULUM_ITERATION


def blocker_probability(path_cfg: GlobalPathConfig) -> float:
    """Return the ramped blocker probability configured on a path pipeline."""
    ramp = max(1, int(path_cfg.block_prob_ramp_iters))
    progress = min(max(path_curriculum_iteration() / ramp, 0.0), 1.0)
    return float(path_cfg.block_prob_start) + (
        float(path_cfg.block_prob_end) - float(path_cfg.block_prob_start)
    ) * progress


# --- A* fallback policy ---
A_STAR_MODE_GRID_FALLBACK: str = "grid_fallback"
A_STAR_MODE_PRM_ONLY: str = "prm_only"
A_STAR_MODES: tuple[str, ...] = (A_STAR_MODE_GRID_FALLBACK, A_STAR_MODE_PRM_ONLY)


def astar_mode() -> str:
    """Return the configured PRM A* fallback policy.

    `prm_only` is the default: it never performs the grid fallback and callers only admit
    PRM-searchable episodes. `grid_fallback` restores the historical behaviour: after a PRM A*
    failure, try an 8-connected cell A* before the straight fallback.

    The environment is read on each call rather than captured at import time so tests and launcher
    scripts can switch modes without restarting Python.
    """
    mode = os.environ.get("GO2W_ASTAR_MODE", A_STAR_MODE_PRM_ONLY).strip().lower()
    if mode not in A_STAR_MODES:
        raise ValueError(
            f"Invalid GO2W_ASTAR_MODE={mode!r}; expected one of {A_STAR_MODES}."
        )
    return mode


# --- v2 progress accounting (metres) ---
SYNC_RATE: float = 1.0
"""Max distance (m) the path tracker may follow the robot's projection in a single step."""

CONT_TOL: float = 0.5
"""Progress is only paid while the tracker is within this distance (m) of the projection."""

PAY_CAP: float = 1.5
"""Max progress (m) paid out on a single step, however far the tracker jumped."""

EPS: float = 0.04
"""Progress below this (m/step) is noise and is not paid."""

# --- S1b refinement (v1.8-rev18, 2026-12-10) ---
S1B_CAP_RATIO: float = 1.5
"""S1b: paid advance may exceed the body's 3D displacement by at most this factor."""

S1B_CAP_SLACK_M: float = 0.02
"""S1b: extra metres allowed on top of `S1B_CAP_RATIO * displacement` when the cap fires."""

S1B_CAP_TRIGGER_RATIO: float = 2.0
"""S1b: the cap only fires when the projection outran the body by more than this factor.

The old additive cap (`displacement + 0.05`) was 2.5-3.5x displacement at crawling speed - exactly
where a projection sliding along a wall pays - and 1.25x at 1 m/s, where it taxed corner cutting.
"""

S1B_JUMP_SLACK_M: float = 0.1
"""S1b: a `jump_over_invalid` payment is bounded by the displacement accumulated since the last
payment plus this slack. Without it the jump exemption pays up to `PAY_CAP` for metres the body
never walked, which is the remaining farm once per-step inflation is capped."""


LOCAL_HORIZON_M: float = 6.0
"""Lookahead (m) covered by the local path observation."""


class GlobalPathConfig:
    """Configuration for global path generation."""

    def __init__(
        self,
        n_waypoints: int = 1,
        num_smooth_points: int = 15,
        add_noise: float = 10,  # noise level in height-map units, applied to infeasible paths
        z_offset: float = 0.5,  # z offset added to all path points (in world units)
        path_categories: list = ["optimal", "mildly_non_optimal", "highly_non_optimal", "infeasible"],
        category_weights: list = [0, 0, 0.5, 0.5],
        visualise: bool = False,
        # --- path pipeline v2 (see `path_pipeline`) ---
        path_pipeline: str = "legacy",
        seg_padding_m: float = 0.31,
        noise_max_m: float = 0.35,
        noise_clearance_frac: float = 0.5,
        noise_reject_tries: int = 5,
        pinch_clearance_m: float = 0.45,
        gate_normal_m: float = 0.5,
        gate_world_path_m: float = 0.8,
        gate_relaxed_m: float = 1.2,
        gate_invalid_min_m: float = 1.6,
        gate_invalid_push_margin: float = 0.6,
        block_prob_start: float = 0.15,
        block_prob_end: float = 0.30,
        block_prob_ramp_iters: int = 2000,
        inject_blocking_event: bool = True,
        num_dense_points: int = 64,
    ):
        self.n_waypoints = n_waypoints
        self.num_smooth_points = num_smooth_points
        self.add_noise = add_noise
        self.z_offset = z_offset
        self.path_categories = path_categories
        if not np.isclose(sum(category_weights), 1.0):
            raise ValueError(f"category_weights must sum to 1.0, got {sum(category_weights)}")
        self.category_weights = category_weights
        self.visualise = visualise

        # "legacy" keeps the original pipeline byte-for-byte (Go2W depends on it). "v2" is the
        # B2W path-aware redesign: clearance-adaptive noise on sparse points, locked endpoints,
        # structured local blocking events, per-segment feasibility masks and a metric progress
        # gate. See docs/archive/2026-12-07/agent_doing.md.
        self.path_pipeline = path_pipeline
        self.seg_padding_m = seg_padding_m
        self.noise_max_m = noise_max_m
        self.noise_clearance_frac = noise_clearance_frac
        self.noise_reject_tries = noise_reject_tries
        self.pinch_clearance_m = pinch_clearance_m
        self.gate_normal_m = gate_normal_m
        self.gate_world_path_m = gate_world_path_m
        self.gate_relaxed_m = gate_relaxed_m
        self.gate_invalid_min_m = gate_invalid_min_m
        self.gate_invalid_push_margin = gate_invalid_push_margin
        self.block_prob_start = block_prob_start
        self.block_prob_end = block_prob_end
        self.block_prob_ramp_iters = block_prob_ramp_iters
        self.inject_blocking_event = inject_blocking_event
        self.num_dense_points = num_dense_points

    def copy(self) -> "GlobalPathConfig":
        return GlobalPathConfig(
            n_waypoints=self.n_waypoints,
            num_smooth_points=self.num_smooth_points,
            add_noise=self.add_noise,
            z_offset=self.z_offset,
            path_categories=self.path_categories,
            category_weights=self.category_weights,
            visualise=self.visualise,
            path_pipeline=self.path_pipeline,
            seg_padding_m=self.seg_padding_m,
            noise_max_m=self.noise_max_m,
            noise_clearance_frac=self.noise_clearance_frac,
            noise_reject_tries=self.noise_reject_tries,
            pinch_clearance_m=self.pinch_clearance_m,
            gate_normal_m=self.gate_normal_m,
            gate_world_path_m=self.gate_world_path_m,
            gate_relaxed_m=self.gate_relaxed_m,
            gate_invalid_min_m=self.gate_invalid_min_m,
            gate_invalid_push_margin=self.gate_invalid_push_margin,
            block_prob_start=self.block_prob_start,
            block_prob_end=self.block_prob_end,
            block_prob_ramp_iters=self.block_prob_ramp_iters,
            inject_blocking_event=self.inject_blocking_event,
            num_dense_points=self.num_dense_points,
        )


class MultiPath:
    """Manager for one :class:`GlobalPath` per environment."""

    def __init__(self, num_envs: int, cfg_path: GlobalPathConfig, prm_manager: MultiPRM, device: torch.device):
        self.path_class = GlobalPath
        self.prm_manager = prm_manager
        self.num_envs = num_envs
        self.device = device
        self.size_path = cfg_path.num_smooth_points
        self.num_seg = max(1, self.size_path - 1)
        self.num_dense = cfg_path.num_dense_points
        self.metrics_v2 = cfg_path.path_pipeline == "v2"
        self.detour_reward_enabled = detour_reward_enabled()
        if self.detour_reward_enabled:
            print("[detour] R1-R3 reward semantics ENABLED", flush=True)
        else:
            print("[detour] R1-R3 reward semantics DISABLED (legacy path unchanged)", flush=True)
        # S1b A/B knob (2026-12-09): `GO2W_S1B_DISPLACEMENT_CAP=0` disables the "pay no more than
        # the body actually moved" cap, reproducing the pre-S1b reward for the plain-resume control
        # arm. Default is on, i.e. the committed behaviour is unchanged.
        self.s1b_displacement_cap = os.environ.get("GO2W_S1B_DISPLACEMENT_CAP", "1") != "0"
        if not self.s1b_displacement_cap:
            print("[S1b] displacement cap DISABLED (plain-resume control arm)", flush=True)

        self.paths: list[GlobalPath] = []
        self.paths_tensor: torch.Tensor = torch.zeros((num_envs, self.size_path, 4), dtype=torch.float32, device=self.device)
        self.paths_w: torch.Tensor = torch.zeros((num_envs, self.size_path, 3), dtype=torch.float32, device=self.device)
        self.paths_unscaled: torch.Tensor = torch.zeros((num_envs, self.size_path, 3), dtype=torch.float32, device=self.device)
        self.last_best_progress: torch.Tensor = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self.closest_point: torch.Tensor = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self.final_lookahead: torch.Tensor = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self.final_lookahead_normalised: torch.Tensor = torch.zeros((num_envs, 4), dtype=torch.float32, device=self.device)

        # --- v2 per-segment state (see `_store_path`) ---
        self.seg_passable: torch.Tensor = torch.ones((num_envs, self.num_seg), dtype=torch.bool, device=self.device)
        self.pinch_mask: torch.Tensor = torch.zeros((num_envs, self.num_seg), dtype=torch.bool, device=self.device)
        self.push_per_seg: torch.Tensor = torch.zeros((num_envs, self.num_seg), dtype=torch.float32, device=self.device)
        self.world_blocker_mask: torch.Tensor = torch.zeros(
            (num_envs, self.num_seg), dtype=torch.bool, device=self.device
        )
        self.blocker_xy_world: torch.Tensor = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)
        self.blocker_valid: torch.Tensor = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)
        self.seg_gate: torch.Tensor = torch.full(
            (num_envs, self.num_seg), float(cfg_path.gate_normal_m), dtype=torch.float32, device=self.device
        )
        self.relax_mask: torch.Tensor = torch.zeros((num_envs, self.num_seg), dtype=torch.bool, device=self.device)
        self.paths_dense_w: torch.Tensor = torch.zeros(
            (num_envs, self.num_dense, 3), dtype=torch.float32, device=self.device
        )
        self.cum_dense: torch.Tensor = torch.zeros((num_envs, self.num_dense), dtype=torch.float32, device=self.device)
        # Arc-length bookkeeping for the metric progress gate (v2): the tracked position and the
        # position already paid for, both in metres along the planned path.
        self.s_track: torch.Tensor = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self.s_reward: torch.Tensor = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self._last_inv_pos: Optional[torch.Tensor] = None
        self._last_inv_rot: Optional[torch.Tensor] = None
        # S1b (2026-12-09): the robot's actual 3D displacement between the two calls to `update`,
        # used to cap the metric progress. `None` on the first call (and for legacy metrics).
        self._prev_robot_pos_w: Optional[torch.Tensor] = None
        self._current_robot_pos_w: Optional[torch.Tensor] = None
        self.step_displacement: Optional[torch.Tensor] = None
        # S1b refinement (v1.8-rev18): body displacement walked while the payment gate was closed,
        # i.e. since the last payment. Bounds the `jump_over_invalid` lump to real detour metres.
        self._unpaid_disp: torch.Tensor = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        # Whether the last rebuild's A* search failed (the path is then a straight spawn->goal
        # fallback, i.e. useless as a guide). Surfaced as a metric so the rate is visible instead of
        # being buried in a console warning storm.
        self.a_star_failed: torch.Tensor = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)
        self.a_star_grid_fallback: torch.Tensor = torch.zeros(
            (num_envs,), dtype=torch.bool, device=self.device
        )
        self.astar_mode = astar_mode()
        print(f"[A*] mode={self.astar_mode}", flush=True)
        self._last_metrics: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._last_idx_glob: Optional[torch.Tensor] = None
        self._last_advance: Optional[torch.Tensor] = None
        # Phase 0 diagnostics. These are observational only: `_v2_path_metrics` still returns the
        # same progress tensor and advances the same state; the breakdown lets callers measure how
        # much of that payment came from passable vs invalid nearest segments.
        self._last_nearest_passable: torch.Tensor = torch.ones(
            (num_envs,), dtype=torch.bool, device=self.device
        )
        self._last_paid_valid: torch.Tensor = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self._last_paid_invalid: torch.Tensor = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        # R1 settlement diagnostics: which steps jumped over an invalid stretch, how many metres
        # that jump actually paid, and how much displacement credit is still stranded.
        self._last_jump_over_invalid: torch.Tensor = torch.zeros(
            (num_envs,), dtype=torch.bool, device=self.device
        )
        self._last_jump_paid: torch.Tensor = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self._last_unpaid_disp: torch.Tensor = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self._block_vertex_index: torch.Tensor = torch.full(
            (num_envs,), -1, dtype=torch.long, device=self.device
        )
        self._last_block_distance: torch.Tensor = torch.full(
            (num_envs,), float("inf"), dtype=torch.float32, device=self.device
        )

        self.build_all(cfg_path.copy())

    def build_all(self, cfg_path: GlobalPathConfig, tile_ids: Optional[torch.Tensor] = None, starts: Optional[torch.Tensor] = None, goals: Optional[torch.Tensor] = None):
        """Build (or rebuild) paths for all environments.

        Args:
            cfg_path: path configuration.
            tile_ids: terrain-tile index per env (shape `(num_envs,)`), or `None` to build without a PRM yet.
            starts: start position per env, `(num_envs, 2)` in height-map coordinates.
            goals: goal position per env, `(num_envs, 2)` in height-map coordinates.
        """
        if cfg_path.num_smooth_points != self.size_path:
            raise RuntimeError(
                f"cfg_path.num_smooth_points ({cfg_path.num_smooth_points}) must match "
                f"MultiPath.size_path ({self.size_path})."
            )
        for env_id in range(self.num_envs):
            prm = self.prm_manager.get(int(tile_ids[env_id])) if tile_ids is not None else None
            start = tuple(starts[env_id].tolist()) if starts is not None else None
            goal = tuple(goals[env_id].tolist()) if goals is not None else None
            self.paths.append(self.path_class(cfg_path.copy(), env_id, prm, start, goal))
            self._store_path(env_id, cfg_path)
        print(f"[MultiPath] Built paths for {self.num_envs} environments.")

    def rebuild(self, cfg_path: GlobalPathConfig, starts: torch.Tensor, goals: torch.Tensor, tile_ids: torch.Tensor, env_ids: Sequence[int]):
        """Rebuild paths for the given environments.

        Args:
            cfg_path: path configuration.
            starts: start position per selected env, `(k, 2)`, world-frame (x, y) - rescaled to
                height-map coordinates internally via `Prm.rescale_points_to_heightmap`.
            goals: goal position per selected env, `(k, 2)`, world-frame (x, y).
            tile_ids: terrain-tile index per selected env, `(k,)`.
            env_ids: environment indices to rebuild paths for.
        """
        if starts.shape[1] != 2 or goals.shape[1] != 2:
            raise RuntimeError("starts and goals must be of shape (k, 2) representing world-frame (x, y).")

        if cfg_path.num_smooth_points != self.size_path:
            raise RuntimeError(
                f"cfg_path.num_smooth_points ({cfg_path.num_smooth_points}) must match "
                f"MultiPath.size_path ({self.size_path})."
            )

        for i, env_id in enumerate(env_ids):
            prm = self.prm_manager.get(int(tile_ids[i]))
            self.paths[env_id].prm = prm
            self.paths[env_id].modify_cfg(**cfg_path.__dict__)

            start_goal = torch.stack((starts[i], goals[i]), dim=0)
            start_goal = prm.rescale_points_to_heightmap(start_goal).detach().cpu().numpy()
            prm.reset_start_goal(start_goal[0], start_goal[1])

            self.paths[env_id].find_path()
            self._store_path(env_id, cfg_path)

    def _store_path(self, env_id: int, cfg_path: GlobalPathConfig) -> None:
        """Copy one env's freshly generated path (and its v2 per-segment state) into the batched tensors."""
        path = self.paths[env_id]
        self.paths_tensor[env_id, : cfg_path.num_smooth_points] = path.path_b
        self.paths_w[env_id, : cfg_path.num_smooth_points] = path.path_w
        self.paths_unscaled[env_id, : cfg_path.num_smooth_points] = path.path_b_unscaled
        self.last_best_progress[env_id] = 0.0
        self.s_track[env_id] = 0.0
        self.s_reward[env_id] = 0.0
        self._unpaid_disp[env_id] = 0.0
        self.a_star_failed[env_id] = bool(path.a_star_failed)
        self.a_star_grid_fallback[env_id] = bool(path.a_star_grid_fallback)

        self.seg_passable[env_id] = torch.as_tensor(path.seg_passable, device=self.device, dtype=torch.bool)
        self.pinch_mask[env_id] = torch.as_tensor(path.pinch_mask, device=self.device, dtype=torch.bool)
        self.push_per_seg[env_id] = torch.as_tensor(path.push_per_seg, device=self.device, dtype=torch.float32)
        self.world_blocker_mask[env_id] = torch.as_tensor(
            path.world_blocker_mask, device=self.device, dtype=torch.bool
        )
        if path.blocker_anchor_h is None:
            self.blocker_valid[env_id] = False
            self.blocker_xy_world[env_id] = 0.0
        else:
            anchor = torch.tensor(
                [path.blocker_anchor_h[0], path.blocker_anchor_h[1], 0.0],
                dtype=torch.float32,
                device=self.device,
            )
            anchor_world = path.prm.rescale_points_to_world(anchor.unsqueeze(0)).squeeze(0)
            self.blocker_xy_world[env_id] = anchor_world[:2]
            self.blocker_valid[env_id] = True
        self._block_vertex_index[env_id] = (
            int(path.blocker_vertex_index) if path.blocker_vertex_index is not None else -1
        )
        # Recompute the derived masks over the whole batch: they are (num_envs x 14) tensor ops, far
        # cheaper than maintaining a second per-env code path with different tensor ranks.
        self.relax_mask = self._compute_relax(self.seg_passable, self.pinch_mask)
        self.seg_gate = self._compute_gates(self.seg_passable, self.relax_mask, self.push_per_seg, cfg_path)

        # Dense path in world coordinates, plus its cumulative arc length (metres).
        if path.prm is not None and np.any(path.path_dense):
            dense_w = path.prm.rescale_points_to_world(
                torch.as_tensor(path.path_dense, dtype=torch.float32, device=self.device)
            )
            self.paths_dense_w[env_id] = dense_w
            seg = torch.norm(dense_w[1:] - dense_w[:-1], dim=-1)
            self.cum_dense[env_id, 0] = 0.0
            self.cum_dense[env_id, 1:] = torch.cumsum(seg, dim=0)

    def _compute_relax(self, seg_passable: torch.Tensor, pinch_mask: torch.Tensor) -> torch.Tensor:
        """Two-sided dilation of the invalid segments, excluding pinch (narrow doorway) neighbourhoods.

        An invalid segment is *always* relaxed: it is infeasible by construction (a blocking event, a
        non-LOS category, or a chord the body cannot fit through), so leaving the path there is the
        correct behaviour and must not be punished. The pinch exclusion only protects the
        *neighbourhood* (left/right dilation) of such segments - a narrow doorway next to a blocked
        segment must stay strict, otherwise the widened penalty exemption spills onto the doorway.

        Only expanding downstream would punish a robot that starts swerving 1-2 m early (its projection
        is still on the upstream, valid segment), which trains late "brake at the wall" behaviour.
        `torch.roll` is deliberately avoided: it would wrap segment 0 into the last segment's state.
        """
        inv = ~seg_passable
        pad = torch.zeros((inv.shape[0], 1), dtype=torch.bool, device=inv.device)
        left = torch.cat([pad, inv[:, :-1]], dim=1)
        right = torch.cat([inv[:, 1:], pad], dim=1)
        return inv | ((left | right) & ~pinch_mask)

    def _compute_gates(
        self,
        seg_passable: torch.Tensor,
        relax_mask: torch.Tensor,
        push_per_seg: torch.Tensor,
        cfg_path: GlobalPathConfig,
    ) -> torch.Tensor:
        """Three-tier payment gate per segment (normal / relaxed / genuinely-infeasible)."""
        inv = ~seg_passable
        gate = torch.full_like(push_per_seg, float(cfg_path.gate_normal_m))
        gate = torch.where(relax_mask & ~inv, torch.full_like(gate, float(cfg_path.gate_relaxed_m)), gate)
        invalid_gate = torch.maximum(
            torch.full_like(gate, float(cfg_path.gate_invalid_min_m)),
            push_per_seg + float(cfg_path.gate_invalid_push_margin),
        )
        gate = torch.where(inv, invalid_gate, gate)
        return gate

    def get_relax_at_nearest(self) -> torch.Tensor:
        """Whether the nearest segment of each env is in the "relaxed" (post-obstacle) class."""
        if self._last_idx_glob is None:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return self.relax_mask.gather(1, self._last_idx_glob.unsqueeze(1)).squeeze(1)

    def get_nearest_passable(self) -> torch.Tensor:
        """Whether each env's most recently projected path segment is physically passable.

        This is diagnostic state only. It aliases the nearest-segment criterion used by the Phase 1
        payment semantics, so the metric is already available while the legacy payment path is still
        active.
        """
        return self._last_nearest_passable

    def get_last_paid_breakdown(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(paid_m_valid, paid_m_invalid)` for the most recent `_v2_path_metrics` call."""
        return self._last_paid_valid, self._last_paid_invalid

    def get_last_settlement_diagnostics(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(jump_over_invalid, jump_paid_m, unpaid_disp_m)` for the latest step.

        `jump_paid_m` is the part of this step's `progress` that was paid by the
        `jump_over_invalid` settlement; `unpaid_disp_m` is the displacement credit still waiting
        for a rejoin. Both are observation-only.
        """
        return self._last_jump_over_invalid, self._last_jump_paid, self._last_unpaid_disp

    def get_block_distance(self) -> torch.Tensor:
        """XY distance from each robot to its injected blocker waypoint, or `inf` without one."""
        return self._last_block_distance

    def mark_episode_blocker(
        self,
        env_ids: torch.Tensor,
        vertex_indices: Sequence[int | None],
        blocker_xy_world: Sequence[tuple[float, float] | None],
        cfg_path: GlobalPathConfig,
        blocker_sizes_m: Sequence[float] | None = None,
    ) -> None:
        """Mark the path segments covered by a per-episode physical blocker.

        `blocker_sizes_m` is the footprint side per placed environment; when given, every nominal
        segment whose cell line intersects the footprint is marked (a large blocker can span more
        than the two segments adjacent to `vertex`). Defaults to the legacy 0.6 m footprint.
        """
        for j, (env_id, vertex, blocker_xy) in enumerate(
            zip(env_ids.tolist(), vertex_indices, blocker_xy_world, strict=False)
        ):
            if vertex is None:
                continue
            path = self.paths[int(env_id)]
            size = 0.6
            if blocker_sizes_m is not None and j < len(blocker_sizes_m):
                size = float(blocker_sizes_m[j])
            segs = {seg for seg in (vertex - 1, vertex) if 0 <= seg < self.num_seg}
            prm = getattr(path, "prm", None)
            path_arr = getattr(path, "path", None)
            if prm is not None and path_arr is not None and blocker_xy is not None:
                xy = np.asarray(path_arr, dtype=np.float64)[:, :2]
                if xy.ndim == 2 and len(xy) >= 2:
                    anchor = prm.rescale_points_to_heightmap(
                        torch.tensor(
                            [[blocker_xy[0], blocker_xy[1], 0.0]],
                            dtype=torch.float32,
                            device=prm.terrain_origin.device,
                        )
                    )[0, :2].detach().cpu().numpy()
                    rows, cols = prm._world_height_np.shape
                    half = int(np.ceil(0.5 * size / float(prm.h_scale)))
                    ax = int(round(float(anchor[0])))
                    ay = int(round(float(anchor[1])))
                    footprint = np.zeros((rows, cols), dtype=bool)
                    footprint[
                        max(0, ax - half) : min(rows, ax + half + 1),
                        max(0, ay - half) : min(cols, ay + half + 1),
                    ] = True
                    for seg in range(min(len(xy) - 1, self.num_seg)):
                        cc, rr = prm._segment_cells(xy[seg], xy[seg + 1])
                        if footprint[cc, rr].any():
                            segs.add(seg)
            for seg in sorted(segs):
                self.world_blocker_mask[int(env_id), seg] = True
                self.seg_passable[int(env_id), seg] = False
                path.world_blocker_mask[seg] = True
                path.seg_passable[seg] = False
            path.blocker_vertex_index = int(vertex)
            self._block_vertex_index[int(env_id)] = int(vertex)
            if blocker_xy is not None:
                self.blocker_xy_world[int(env_id)] = torch.tensor(
                    blocker_xy, dtype=torch.float32, device=self.device
                )
                self.blocker_valid[int(env_id)] = True
                anchor_world = torch.tensor(
                    [[blocker_xy[0], blocker_xy[1]]], dtype=torch.float32, device=self.device
                )
                path.blocker_anchor_h = (
                    path.prm.rescale_points_to_heightmap(anchor_world)[0, :2].detach().cpu().numpy()
                )
        self.relax_mask = self._compute_relax(self.seg_passable, self.pinch_mask)
        self.seg_gate = self._compute_gates(
            self.seg_passable, self.relax_mask, self.push_per_seg, cfg_path
        )

    def get(self, env_id: int) -> "GlobalPath":
        """Access a specific `GlobalPath`."""
        return self.paths[env_id]

    def get_all_tensors(self) -> torch.Tensor:
        """All paths in body frame, `(num_envs, num_smooth_points, 4)` = `(direction_xyz, log_distance)`."""
        return self.paths_tensor

    def update(self, inv_pos: torch.Tensor, inv_rot: torch.Tensor, robot_pos_w: torch.Tensor, robot_quat_w: torch.Tensor) -> torch.Tensor:
        """Vectorized per-step update: transform all paths into the current body frame.

        Args:
            inv_pos: inverse robot position, `(num_envs, 3)`.
            inv_rot: inverse robot rotation, `(num_envs, 4)` quaternion.
            robot_pos_w: robot position in world frame, `(num_envs, 3)` (for marker visualization only).
            robot_quat_w: robot orientation in world frame, `(num_envs, 4)` (for marker visualization only).

        Returns:
            Mean distance from the robot to its path, across all environments (scalar, for logging).
        """
        path_b_unscaled = transform_points(self.paths_w, inv_pos, inv_rot)  # (B, N, 3)
        self.paths_unscaled.copy_(path_b_unscaled)
        self._last_inv_pos = inv_pos
        self._last_inv_rot = inv_rot
        # S1b: cap the metric progress by what the body actually moved. The path arc is not the
        # travelled distance: at a kink (or an injected blocking event) the projection slides up one
        # leg and down the other while the robot walks straight, so `s_track` can advance ~2x the
        # body displacement. Measured 2026-12-09 on r3: invalid-nearest steps paid 0.140 m/step vs
        # 0.070 m/step on valid ones, and 69% of all paid metres came from invalid segments.
        if self._prev_robot_pos_w is None:
            self.step_displacement = None
        else:
            self.step_displacement = torch.norm(robot_pos_w - self._prev_robot_pos_w, dim=1)
        self._prev_robot_pos_w = robot_pos_w.clone()
        self._current_robot_pos_w = robot_pos_w

        distances = torch.norm(path_b_unscaled, dim=-1, keepdim=True) + 1e-9
        path_dirs = path_b_unscaled / distances
        path_logdist = torch.log(distances + 1.0)
        max_dist = torch.clamp(path_logdist.max(dim=1, keepdim=True)[0], min=1e-9)
        norm_dist = path_logdist / max_dist

        self.paths_tensor[:, :, :3].copy_(path_dirs)
        self.paths_tensor[:, :, 3:].copy_(norm_dist)

        self.compute_lookahead_and_closest()
        distance_look_ahead = torch.norm(self.final_lookahead[:, :3], dim=-1, keepdim=True) + 1e-6
        self.final_lookahead_normalised[:, :3] = self.final_lookahead[:, :3] / distance_look_ahead
        self.final_lookahead_normalised[:, 3:] = torch.log(distance_look_ahead + 1.0)

        distance_to_path = torch.norm(self.closest_point, dim=-1, keepdim=True)
        mean_distance_to_path = torch.mean(distance_to_path)
        return mean_distance_to_path

    def compute_lookahead_and_closest(self, lookahead_dist: float = 3.0):
        """Compute, per env, the closest point on the path and a fixed-distance lookahead point ahead of it.

        Populates `self.closest_point` and `self.final_lookahead`, both `(num_envs, 3)` in body frame.
        """
        B, N, D = self.paths_unscaled.shape
        if D == 2:
            raise RuntimeError("2D paths not supported yet.")

        last_point = self.paths_unscaled[:, -1, :]

        a = self.paths_unscaled[:, :-1, :]
        b = self.paths_unscaled[:, 1:, :]
        seg_vecs = b - a
        seg_lens = torch.norm(seg_vecs, dim=-1) + 1e-9

        t = (-torch.sum(a * seg_vecs, dim=-1)) / (seg_lens**2)
        t_clamped = torch.clamp(t, 0.0, 1.0)

        proj = a + t_clamped.unsqueeze(-1) * seg_vecs
        dist = torch.norm(proj, dim=-1)

        best_dist, best_idx = torch.min(dist, dim=1)
        closest_point = proj[torch.arange(B), best_idx]

        curr_seg = best_idx.clone()
        curr_t = t_clamped.gather(1, best_idx.unsqueeze(1)).squeeze(1)

        remaining = torch.full_like(curr_t, lookahead_dist)
        active = torch.ones_like(curr_t, dtype=torch.bool)
        last_seg_index = seg_vecs.shape[1] - 1

        while active.any():
            seg_len_curr = seg_lens.gather(1, curr_seg.unsqueeze(1)).squeeze(1)
            remain_t = 1.0 - curr_t
            remain_len = remain_t * seg_len_curr

            at_last_seg = curr_seg == last_seg_index
            must_stop = at_last_seg & (remaining > remain_len)
            if must_stop.any():
                active[must_stop] = False
                remaining[must_stop] = -1e9
                curr_t[must_stop] = 1.0

            reached = (remaining <= remain_len) & active
            curr_t[reached] = curr_t[reached] + remaining[reached] / seg_len_curr[reached]
            active[reached] = False

            unfinished = active & (~reached) & (~must_stop)
            remaining = remaining - remain_len
            curr_seg = curr_seg + unfinished * 1
            curr_t[unfinished] = 0.0
            curr_seg = torch.clamp(curr_seg, max=last_seg_index)

        index = curr_seg.unsqueeze(1).unsqueeze(1).expand(-1, -1, D)
        seg_vec_final = seg_vecs.gather(1, index).squeeze(1)
        a_final = a.gather(1, index).squeeze(1)
        final_lookahead = a_final + curr_t.unsqueeze(-1) * seg_vec_final

        beyond_end = curr_t == 1.0
        final_lookahead[beyond_end] = last_point[beyond_end]

        self.closest_point = closest_point
        self.final_lookahead = final_lookahead

    def get_all_path_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Distance-to-path and progress-along-path, across all environments.

        **Not idempotent - call at most once per sim step.** This isn't a pure query: it mutates
        `s_track`/`s_reward` (v2) or `last_best_progress` (legacy) as it computes progress, so the
        returned `progress` is only meaningful relative to whenever this was last called. Calling it
        twice in the same step (e.g. once from a reward term and again from an observation/logging
        term) would silently zero out `progress` for the second caller. `RobotNavigationGoalCommand`
        therefore calls it exactly once per step and caches the result for every consumer.

        Returns:
            dists: distance from the robot to the closest point on its path, `(num_envs,)`.
            progress: v2 - metres advanced along the path and actually paid for on this step (0 if
                not payable, or on regression). Legacy - percent of the total path length.
        """
        if self.metrics_v2:
            return self._v2_path_metrics()
        return self._legacy_path_metrics()

    def _v2_path_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Dispatch to the opt-in detour semantics or the bit-for-bit legacy implementation."""
        if self.detour_reward_enabled:
            return self._v2_path_metrics_detour()
        return self._v2_path_metrics_legacy()

    def _v2_path_metrics_legacy(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Metre-based progress with a rate-limited tracker and a three-tier payment gate.

        The tracker (`s_track`) follows the robot's projection onto the path at no more than
        `SYNC_RATE` m/step, so a projection that *jumps* across a U-shaped detour cannot bank metres it
        never walked; the only exception is a jump whose interior contains no passable segment (the
        robot genuinely went around a blocked one). Credit is paid at most `PAY_CAP` m/step and only
        while the robot is within `CONT_TOL` m of the tracker and inside the segment's gate.
        `s_reward` is ratcheted up even when nothing is paid - it never owes, and never pays back.
        """
        sync_rate, cont_tol, pay_cap, eps = SYNC_RATE, CONT_TOL, PAY_CAP, EPS

        a = self.paths_unscaled[:, :-1, :]
        b = self.paths_unscaled[:, 1:, :]
        seg_vecs = b - a
        seg_lens = torch.norm(seg_vecs, dim=-1) + 1e-9

        # Horizontal (body-frame xy) projection/distance: the path z is a terrain-offset height and
        # the robot root has its own height, so a 3D distance includes the path-z mismatch on a
        # staircase (up to ~0.5-0.9 m for 0.15-0.20 m steps). `seg_lens` stays 3D below so climbing
        # metres keep being paid.
        a_xy = a[..., :2]
        seg_xy = seg_vecs[..., :2]
        seg_xy_sq = torch.sum(seg_xy * seg_xy, dim=-1) + 1e-9
        t = (-torch.sum(a_xy * seg_xy, dim=-1)) / seg_xy_sq
        t_clamped = torch.clamp(t, 0.0, 1.0)
        proj_xy = a_xy + t_clamped.unsqueeze(-1) * seg_xy
        dist = torch.norm(proj_xy, dim=-1)
        d_glob, idx_glob = torch.min(dist, dim=1)

        cum_end = torch.cumsum(seg_lens, dim=1)
        cum_start = cum_end - seg_lens
        s_glob = (cum_start + t_clamped * seg_lens).gather(1, idx_glob.unsqueeze(1)).squeeze(1)

        num_seg = seg_lens.shape[1]
        idx_track = (cum_end < self.s_track.unsqueeze(1)).sum(dim=1).clamp(max=num_seg - 1)
        vc = torch.cat(
            [torch.zeros((seg_lens.shape[0], 1), device=seg_lens.device), torch.cumsum(self.seg_passable.float(), dim=1)],
            dim=1,
        )
        lo = torch.minimum(idx_track, idx_glob)
        hi = torch.maximum(idx_track, idx_glob)
        n_valid_interior = (
            vc.gather(1, hi.unsqueeze(1)) - vc.gather(1, (lo + 1).clamp(max=num_seg).unsqueeze(1))
        ).squeeze(1).clamp(min=0)
        jump_over_invalid = (n_valid_interior <= 0) & ((s_glob - self.s_track).abs() > sync_rate)

        rate = torch.where(jump_over_invalid, torch.full_like(s_glob, 1.0e9), torch.full_like(s_glob, sync_rate))
        s_track_new = self.s_track + torch.clamp(s_glob - self.s_track, min=-rate, max=rate)

        gate = self.seg_gate.gather(1, idx_glob.unsqueeze(1)).squeeze(1)
        nearest_passable = self.seg_passable.gather(1, idx_glob.unsqueeze(1)).squeeze(1)
        # v1.8: a path A* could not build is the straight spawn->goal fallback. Following it drives
        # the robot into a wall or off a ledge, and the policy has no depth-free way to tell a bad
        # path from a good one (measured 2026-12-07: on stairs tiles A* failed so often that the
        # returned paths were straight lines through the staircase). It may not pay progress.
        payable = (
            ((s_glob - s_track_new).abs() <= cont_tol) & (d_glob <= gate) & ~self.a_star_failed
        )

        advance = torch.clamp(s_track_new - self.s_reward, min=0.0, max=pay_cap)
        # S1b (v1.8-rev14/rev18): no metre of inflation. The projection may slide along a
        # kinked/blocked stretch faster than the robot walks it, and the pre-S1b code paid that arc
        # in full. The cap is ratio-based and only fires where the projection clearly outran the
        # body; the `jump_over_invalid` exemption (the robot genuinely went around a blocked
        # stretch) is settled against the displacement actually walked while the gate was closed.
        if getattr(self, "s1b_displacement_cap", True) and getattr(self, "step_displacement", None) is not None:
            disp = self.step_displacement
            slide = (advance > S1B_CAP_TRIGGER_RATIO * disp) & ~jump_over_invalid
            advance = torch.where(
                slide, torch.minimum(advance, S1B_CAP_RATIO * disp + S1B_CAP_SLACK_M), advance
            )
            jump_credit = torch.clamp(self._unpaid_disp + S1B_JUMP_SLACK_M, max=float(pay_cap))
            advance = torch.where(jump_over_invalid, torch.minimum(advance, jump_credit), advance)
        progress = torch.where(payable & (advance > eps), advance, torch.zeros_like(advance))
        if getattr(self, "s1b_displacement_cap", True) and getattr(self, "step_displacement", None) is not None:
            # Metres walked while the gate was closed feed the next jump payment; any payment
            # (including the jump itself) resets the tally. The per-step add is clamped so an
            # episode-reset teleport cannot bank credit for a later jump.
            self._unpaid_disp = torch.where(
                progress > 0.0,
                torch.zeros_like(self._unpaid_disp),
                torch.where(
                    payable,
                    self._unpaid_disp,
                    self._unpaid_disp + self.step_displacement.clamp(max=float(pay_cap)),
                ),
            )

        self._last_jump_over_invalid = jump_over_invalid
        self._last_jump_paid = torch.where(jump_over_invalid, progress, torch.zeros_like(progress))
        self._last_unpaid_disp = self._unpaid_disp
        self.s_reward = torch.maximum(self.s_reward, s_track_new)
        self.s_track = s_track_new
        self._last_idx_glob = idx_glob
        self._last_advance = advance
        self._last_nearest_passable = nearest_passable
        self._last_paid_valid = torch.where(nearest_passable, progress, torch.zeros_like(progress))
        self._last_paid_invalid = torch.where(nearest_passable, torch.zeros_like(progress), progress)
        robot_xy = (
            self._current_robot_pos_w[:, :2]
            if self._current_robot_pos_w is not None
            else torch.zeros_like(self.blocker_xy_world)
        )
        self._last_block_distance = torch.where(
            self.blocker_valid,
            torch.norm(self.blocker_xy_world - robot_xy, dim=1),
            torch.full((self.num_envs,), float("inf"), device=self.device),
        )
        return d_glob, progress

    def _v2_path_metrics_detour(self) -> tuple[torch.Tensor, torch.Tensor]:
        """R1: disable real-time payment on invalid segments and settle the detour on a jump.

        This path is reached only when `GO2W_DETOUR_REWARD=1`. The enabled implementation still
        records the Phase 0 valid/invalid split, but `payable` now also requires the nearest segment
        to be passable. Displacement accumulated while blocked is settled by `jump_over_invalid`.
        """
        sync_rate, cont_tol, pay_cap, eps = SYNC_RATE, CONT_TOL, PAY_CAP, EPS

        a = self.paths_unscaled[:, :-1, :]
        b = self.paths_unscaled[:, 1:, :]
        seg_vecs = b - a
        seg_lens = torch.norm(seg_vecs, dim=-1) + 1e-9

        # Horizontal (body-frame xy) projection/distance: the path z is a terrain-offset height and
        # the robot root has its own height, so a 3D distance includes the path-z mismatch on a
        # staircase (up to ~0.5-0.9 m for 0.15-0.20 m steps). `seg_lens` stays 3D below so climbing
        # metres keep being paid.
        a_xy = a[..., :2]
        seg_xy = seg_vecs[..., :2]
        seg_xy_sq = torch.sum(seg_xy * seg_xy, dim=-1) + 1e-9
        t = (-torch.sum(a_xy * seg_xy, dim=-1)) / seg_xy_sq
        t_clamped = torch.clamp(t, 0.0, 1.0)
        proj_xy = a_xy + t_clamped.unsqueeze(-1) * seg_xy
        dist = torch.norm(proj_xy, dim=-1)
        d_glob, idx_glob = torch.min(dist, dim=1)

        cum_end = torch.cumsum(seg_lens, dim=1)
        cum_start = cum_end - seg_lens
        s_glob = (cum_start + t_clamped * seg_lens).gather(1, idx_glob.unsqueeze(1)).squeeze(1)

        num_seg = seg_lens.shape[1]
        idx_track = (cum_end < self.s_track.unsqueeze(1)).sum(dim=1).clamp(max=num_seg - 1)
        gate = self.seg_gate.gather(1, idx_glob.unsqueeze(1)).squeeze(1)
        nearest_passable = self.seg_passable.gather(1, idx_glob.unsqueeze(1)).squeeze(1)
        # Test doubles may bypass `__init__`; the first call has no prior nearest segment and must
        # not manufacture a rejoin event.
        previous_passable = getattr(self, "_last_nearest_passable", torch.ones_like(nearest_passable))
        vc = torch.cat(
            [
                torch.zeros((seg_lens.shape[0], 1), device=seg_lens.device),
                torch.cumsum(self.seg_passable.float(), dim=1),
            ],
            dim=1,
        )
        lo = torch.minimum(idx_track, idx_glob)
        hi = torch.maximum(idx_track, idx_glob)
        n_valid_interior = (
            vc.gather(1, hi.unsqueeze(1))
            - vc.gather(1, (lo + 1).clamp(max=num_seg).unsqueeze(1))
        ).squeeze(1).clamp(min=0)
        projection_jump = (s_glob - self.s_track).abs() > sync_rate
        # A settlement starts either when the projection crosses a no-passable interior in one
        # step, or when the nearest segment changes invalid -> valid while the paid frontier is
        # still behind the robot. The latter must not require a large projection jump: robots
        # usually rejoin the path gradually, so a `SYNC_RATE`-sized final correction is still the
        # settlement event that releases the displacement accumulated while blocked.
        crossed_invalid_interior = (n_valid_interior <= 0) & projection_jump
        rejoined_with_unpaid_arc = (
            ~previous_passable
            & nearest_passable
            & ((s_glob - self.s_reward) > eps)
        )
        jump_over_invalid = crossed_invalid_interior | rejoined_with_unpaid_arc

        rate = torch.where(
            jump_over_invalid, torch.full_like(s_glob, 1.0e9), torch.full_like(s_glob, sync_rate)
        )
        s_track_new = self.s_track + torch.clamp(s_glob - self.s_track, min=-rate, max=rate)

        payable = (
            ((s_glob - s_track_new).abs() <= cont_tol)
            & (d_glob <= gate)
            & ~self.a_star_failed
            & nearest_passable
        )

        advance = torch.clamp(s_track_new - self.s_reward, min=0.0, max=pay_cap)
        if getattr(self, "s1b_displacement_cap", True) and getattr(self, "step_displacement", None) is not None:
            disp = self.step_displacement
            slide = (advance > S1B_CAP_TRIGGER_RATIO * disp) & ~jump_over_invalid
            advance = torch.where(
                slide, torch.minimum(advance, S1B_CAP_RATIO * disp + S1B_CAP_SLACK_M), advance
            )

        # R1 settlement is part of the reward semantics, independent of whether S1b's per-step
        # inflation guard is enabled. A genuine jump pays at most the displacement walked while the
        # gate was closed, plus a small slack.
        jump_credit = torch.clamp(self._unpaid_disp + S1B_JUMP_SLACK_M, max=float(pay_cap))
        advance = torch.where(jump_over_invalid, torch.minimum(advance, jump_credit), advance)
        progress = torch.where(payable & (advance > eps), advance, torch.zeros_like(advance))

        if getattr(self, "step_displacement", None) is not None:
            self._unpaid_disp = torch.where(
                progress > 0.0,
                torch.zeros_like(self._unpaid_disp),
                torch.where(
                    payable,
                    self._unpaid_disp,
                    self._unpaid_disp + self.step_displacement.clamp(max=float(pay_cap)),
                ),
            )

        self._last_jump_over_invalid = jump_over_invalid
        self._last_jump_paid = torch.where(jump_over_invalid, progress, torch.zeros_like(progress))
        self._last_unpaid_disp = self._unpaid_disp
        # R1's paid frontier must stop at the invalid segment. Ratcheting it while blocked made the
        # eventual `s_track_new - s_reward` advance look already paid, so the real detour metres
        # could never settle (measured: 0.1 m paid and 4.1 m stranded over 222 forced blocker
        # episodes). Only a payable step may move the paid frontier.
        self.s_reward = torch.where(
            payable, torch.maximum(self.s_reward, s_track_new), self.s_reward
        )
        self.s_track = s_track_new
        self._last_idx_glob = idx_glob
        self._last_advance = advance
        self._last_nearest_passable = nearest_passable
        self._last_paid_valid = torch.where(nearest_passable, progress, torch.zeros_like(progress))
        self._last_paid_invalid = torch.where(nearest_passable, torch.zeros_like(progress), progress)
        robot_xy = (
            self._current_robot_pos_w[:, :2]
            if self._current_robot_pos_w is not None
            else torch.zeros_like(self.blocker_xy_world)
        )
        self._last_block_distance = torch.where(
            self.blocker_valid,
            torch.norm(self.blocker_xy_world - robot_xy, dim=1),
            torch.full((self.num_envs,), float("inf"), device=self.device),
        )
        return d_glob, progress

    def get_path_local(
        self,
        horizon_m: float = LOCAL_HORIZON_M,
        num_points: Optional[int] = None,
        include_start: bool = True,
        raw_log_distance: bool = False,
        distances_m: Optional[list[float]] = None,
    ) -> torch.Tensor:
        """`(num_envs, num_points, 4)` body-frame path from the tracker forward `horizon_m` metres.

        Unlike the global 15-point path (which spans the whole route and therefore thins out to 2-3 m
        spacing on a 40 m path), this always covers the next few metres, so the policy sees the actual
        geometry it is about to drive. Encoded like the global path: unit direction (xyz) plus a log
        distance.

        `include_start=False` samples `(i+1) * horizon_m / num_points` instead of including the point
        on the robot, whose direction is degenerate (`[-0.05, 0.03, 0.998]` on a straight path). The
        last sample stays at `horizon_m` in both modes, which `heading_progress_to_path` relies on.

        `distances_m` samples explicit arc-length offsets instead of the uniform spacing (the
        actor-local-only layout uses `[0.4, 0.8, 1.2, 2.0, 3.0, 4.5]` so the near field keeps its
        0.4 m resolution while the mid field reaches 4.5 m). `horizon_m`/`num_points`/`include_start`
        are then ignored.

        `raw_log_distance=True` returns `log(1 + d)` instead of dividing it by the largest log
        distance in the row. The query token shares `info_proj` with the goal command, whose distance
        slot is raw `log(1 + d)` (`goal_commands.py::_update_command`); the normalised value would be
        a different scale in the same slot.
        """
        if distances_m is not None and len(distances_m) > 0:
            offsets = torch.as_tensor(list(distances_m), dtype=torch.float32, device=self.device).unsqueeze(0)
            num_points = int(offsets.shape[1])
        else:
            num_points = num_points or self.size_path
            if include_start:
                fraction = torch.linspace(0.0, 1.0, num_points, device=self.device)
            else:
                fraction = (
                    torch.arange(1, num_points + 1, device=self.device, dtype=torch.float32) / num_points
                )
            offsets = (fraction * horizon_m).unsqueeze(0)
        if self._last_inv_pos is None:
            return torch.zeros((self.num_envs, num_points, 4), dtype=torch.float32, device=self.device)

        dense_b = transform_points(self.paths_dense_w, self._last_inv_pos, self._last_inv_rot)  # (B, M, 3)
        targets = self.s_track.unsqueeze(1) + offsets
        idx = torch.searchsorted(self.cum_dense.contiguous(), targets.contiguous()).clamp(1, self.num_dense - 1)
        i1 = idx
        i0 = idx - 1
        c0 = self.cum_dense.gather(1, i0)
        c1 = self.cum_dense.gather(1, i1)
        w = ((targets - c0) / (c1 - c0 + 1e-9)).clamp(0.0, 1.0).unsqueeze(-1)
        p0 = dense_b.gather(1, i0.unsqueeze(-1).expand(-1, -1, 3))
        p1 = dense_b.gather(1, i1.unsqueeze(-1).expand(-1, -1, 3))
        local_b = p0 + w * (p1 - p0)

        distance = torch.norm(local_b, dim=-1, keepdim=True) + 1e-9
        log_distance = torch.log(distance + 1.0)
        if raw_log_distance:
            distance_feature = log_distance
        else:
            max_log = torch.clamp(log_distance.max(dim=1, keepdim=True)[0], min=1e-9)
            distance_feature = log_distance / max_log
        return torch.cat([local_b / distance, distance_feature], dim=-1)

    def _legacy_path_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Original percent-of-path progress (kept verbatim for the Go2W task)."""
        a = self.paths_unscaled[:, :-1, :]
        b = self.paths_unscaled[:, 1:, :]
        seg_vecs = b - a
        seg_lens = torch.norm(seg_vecs, dim=-1) + 1e-9

        t = (-torch.sum(a * seg_vecs, dim=-1)) / (seg_lens**2)
        t_clamped = torch.clamp(t, 0.0, 1.0)

        proj = a + t_clamped.unsqueeze(-1) * seg_vecs
        dist = torch.norm(proj, dim=-1)
        best_dist, best_idx = torch.min(dist, dim=1)

        cum_lens = torch.cumsum(seg_lens, dim=1)
        cum_lens_prev = torch.cat([torch.zeros((seg_lens.shape[0], 1), device=seg_lens.device), cum_lens[:, :-1]], dim=1)
        total_len = torch.sum(seg_lens, dim=1, keepdim=True)

        # Paper (Haro et al. 2026, eq. 12) defines progress in percent of the total path length.
        # Keeping it as a [0, 1] fraction made the 0.15 shortcut threshold mean 15% per step, which
        # never fires (a 0.2 s step at 1.5 m/s advances <3% of a 10-40 m path), so the term was inert.
        progress_along_path = 100.0 * (cum_lens_prev + t_clamped * seg_lens) / total_len
        best_progress = progress_along_path.gather(1, best_idx.unsqueeze(1)).squeeze(1)

        progress_diff = torch.where(
            best_progress > self.last_best_progress,
            best_progress - self.last_best_progress,
            torch.zeros_like(best_progress),
        )
        best_progress = torch.where(best_progress < self.last_best_progress, torch.zeros_like(best_progress), best_progress)
        self.last_best_progress = torch.max(self.last_best_progress, best_progress)

        # epsilon = 0.15% of the path per step (paper eq. 12), filtering sensor/geometry noise
        progress = torch.where(progress_diff > 0.15, progress_diff, torch.zeros_like(progress_diff))

        return best_dist, progress


class GlobalPath:
    """A single environment's global path: A* over the PRM roadmap + line-of-sight smoothing."""

    prm: Optional[Prm]
    cfg: GlobalPathConfig
    waypoints: list[int]  # indices into prm.nodes
    path: list[tuple]  # path nodes in height-map coordinates
    path_w: torch.Tensor  # path nodes in world coordinates
    path_b: torch.Tensor  # path nodes in body frame, with log-distance as 4th element
    path_b_unscaled: torch.Tensor  # path nodes in body frame, without direction/distance scaling

    def __init__(
        self,
        cfg: GlobalPathConfig,
        env_id: int,
        prm: Optional[Prm] = None,
        start: Optional[tuple[int, int]] = None,
        goal: Optional[tuple[int, int]] = None,
    ) -> None:
        self.cfg = cfg
        self.env_id = env_id
        self.path_w = torch.zeros((cfg.num_smooth_points, 3), dtype=torch.float32)
        self.path_b = torch.zeros((cfg.num_smooth_points, 4), dtype=torch.float32)
        self.path_b_unscaled = torch.zeros((cfg.num_smooth_points, 3), dtype=torch.float32)
        self.path = []
        self.waypoints = []
        self.prm = None

        # v2 pipeline per-segment state. Legacy paths keep the permissive defaults below, which makes
        # them behave exactly as before (no relaxed gate, no corridor penalty, full payment).
        num_seg = cfg.num_smooth_points - 1
        self.seg_passable = np.ones(num_seg, dtype=bool)
        self.pinch_mask = np.zeros(num_seg, dtype=bool)
        self.push_per_seg = np.zeros(num_seg, dtype=np.float32)
        self.world_blocker_mask = np.zeros(num_seg, dtype=bool)
        self.blocker_vertex_index: Optional[int] = None
        self.blocker_anchor_h: Optional[np.ndarray] = None
        self.path_dense = np.zeros((cfg.num_dense_points, 3), dtype=np.float64)
        self.block_event: Optional[tuple[int, float]] = None
        self.category: Optional[str] = None
        self.a_star_failed: bool = False
        self.a_star_grid_fallback: bool = False

        if prm is not None:
            self.prm = prm
            self.sample_waypoints()
        if start is not None and goal is not None:
            start_3d = (start[0], start[1], int(prm.height_map[start[0], start[1]]))
            goal_3d = (goal[0], goal[1], int(prm.height_map[goal[0], goal[1]]))
            self.prm.reset_start_goal(np.array(start_3d), np.array(goal_3d))
            self.find_path()

    def modify_cfg(self, **kwargs):
        """Modify the `GlobalPathConfig`."""
        for key, value in kwargs.items():
            if hasattr(self.cfg, key):
                setattr(self.cfg, key, value)
            else:
                raise AttributeError(f"GlobalPathConfig has no attribute '{key}'")

    def sample_waypoints(self):
        """Sample `cfg.n_waypoints` random intermediate waypoints from the PRM's free nodes."""
        if self.cfg.n_waypoints == 0:
            return
        self.waypoints = random.sample(self.prm.free_nodes, self.cfg.n_waypoints)

    def find_path(self):
        """Find a new path from the PRM's current start/goal and store it in `self.path`/`self.path_w`.

        Samples a path category (optimal / mildly non-optimal / highly non-optimal / infeasible) per
        `cfg.path_categories`/`cfg.category_weights`, runs A* accordingly, smooths with line-of-sight,
        and (for infeasible paths) perturbs the result with noise.

        `cfg.path_pipeline == "v2"` routes to :meth:`_find_path_v2` instead, which keeps the same
        category semantics but replaces the noise/injection/feasibility stages (see that method).
        """
        if self.cfg.path_pipeline == "v2":
            return self._find_path_v2()

        if self.prm.cfg.start_idx is None or self.prm.cfg.goal_idx is None:
            raise RuntimeError("Start and goal indices must be set in the PRM before finding a path.")

        path = np.array([self.prm.nodes[self.prm.cfg.start_idx]])
        choice = random.choices(self.cfg.path_categories, weights=self.cfg.category_weights, k=1)[0]

        if choice == "optimal":
            optimal, los = True, True
        elif choice == "mildly_non_optimal":
            optimal, los = False, True
            if self.cfg.n_waypoints > 0:
                self.sample_waypoints()
        elif choice == "highly_non_optimal":
            optimal, los = False, False
            if self.cfg.n_waypoints > 0:
                self.sample_waypoints()
        elif choice == "infeasible":
            optimal, los = False, False
            if self.cfg.n_waypoints > 0:
                self.sample_waypoints()
        else:
            raise RuntimeError(f"Invalid path category choice: {choice}")

        path_segment = self.astar(self.prm.cfg.start_idx, self.prm.cfg.goal_idx, optimal=optimal)
        if path_segment.size != 0:
            if los:
                path = np.vstack((path, self.smooth_path_los(path_segment)[1:]))
            else:
                path = np.vstack((path, self.smooth_path_los_for_non_optimal(path_segment)[1:]))

        # A* failing to connect start->goal should not happen except in pathological cases; fall back
        # to a direct start->goal segment so the rest of the pipeline always has a valid path.
        if not np.array_equal(np.array(path[-1]), self.prm.nodes[self.prm.cfg.goal_idx]):
            print(f"[GlobalPath] WARNING: Path does not reach goal! Path length: {len(path)}")
            if len(path) == 1:
                path = np.vstack((path, self.prm.nodes[self.prm.cfg.goal_idx]))

        for i in range(len(path) - 1):
            if not self.prm.is_traversable(path[i], path[i + 1], check_padding=False):
                print(f"[GlobalPath] WARNING: Path segment from {i} to {i + 1} is not traversable! (path length: {len(path)})")

        path = self.resample_path(path, num_points=self.cfg.num_smooth_points)

        if not np.array_equal(path[-1], self.prm.nodes[self.prm.cfg.goal_idx]):
            raise RuntimeError(f"[GlobalPath] Path does not reach goal after resampling! Path length: {len(path)}")

        if choice == "infeasible":
            path = self.add_noise_to_path(path, noise_level=self.cfg.add_noise)

        path = [(x, y, z + self.cfg.z_offset / self.prm.v_scale) for (x, y, z) in path]
        self.path = path
        self.scale_path_to_world()
        if self.cfg.visualise:
            self.visualise(color=(1, 1, 1, 1))

    # =========================================================================
    # Path pipeline v2
    # =========================================================================

    def _find_path_v2(self) -> None:
        """v2 path pipeline: A* -> LOS smoothing -> corner-chord repair -> shaped noise -> blocking event.

        Differences from the legacy `find_path` (which stays untouched so Go2W is unaffected):

        * noise is applied to the **sparse** smoothed waypoints (before resampling), its amplitude is
          `min(noise_max_m, noise_clearance_frac * clearance)`, candidates are rejection-sampled, and
          the first/last waypoints are locked to the spawn/goal - so the path can no longer disagree
          with the goal, and noise never squeezes a waypoint through a wall;
        * the `infeasible` category no longer means "1 m of noise everywhere"; it means "GBFS path with
          no LOS smoothing plus one guaranteed structured blocking event" (see `inject_blocking_event`);
        * every one of the `num_smooth_points - 1` segments gets a feasibility / pinch mask and a
          payment gate, consumed by `MultiPath.get_all_path_metrics` and the reward terms.
        """
        if self.prm.cfg.start_idx is None or self.prm.cfg.goal_idx is None:
            raise RuntimeError("Start and goal indices must be set in the PRM before finding a path.")

        choice = random.choices(self.cfg.path_categories, weights=self.cfg.category_weights, k=1)[0]
        self.category = choice
        if choice == "optimal":
            optimal, los = True, True
        elif choice == "mildly_non_optimal":
            optimal, los = False, True
        elif choice in ("highly_non_optimal", "infeasible"):
            optimal, los = False, False
        else:
            raise RuntimeError(f"Invalid path category choice: {choice}")
        if not optimal and self.cfg.n_waypoints > 0:
            self.sample_waypoints()

        start_node = self.prm.nodes[self.prm.cfg.start_idx].astype(np.float64)
        goal_node = self.prm.nodes[self.prm.cfg.goal_idx].astype(np.float64)
        path_segment = self.astar(self.prm.cfg.start_idx, self.prm.cfg.goal_idx, optimal=optimal)

        self.a_star_failed = path_segment.size == 0
        self.a_star_grid_fallback = False
        if self.a_star_failed and astar_mode() == A_STAR_MODE_GRID_FALLBACK:
            # The PRM is a sparse random graph; a narrow corridor it failed to thread can still be
            # connected on the free grid. Try the deterministic cell-level A* before the straight
            # fallback (which is only for genuinely unreachable spawn/goal pairs).
            # Grid fallback is a rescue for PRM disconnects: keep it on the validity threshold
            # itself (0.31) so tight-but-valid 0.6-0.8 m gaps that the margin-filtered PRM missed
            # are still recovered; final compute_segment_masks enforces the same 0.31 contract.
            grid_path = self.prm.grid_astar(start_node, goal_node, clearance_m=self.cfg.seg_padding_m)
            if grid_path is not None and grid_path.shape[0] >= 2:
                path_segment = grid_path
                self.a_star_failed = False
                self.a_star_grid_fallback = True
                print("[GlobalPath] PRM A* failed; grid A* produced a fallback path.")
        if self.a_star_failed:
            print("[GlobalPath] WARNING: A* failed to find a path; falling back to a direct segment.")
            path = np.vstack([start_node, goal_node])
        elif los:
            smoothed, idx = self.smooth_path_los_with_indices(path_segment)
            path = self.repair_corner_chords(smoothed, path_segment, idx)
        else:
            path = self.smooth_path_los_for_non_optimal(path_segment)

        path = self._lock_endpoints(path)

        # 1) clearance-adaptive noise on the sparse waypoints (endpoints stay locked)
        path = self.add_shaped_noise_to_path(path)

        # 2) resample to the fixed waypoint count, endpoints still locked; preserve corner
        # vertices so the 15-point chords stay on validated edges instead of cutting corners
        path = self.resample_path_preserving_vertices(path, num_points=self.cfg.num_smooth_points)
        path = self._lock_endpoints(path)
        # 2b) replace the linear z chord between sparse waypoints with the height-map height at
        # each resampled xy. LOS collapses a staircase into one chord (per-cell step rise <=
        # max_height_diff), and `resample_path` interpolates z straight across it, so the path
        # floated through/inside the steps on long spans and its dir_z was a shallow ramp. Snapping
        # z here also makes the injection guard below see real stair dz values. If a long chord
        # still skips a terrain rise between waypoints, rebuild the 15 points from a cell-resolution
        # terrain-following polyline so at least the hill/platform is represented.
        path = self.snap_path_z_to_heightfield(path)
        path = self._refine_terrain_waypoints(path)

        # 3) at most one structured local blocking event per episode
        self.block_event = None
        if self.cfg.inject_blocking_event and (
            choice == "infeasible" or random.random() < self._block_probability()
        ):
            self.block_event = self.inject_blocking_event(path)

        # 4) per-segment feasibility / pinch masks (after noise + injection, before z_offset)
        self.compute_segment_masks(path)

        # 5) dense equal-arc-length path for progress tracking and the local observation
        self.build_dense_path(path)

        path = [(x, y, z + self.cfg.z_offset / self.prm.v_scale) for (x, y, z) in path]
        self.path = path
        self.scale_path_to_world()
        if self.cfg.visualise:
            self.visualise(color=(1, 1, 1, 1))

    def _lock_endpoints(self, path: np.ndarray) -> np.ndarray:
        """Force the first/last waypoints onto the spawn/goal PRM nodes."""
        path = np.array(path, dtype=np.float64, copy=True)
        path[0] = self.prm.nodes[self.prm.cfg.start_idx]
        path[-1] = self.prm.nodes[self.prm.cfg.goal_idx]
        return path

    def snap_path_z_to_heightfield(self, path: np.ndarray) -> np.ndarray:
        """Set each in-bounds waypoint's z to the height-map height under its (x, y).

        `resample_path` interpolates (x, y, z) linearly between sparse waypoints, which turns a
        staircase chord into a ramp that sits below the treads and cuts through the upper steps.
        The waypoint xy stay where the A*/smoothing/resampling put them; only z is refreshed before
        the blocking-event guard and the dense-path resampling consume it.
        """
        snapped = np.array(path, dtype=np.float64, copy=True)
        heights = self.prm._height_np
        rows, cols = heights.shape
        for i in range(len(snapped)):
            x, y = snapped[i, 0], snapped[i, 1]
            if not self.prm.in_bounds((x, y, snapped[i, 2])):
                continue
            ix = int(np.clip(np.rint(x), 0, rows - 1))
            iy = int(np.clip(np.rint(y), 0, cols - 1))
            snapped[i, 2] = float(heights[ix, iy])
        return snapped

    def _segment_worst_cut(self, a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray, float]:
        """Largest height-map excess above the straight 3D chord a->b along its xy rasterisation.

        Returns `(excess_in_height_units, xy_point, z_height)` at the worst cell; excess <= 0 means
        the chord stays on/above the terrain everywhere along the segment.
        """
        heights = self.prm._height_np
        cc, rr = self.prm._segment_cells(a, b)
        if cc.size == 0:
            return -1.0, a[:2].copy(), float(a[2])
        x0, y0, z0 = float(a[0]), float(a[1]), float(a[2])
        x1, y1, z1 = float(b[0]), float(b[1]), float(b[2])
        dx, dy = x1 - x0, y1 - y0
        dxy2 = dx * dx + dy * dy
        if dxy2 < 1e-12:
            t = np.zeros(cc.shape, dtype=np.float64)
        else:
            t = np.clip(((cc - x0) * dx + (rr - y0) * dy) / dxy2, 0.0, 1.0)
        z_chord = z0 + t * (z1 - z0)
        terrain_h = heights[cc, rr].astype(np.float64)
        excess = terrain_h - z_chord
        k = int(np.argmax(excess))
        tk = float(t[k])
        point_xy = np.array([x0 + tk * dx, y0 + tk * dy], dtype=np.float64)
        return float(excess[k]), point_xy, float(terrain_h[k])

    def _refine_terrain_waypoints(self, path: np.ndarray) -> np.ndarray:
        """Insert a terrain-peak waypoint when a 15-point chord skips a stair/platform hill.

        LOS smoothing may collapse a full ground->stairs->platform->stairs->ground hill into one
        straight xy segment (each tread rise is <= max_height_diff); snapping only the sparse
        waypoints then leaves both endpoints at ground z and the 3D segment passes through the
        hill. For each offending chord insert the terrain peak (on the same validated xy line, so
        the split sub-segments remain passable); when the fixed waypoint budget is full, drop the
        least-deviating interior corner whose shortcut is still passable and terrain-safe.
        """
        pts = np.asarray(path, dtype=np.float64).copy()
        num_points = int(self.cfg.num_smooth_points)
        tol_units = 0.10 / max(float(self.prm.v_scale), 1e-9)  # 10 cm physical tolerance
        for _ in range(max(2, num_points)):
            worst = None
            for i in range(len(pts) - 1):
                excess, xy, z_h = self._segment_worst_cut(pts[i], pts[i + 1])
                if excess > tol_units and (worst is None or excess > worst[0]):
                    worst = (excess, i, xy, z_h)
            if worst is None:
                break
            _, seg_i, xy, z_h = worst
            new_pt = np.array([xy[0], xy[1], z_h], dtype=np.float64)
            if float(np.min(np.linalg.norm(pts[:, :2] - new_pt[:2], axis=1))) < 1e-6:
                break
            if len(pts) < num_points:
                pts = np.insert(pts, seg_i + 1, new_pt, axis=0)
                continue
            if len(pts) > num_points:
                break
            # Budget full: free one slot by dropping the least-deviating removable interior corner.
            best = None
            for j in range(1, len(pts) - 1):
                a, b = pts[j - 1], pts[j + 1]
                if j == seg_i + 1:
                    continue  # don't delete the endpoint of the offending segment we are splitting
                if not self.prm.segment_passable(a, b, self._plan_padding_m):
                    continue
                excess_j, _, _ = self._segment_worst_cut(a, b)
                if excess_j > tol_units:
                    continue
                ab = b[:2] - a[:2]
                l2 = float(ab @ ab)
                if l2 < 1e-12:
                    dev = float(np.linalg.norm(pts[j, :2] - a[:2]))
                else:
                    t = float(np.clip((pts[j, :2] - a[:2]) @ ab / l2, 0.0, 1.0))
                    dev = float(np.linalg.norm(pts[j, :2] - (a[:2] + t * ab)))
                if best is None or dev < best[0]:
                    best = (dev, j)
            if best is None:
                break
            drop_j = best[1]
            ins = seg_i + 1
            pts = np.insert(pts, ins, new_pt, axis=0)
            remove_idx = drop_j if drop_j < ins else drop_j + 1
            if remove_idx == ins:
                remove_idx += 1 if ins + 1 < len(pts) else -1
                if remove_idx < 0 or remove_idx >= len(pts) or remove_idx in (0, len(pts) - 1):
                    break
            pts = np.delete(pts, remove_idx, axis=0)
        return pts

    def _block_probability(self) -> float:
        """Ramped probability of injecting a blocking event (0.15 -> 0.30 over `block_prob_ramp_iters`)."""
        return blocker_probability(self.cfg)

    def smooth_path_los_with_indices(self, path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`smooth_path_los`, also returning which nodes of `path` each kept point came from.

        Unlike the legacy smoother, the line-of-sight test is the *body-width* `segment_passable`, not
        the PRM's 0.4 m cell dilation. A chord that clips the corner of a 0.8 m doorway can satisfy the
        cell test while being too narrow for the robot; rejecting it here keeps the doorway crossing
        straight, which is the one place the path must stay strict.
        """
        if path.size == 0:
            return path, np.zeros(0, dtype=np.int64)
        smoothed = [path[0]]
        idx = [0]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if self.prm.segment_passable(path[i], path[j], self._plan_padding_m):
                    break
                j -= 1
            smoothed.append(path[j])
            idx.append(j)
            i = j
        return np.array(smoothed), np.array(idx, dtype=np.int64)

    def repair_corner_chords(self, path: np.ndarray, raw: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Give an impassable smoothed chord a 50/50 chance of being repaired back into the corner.

        `smooth_path_los` cuts corners; a chord that is not actually passable for the body is exactly
        the "two endpoints free, everything in between blocked" signature a real obstacle produces.
        Half the time we restore the original A* corner nodes (a repaired, passable detour); the other
        half we leave the chord alone and let `compute_segment_masks` mark it invalid.
        """
        if len(path) < 2:
            return path
        out = [path[0]]
        for k in range(len(path) - 1):
            a, b = int(idx[k]), int(idx[k + 1])
            if b <= a + 1:
                out.append(path[k + 1])
                continue
            p1, p2 = path[k], path[k + 1]
            impassable = not self.prm.segment_passable(p1, p2, self._plan_padding_m)
            is_pinch = self.prm.segment_min_clearance(p1, p2) < self.cfg.pinch_clearance_m
            if impassable and not is_pinch and random.random() < 0.5:
                out.extend(raw[a + 1 : b + 1])
            else:
                out.append(path[k + 1])
        # drop consecutive duplicates (restored corners can coincide with the chord endpoints)
        deduped = [out[0]]
        for p in out[1:]:
            if np.linalg.norm(p[:2] - deduped[-1][:2]) > 1e-6:
                deduped.append(p)
        if len(deduped) < 2:
            deduped = [path[0], path[-1]]
        return np.array(deduped, dtype=np.float64)

    def add_shaped_noise_to_path(self, path: np.ndarray) -> np.ndarray:
        """Clearance-adaptive, rejection-sampled 2D noise on the interior waypoints.

        Amplitude is `min(noise_max_m, noise_clearance_frac * clearance(p_i))` (metres, converted to
        height-map cells), so a waypoint in a 0.8 m doorway gets (almost) no noise while an open-floor
        waypoint gets up to `noise_max_m`. Endpoints are never perturbed: the path's tail must agree
        with the goal the robot is actually rewarded for reaching.
        """
        h_scale = self.prm.h_scale
        noisy = np.array(path, dtype=np.float64, copy=True)
        for i in range(1, len(path) - 1):
            # A waypoint that is already outside the tile (a failed A* falls back to a straight
            # spawn-goal segment, which can leave the map) must not be perturbed: `segment_passable`
            # rejects out-of-map points, so every candidate would be refused anyway.
            if not self.prm.in_bounds(path[i]):
                continue
            # Never perturb a waypoint that belongs to a pinch (narrow doorway / corridor) segment.
            # Rejection sampling alone is not enough: it validates the *sparse* segments, but after
            # resampling a nudged endpoint can still clip the corner of a 0.8 m doorway.
            if self.prm.segment_min_clearance(path[i - 1], path[i]) < self.cfg.pinch_clearance_m:
                continue
            if self.prm.segment_min_clearance(path[i], path[i + 1]) < self.cfg.pinch_clearance_m:
                continue
            clearance_m = self.prm.clearance_at(path[i])
            amp_m = min(self.cfg.noise_max_m, self.cfg.noise_clearance_frac * clearance_m)
            amp_cells = amp_m / h_scale
            if amp_cells <= 1e-3:
                continue
            for _ in range(max(1, self.cfg.noise_reject_tries)):
                r = amp_cells * np.sqrt(np.random.uniform(0.0, 1.0))
                theta = np.random.uniform(0.0, 2.0 * np.pi)
                candidate = path[i].copy()
                candidate[0] += r * np.cos(theta)
                candidate[1] += r * np.sin(theta)
                # Validate against the already-updated left neighbour (`noisy[i-1]`), not the
                # original `path[i-1]`: checking against originals let adjacent moved waypoints
                # form an unvalidated chord that clips corners / clearance < seg_padding_m.
                if self.prm.segment_passable(noisy[i - 1], candidate, self._plan_padding_m) and self.prm.segment_passable(
                    candidate, path[i + 1], self._plan_padding_m
                ):
                    noisy[i] = candidate
                    break
        return noisy

    def inject_blocking_event(self, path: np.ndarray) -> Optional[tuple[int, float]]:
        """Push one interior waypoint into the nearest wall, faking a newly appeared obstacle.

        This is the *only* way the pipeline produces a genuinely infeasible segment: the path is
        otherwise geometrically valid. Constraints from the design (all of them protect something
        specific):

        * clearance in [0.30, 1.00] m - close enough that pushing lands inside the obstacle, and far
          enough that there is room on the other side to detour;
        * at least 1.5 m of free space on the opposite side - a detour must exist;
        * no |dz| > 0.15 m over the three neighbouring waypoints - never inject on stairs or pits;
        * at least two segments away from any pinch segment - narrow doorways stay strictly valid.

        Returns `(waypoint_index, push_distance_m)` or `None`.
        """
        n = len(path)
        h_scale = self.prm.h_scale
        candidates = list(range(2, min(n - 2, 12) + 1))
        random.shuffle(candidates)
        for i in candidates:
            p = path[i]
            clearance_m = self.prm.clearance_at(p)
            if not (0.30 <= clearance_m <= 1.00):
                continue

            # never inject on stairs / pit edges
            dz = max(abs(path[j][2] - p[2]) for j in (i - 1, i, i + 1))
            if dz > 0.15 / self.prm.v_scale:
                continue

            # stay at least two segments away from any pinch segment
            near_pinch = False
            for j in range(max(0, i - 2), min(n - 1, i + 2)):
                if self.prm.segment_min_clearance(path[j], path[j + 1]) < self.cfg.pinch_clearance_m:
                    near_pinch = True
                    break
            if near_pinch:
                continue

            # perpendicular to the local path direction, pointing at the tighter side
            d = path[i + 1][:2] - path[i - 1][:2]
            norm = np.linalg.norm(d)
            if norm < 1e-6:
                continue
            perp = np.array([-d[1], d[0]]) / norm
            probe = np.array([perp[0], perp[1], 0.0]) * (0.2 / h_scale)
            if self.prm.clearance_at(p + probe) > self.prm.clearance_at(p - probe):
                perp = -perp

            # the opposite side must stay free for at least 1.5 m
            free_behind = True
            for s in np.linspace(0.2, 1.5, 7):
                behind = p + np.array([-perp[0], -perp[1], 0.0]) * (s / h_scale)
                if self.prm.clearance_at(behind) <= 0.0:
                    free_behind = False
                    break
            if not free_behind:
                continue

            push_m = clearance_m + 0.30
            new_xy = p[:2] + perp * (push_m / h_scale)
            # `clearance_at` clamps to the map, so an out-of-map point could otherwise be accepted
            # as "inside an obstacle" and poison the path with a waypoint outside the tile.
            if not self.prm.in_bounds(new_xy):
                continue
            if self.prm.clearance_at([new_xy[0], new_xy[1], p[2]]) != 0.0:
                continue

            # z is deliberately left untouched: re-reading the height map here would teleport the
            # waypoint onto the wall top or into a pit floor.
            path[i][0], path[i][1] = new_xy
            return (i, push_m)
        return None

    def compute_segment_masks(self, path: np.ndarray) -> None:
        """Per-segment feasibility, pinch and push masks over the final waypoint set."""
        n = len(path)
        num_seg = n - 1
        seg_passable = np.zeros(num_seg, dtype=bool)
        pinch_mask = np.zeros(num_seg, dtype=bool)
        push_per_seg = np.zeros(num_seg, dtype=np.float32)
        world_blocker_mask = np.zeros(num_seg, dtype=bool)
        blocker_anchor_h = None
        for i in range(num_seg):
            seg_passable[i] = self.prm.world_segment_passable(
                path[i], path[i + 1], self.cfg.seg_padding_m
            )
            pinch_mask[i] = (
                self.prm.world_segment_min_clearance(path[i], path[i + 1])
                < self.cfg.pinch_clearance_m
            )
            world_blocker_mask[i] = self.prm.segment_has_unmapped_blocker(path[i], path[i + 1])
            if world_blocker_mask[i] and blocker_anchor_h is None:
                blocker_anchor_h = self.prm.segment_unmapped_blocker_center(path[i], path[i + 1])

        if self.block_event is not None:
            i, push_m = self.block_event
            for seg in (i - 1, i):
                if 0 <= seg < num_seg:
                    seg_passable[seg] = False
                    push_per_seg[seg] = push_m
                    world_blocker_mask[seg] = True
            blocker_anchor_h = np.asarray(path[i, :2], dtype=np.float64)

        self.seg_passable = seg_passable
        self.pinch_mask = pinch_mask
        self.push_per_seg = push_per_seg
        self.world_blocker_mask = world_blocker_mask
        blocked_segments = np.flatnonzero(world_blocker_mask)
        self.blocker_vertex_index = int(blocked_segments[0]) if blocked_segments.size else None
        self.blocker_anchor_h = blocker_anchor_h

    def build_dense_path(self, path: np.ndarray) -> None:
        """Dense path in height-map coordinates, with `z_offset` already applied.

        Vertex-preserving in xy so the 64-point local-path observation follows the same polyline
        as the global path instead of cutting its corners, and every dense point's z is refreshed
        from the height map: linear z interpolation between sparse waypoints left the local path
        (and its dir_z / FiLM context) at ground height inside stair flights and platforms.
        """
        dense = self.resample_path_preserving_vertices(
            np.array(path, dtype=np.float64), self.cfg.num_dense_points
        )
        dense = self.snap_path_z_to_heightfield(dense)
        dense[:, 2] += self.cfg.z_offset / self.prm.v_scale
        self.path_dense = dense

    def euclidean(self, p1: np.ndarray, p2: np.ndarray, optimal: bool = True) -> float:
        """Distance heuristic between two points: true Euclidean distance if `optimal`, otherwise a
        blend biased towards the first sampled waypoint (to encourage non-optimal routes)."""
        assert len(p1) == len(p2) and len(p1) in (2, 3), "Points must both be 2D or 3D."
        true_distance = float(np.linalg.norm(p1 - p2))
        if optimal:
            return true_distance

        wp = self.prm.nodes[self.waypoints[0]]
        distance_waypoint = float(np.linalg.norm(p1 - wp))
        beta = 0.1
        return beta * true_distance + (1 - beta) * distance_waypoint

    def astar(self, start: int, goal: int, optimal: bool = True) -> np.ndarray:
        """A* search over the PRM roadmap, returning the path as an array of height-map coordinates.

        When `optimal=False`, this isn't really A* despite the `g_score`/`f_score` naming: edge costs
        are never accumulated into `tentative_g` (see below), so the search degenerates to greedy
        best-first search (GBFS), biased towards `self.waypoints[0]` via `euclidean`'s non-optimal
        heuristic. That's deliberate - it's what produces the intentionally suboptimal/meandering
        paths for the non-"optimal" path categories - but worth knowing before assuming `g_score`
        here means real path cost.
        """
        num_nodes = self.prm.nodes.shape[0]

        if not hasattr(self, "_came_from") or self._came_from.shape[0] != num_nodes:
            self._came_from = np.empty(num_nodes, dtype=np.int32)
        came_from = self._came_from
        came_from[:] = -1  # -1 means "no parent"

        if not hasattr(self, "_open_mask") or self._open_mask.shape[0] != num_nodes:
            self._open_mask = np.zeros(num_nodes, dtype=bool)
        open_mask = self._open_mask
        open_mask[:] = False
        open_mask[start] = True

        if not hasattr(self, "_g_score"):
            self._g_score = np.full(num_nodes, np.inf, dtype=np.float32)
        g_score = self._g_score
        g_score[:] = np.inf
        g_score[start] = 0.0

        if not hasattr(self, "_f_score"):
            self._f_score = np.full(num_nodes, np.inf, dtype=np.float32)
        f_score = self._f_score
        f_score[:] = np.inf
        f_score[start] = self.euclidean(self.prm.nodes[start], self.prm.nodes[goal], optimal=optimal)

        while open_mask.any():
            candidates = np.where(open_mask, f_score, np.inf)
            current = np.argmin(candidates)

            if current == goal:
                path_nodes = [current]
                while came_from[current] != -1:
                    current = came_from[current]
                    path_nodes.append(current)
                path_nodes.reverse()
                return self.prm.nodes[path_nodes]

            open_mask[current] = False
            for neighbor in self.prm.roadmap[current]:
                tentative_g = g_score[current]
                if optimal:
                    tentative_g += self.euclidean(self.prm.nodes[current], self.prm.nodes[neighbor])
                # else: no edge cost added - g_score stays 0 along the frontier, so ordering is driven
                # purely by f_score's (biased) heuristic below. This is what makes optimal=False GBFS,
                # not A* - see the docstring.

                if tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.euclidean(self.prm.nodes[neighbor], self.prm.nodes[goal], optimal=optimal)
                    open_mask[neighbor] = True

        print("[GlobalPath] WARNING: A* failed to find a path.")
        return np.array([])

    def smooth_path_los(self, path: np.ndarray) -> np.ndarray:
        """Simplify a path by connecting waypoints directly whenever there's line-of-sight.

        From each waypoint, tries to jump as far ahead as possible (all the way to the end first,
        backing off until a traversable straight line is found).
        """
        if path.size == 0:
            return path
        assert path.ndim == 2 and path.shape[1] == 3, f"Expected path shape (N, 3), got {path.shape}"

        smoothed_path = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1  # try to jump straight to the end
            while j > i + 1:
                if self.prm.is_traversable(path[i], path[j], check_padding=True):
                    break
                j -= 1
            smoothed_path.append(path[j])
            i = j
        return np.array(smoothed_path)

    def smooth_path_los_for_non_optimal(self, path: np.ndarray) -> np.ndarray:
        """Line-of-sight smoothing variant that keeps the path non-optimal.

        Unlike `smooth_path_los` (which jumps as far as possible), this walks forward one waypoint
        at a time and stops advancing as soon as line-of-sight to the next point would break,
        preserving more of the original (longer, less direct) route.
        """
        if path.size == 0:
            return path
        assert path.ndim == 2 and path.shape[1] == 3, f"Expected path shape (N, 3), got {path.shape}"

        smoothed_path = [path[0]]
        i = 0
        while i < len(path) - 2:
            j = i
            traversable = True
            while j < len(path) - 1:
                j += 1
                traversable = self.prm.is_traversable(path[i], path[j], check_padding=True)
                if not traversable:
                    break
            smoothed_path.append(path[j - 1])
            if (not traversable) and j - 1 == i:
                raise RuntimeError(f"Cannot progress from point {i} to {i + 1} in path smoothing!")
            i = j - 1
        smoothed_path.append(path[-1])
        return np.array(smoothed_path)

    @property
    def _plan_padding_m(self) -> float:
        """Planning clearance: the validity threshold plus a half-cell rasterisation margin."""
        return float(self.cfg.seg_padding_m) + 0.5 * float(self.prm.h_scale)

    def resample_path_preserving_vertices(self, path: np.ndarray, num_points: int) -> np.ndarray:
        """Resample a polyline to `num_points` while keeping its corner vertices.

        Equal-arc resampling without vertices cuts every corner (the 15-point output is built by
        connecting samples on different legs), which routinely clips wall/pit clearance even when
        the pre-resample path is `segment_passable` end to end. Keeping the vertices and
        subdividing the segments proportional to their lengths keeps every output segment on a
        validated edge of the input polyline.
        """
        pts = np.asarray(path, dtype=np.float64)
        # Drop consecutive duplicate xy points.
        dedup = [pts[0]]
        for p in pts[1:]:
            if np.linalg.norm(p[:2] - dedup[-1][:2]) > 1e-9:
                dedup.append(p)
        pts = np.asarray(dedup, dtype=np.float64)
        if len(pts) == 1:
            return np.repeat(pts, num_points, axis=0)
        # Too many vertices: greedily drop the smallest-deviation vertex whose shortcut is still
        # passable on the same clearance/height contract.
        while len(pts) > num_points:
            best_i = None
            best_dev = None
            for i in range(1, len(pts) - 1):
                if not self.prm.segment_passable(pts[i - 1], pts[i + 1], self._plan_padding_m):
                    continue
                ab = pts[i + 1, :2] - pts[i - 1, :2]
                l2 = float(ab @ ab)
                if l2 < 1e-12:
                    dev = float(np.linalg.norm(pts[i, :2] - pts[i - 1, :2]))
                else:
                    t = float(np.clip((pts[i, :2] - pts[i - 1, :2]) @ ab / l2, 0.0, 1.0))
                    dev = float(np.linalg.norm(pts[i, :2] - (pts[i - 1, :2] + t * ab)))
                if best_dev is None or dev < best_dev:
                    best_dev = dev
                    best_i = i
            if best_i is None:
                return self.resample_path(pts, num_points)
            pts = np.delete(pts, best_i, axis=0)
        n_extra = num_points - len(pts)
        seg_len = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
        counts = np.ones(len(seg_len), dtype=np.int64)
        if n_extra > 0 and len(seg_len) > 0 and seg_len.sum() > 0:
            add = n_extra * seg_len / seg_len.sum()
            base = np.floor(add).astype(np.int64)
            rem = int(n_extra - base.sum())
            if rem > 0:
                order = np.argsort(-(add - base))
                base[order[:rem]] += 1
            counts += base
        out = [pts[0]]
        for seg_i, n_sub in enumerate(counts.tolist()):
            a = pts[seg_i]
            b = pts[seg_i + 1]
            for k in range(1, n_sub + 1):
                t = k / float(n_sub)
                out.append((1.0 - t) * a + t * b)
        out = np.asarray(out, dtype=np.float64)
        if out.shape[0] != num_points:
            return self.resample_path(pts, num_points)
        return out

    def resample_path(self, path: np.ndarray, num_points: int) -> np.ndarray:
        """Resample a path to a fixed number of points, evenly spaced by arc length (straight-line interpolation)."""
        distances = np.cumsum(np.array([0] + [np.linalg.norm(path[i] - path[i - 1]) for i in range(1, len(path))]))
        total_dist = distances[-1]
        if total_dist == 0:
            first_pt = path[0]
            return np.repeat(first_pt[np.newaxis, :], num_points, axis=0)

        sample_distances = np.linspace(0, total_dist, num_points)
        resampled_path = []
        for d in sample_distances:
            idx = np.searchsorted(distances, d)
            if idx == 0:
                resampled_path.append(path[0])
            elif idx >= len(path):
                resampled_path.append(path[-1])
            else:
                t = (d - distances[idx - 1]) / (distances[idx] - distances[idx - 1])
                resampled_path.append((1 - t) * path[idx - 1] + t * path[idx])
        return np.array(resampled_path)

    def add_noise_to_path(self, path: np.ndarray, noise_level: float = 1) -> np.ndarray:
        """Add random 2D (x, y) noise to every waypoint, sampled uniformly within `noise_level` radius."""
        assert path.ndim == 2 and path.shape[1] == 3, f"Expected path shape (N, 3), got {path.shape}"

        n_points = path.shape[0]
        r = noise_level * np.sqrt(np.random.uniform(0, 1, size=n_points))
        theta = np.random.uniform(0, 2 * np.pi, size=n_points)

        noisy_path = path.copy()
        noisy_path[:, 0] += r * np.cos(theta)
        noisy_path[:, 1] += r * np.sin(theta)
        return noisy_path

    def scale_path_to_world(self) -> None:
        """Rescale `self.path` (height-map coordinates) to world coordinates, stored in `self.path_w`."""
        self.path_w = self.prm.rescale_points_to_world(torch.tensor(self.path, dtype=torch.float32))

    def visualise(self, color: tuple = (1, 1, 1, 1), print_wp: bool = False) -> None:
        from omni.isaac.debug_draw import _debug_draw

        rescaled_path = self.prm.rescale_points_to_world(torch.tensor(self.path, dtype=torch.float32)).tolist()
        draw = _debug_draw.acquire_debug_draw_interface()
        draw.draw_lines(rescaled_path[:-1], rescaled_path[1:], [color] * len(rescaled_path[1:]), [2] * len(rescaled_path[1:]))

        if self.cfg.n_waypoints > 0 and print_wp:
            waypoint_coords = [self.prm.nodes[idx] for idx in self.waypoints]
            print("Waypoints (bin coords):", waypoint_coords)


class WorldPathTracker:
    """Privileged per-episode H_world reference path (2026-12-14, changes 2/3).

    The full spawn->goal cell-A* route on H_world with the placed episode prop's footprint is
    recorded at placement time (`set`). The actor never sees it; the critic's path observations and
    the progress/deviation/heading rewards use it on prop episodes (`active=True`). Inactive
    episodes fall back to the nominal path at every call site, so both layouts share one code path.

    When a case-A blocker admits symmetric local detours on both sides (`set_pair`), the tracker
    keeps both routes and pays whichever side the robot takes; it locks that side once the robot
    commits past the shared prefix so progress cannot be doubled by switching sides.

    Progress uses the same payment contract as the nominal v2 tracker: the projection is followed
    at most `SYNC_RATE` m/step, credit is paid at most `PAY_CAP` m/step while within `gate_m` of
    the route and within `CONT_TOL` of the projection, and the optional S1b displacement cap
    (`GO2W_S1B_DISPLACEMENT_CAP`) applies. The world path is always passable, so there is no
    invalid/relax/settlement machinery here - continuous payment is the intended teacher signal.
    """

    def __init__(
        self,
        num_envs: int,
        max_points: int,
        device: torch.device,
        gate_m: float = 0.8,
        s1b_displacement_cap: Optional[bool] = None,
    ):
        self.num_envs = int(num_envs)
        self.max_points = int(max_points)
        self.device = device
        self.gate_m = float(gate_m)
        self.s1b_displacement_cap = (
            os.environ.get("GO2W_S1B_DISPLACEMENT_CAP", "1") != "0"
            if s1b_displacement_cap is None
            else bool(s1b_displacement_cap)
        )
        self.points_w = torch.zeros((self.num_envs, self.max_points, 3), dtype=torch.float32, device=device)
        self.mask = torch.zeros((self.num_envs, self.max_points), dtype=torch.bool, device=device)
        self.cum = torch.zeros((self.num_envs, self.max_points), dtype=torch.float32, device=device)
        # Optional mirrored side route for case-A blockers where both sides are passable.
        self.alt_points_w = torch.zeros_like(self.points_w)
        self.alt_mask = torch.zeros_like(self.mask)
        self.alt_cum = torch.zeros_like(self.cum)
        self.has_alt = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
        self.selected_side = torch.zeros((self.num_envs,), dtype=torch.long, device=device)
        self.side_locked = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
        self.divergence_arc = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
        self.active = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
        self.s_track = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
        self.s_reward = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
        self.distance = torch.full((self.num_envs,), float("inf"), dtype=torch.float32, device=device)
        self.progress = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
        self._last_inv_pos: Optional[torch.Tensor] = None
        self._last_inv_rot: Optional[torch.Tensor] = None
        self._prev_robot_pos_w: Optional[torch.Tensor] = None
        self._prev_pos_valid = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)

    def reset(self, env_ids) -> None:
        if isinstance(env_ids, torch.Tensor):
            if env_ids.numel() == 0:
                return
            ids = env_ids.to(self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(list(env_ids), device=self.device, dtype=torch.long)
            if ids.numel() == 0:
                return
        self.active[ids] = False
        self.mask[ids] = False
        self.alt_mask[ids] = False
        self.has_alt[ids] = False
        self.selected_side[ids] = 0
        self.side_locked[ids] = False
        self.divergence_arc[ids] = 0.0
        self.s_track[ids] = 0.0
        self.s_reward[ids] = 0.0
        self.distance[ids] = float("inf")
        self.progress[ids] = 0.0
        self._prev_pos_valid[ids] = False

    def _write_route(self, env_id: int, points: torch.Tensor, points_buf, mask_buf, cum_buf) -> int:
        count = min(int(points.shape[0]), self.max_points)
        points_buf[env_id] = 0.0
        mask_buf[env_id] = False
        cum_buf[env_id] = 0.0
        if count < 2:
            return count
        points_buf[env_id, :count] = points[:count]
        mask_buf[env_id, :count] = True
        seg = torch.norm(points[1:count] - points[: count - 1], dim=-1)
        cum_buf[env_id, 0] = 0.0
        cum_buf[env_id, 1:count] = torch.cumsum(seg, dim=0)
        if count < self.max_points:
            cum_buf[env_id, count:] = cum_buf[env_id, count - 1]
        return count

    def _reset_tracking(self, env_id: int, active: bool) -> None:
        self.s_track[env_id] = 0.0
        self.s_reward[env_id] = 0.0
        self.distance[env_id] = float("inf")
        self.progress[env_id] = 0.0
        self.active[env_id] = active
        self._prev_pos_valid[env_id] = False

    def set(self, env_id: int, points_w: torch.Tensor) -> None:
        """Record one env's world-frame reference path, `(M, 3)`, and activate it."""
        points = points_w.to(self.device, dtype=torch.float32)
        count = self._write_route(env_id, points, self.points_w, self.mask, self.cum)
        self.alt_mask[env_id] = False
        self.has_alt[env_id] = False
        self.selected_side[env_id] = 0
        self.side_locked[env_id] = False
        self.divergence_arc[env_id] = 0.0
        self._reset_tracking(env_id, count >= 2)

    def set_pair(self, env_id: int, points_a: torch.Tensor, points_b: torch.Tensor) -> None:
        """Record two world-frame side routes (shared nominal prefix/suffix) for one env.

        Both sides are valid at placement; the tracker picks whichever the robot approaches and
        locks that side once the robot commits past the shared prefix, so the same episode cannot
        earn progress on both routes.
        """
        a = points_a.to(self.device, dtype=torch.float32)
        b = points_b.to(self.device, dtype=torch.float32)
        ca = self._write_route(env_id, a, self.points_w, self.mask, self.cum)
        cb = self._write_route(env_id, b, self.alt_points_w, self.alt_mask, self.alt_cum)
        if ca < 2 and cb < 2:
            self.active[env_id] = False
            self.has_alt[env_id] = False
            self._reset_tracking(env_id, False)
            return
        if ca < 2 or cb < 2:
            if cb >= 2:
                self.points_w[env_id] = self.alt_points_w[env_id]
                self.mask[env_id] = self.alt_mask[env_id]
                self.cum[env_id] = self.alt_cum[env_id]
            self.alt_mask[env_id] = False
            self.has_alt[env_id] = False
            self.selected_side[env_id] = 0
            self.side_locked[env_id] = False
            self.divergence_arc[env_id] = 0.0
            self._reset_tracking(env_id, True)
            return
        n = min(ca, cb)
        diff = torch.norm(
            self.points_w[env_id, :n, :2] - self.alt_points_w[env_id, :n, :2], dim=-1
        ) > 1e-4
        idxs = torch.nonzero(diff, as_tuple=False)
        if idxs.numel() == 0:
            self.alt_mask[env_id] = False
            self.has_alt[env_id] = False
            self.divergence_arc[env_id] = 0.0
        else:
            di = int(idxs[0].item())
            self.has_alt[env_id] = True
            self.divergence_arc[env_id] = (
                float(self.cum[env_id, max(di - 1, 0)].item()) if di > 0 else 0.0
            )
        self.selected_side[env_id] = 0
        self.side_locked[env_id] = False
        self._reset_tracking(env_id, True)

    def active_points(self, env_id: int) -> torch.Tensor:
        """Selected reference route for one env, `(M, 3)` (main or alternative side)."""
        points, mask, _ = self._selected_route()
        count = int(mask[env_id].sum().item())
        return points[env_id, :count]

    def _selected_route(self):
        if not bool(self.has_alt.any()):
            return self.points_w, self.mask, self.cum
        use_alt = self.has_alt & (self.selected_side == 1)
        if not bool(use_alt.any()):
            return self.points_w, self.mask, self.cum
        points = torch.where(use_alt[:, None, None], self.alt_points_w, self.points_w)
        mask = torch.where(use_alt[:, None], self.alt_mask, self.mask)
        cum = torch.where(use_alt[:, None], self.alt_cum, self.cum)
        return points, mask, cum

    def _project_route(self, points, mask, cum, robot_pos_w):
        pts = points[..., :2]
        a = pts[:, :-1]
        b = pts[:, 1:]
        seg = b - a
        lens = torch.norm(seg, dim=-1) + 1e-9
        valid = mask[:, :-1] & mask[:, 1:]
        robot = robot_pos_w[:, None, :2]
        t = (torch.sum((robot - a) * seg, dim=-1) / (lens**2)).clamp(0.0, 1.0)
        proj = a + t.unsqueeze(-1) * seg
        dist = torch.norm(robot - proj, dim=-1)
        dist = torch.where(valid, dist, torch.full_like(dist, float("inf")))
        best_d, best_i = torch.min(dist, dim=1)
        best_lens = lens.gather(1, best_i.unsqueeze(1)).squeeze(1)
        best_t = t.gather(1, best_i.unsqueeze(1)).squeeze(1)
        # `cum[i]` is the arc length at point i, i.e. the start of segment i.
        prev_cum = cum.gather(1, best_i.unsqueeze(1)).squeeze(1)
        return best_d, prev_cum + best_t * best_lens

    def refresh_frame(self, inverse_pos: torch.Tensor, inverse_rot: torch.Tensor) -> None:
        """Refresh only the body-frame transform used by the encoders.

        The stateful progress bookkeeping must run exactly once per sim step in `update`; the
        reset-placement path uses this after teleporting the robot so the first critic observation
        sees the new spawn frame without consuming (or zeroing) the step's progress.
        """
        self._last_inv_pos = inverse_pos
        self._last_inv_rot = inverse_rot

    def update(self, inverse_pos: torch.Tensor, inverse_rot: torch.Tensor, robot_pos_w: torch.Tensor) -> None:
        """Project every env onto its reference path and pay the advance. Call once per sim step."""
        if self._prev_robot_pos_w is None:
            disp = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
            disp_valid = torch.zeros_like(self.active)
            self._prev_robot_pos_w = robot_pos_w.clone()
        else:
            disp = torch.norm(robot_pos_w - self._prev_robot_pos_w, dim=1)
            disp_valid = self._prev_pos_valid.clone()
            self._prev_robot_pos_w = robot_pos_w.clone()
        self._prev_pos_valid.fill_(True)

        self._last_inv_pos = inverse_pos
        self._last_inv_rot = inverse_rot
        self.progress = torch.zeros_like(self.progress)
        best_d, s_glob = self._project_route(
            self.points_w, self.mask, self.cum, robot_pos_w
        )
        if bool(self.has_alt.any()):
            alt_d, alt_s = self._project_route(
                self.alt_points_w, self.alt_mask, self.alt_cum, robot_pos_w
            )
            both = self.has_alt
            choose_alt = alt_d < best_d - 1e-6
            cand = choose_alt.long()
            cand_s = torch.where(choose_alt, alt_s, s_glob)
            dmin = torch.minimum(best_d, alt_d)
            diff = (best_d - alt_d).abs()
            can_lock = (
                both
                & ~self.side_locked
                & (dmin <= self.gate_m)
                & (diff > 0.25)
                & (cand_s > self.divergence_arc + 0.25)
            )
            self.side_locked = self.side_locked | can_lock
            locked_sel = torch.where(can_lock, cand, self.selected_side)
            new_sel = torch.where(self.side_locked, locked_sel, cand)
            new_sel = torch.where(both, new_sel, torch.zeros_like(new_sel))
            self.selected_side = new_sel
            use_alt = new_sel == 1
            best_d = torch.where(use_alt, alt_d, best_d)
            s_glob = torch.where(use_alt, alt_s, s_glob)
        active = self.active
        self.distance = torch.where(active, best_d, torch.full_like(best_d, float("inf")))
        s_track_new = self.s_track + (s_glob - self.s_track).clamp(-SYNC_RATE, SYNC_RATE)
        payable = active & (best_d <= self.gate_m) & ((s_glob - s_track_new).abs() <= CONT_TOL)
        advance = (s_track_new - self.s_reward).clamp(min=0.0, max=PAY_CAP)
        if self.s1b_displacement_cap:
            slide = payable & disp_valid & (advance > S1B_CAP_TRIGGER_RATIO * disp)
            advance = torch.where(
                slide, torch.minimum(advance, S1B_CAP_RATIO * disp + S1B_CAP_SLACK_M), advance
            )
        self.progress = torch.where(payable & (advance > EPS), advance, torch.zeros_like(advance))
        self.s_reward = torch.where(active, torch.maximum(self.s_reward, s_track_new), self.s_reward)
        self.s_track = torch.where(active, s_track_new, self.s_track)

    def _sample(self, s: torch.Tensor) -> torch.Tensor:
        """Sample the selected route at arc lengths `s` `(B, N)`, clamped to the path ends."""
        points, mask, cum = self._selected_route()
        s = s.clamp(min=0.0)
        idx = torch.searchsorted(cum, s.contiguous(), right=True)
        # The padded tail repeats the final arc length, so `searchsorted(right=True)` lands past
        # the valid points at `s = L`. Clamp to the last real segment.
        counts = mask.sum(dim=1).clamp(min=2)
        idx = torch.minimum(idx, (counts - 1).unsqueeze(1).expand_as(idx)).clamp(min=1)
        i0 = idx - 1
        i1 = idx
        c0 = cum.gather(1, i0)
        c1 = cum.gather(1, i1)
        w = ((s - c0) / (c1 - c0 + 1e-9)).clamp(0.0, 1.0).unsqueeze(-1)
        p0 = points.gather(1, i0.unsqueeze(-1).expand(-1, -1, 3))
        p1 = points.gather(1, i1.unsqueeze(-1).expand(-1, -1, 3))
        return p0 + w * (p1 - p0)

    def _encode(self, s: torch.Tensor, raw_log_distance: bool) -> torch.Tensor:
        if self._last_inv_pos is None:
            return torch.zeros((*s.shape, 4), dtype=torch.float32, device=self.device)
        body = transform_points(self._sample(s), self._last_inv_pos, self._last_inv_rot)
        d = torch.norm(body, dim=-1, keepdim=True) + 1e-9
        log_distance = torch.log(d + 1.0)
        if raw_log_distance:
            distance_feature = log_distance
        else:
            max_log = torch.clamp(log_distance.max(dim=1, keepdim=True)[0], min=1e-9)
            distance_feature = log_distance / max_log
        return torch.cat([body / d, distance_feature], dim=-1)

    def encode_global(self, num_points: int = 15) -> torch.Tensor:
        """`(B, N, 4)` body-frame route, direction + row-normalised log distance (nominal encoding)."""
        _, mask, cum = self._selected_route()
        count = mask.sum(dim=1).clamp(min=2)
        total = cum.gather(1, (count - 1).unsqueeze(1))
        fraction = torch.linspace(0.0, 1.0, num_points, device=self.device)
        return self._encode(fraction.unsqueeze(0) * total, raw_log_distance=False)

    def encode_local(
        self,
        horizon_m: float,
        num_points: int,
        include_start: bool,
        raw_log_distance: bool,
    ) -> torch.Tensor:
        """`(B, N, 4)` body-frame near segment starting at the tracked arc length."""
        if include_start:
            fraction = torch.linspace(0.0, 1.0, num_points, device=self.device)
        else:
            fraction = torch.arange(1, num_points + 1, device=self.device, dtype=torch.float32) / num_points
        s = self.s_track.unsqueeze(1) + (fraction * horizon_m).unsqueeze(0)
        return self._encode(s, raw_log_distance=raw_log_distance)
