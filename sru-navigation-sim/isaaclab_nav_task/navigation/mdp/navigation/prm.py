# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Probabilistic roadmap (PRM) for global path planning over maze terrains.

One :class:`Prm` roadmap is built per terrain tile from the tile's height field
(`env.scene.terrain._height_field_visual`, populated by the terrain "patches" system - see
:mod:`isaaclab_nav_task.terrains.patches`). :class:`MultiPRM` owns one roadmap per tile and is
built once per environment instance (see
:class:`isaaclab_nav_task.navigation.mdp.navigation.goal_commands.RobotNavigationGoalCommand`).
"""

from __future__ import annotations

import heapq
import math
import random
import sys
from typing import Optional, TYPE_CHECKING

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial import distance_matrix
from skimage.draw import line

from isaaclab_nav_task.terrains.terrain_constants import THRESHOLDS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_NUMBA_WORLD_ASTAR = None
_NUMBA_WORLD_ASTAR_TRIED = False
_WORLD_ASTAR_FALLBACK = object()


def _get_numba_world_astar():
    """Lazily compile the numba 8-neighbour A* kernel for the no-footprint world route.

    The pure-Python reference A* (`Prm._world_astar_python`) is correct but mid-BFS plateau
    expansion on a 300x300 world grid costs 0.3-1.0 s per call; case-B seeding calls it on ~60%
    of environmental resets. This kernel keeps the exact same constraints (free & padding mask,
    clearance >= clearance_m, per-step height diff <= max_height_diff, diagonal steps require both
    orthogonal cells passable, start/goal cell exemption) and 8-neighbour unit/sqrt2 costs, so the
    returned route has the same cost class; tie-breaking among equal-cost optimal routes may pick
    a different (equally valid) route than the Python reference. Returns None if numba is missing.

    The kernel returns `(status, flat_cells)`: 0 = no route, 1 = route found (flat `x * cols + y`
    indices start->goal), 2 = heap-capacity overflow (caller must fall back to the Python path).
    """
    global _NUMBA_WORLD_ASTAR, _NUMBA_WORLD_ASTAR_TRIED
    if _NUMBA_WORLD_ASTAR_TRIED:
        return _NUMBA_WORLD_ASTAR
    _NUMBA_WORLD_ASTAR_TRIED = True
    # AppLauncher adds Isaac Sim's bundled `pip_prebundle` to sys.path, whose old `coverage`
    # (7.4.4) lacks `coverage.types.Tracer` and makes numba fail to import with an
    # AttributeError. Numba only uses coverage for optional JIT-coverage hooks and catches
    # ImportError itself, so hide coverage for the import if it was not imported already.
    if "coverage" not in sys.modules:
        sys.modules["coverage"] = None
        try:
            from numba import njit
        except Exception:
            return None
        finally:
            if sys.modules.get("coverage") is None:
                del sys.modules["coverage"]
    else:
        try:
            from numba import njit
        except Exception:
            return None

    @njit(cache=False)
    def _kernel(h, free, clear, sx, sy, gx, gy, max_dh):
        rows, cols = h.shape
        if sx < 0 or sy < 0 or sx >= rows or sy >= cols or gx < 0 or gy < 0 or gx >= rows or gy >= cols:
            return 0, np.empty(0, dtype=np.int32)
        n = rows * cols
        sf = sx * cols + sy
        gf = gx * cols + gy
        hf = h.reshape(n)
        ff = free.reshape(n)
        cf = clear.reshape(n)
        if not ff[sf] or not ff[gf]:
            return 0, np.empty(0, dtype=np.int32)
        if sf == gf:
            return 1, np.array([sf], dtype=np.int32)

        inf = np.float64(1.0e30)
        gscore = np.full(n, inf, dtype=np.float64)
        came = np.full(n, -1, dtype=np.int32)
        cap = n * 6
        fa = np.empty(cap, dtype=np.float64)
        ga = np.empty(cap, dtype=np.float64)
        ia = np.empty(cap, dtype=np.int32)

        gscore[sf] = 0.0
        dx0 = gx - sx
        dy0 = gy - sy
        fa[0] = math.sqrt(dx0 * dx0 + dy0 * dy0)
        ga[0] = 0.0
        ia[0] = sf
        size = 1
        found = False
        while size > 0:
            f = fa[0]
            pg = ga[0]
            cur = ia[0]
            size -= 1
            if size > 0:
                fa[0] = fa[size]
                ga[0] = ga[size]
                ia[0] = ia[size]
                p = 0
                while True:
                    l = 2 * p + 1
                    r = l + 1
                    sm = p
                    if l < size and fa[l] < fa[sm]:
                        sm = l
                    if r < size and fa[r] < fa[sm]:
                        sm = r
                    if sm == p:
                        break
                    tf = fa[p]; tg = ga[p]; ti = ia[p]
                    fa[p] = fa[sm]; ga[p] = ga[sm]; ia[p] = ia[sm]
                    fa[sm] = tf; ga[sm] = tg; ia[sm] = ti
                    p = sm
            if pg > gscore[cur] + 1e-9:
                continue
            if cur == gf:
                found = True
                break
            cx = cur // cols
            cy = cur - cx * cols
            for k in range(8):
                if k == 0:
                    nx = cx + 1; ny = cy; step = 1.0
                elif k == 1:
                    nx = cx - 1; ny = cy; step = 1.0
                elif k == 2:
                    nx = cx; ny = cy + 1; step = 1.0
                elif k == 3:
                    nx = cx; ny = cy - 1; step = 1.0
                elif k == 4:
                    nx = cx + 1; ny = cy + 1; step = 1.4142135623730951
                elif k == 5:
                    nx = cx + 1; ny = cy - 1; step = 1.4142135623730951
                elif k == 6:
                    nx = cx - 1; ny = cy + 1; step = 1.4142135623730951
                else:
                    nx = cx - 1; ny = cy - 1; step = 1.4142135623730951
                if nx < 0 or ny < 0 or nx >= rows or ny >= cols:
                    continue
                nb = nx * cols + ny
                if not ff[nb]:
                    continue
                if nb != sf and nb != gf and not cf[nb]:
                    continue
                if abs(float(hf[cur]) - float(hf[nb])) > max_dh:
                    continue
                if k >= 4:
                    o1 = cx * cols + ny
                    o2 = nx * cols + cy
                    if not ff[o1] or (o1 != sf and o1 != gf and not cf[o1]):
                        continue
                    if not ff[o2] or (o2 != sf and o2 != gf and not cf[o2]):
                        continue
                ng = pg + step
                if ng < gscore[nb] - 1e-9:
                    gscore[nb] = ng
                    came[nb] = cur
                    if size >= cap:
                        return 2, np.empty(0, dtype=np.int32)
                    i = size
                    size += 1
                    dxn = nx - gx
                    dyn = ny - gy
                    fa[i] = ng + math.sqrt(dxn * dxn + dyn * dyn)
                    ga[i] = ng
                    ia[i] = nb
                    while i > 0:
                        p = (i - 1) // 2
                        if fa[p] <= fa[i]:
                            break
                        tf = fa[p]; tg = ga[p]; ti = ia[p]
                        fa[p] = fa[i]; ga[p] = ga[i]; ia[p] = ia[i]
                        fa[i] = tf; ga[i] = tg; ia[i] = ti
                        i = p
        if not found:
            return 0, np.empty(0, dtype=np.int32)
        out = np.empty(n, dtype=np.int32)
        c = gf
        m = 0
        out[m] = c
        m += 1
        while c != sf:
            c = came[c]
            if c < 0:
                return 0, np.empty(0, dtype=np.int32)
            out[m] = c
            m += 1
        res = np.empty(m, dtype=np.int32)
        for i in range(m):
            res[i] = out[m - 1 - i]
        return 1, res

    _NUMBA_WORLD_ASTAR = _kernel
    print("[world-path] numba world A* fast path ready", flush=True)
    return _NUMBA_WORLD_ASTAR


class PrmConfig:
    """Configuration for a single terrain tile's probabilistic roadmap."""

    def __init__(
        self,
        N: int = 3000,
        k: int = 11,
        start_idx: Optional[int] = None,
        goal_idx: Optional[int] = None,
        max_height_diff: float = 50.0,
        fpr: float = 0.0,
        fnr: float = 0.0,
        padding: int = 4,
        seg_padding_m: float = 0.31,
        visualise: bool = False,
    ):
        self.N = N
        self.k = k
        self.max_height_diff = max_height_diff
        self.start_idx = start_idx
        self.goal_idx = goal_idx
        self.fpr = fpr
        self.fnr = fnr
        self.padding = padding
        # Same body-clearance contract `world_segment_passable` / `GlobalPathConfig.seg_padding_m`
        # uses; PRM node sampling and edge checks enforce it so generated paths are valid.
        self.seg_padding_m = float(seg_padding_m)
        self.visualise = visualise

    def copy(self) -> "PrmConfig":
        return PrmConfig(
            N=self.N,
            k=self.k,
            start_idx=self.start_idx,
            goal_idx=self.goal_idx,
            max_height_diff=self.max_height_diff,
            fpr=self.fpr,
            fnr=self.fnr,
            padding=self.padding,
            seg_padding_m=self.seg_padding_m,
            visualise=self.visualise,
        )


class MultiPRM:
    """Manager for one PRM roadmap per terrain tile."""

    def __init__(self, prm_cfg: PrmConfig, env: "ManagerBasedRLEnv"):
        height_field = getattr(env.scene.terrain, "_height_field_visual", None)
        if height_field is None:
            raise RuntimeError(
                "env.scene.terrain._height_field_visual is not set. Ensure add_goal=True on the"
                " maze sub-terrain configs and that terrain generation has run before building the PRM."
            )

        self.prm_class = Prm
        self.num_terrains = height_field.shape[0]

        terrain_gen_cfg = env.cfg.scene.terrain.terrain_generator
        self._num_rows = terrain_gen_cfg.num_rows
        self._num_cols = terrain_gen_cfg.num_cols
        self._curriculum = terrain_gen_cfg.curriculum

        self.prms: list[Prm] = []
        self.build_all(prm_cfg.copy(), env)

    def _tile_origin(self, env: "ManagerBasedRLEnv", tile_id: int) -> torch.Tensor:
        """World-frame origin of a terrain tile, matching `goal_commands._get_terrain_indices`'s indexing."""
        if self._curriculum:
            level = tile_id % self._num_rows
            terrain_type = tile_id // self._num_rows
        else:
            level = tile_id // self._num_cols
            terrain_type = tile_id % self._num_cols
        return env.scene.terrain.terrain_origins[level, terrain_type]

    def build_all(self, prm_cfg: PrmConfig, env: "ManagerBasedRLEnv"):
        """Build a roadmap for every terrain tile."""
        for tile_id in range(self.num_terrains):
            origin = self._tile_origin(env, tile_id)
            prm = self.prm_class(prm_cfg.copy(), env, tile_id, origin)
            self.prms.append(prm)
        blocker_tiles = sum(
            int(getattr(prm, "unmapped_blocker_mask", None) is not None)
            and bool(prm.unmapped_blocker_mask.any())
            for prm in self.prms
        )
        print(
            f"[MultiPRM] Built roadmaps for {self.num_terrains} terrain tiles; "
            f"unmapped blockers on {blocker_tiles}.",
            flush=True,
        )

    def rebuild(self, tile_ids: torch.Tensor, prm_cfg: PrmConfig):
        """Rebuild the roadmap for a subset of terrain tiles (e.g. with a different `PrmConfig`)."""
        for tile_id in tile_ids:
            self.prms[int(tile_id)].modify_cfg(**prm_cfg.__dict__)
            self.prms[int(tile_id)].build_prm()

    def get(self, tile_id: int) -> "Prm":
        """Access the roadmap for a specific terrain tile."""
        return self.prms[tile_id]


class Prm:
    """Probabilistic roadmap over a single terrain tile's height field."""

    cfg: PrmConfig
    nodes: np.ndarray  # (N, 3) nodes in height-map coordinates (x, y, height)
    free_nodes: list  # indices into `nodes` that lie in free (non-wall/pit) space
    roadmap: dict  # adjacency list: node index -> list of connected neighbor indices
    height_map: torch.Tensor
    padding_mask: torch.Tensor
    free_mask: torch.Tensor

    def __init__(
        self,
        cfg: PrmConfig,
        env: "ManagerBasedRLEnv",
        tile_id: int,
        terrain_origin: torch.Tensor,
    ) -> None:
        self.cfg = cfg
        self.tile_id = tile_id
        self.world_height_map = env.scene.terrain._height_field_visual[tile_id]
        plan = getattr(env.scene.terrain, "_height_field_plan", None)
        self.height_map = self.world_height_map if plan is None else plan[tile_id]
        # v1.5: the generator's own obstacle mask (walls/pillars/pits as *placed*, before any
        # safety padding). Without it the free mask cannot tell a 0.75 m pillar from a stair
        # tread - both sit inside the walkable height band - and the path can be drawn through a
        # low obstacle (measured: 3/200 v1p4 episodes, SR 0.33).
        obstacle = getattr(env.scene.terrain, "_height_field_obstacle_mask", None)
        self.obstacle_mask = None if obstacle is None else obstacle[tile_id]
        unmapped = getattr(env.scene.terrain, "_height_field_unmapped_blocker_mask", None)
        self.unmapped_blocker_mask = None if unmapped is None else unmapped[tile_id]
        # v1.6 narrow doors: two centerline nodes stored by the terrain generator. The PRM adds
        # them so a 1.0-1.1 m opening is reachable; pure random sampling cannot thread it at the
        # default node density (docs/archive/2026-12-07/v1p5_obstacle_plan.md section 0.5).
        door = getattr(env.scene.terrain, "_height_field_door_points", None)
        self.door_points = None if door is None else door[tile_id]

        self.compute_free_mask()
        self.compute_padding_mask()

        # The roadmap build walks these maps cell-by-cell from Python; a host copy keeps every
        # lookup a plain numpy access instead of a GPU synchronisation (millions across all tiles).
        self._height_np = self.height_map.detach().cpu().numpy()
        self._world_height_np = self.world_height_map.detach().cpu().numpy()
        self._padding_np = self.padding_mask.detach().cpu().numpy()
        self._free_np = self.free_mask.detach().cpu().numpy()
        self._unmapped_np = (
            np.zeros_like(self._height_np, dtype=bool)
            if self.unmapped_blocker_mask is None
            else self.unmapped_blocker_mask.detach().cpu().numpy()
        )

        self.terrain_origin = terrain_origin
        terrain_gen_cfg = env.cfg.scene.terrain.terrain_generator
        self.h_scale = terrain_gen_cfg.horizontal_scale
        self.v_scale = terrain_gen_cfg.vertical_scale
        self.size = terrain_gen_cfg.size

        self.compute_clearance_map()
        self.compute_world_maps()

        self.build_prm()
        if self.cfg.visualise:
            self.visualise()

    def modify_cfg(self, **kwargs):
        """Modify the PRM configuration."""
        for key, value in kwargs.items():
            if hasattr(self.cfg, key):
                setattr(self.cfg, key, value)
            else:
                raise AttributeError(f"PrmConfig has no attribute '{key}'")

    def compute_free_mask(self):
        """Mark cells that are valid ground or walkable elevation (i.e. safe to route through).

        The lower bound is `GROUND_MIN`: pits are negative and must never be routed through. The
        **upper** bound used to be `PLATFORM_MAX` (1.025 m), which is exactly the 5-step staircase
        (`STAIRS.NUM_STEPS * STEP_HEIGHT_METERS = 1.0 m`) the constant was written for. Go2W v1.6
        runs a 10-step 0.15-0.20 m staircase, so its platform sits at **1.55-1.98 m** - above the
        ceiling - and the top half of every flight plus the whole platform fell outside the free
        mask. Measured on the real terrain (2026-12-07): 100 % of platform cells and 74 % of the
        walkable stair cells were non-free, so the roadmap had no nodes there, A* could not connect
        the ground to a platform goal, and the pipeline fell back to a straight start->goal segment
        (the "straight line through the staircase" in the viewer); every segment above 1.025 m also
        reported clearance 0 and was marked invalid/relaxed.

        When the terrain generator's obstacle mask is available it is the authority on what is a
        wall/pillar/pit (see the v1.5 note below), so no absolute height ceiling is applied: this
        task's stairways are legitimately taller than its walls (2.0 m vs 1.5 m). The height band
        survives only as a fallback for environments without the mask.
        """
        h = self.height_map
        free = h >= THRESHOLDS.GROUND_MIN
        # v1.5: subtract the obstacles the generator actually placed. The height range above is a
        # *walkable height* test, and obstacle heights (1.5 m x U(0.5, 1.5) = 0.75-2.25 m) overlap
        # it: the ~18% below 1.025 m used to read as free space, so clearance, the noise amplitude,
        # the pinch test and the blocking-event push all treated them as open floor.
        obstacle = getattr(self, "obstacle_mask", None)
        if obstacle is not None:
            free = free & ~obstacle.to(free.device).bool()
        else:
            free = free & (h <= THRESHOLDS.PLATFORM_MAX)
        self.free_mask = free

    def compute_world_maps(self):
        """Build free-space and clearance maps from physics/depth heights, including unseen blockers."""
        h = self.world_height_map
        free = h >= THRESHOLDS.GROUND_MIN
        obstacle = getattr(self, "obstacle_mask", None)
        unmapped = getattr(self, "unmapped_blocker_mask", None)
        if obstacle is not None or unmapped is not None:
            if obstacle is not None:
                free = free & ~obstacle.to(free.device).bool()
            if unmapped is not None:
                free = free & ~unmapped.to(free.device).bool()
        else:
            free = free & (h <= THRESHOLDS.PLATFORM_MAX)
        self.world_free_mask = free
        self._world_free_np = free.detach().cpu().numpy()
        self._world_clearance_np = (
            distance_transform_edt(self._world_free_np) * self.h_scale
        ).astype(np.float32)

    def compute_padding_mask(self):
        """Mark cells near a height "cliff" (large height jump between neighbors) as non-traversable.

        This is a PRM-local traversability margin, distinct from the terrain generator's own
        goal/spawn safety padding (`terrain_constants.PADDING`). Uses the same threshold as
        `is_traversable`'s straight-line height-diff check (`cfg.max_height_diff`) so the two stay
        consistent when a caller tunes it.
        """
        cliff_height_threshold = self.cfg.max_height_diff

        h = self.height_map
        cliff_mask = torch.zeros_like(h, dtype=torch.bool)

        v_exceeds = torch.abs(h[:-1, :] - h[1:, :]) > cliff_height_threshold
        cliff_mask[:-1, :] |= v_exceeds
        cliff_mask[1:, :] |= v_exceeds

        h_exceeds = torch.abs(h[:, :-1] - h[:, 1:]) > cliff_height_threshold
        cliff_mask[:, :-1] |= h_exceeds
        cliff_mask[:, 1:] |= h_exceeds

        # dilate the cliff mask so nodes/segments near a cliff are also excluded
        k = 2 * self.cfg.padding + 1
        mask_float = cliff_mask.to(torch.float32).unsqueeze(0).unsqueeze(0)
        dilated = torch.nn.functional.max_pool2d(mask_float, kernel_size=k, stride=1, padding=self.cfg.padding)
        self.padding_mask = dilated.squeeze(0).squeeze(0).to(torch.bool)

    def compute_clearance_map(self):
        """Distance (in metres) from every cell to the nearest non-free cell.

        This is the per-tile "how much room is left" map used by the path pipeline: noise amplitude,
        the local blocking-event push, the pinch mask and the metric `segment_passable` test are all
        expressed in this quantity. Cell centres inside a free corridor therefore report roughly the
        corridor's **half**-width.
        """
        free = self._free_np if hasattr(self, "_free_np") else self.free_mask.detach().cpu().numpy()
        self._clearance_np = (distance_transform_edt(free) * self.h_scale).astype(np.float32)

    @property
    def clearance_map(self) -> np.ndarray:
        """`(X, Y)` array of distance-to-obstacle in metres (see `compute_clearance_map`)."""
        return self._clearance_np

    def clearance_at(self, point) -> float:
        """Clearance (metres) at a single height-map point, with index clamping."""
        x = int(np.clip(round(point[0]), 0, self._clearance_np.shape[0] - 1))
        y = int(np.clip(round(point[1]), 0, self._clearance_np.shape[1] - 1))
        return float(self._clearance_np[x, y])

    def in_bounds(self, point) -> bool:
        """Whether a height-map point (x, y) falls inside the map.

        The clearance map does not taper at the tile border, so a waypoint near the edge can be
        pushed outside by noise or by a blocking event. Callers must check this before using such a
        point: `line()` happily produces out-of-range cells and the height/clearance arrays are
        indexed without wrapping.
        """
        rows, cols = self._height_np.shape
        return 0.0 <= point[0] <= rows - 1 and 0.0 <= point[1] <= cols - 1

    def _segment_cells(self, p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cells along the line between two height-map points, clipped to the map."""
        rr, cc = line(int(p1[1]), int(p1[0]), int(p2[1]), int(p2[0]))
        rows, cols = self._height_np.shape
        return np.clip(cc, 0, rows - 1), np.clip(rr, 0, cols - 1)

    def segment_min_clearance(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """Minimum clearance (metres) over the cells a straight segment passes through."""
        cc, rr = self._segment_cells(p1, p2)
        return float(self._clearance_np[cc, rr].min())

    def segment_passable(self, p1: np.ndarray, p2: np.ndarray, clearance_m: float) -> bool:
        """Whether a straight segment is physically passable for a body of radius `clearance_m`.

        Unlike `is_traversable`, this asks a *metric* question ("does the robot fit?") rather than a
        cell-dilation one, so it can be asked with a body radius that differs from `cfg.padding` -
        the PRM's 4-cell dilation (0.4 m) is much wider than the measured B2W half-width and would
        misjudge genuine 0.8 m doorways as impassable.

        Height discontinuities are checked exactly as in `is_traversable` (same `max_height_diff`
        threshold), so stairs remain passable. Points outside the map are rejected outright rather
        than clipped: a segment that leaves the tile is not something the robot can drive.
        """
        if not (self.in_bounds(p1) and self.in_bounds(p2)):
            return False
        cc, rr = self._segment_cells(p1, p2)
        heights = self._height_np[cc, rr]
        if not np.all(np.abs(np.diff(heights)) <= self.cfg.max_height_diff):
            return False
        return float(self._clearance_np[cc, rr].min()) >= clearance_m

    def world_segment_min_clearance(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """Minimum world clearance over a straight segment, including unseen blockers."""
        cc, rr = self._segment_cells(p1, p2)
        return float(self._world_clearance_np[cc, rr].min())

    def world_segment_passable(
        self, p1: np.ndarray, p2: np.ndarray, clearance_m: float
    ) -> bool:
        """Whether a segment is passable in H_world, after the planner produced the path."""
        if not (self.in_bounds(p1) and self.in_bounds(p2)):
            return False
        cc, rr = self._segment_cells(p1, p2)
        heights = self._world_height_np[cc, rr]
        if not np.all(np.abs(np.diff(heights)) <= self.cfg.max_height_diff):
            return False
        return float(self._world_clearance_np[cc, rr].min()) >= clearance_m

    def segment_has_unmapped_blocker(self, p1: np.ndarray, p2: np.ndarray) -> bool:
        """Whether a segment crosses any H_world-only blocker cell."""
        mask = getattr(self, "unmapped_blocker_mask", None)
        if mask is None:
            return False
        cc, rr = self._segment_cells(p1, p2)
        unmapped = getattr(self, "_unmapped_np", None)
        if unmapped is None:
            unmapped = mask.detach().cpu().numpy()
            self._unmapped_np = unmapped
        return bool(unmapped[cc, rr].any())

    def segment_unmapped_blocker_center(self, p1: np.ndarray, p2: np.ndarray) -> Optional[np.ndarray]:
        """Return the centroid of H_world-only blocker cells crossed by a segment."""
        mask = getattr(self, "unmapped_blocker_mask", None)
        if mask is None:
            return None
        cc, rr = self._segment_cells(p1, p2)
        unmapped = getattr(self, "_unmapped_np", None)
        if unmapped is None:
            unmapped = mask.detach().cpu().numpy()
            self._unmapped_np = unmapped
        hit = unmapped[cc, rr]
        if not hit.any():
            return None
        return np.array([float(cc[hit].mean()), float(rr[hit].mean())], dtype=np.float64)

    def grid_astar(self, start_xy: np.ndarray, goal_xy: np.ndarray, clearance_m: float) -> Optional[np.ndarray]:
        """Cell-level A* over the same free / padding / clearance constraints as the roadmap.

        The PRM graph is a sparse random graph: in a narrow corridor (the 1.35 m stairwell, a maze
        gap) it can be disconnected even when the free grid is connected, and the pipeline used to
        answer that with the straight start->goal fallback. This is the deterministic second
        attempt: 8-connected A* on the 0.1 m height-map grid, rejecting cells inside obstacles,
        inside the PRM's cliff padding, or with less than `clearance_m` of free space.

        Returns `(x, y, height)` points in height-map coordinates, decimated to ~0.3 m with the
        endpoints kept, or `None` when the grid is disconnected too.
        """
        h = self._height_np
        rows, cols = h.shape
        free = self._free_np & ~self._padding_np
        clear = self._clearance_np >= clearance_m
        s = (int(round(float(start_xy[0]))), int(round(float(start_xy[1]))))
        g = (int(round(float(goal_xy[0]))), int(round(float(goal_xy[1]))))

        def ok(cell: tuple[int, int]) -> bool:
            x, y = cell
            if x < 0 or y < 0 or x >= rows or y >= cols or not free[x, y]:
                return False
            # the spawn/goal cells are where the robot actually is; only reject them for obstacles
            return bool(clear[x, y]) or cell == s or cell == g

        if not ok(s) or not ok(g):
            return None

        max_dh = float(self.cfg.max_height_diff)

        def hdiff(a: tuple[int, int], b: tuple[int, int]) -> float:
            return abs(float(h[a[0], a[1]]) - float(h[b[0], b[1]]))

        neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        g_score = {s: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        heap = [(math.hypot(g[0] - s[0], g[1] - s[1]), 0.0, s)]
        found = s == g
        while heap:
            _, gc, cur = heapq.heappop(heap)
            if cur == g:
                found = True
                break
            if gc > g_score.get(cur, math.inf):
                continue
            for dx, dy in neighbors:
                nb = (cur[0] + dx, cur[1] + dy)
                if not ok(nb) or hdiff(cur, nb) > max_dh:
                    continue
                if dx != 0 and dy != 0:
                    # no corner cutting through an obstacle / padding cell
                    if not ok((cur[0] + dx, cur[1])) or not ok((cur[0], cur[1] + dy)):
                        continue
                step = math.sqrt(2.0) if dx != 0 and dy != 0 else 1.0
                ng = gc + step
                if ng < g_score.get(nb, math.inf):
                    g_score[nb] = ng
                    came_from[nb] = cur
                    heapq.heappush(heap, (ng + math.hypot(nb[0] - g[0], nb[1] - g[1]), ng, nb))

        if not found:
            return None
        cells = [g]
        while cells[-1] != s:
            cells.append(came_from[cells[-1]])
        cells.reverse()
        kept = cells[::3]
        if kept[-1] != cells[-1]:
            kept.append(cells[-1])
        return np.array([[x, y, int(h[x, y])] for x, y in kept], dtype=np.float64)

    def world_astar_path(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        extra_obstacle_mask: Optional[np.ndarray] = None,
        clearance_m: float = 0.31,
    ) -> Optional[np.ndarray]:
        """Cell A* on H_world with an optional extra footprint; returns decimated `(x, y, height)`.

        Same constraints as `grid_astar`, but on the world maps plus `extra_obstacle_mask` (the
        episode prop footprint when one is placed). `extra_obstacle_mask=None` routes on the clean
        world map, which is the privileged teacher route for invalid/noisy nominal paths (case B).
        The padded-world distance transform is cached per tile for the no-footprint case so the
        per-reset case-B teacher does not repeat an EDT over the whole 300x300 map.
        `None` means no route at this clearance. `world_detour_exists` is the boolean form.

        The no-footprint call takes a numba-compiled fast path (`_world_astar_fast`) that keeps the
        exact constraints and cost but may pick a different equally-valid optimal route on
        equal-cost plateaus; if numba is unavailable or its kernel raises overflows, it falls back
        to the pure-Python reference (`_world_astar_python`). Footprint calls always use the Python
        reference so case-A blocker placement behaves exactly as before.
        """
        if extra_obstacle_mask is None:
            try:
                fast = self._world_astar_fast(start_xy, goal_xy, clearance_m)
            except Exception:
                fast = _WORLD_ASTAR_FALLBACK
            if fast is not _WORLD_ASTAR_FALLBACK:
                return fast
        return self._world_astar_python(start_xy, goal_xy, extra_obstacle_mask, clearance_m)

    def _world_astar_fast(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        clearance_m: float,
    ) -> Optional[np.ndarray]:
        """Numba fast path for `world_astar_path(..., extra_obstacle_mask=None)`.

        Returns the decimated `(x, y, height)` route, `None` when no route exists, or
        `_WORLD_ASTAR_FALLBACK` when the compiled kernel is unavailable / overflows.
        """
        raw = self._world_astar_fast_raw(start_xy, goal_xy, clearance_m)
        if raw is _WORLD_ASTAR_FALLBACK or raw is None:
            return raw
        h = self._world_height_np
        kept = raw[::3]
        if kept[-1] != raw[-1]:
            kept.append(raw[-1])
        return np.array([[x, y, int(h[x, y])] for x, y in kept], dtype=np.float64)

    def _world_astar_fast_raw(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        clearance_m: float,
    ):
        """Full (non-decimated) cell path from the numba kernel, or `None` / `_WORLD_ASTAR_FALLBACK`."""
        kernel = _get_numba_world_astar()
        if kernel is None:
            return _WORLD_ASTAR_FALLBACK
        h = self._world_height_np
        rows, cols = h.shape
        free = self._world_free_np & ~self._padding_np
        clear_distance = getattr(self, "_world_padded_clearance_m", None)
        if clear_distance is None or clear_distance.shape != free.shape:
            clear_distance = distance_transform_edt(free) * self.h_scale
            self._world_padded_clearance_m = clear_distance
        clear = clear_distance >= clearance_m
        s = (int(round(float(start_xy[0]))), int(round(float(start_xy[1]))))
        g = (int(round(float(goal_xy[0]))), int(round(float(goal_xy[1]))))
        status, flat = kernel(
            np.ascontiguousarray(h, dtype=np.int32),
            np.ascontiguousarray(free, dtype=np.bool_),
            np.ascontiguousarray(clear, dtype=np.bool_),
            s[0], s[1], g[0], g[1],
            float(self.cfg.max_height_diff),
        )
        if status == 2:
            return _WORLD_ASTAR_FALLBACK
        if status == 0:
            return None
        return [(int(idx) // cols, int(idx) % cols) for idx in flat.tolist()]

    def _world_astar_python(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        extra_obstacle_mask: Optional[np.ndarray] = None,
        clearance_m: float = 0.31,
        decimate: bool = True,
    ):
        """Pure-Python cell A* reference and fallback for `world_astar_path`."""
        h = self._world_height_np
        rows, cols = h.shape
        free = self._world_free_np & ~self._padding_np
        if extra_obstacle_mask is not None:
            extra = extra_obstacle_mask.astype(bool, copy=False)
            free = free & ~extra
            clear_distance = distance_transform_edt(free) * self.h_scale
        else:
            clear_distance = getattr(self, "_world_padded_clearance_m", None)
            if clear_distance is None or clear_distance.shape != free.shape:
                clear_distance = distance_transform_edt(free) * self.h_scale
                self._world_padded_clearance_m = clear_distance
        clear = clear_distance >= clearance_m
        s = (int(round(float(start_xy[0]))), int(round(float(start_xy[1]))))
        g = (int(round(float(goal_xy[0]))), int(round(float(goal_xy[1]))))

        def ok(cell: tuple[int, int]) -> bool:
            x, y = cell
            if x < 0 or y < 0 or x >= rows or y >= cols or not free[x, y]:
                return False
            return bool(clear[x, y]) or cell == s or cell == g

        if not ok(s) or not ok(g):
            return None
        max_dh = float(self.cfg.max_height_diff)
        neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        g_score = {s: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        heap = [(math.hypot(g[0] - s[0], g[1] - s[1]), 0.0, s)]
        found = s == g
        while heap:
            _, gc, cur = heapq.heappop(heap)
            if cur == g:
                found = True
                break
            if gc > g_score.get(cur, math.inf):
                continue
            for dx, dy in neighbors:
                nb = (cur[0] + dx, cur[1] + dy)
                if not ok(nb) or abs(float(h[cur[0], cur[1]]) - float(h[nb[0], nb[1]])) > max_dh:
                    continue
                if dx != 0 and dy != 0:
                    if not ok((cur[0] + dx, cur[1])) or not ok((cur[0], cur[1] + dy)):
                        continue
                step = math.sqrt(2.0) if dx != 0 and dy != 0 else 1.0
                ng = gc + step
                if ng < g_score.get(nb, math.inf):
                    g_score[nb] = ng
                    came_from[nb] = cur
                    heapq.heappush(heap, (ng + math.hypot(nb[0] - g[0], nb[1] - g[1]), ng, nb))
        if not found:
            return None
        cells = [g]
        while cells[-1] != s:
            cells.append(came_from[cells[-1]])
        cells.reverse()
        if not decimate:
            return cells
        kept = cells[::3]
        if kept[-1] != cells[-1]:
            kept.append(cells[-1])
        return np.array([[x, y, int(h[x, y])] for x, y in kept], dtype=np.float64)

    @staticmethod
    def _signed_lateral_cells(points_xy: np.ndarray, polyline_xy: np.ndarray) -> np.ndarray:
        """Signed lateral distance (height-map cells) of points to the nearest polyline segment.

        Positive means the point lies to the left of the polyline direction (a -> b); zero on the
        line. Used to split a blocked run's local detour into its two symmetric sides.
        """
        pts = np.asarray(points_xy, dtype=np.float64)
        poly = np.asarray(polyline_xy, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        best_d2 = np.full(pts.shape[0], np.inf, dtype=np.float64)
        signed = np.zeros(pts.shape[0], dtype=np.float64)
        for a, b in zip(poly[:-1], poly[1:]):
            vx = float(b[0] - a[0])
            vy = float(b[1] - a[1])
            l2 = vx * vx + vy * vy
            if l2 < 1e-12:
                continue
            t = np.clip(((pts[:, 0] - a[0]) * vx + (pts[:, 1] - a[1]) * vy) / l2, 0.0, 1.0)
            dx = pts[:, 0] - (a[0] + t * vx)
            dy = pts[:, 1] - (a[1] + t * vy)
            d2 = dx * dx + dy * dy
            closer = d2 < best_d2
            cross = vx * dy - vy * dx
            sign = np.where(cross >= 0.0, 1.0, -1.0)
            signed = np.where(closer, sign * np.sqrt(d2), signed)
            best_d2 = np.where(closer, d2, best_d2)
        return signed

    def local_world_reference_path(
        self,
        path_h: np.ndarray,
        extra_obstacle_mask: Optional[np.ndarray] = None,
        clearance_m: float = 0.31,
        tube_radius_m: float = 2.0,
    ) -> Optional[np.ndarray]:
        """H_world reference that keeps the nominal route and only adds local detours.

        Each contiguous run of nominal *dense* samples that is not passable on H_world (prop
        footprint added, or the case-B invalid/noisy segments) is replaced by an 8-connected cell
        A* detour restricted to a tube of `tube_radius_m` around that part of the nominal polyline.
        The nominal prefix and suffix are kept verbatim (including their z values and the path
        z_offset); the run boundaries are found on a one-cell (0.1 m) resampling of the nominal
        polyline, so the detour starts/rejoins ~0.5-1 m before/after the blocker instead of at the
        nearest sparse 15-waypoint vertex. Returns `None` when a blocked run has no detour inside
        the tube, so the caller rejects the prop placement / case-B teacher instead of accepting a
        far-away global reroute.

        Passage feasibility matches the nominal ``world_segment_passable`` contract: ``world_free``
        (no PRM cliff padding) with clearance >= ``clearance_m`` on the world clearance map; when a
        prop footprint is given, the clearance distance is min(world clearance, distance to the
        footprint). Padding the free mask first made the local teacher require ~0.8 m from walls and
        reject nominally-passable segments.
        """
        routes = self.local_world_reference_paths(
            path_h,
            extra_obstacle_mask=extra_obstacle_mask,
            clearance_m=clearance_m,
            tube_radius_m=tube_radius_m,
            both_sides=False,
        )
        return routes[0] if routes else None

    def local_world_reference_paths(
        self,
        path_h: np.ndarray,
        extra_obstacle_mask: Optional[np.ndarray] = None,
        clearance_m: float = 0.31,
        tube_radius_m: float = 2.0,
        both_sides: bool = False,
    ) -> list[np.ndarray]:
        """Local H_world reference route(s), optionally one per side of the blocked run.

        With ``both_sides=False`` (case-B repair, default) returns at most one route, identical to
        ``local_world_reference_path``. With ``both_sides=True`` only the blocked run(s) that touch
        the supplied footprint are solved twice with an A* preference for the left and right side
        of the local nominal polyline; other blocked runs (invalid/noisy nominal segments) use one
        shared single-sided repair. When the blocker's both sides are valid and separated by at
        least 2 cells (0.2 m), two complete routes are returned (both share the nominal prefix/
        suffix; only the blocker run's bypass differs). When only one side is passable, the route is
        not side-pure, or the two variants nearly coincide, a single route is returned.
        """
        pts = np.asarray(path_h, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
            return []
        xy = pts[:, :2]
        rows, cols = self._world_height_np.shape

        free_base = self._world_free_np
        base_clear = getattr(self, "_world_clearance_np", None)
        if base_clear is None or base_clear.shape != free_base.shape:
            base_clear = (distance_transform_edt(free_base) * self.h_scale).astype(np.float32)
            self._world_clearance_np = base_clear
        else:
            base_clear = np.asarray(base_clear, dtype=np.float32)
        if extra_obstacle_mask is not None:
            footprint = extra_obstacle_mask.astype(bool, copy=False)
            if footprint.shape != free_base.shape:
                return []
            footprint_mask = footprint
            free = free_base & ~footprint
            dist_footprint = (distance_transform_edt(~footprint) * self.h_scale).astype(np.float32)
            clear_dist = np.minimum(base_clear, dist_footprint)
        else:
            footprint_mask = None
            free = free_base
            clear_dist = base_clear
        allowed = free & (clear_dist >= clearance_m)

        has_z = pts.shape[1] >= 3
        if has_z:
            zs = pts[:, 2].astype(np.float64)
        else:
            ix0 = np.clip(np.rint(xy[:, 0]).astype(np.int64), 0, rows - 1)
            iy0 = np.clip(np.rint(xy[:, 1]).astype(np.int64), 0, cols - 1)
            zs = self._world_height_np[ix0, iy0].astype(np.float64)
        ix0 = np.clip(np.rint(xy[:, 0]).astype(np.int64), 0, rows - 1)
        iy0 = np.clip(np.rint(xy[:, 1]).astype(np.int64), 0, cols - 1)
        z_offset_units = float(np.median(zs - self._world_height_np[ix0, iy0].astype(np.float64)))

        # Dense one-cell resampling of the nominal polyline (h_scale = 0.1 m). The sparse 15-point
        # nominal path can have 1.5-2.5 m segment spacing; anchoring only at its vertices made the
        # detour leave/rejoin that far from the blocker.
        step_cells = 1.0
        n_pts = len(xy)
        seg_vec = xy[1:] - xy[:-1]
        seg_len = np.linalg.norm(seg_vec, axis=1)
        cum_orig = np.concatenate([[0.0], np.cumsum(seg_len)])
        dense_xy_l: list[np.ndarray] = []
        dense_z_l: list[float] = []
        dense_arc_l: list[float] = []
        dense_src_seg: list[int] = []
        for i in range(n_pts - 1):
            p0, p1 = xy[i], xy[i + 1]
            length = float(seg_len[i])
            if length < 1e-12:
                continue
            n_steps = max(1, int(math.ceil(length / step_cells)))
            for k in range(n_steps):
                t = k / float(n_steps)
                dense_xy_l.append(p0 + t * (p1 - p0))
                dense_z_l.append(float(zs[i] + t * (zs[i + 1] - zs[i])))
                dense_arc_l.append(float(cum_orig[i] + t * length))
                dense_src_seg.append(i)
        dense_xy_l.append(xy[-1].copy())
        dense_z_l.append(float(zs[-1]))
        dense_arc_l.append(float(cum_orig[-1]))
        dense_src_seg.append(n_pts - 2)
        dense_xy = np.asarray(dense_xy_l, dtype=np.float64)
        dense_z = np.asarray(dense_z_l, dtype=np.float64)
        dense_arc = np.asarray(dense_arc_l, dtype=np.float64)
        if len(dense_xy) < 2:
            return []
        n_dense = len(dense_xy)

        max_dh = float(self.cfg.max_height_diff)
        dense_blocked = np.zeros(n_dense - 1, dtype=bool)
        for k in range(n_dense - 1):
            p1, p2 = dense_xy[k], dense_xy[k + 1]
            if not (self.in_bounds(p1) and self.in_bounds(p2)):
                dense_blocked[k] = True
                continue
            cc, rr = self._segment_cells(p1, p2)
            heights = self._world_height_np[cc, rr]
            if not np.all(np.abs(np.diff(heights)) <= max_dh) or not allowed[cc, rr].all():
                dense_blocked[k] = True
        # A long sparse nominal chord can rasterise through an invalid cell that the one-cell
        # resampling misses. For every such bad cell, mark the nearest dense step of its origin
        # segment blocked so that only that local piece is repaired (not the whole sparse leg).
        steps_by_seg: dict[int, list[int]] = {}
        for k in range(n_dense - 1):
            steps_by_seg.setdefault(int(dense_src_seg[k]), []).append(k)
        for i in range(n_pts - 1):
            ks = steps_by_seg.get(i)
            if not ks:
                continue
            p1, p2 = xy[i], xy[i + 1]
            if not (self.in_bounds(p1) and self.in_bounds(p2)):
                continue
            cc, rr = self._segment_cells(p1, p2)
            heights = self._world_height_np[cc, rr]
            bad_cells = ~allowed[cc, rr]
            if len(heights) > 1:
                dh_bad = np.abs(np.diff(heights)) > max_dh
                if dh_bad.any():
                    affected = np.zeros(len(heights), dtype=bool)
                    affected[:-1] |= dh_bad
                    affected[1:] |= dh_bad
                    bad_cells = bad_cells | affected
            if not bad_cells.any():
                continue
            # dense point candidates covering this original segment
            cand_idx = list(ks) + [ks[-1] + 1]
            cand_xy = dense_xy[cand_idx, :2]
            bad_xy = np.column_stack([cc[bad_cells], rr[bad_cells]]).astype(np.float64)
            seg_steps = set(steps_by_seg[i])
            for cell_xy in bad_xy:
                j = int(np.argmin(np.linalg.norm(cand_xy - cell_xy[None, :], axis=1)))
                point_idx = cand_idx[j]
                # Mark the dense steps on both sides of the nearest sample so the run brackets
                # the bad cell and its anchors cannot leave a nominal chord crossing it.
                for dense_step in (point_idx - 1, point_idx):
                    if dense_step in seg_steps:
                        dense_blocked[dense_step] = True

        def dense_point_ok(k: int) -> bool:
            px = float(dense_xy[k, 0])
            py = float(dense_xy[k, 1])
            # `_segment_cells` rasterises with int() (floor on the positive height-map grid),
            # while A* endpoints use round(); require both cells to be allowed so fractional
            # anchors near a cell boundary cannot make the first/last chord clip clearance.
            for x, y in (
                (int(round(px)), int(round(py))),
                (int(px), int(py)),
            ):
                if not (0 <= x < rows and 0 <= y < cols) or not free[x, y]:
                    return False
                if not bool(allowed[x, y]) and k != 0 and k != n_dense - 1:
                    return False
            return True

        runs: list[list[int]] = []
        i = 0
        while i < n_dense - 1:
            if not dense_blocked[i]:
                i += 1
                continue
            j = i
            while j + 1 < n_dense - 1 and dense_blocked[j + 1]:
                j += 1
            a, b = i, j + 1
            while a > 0 and not dense_point_ok(a):
                a -= 1
            while b < n_dense - 1 and not dense_point_ok(b):
                b += 1
            if not dense_point_ok(a) or not dense_point_ok(b):
                return []
            if runs and a <= runs[-1][1]:
                runs[-1][1] = max(runs[-1][1], b)
            else:
                runs.append([a, b])
            i = j + 1

        if not runs:
            return [pts.copy()]

        def chord_ok(p1: np.ndarray, p2: np.ndarray) -> bool:
            """Whether a straight chord stays inside the allowed cells and height band."""
            if not (self.in_bounds(p1) and self.in_bounds(p2)):
                return False
            cc, rr = self._segment_cells(p1, p2)
            if not allowed[cc, rr].all():
                return False
            heights = self._world_height_np[cc, rr]
            return len(heights) <= 1 or bool(np.all(np.abs(np.diff(heights)) <= max_dh))

        def simplify_patch_xy(cells: list[tuple[int, int]], a: int, b: int) -> np.ndarray:
            """Greedy chord-safe simplification of the A* cell path (no blind every-3rd cell)."""
            cell_pts = [np.asarray(c, dtype=np.float64) for c in cells]
            if len(cell_pts) < 2:
                return np.vstack([dense_xy[a], dense_xy[b]]).astype(np.float64)
            # Keep the rounded cell centres as candidate points around the fractional nominal
            # anchors so the tiny anchor-to-cell segment can also be chord-checked.
            pts = [dense_xy[a].copy(), *cell_pts, dense_xy[b].copy()]
            n = len(pts)
            kept = [pts[0]]
            i = 0
            while i < n - 1:
                j = n - 1
                while j > i + 1 and not chord_ok(pts[i], pts[j]):
                    j -= 1
                # If even the adjacent cell fails due to anchor/fractional rounding, keep it;
                # the A* cell path itself is valid and the next iteration can continue from there.
                kept.append(pts[j])
                i = j
            return np.asarray(kept, dtype=np.float64)

        def make_patch(a: int, b: int, cells: list[tuple[int, int]]) -> np.ndarray:
            patch_xy = simplify_patch_xy(cells, a, b)
            if len(patch_xy) >= 2:
                pz = self._world_height_np[
                    np.clip(np.rint(patch_xy[:, 0]).astype(np.int64), 0, rows - 1),
                    np.clip(np.rint(patch_xy[:, 1]).astype(np.int64), 0, cols - 1),
                ].astype(np.float64) + z_offset_units
                pz[0] = dense_z[a]
                pz[-1] = dense_z[b]
            else:
                patch_xy = np.vstack([dense_xy[a], dense_xy[b]])
                pz = np.array([dense_z[a], dense_z[b]], dtype=np.float64)
            return np.column_stack([patch_xy, pz])

        def cells_for_run(a: int, b: int, side: int):
            start = (int(round(float(dense_xy[a, 0]))), int(round(float(dense_xy[a, 1]))))
            goal = (int(round(float(dense_xy[b, 0]))), int(round(float(dense_xy[b, 1]))))
            return self._local_detour_cells(
                dense_xy[a : b + 1],
                start,
                goal,
                free,
                allowed,
                clearance_m,
                tube_radius_m,
                side_preference=side,
            )

        def pure_side(cells, side: int, polyline: np.ndarray) -> bool:
            if cells is None or len(cells) == 0:
                return False
            lat = self._signed_lateral_cells(np.asarray(cells, dtype=np.float64), polyline)
            # One cell of tolerance keeps centerline anchor cells neutral.
            return bool(np.all(side * lat >= -1.0))

        def run_touches_footprint(a: int, b: int) -> bool:
            if footprint_mask is None:
                return False
            for k in range(a, b + 1):
                x = int(round(float(dense_xy[k, 0])))
                y = int(round(float(dense_xy[k, 1])))
                if 0 <= x < rows and 0 <= y < cols and footprint_mask[x, y]:
                    return True
            for k in range(a, b):
                p1, p2 = dense_xy[k], dense_xy[k + 1]
                if not (self.in_bounds(p1) and self.in_bounds(p2)):
                    continue
                cc, rr = self._segment_cells(p1, p2)
                if footprint_mask[cc, rr].any():
                    return True
            return False

        def polyline_separation(a_xy: np.ndarray, b_xy: np.ndarray) -> float:
            def max_min(points: np.ndarray, poly: np.ndarray) -> float:
                dist = np.full(len(points), np.inf, dtype=np.float64)
                for q0, q1 in zip(poly[:-1], poly[1:]):
                    ab = q1 - q0
                    l2 = float(ab @ ab)
                    if l2 < 1e-12:
                        dist = np.minimum(dist, np.linalg.norm(points - q0, axis=1))
                        continue
                    t = np.clip(((points - q0) @ ab) / l2, 0.0, 1.0)
                    dist = np.minimum(
                        dist, np.linalg.norm(points - (q0 + t[:, None] * ab), axis=1)
                    )
                return float(dist.max())

            return max(max_min(a_xy, b_xy), max_min(b_xy, a_xy))

        run_patches: list[dict] = []
        has_two_sides = False
        for a, b in runs:
            if not (both_sides and run_touches_footprint(a, b)):
                cells = cells_for_run(a, b, 0)
                if cells is None:
                    return []
                run_patches.append({"a": a, "b": b, "single": make_patch(a, b, cells)})
                continue
            polyline = dense_xy[a : b + 1]
            cells_l = cells_for_run(a, b, 1)
            cells_r = cells_for_run(a, b, -1)
            ok_l = pure_side(cells_l, 1, polyline)
            ok_r = pure_side(cells_r, -1, polyline)
            if ok_l and ok_r:
                p_l = make_patch(a, b, cells_l)
                p_r = make_patch(a, b, cells_r)
                # Require a real geometric separation (>= 2 cells = 0.2 m); a one-cell tie/dither
                # on the same side of the blocker is not a symmetric two-sided bypass.
                if polyline_separation(p_l[:, :2], p_r[:, :2]) < 2.0:
                    run_patches.append({"a": a, "b": b, "single": p_l})
                else:
                    run_patches.append({"a": a, "b": b, "left": p_l, "right": p_r})
                    has_two_sides = True
            elif ok_l:
                run_patches.append({"a": a, "b": b, "single": make_patch(a, b, cells_l)})
            elif ok_r:
                run_patches.append({"a": a, "b": b, "single": make_patch(a, b, cells_r)})
            else:
                cells0 = cells_for_run(a, b, 0)
                if cells0 is None:
                    return []
                run_patches.append({"a": a, "b": b, "single": make_patch(a, b, cells0)})

        def assemble(patches: list[tuple[int, int, np.ndarray]]) -> Optional[np.ndarray]:
            out_pts: list[np.ndarray] = []

            def add_point(pt: np.ndarray) -> None:
                if out_pts and np.linalg.norm(pt[:2] - out_pts[-1][:2]) <= 1e-6:
                    return
                out_pts.append(pt)

            orig_idx = 0
            for a, b, patch in patches:
                s_a = float(dense_arc[a])
                s_b = float(dense_arc[b])
                while orig_idx < n_pts and cum_orig[orig_idx] < s_a - 1e-6:
                    add_point(pts[orig_idx])
                    orig_idx += 1
                while orig_idx < n_pts and cum_orig[orig_idx] <= s_b + 1e-6:
                    orig_idx += 1
                add_point(patch[0])
                for pt in patch[1:]:
                    add_point(pt)
            while orig_idx < n_pts:
                add_point(pts[orig_idx])
                orig_idx += 1
            out = np.asarray(out_pts, dtype=np.float64)
            if out.ndim != 2 or out.shape[0] < 2:
                return None
            return out

        if not has_two_sides:
            patches = [
                (rp["a"], rp["b"], rp.get("single", rp.get("left")))
                for rp in run_patches
            ]
            out = assemble(patches)
            return [out] if out is not None else []

        routes: list[np.ndarray] = []
        for which in ("left", "right"):
            patches = [
                (rp["a"], rp["b"], rp[which] if which in rp else rp["single"])
                for rp in run_patches
            ]
            out = assemble(patches)
            if out is not None:
                routes.append(out)
        if (
            len(routes) == 2
            and routes[0].shape == routes[1].shape
            and np.allclose(routes[0][:, :2], routes[1][:, :2], atol=1e-6)
        ):
            return [routes[0]]
        return routes

    def _local_detour_cells(
        self,
        polyline: np.ndarray,
        start: tuple[int, int],
        goal: tuple[int, int],
        free: np.ndarray,
        allowed: np.ndarray,
        clearance_m: float,
        tube_radius_m: float,
        side_preference: int = 0,
    ) -> Optional[list[tuple[int, int]]]:
        """8-connected cell A* between two anchors inside a tube around `polyline`.

        ``side_preference`` (+1 = left, -1 = right of the local polyline direction) adds a large
        per-cell penalty for cells on the opposite side, producing the two symmetric bypasses when
        both sides are passable. ``0`` keeps the original unrestricted shortest path.
        """
        rows, cols = self._world_height_np.shape
        if start == goal:
            return [start]
        if not (0 <= start[0] < rows and 0 <= start[1] < cols):
            return None
        if not (0 <= goal[0] < rows and 0 <= goal[1] < cols):
            return None
        radius_cells = float(tube_radius_m) / float(self.h_scale)
        pad = int(np.ceil(radius_cells)) + 1
        x0 = max(0, int(np.floor(polyline[:, 0].min())) - pad)
        x1 = min(rows - 1, int(np.ceil(polyline[:, 0].max())) + pad)
        y0 = max(0, int(np.floor(polyline[:, 1].min())) - pad)
        y1 = min(cols - 1, int(np.ceil(polyline[:, 1].max())) + pad)
        if not (
            x0 <= start[0] <= x1
            and x0 <= goal[0] <= x1
            and y0 <= start[1] <= y1
            and y0 <= goal[1] <= y1
        ):
            return None
        gx, gy = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float64),
            np.arange(y0, y1 + 1, dtype=np.float64),
            indexing="ij",
        )
        d2 = np.full(gx.shape, np.inf, dtype=np.float64)
        signed_grid = None
        best_d2_side = None
        if side_preference != 0:
            signed_grid = np.zeros(gx.shape, dtype=np.float64)
            best_d2_side = np.full(gx.shape, np.inf, dtype=np.float64)
        for k in range(len(polyline) - 1):
            ax, ay = float(polyline[k, 0]), float(polyline[k, 1])
            bx, by = float(polyline[k + 1, 0]), float(polyline[k + 1, 1])
            vx, vy = bx - ax, by - ay
            length2 = vx * vx + vy * vy
            if length2 < 1e-12:
                t = np.zeros_like(gx)
            else:
                t = np.clip(((gx - ax) * vx + (gy - ay) * vy) / length2, 0.0, 1.0)
            px = ax + t * vx
            py = ay + t * vy
            dx = gx - px
            dy = gy - py
            d_k = dx * dx + dy * dy
            if signed_grid is not None:
                closer = d_k < best_d2_side
                cross = vx * dy - vy * dx
                sign = np.where(cross >= 0.0, 1.0, -1.0)
                signed_grid = np.where(closer, sign * np.sqrt(d_k), signed_grid)
                best_d2_side = np.where(closer, d_k, best_d2_side)
            d2 = np.minimum(d2, d_k)
        tube = d2 <= (radius_cells * radius_cells + 1e-9)
        side_bad = None
        if signed_grid is not None:
            side_bad = (float(side_preference) * signed_grid) < -1.0
        sub_free = free[x0 : x1 + 1, y0 : y1 + 1]
        sub_allowed = allowed[x0 : x1 + 1, y0 : y1 + 1] & tube
        h = self._world_height_np[x0 : x1 + 1, y0 : y1 + 1]
        s = (start[0] - x0, start[1] - y0)
        g = (goal[0] - x0, goal[1] - y0)
        nx, ny = h.shape

        def ok(x: int, y: int) -> bool:
            if x < 0 or y < 0 or x >= nx or y >= ny or not sub_free[x, y]:
                return False
            return bool(sub_allowed[x, y]) or (x, y) == s or (x, y) == g

        if not ok(*s) or not ok(*g):
            return None
        max_dh = float(self.cfg.max_height_diff)
        neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        side_penalty = 1000.0
        g_score = {s: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        heap = [(math.hypot(g[0] - s[0], g[1] - s[1]), 0.0, s)]
        found = False
        while heap:
            _, gc, cur = heapq.heappop(heap)
            if cur == g:
                found = True
                break
            if gc > g_score.get(cur, math.inf):
                continue
            for dx, dy in neighbors:
                nb = (cur[0] + dx, cur[1] + dy)
                if not ok(*nb) or abs(float(h[cur[0], cur[1]]) - float(h[nb[0], nb[1]])) > max_dh:
                    continue
                if dx != 0 and dy != 0:
                    if not ok(cur[0] + dx, cur[1]) or not ok(cur[0], cur[1] + dy):
                        continue
                    if side_bad is not None and (
                        side_bad[cur[0] + dx, cur[1]] or side_bad[cur[0], cur[1] + dy]
                    ):
                        continue
                step = math.sqrt(2.0) if dx != 0 and dy != 0 else 1.0
                if side_bad is not None and side_bad[nb[0], nb[1]]:
                    step += side_penalty
                ng = gc + step
                if ng < g_score.get(nb, math.inf):
                    g_score[nb] = ng
                    came_from[nb] = cur
                    heapq.heappush(heap, (ng + math.hypot(nb[0] - g[0], nb[1] - g[1]), ng, nb))
        if not found:
            return None
        cells = [g]
        while cells[-1] != s:
            cells.append(came_from[cells[-1]])
        cells.reverse()
        return [(x0 + x, y0 + y) for x, y in cells]

    def world_detour_exists(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        extra_obstacle_mask: np.ndarray,
        clearance_m: float,
    ) -> bool:
        """Run cell A* on H_world with the candidate prop footprint added."""
        return self.world_astar_path(start_xy, goal_xy, extra_obstacle_mask, clearance_m) is not None

    def sample_free_point(self) -> tuple[int, int, int]:
        """Randomly sample a free, non-padded point with >= seg_padding_m clearance.

        `world_segment_passable` later requires `free & clearance >= seg_padding_m`; sampling nodes
        without the clearance check let PRM paths hug low-relief obstacles (whose boundaries are not
        height cliffs, so `padding_mask` does not cover them), producing invalid segments even on
        optimal paths. Keep node sampling and edge checks on the same contract.
        """
        max_attempts = 10000
        # `x`/`y` index `height_map`/`padding_mask` directly (`height_map[x, y]`), so their ranges
        # must match those tensors' own axis sizes - not swapped, or this breaks for non-square tiles.
        rows, cols = self._height_np.shape
        # Half-cell margin over the validity threshold: final 15-point resampling re-rasterises
        # sub-segments and can shift a cell at the boundary (0.31 vs 0.30). Keep below 0.09 so an
        # 0.8 m doorway (max cell clearance 0.4 m) stays passable.
        min_clear = float(self.cfg.seg_padding_m) + 0.5 * float(self.h_scale)
        for _ in range(max_attempts):
            x = random.randint(0, rows - 1)
            y = random.randint(0, cols - 1)
            if self._padding_np[x, y]:
                continue
            if not self._free_np[x, y]:
                continue
            if float(self._clearance_np[x, y]) < min_clear:
                continue
            return (x, y, int(self._height_np[x, y]))
        raise RuntimeError(f"Could not sample free point after {max_attempts} attempts. Check height map / padding settings.")

    def k_closest(self, points: np.ndarray, k: int) -> list[list[int]]:
        """Return the k closest neighbors (by 2D distance) for each point, excluding itself."""
        assert isinstance(points, np.ndarray) and points.ndim == 2 and points.shape[1] == 3, (
            f"points must have shape (N, 3), got {getattr(points, 'shape', None)}"
        )

        points_2d = points[:, :2]
        dist_mat = distance_matrix(points_2d, points_2d)

        neighbors = []
        for i in range(len(points)):
            idx = np.argsort(dist_mat[i])[1 : k + 1]
            neighbors.append(idx.tolist())
        return neighbors

    def reset_start_goal(self, start: np.ndarray, goal: np.ndarray):
        """Insert/replace the start and goal nodes and (re)connect them to their k-nearest neighbors."""
        assert start.shape == (3,), "Start must be a 1D array of shape (3,)."
        assert goal.shape == (3,), "Goal must be a 1D array of shape (3,)."

        if self.cfg.start_idx is None:
            self.cfg.start_idx = len(self.nodes)
            if self.cfg.start_idx in self.roadmap:
                raise RuntimeError("Start index already exists in roadmap; set start_idx explicitly in PrmConfig.")
            self.nodes = np.vstack((self.nodes, start))

        if self.cfg.goal_idx is None:
            self.cfg.goal_idx = len(self.nodes)
            if self.cfg.goal_idx in self.roadmap:
                raise RuntimeError("Goal index already exists in roadmap; set goal_idx explicitly in PrmConfig.")
            self.nodes = np.vstack((self.nodes, goal))

        self.nodes[self.cfg.start_idx] = start
        self.nodes[self.cfg.goal_idx] = goal

        idx = [self.cfg.start_idx, self.cfg.goal_idx]
        start_goal_points = np.array([start, goal])
        nodes_2d = self.nodes[:, :2]
        distances = distance_matrix(start_goal_points[:, :2], nodes_2d)
        neighbors = [np.argsort(distances[i])[1 : self.cfg.k + 1] for i in range(2)]

        # detach start/goal from any previous connections before reconnecting
        if self.cfg.start_idx in self.roadmap:
            for nb in self.roadmap[self.cfg.start_idx]:
                self.roadmap[nb].remove(self.cfg.start_idx)
        if self.cfg.goal_idx in self.roadmap:
            for nb in self.roadmap[self.cfg.goal_idx]:
                self.roadmap[nb].remove(self.cfg.goal_idx)

        self.roadmap[self.cfg.start_idx] = []
        self.roadmap[self.cfg.goal_idx] = []

        for i in range(len(idx)):
            for j in neighbors[i]:
                if self.is_traversable(self.nodes[idx[i]], self.nodes[j], check_padding=True, rev=True):
                    if j not in self.roadmap[idx[i]]:
                        self.roadmap[idx[i]].append(j)
                        self.roadmap[j].append(idx[i])

    def is_traversable(self, p1: np.ndarray, p2: np.ndarray, check_padding: bool = True, rev: bool = False) -> bool:
        """Check whether the straight line between two height-map points is traversable.

        Simulates sensor noise via `PrmConfig.fpr`/`fnr` (false positive / false negative rate).
        """
        rr, cc = line(int(p1[1]), int(p1[0]), int(p2[1]), int(p2[0]))

        p1_padding = self._padding_np[int(p1[0]), int(p1[1])]
        p2_padding = self._padding_np[int(p2[0]), int(p2[1])]
        points_not_padding = (not p1_padding) and (not p2_padding)

        min_clear = float(getattr(self.cfg, "seg_padding_m", 0.0))
        if min_clear > 0.0:
            min_clear += 0.5 * float(self.h_scale)
        if rev:
            rr_rev, cc_rev = line(int(p2[1]), int(p2[0]), int(p1[1]), int(p1[0]))
            if check_padding and points_not_padding:
                if self._padding_np[cc_rev, rr_rev].any():
                    return False
                heights = self._height_np[cc_rev, rr_rev]
                if not np.all(np.abs(np.diff(heights)) <= self.cfg.max_height_diff):
                    return False
            if check_padding and min_clear > 0.0:
                if not self._free_np[cc_rev, rr_rev].all():
                    return False
                if float(self._clearance_np[cc_rev, rr_rev].min()) < min_clear:
                    return False

        if check_padding:
            if points_not_padding and self._padding_np[cc, rr].any():
                return False
            if not self._free_np[cc, rr].all():
                return False
            if min_clear > 0.0 and float(self._clearance_np[cc, rr].min()) < min_clear:
                return False

        heights = self._height_np[cc, rr]
        traversable = np.all(np.abs(np.diff(heights)) <= self.cfg.max_height_diff)

        if traversable:
            return random.random() >= self.cfg.fnr  # simulate false negative
        else:
            return random.random() < self.cfg.fpr  # simulate false positive

    def build_prm(self):
        """Sample `PrmConfig.N` free points and connect each to its k-nearest traversable neighbors.

        v1.6: if the tile is a narrow-door tile, its stored door-centerline nodes are appended and
        paired explicitly. Without that pair a 1.0-1.1 m opening is almost never threaded at the
        default node density.
        """
        nodes = []
        free_nodes_mask = []
        for _ in range(self.cfg.N):
            nodes.append(self.sample_free_point())
            free_nodes_mask.append(bool(self._free_np[nodes[-1][0], nodes[-1][1]]))

        door_node_idx = []
        if self.door_points is not None:
            rows, cols = self._height_np.shape
            for p in self.door_points:
                x = int(round(float(p[0])))
                y = int(round(float(p[1])))
                if x < 0 or y < 0:
                    continue
                x = min(max(x, 0), rows - 1)
                y = min(max(y, 0), cols - 1)
                nodes.append((x, y, int(self._height_np[x, y])))
                free_nodes_mask.append(bool(self._free_np[x, y]))
                door_node_idx.append(len(nodes) - 1)

        nodes = np.array(nodes)

        self.free_nodes = [i for i in range(len(nodes)) if free_nodes_mask[i]]

        roadmap = {i: [] for i in range(len(nodes))}
        neighbors = self.k_closest(nodes, self.cfg.k)
        for i, node_neighbors in enumerate(neighbors):
            for j in node_neighbors:
                if self.is_traversable(nodes[i], nodes[j], rev=True):
                    if j not in roadmap[i]:
                        roadmap[i].append(j)
                        roadmap[j].append(i)

        # Force-connect the two centerline nodes of each door. They are 1.2 m apart and may not be
        # inside each other's k-nearest set once the random nodes are present.
        for a, b in zip(door_node_idx[0::2], door_node_idx[1::2]):
            if self.is_traversable(nodes[a], nodes[b], check_padding=True, rev=True):
                if b not in roadmap[a]:
                    roadmap[a].append(b)
                    roadmap[b].append(a)

        self.nodes = nodes
        self.roadmap = roadmap

    def rescale_points_to_world(self, points: torch.Tensor) -> torch.Tensor:
        """Rescale points from height-map coordinates to world coordinates."""
        rescaled = points.clone().to(self.terrain_origin.device)
        rescaled[:, 0] = rescaled[:, 0] * self.h_scale - self.size[0] / 2 + self.terrain_origin[0]
        rescaled[:, 1] = rescaled[:, 1] * self.h_scale - self.size[1] / 2 + self.terrain_origin[1]
        rescaled[:, 2] = rescaled[:, 2] * self.v_scale
        return rescaled

    def rescale_points_to_heightmap(self, points: torch.Tensor) -> torch.Tensor:
        """Rescale points from world coordinates to height-map coordinates.

        If `points` only has (x, y), the height is looked up from the height map.
        """
        rescaled = points.clone()
        rescaled[:, 0] = (rescaled[:, 0] - self.terrain_origin[0] + self.size[0] / 2) / self.h_scale
        rescaled[:, 1] = (rescaled[:, 1] - self.terrain_origin[1] + self.size[1] / 2) / self.h_scale

        if points.shape[1] == 2:
            heights = torch.zeros((rescaled.shape[0], 1), device=rescaled.device)
            for i in range(rescaled.shape[0]):
                x, y = int(rescaled[i, 0].item()), int(rescaled[i, 1].item())
                heights[i, 0] = self.height_map[x, y]
            rescaled = torch.cat((rescaled[:, :2], heights), dim=1)
        elif points.shape[1] == 3:
            rescaled[:, 2] = rescaled[:, 2] / self.v_scale
        else:
            raise RuntimeError("points must have shape (N, 2) or (N, 3).")
        return rescaled

    def visualise(self):
        from omni.isaac.debug_draw import _debug_draw

        rescaled_nodes = self.rescale_points_to_world(torch.tensor(self.nodes, dtype=torch.float32)).tolist()
        draw = _debug_draw.acquire_debug_draw_interface()
        draw.draw_points(rescaled_nodes, [(1, 0, 0, 1)] * len(rescaled_nodes), [10] * len(rescaled_nodes))

        point_list_1, point_list_2 = [], []
        for i in range(len(self.roadmap)):
            point_list_1 += [rescaled_nodes[i]] * len(self.roadmap[i])
            point_list_2 += [rescaled_nodes[j] for j in self.roadmap[i]]
        draw.draw_lines(point_list_1, point_list_2, [(0, 0, 1, 1)] * len(point_list_2), [2] * len(point_list_2))
