"""Unit tests for the v2 path pipeline, the metric progress accounting and the goal dwell.

These are the acceptance tests from `docs/archive/2026-12-07/agent_doing.md` stages A4, B9 and C1. They run against a
synthetic height field and a hand-built roadmap, so they exercise the real `Prm` / `GlobalPath` /
`MultiPath` code without needing a full Isaac Lab environment.

Run with:
    cd IsaacLab && ./isaaclab.sh -p -m pytest ../sru-navigation-sim/tests -q
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.ndimage import distance_transform_edt

from isaaclab_nav_task.navigation.mdp.navigation.path_generator import GlobalPath, GlobalPathConfig, MultiPath
from isaaclab_nav_task.navigation.mdp.navigation.prm import Prm, PrmConfig

H_SCALE = 0.1
V_SCALE = 0.005
FREE = 0
WALL = 300


# ---------------------------------------------------------------------------
# Synthetic terrain + roadmap helpers
# ---------------------------------------------------------------------------


def make_height_map(size_cells: int = 200) -> np.ndarray:
    """A flat free 20x20 m field with a vertical wall at x=100 that has a 0.8 m doorway.

    The doorway is 8 cells wide (0.8 m), i.e. exactly the "tight but passable for a 0.52 m body"
    case the whole design is built around.
    """
    h = np.zeros((size_cells, size_cells), dtype=np.int16)
    wall_col = size_cells // 2
    h[:, wall_col] = WALL
    door_y = size_cells // 2
    h[door_y - 4 : door_y + 4, wall_col] = FREE
    return h


def make_prm(height_map: np.ndarray) -> Prm:
    """Build a `Prm` without running the (slow) sampling-based constructor."""
    prm = Prm.__new__(Prm)
    prm.cfg = PrmConfig(fpr=0.0, fnr=0.0, padding=4, max_height_diff=50.0, N=10)
    prm._height_np = height_map
    prm.height_map = torch.from_numpy(height_map)
    prm.world_height_map = torch.from_numpy(height_map.copy())
    prm._world_height_np = height_map
    prm.h_scale = H_SCALE
    prm.v_scale = V_SCALE
    prm.size = (height_map.shape[0] * H_SCALE, height_map.shape[1] * H_SCALE)
    prm.terrain_origin = torch.zeros(3)
    free = (height_map >= 0) & (height_map <= 10)
    prm.free_mask = torch.from_numpy(free)
    prm._free_np = free
    prm._padding_np = np.zeros_like(free)
    prm.compute_clearance_map()
    prm.world_free_mask = prm.free_mask
    prm._world_free_np = free
    prm._world_clearance_np = prm._clearance_np.copy()
    return prm


def build_grid_roadmap(prm: Prm, spacing: int = 10) -> dict:
    """A regular 1 m grid of free nodes, 4-connected where the segment is traversable."""
    rows, cols = prm._height_np.shape
    index: dict[tuple[int, int], int] = {}
    nodes = []
    for x in range(0, rows, spacing):
        for y in range(0, cols, spacing):
            if prm._free_np[x, y] and prm._clearance_np[x, y] >= 0.3:
                index[(x, y)] = len(nodes)
                nodes.append((float(x), float(y), 0.0))
    prm.nodes = np.array(nodes, dtype=np.float64)
    prm.free_nodes = list(range(len(nodes)))
    prm.roadmap = {i: [] for i in range(len(nodes))}
    for (x, y), i in index.items():
        for dx, dy in ((spacing, 0), (-spacing, 0), (0, spacing), (0, -spacing)):
            j = index.get((x + dx, y + dy))
            if j is None:
                continue
            if prm.is_traversable(prm.nodes[i], prm.nodes[j], check_padding=False):
                prm.roadmap[i].append(j)
                prm.roadmap[j].append(i)
    return index


def v2_cfg(**overrides) -> GlobalPathConfig:
    # n_waypoints=0: the synthetic roads have no sampled free-node list to bias GBFS towards, and
    # every test here uses the optimal (A* + LOS) category.
    cfg = GlobalPathConfig(n_waypoints=0, category_weights=[1.0, 0.0, 0.0, 0.0], path_pipeline="v2")
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def make_optimal_path(**cfg_overrides):
    """An optimal (A* + LOS) path across the doorway on the synthetic terrain."""
    prm = make_prm(make_height_map())
    index = build_grid_roadmap(prm)
    prm.cfg.start_idx = index[(10, 10)]
    prm.cfg.goal_idx = index[(190, 190)]
    path = GlobalPath(v2_cfg(**cfg_overrides), env_id=0, prm=prm)
    path.find_path()
    return prm, path


# ---------------------------------------------------------------------------
# Stage B9: path pipeline
# ---------------------------------------------------------------------------


def test_endpoints_exactly_on_spawn_and_goal():
    """B9.1 - the first/last waypoints are the spawn/goal nodes, not a noisy approximation."""
    prm, path = make_optimal_path()
    start = prm.nodes[prm.cfg.start_idx]
    goal = prm.nodes[prm.cfg.goal_idx]
    # path points are height-map coordinates with z_offset added in z only
    assert path.path[0][0] == pytest.approx(start[0])
    assert path.path[0][1] == pytest.approx(start[1])
    assert path.path[-1][0] == pytest.approx(goal[0])
    assert path.path[-1][1] == pytest.approx(goal[1])
    assert len(path.path) == 15


def test_doorway_segment_stays_passable():
    """B9.3 - the most important regression: a genuine 0.8 m doorway must not be marked invalid."""
    prm, path = make_optimal_path()
    wall_y = prm._height_np.shape[1] // 2
    crossing = [
        i
        for i in range(len(path.path) - 1)
        if (path.path[i][1] - wall_y) * (path.path[i + 1][1] - wall_y) <= 0
    ]
    assert crossing, "expected at least one segment to cross the wall"
    for i in crossing:
        min_clearance = prm.segment_min_clearance(path.path[i], path.path[i + 1])
        assert min_clearance >= 0.3, f"segment {i} does not go through the doorway (clearance {min_clearance})"
        assert path.seg_passable[i], f"doorway segment {i} was marked impassable"
        assert path.pinch_mask[i], f"doorway segment {i} should be a pinch segment"


def test_injected_event_marks_segments_invalid_and_keeps_z():
    """B9.2 + B9.4 - an injected point makes its two segments invalid and never changes z."""
    height_map = np.zeros((200, 200), dtype=np.int16)
    height_map[:, 56:70] = WALL  # a 1.4 m thick wall 0.6 m to the +y side of the test path
    prm = make_prm(height_map)

    gp = GlobalPath(v2_cfg(), env_id=0, prm=prm)
    xs = np.linspace(20, 180, 15)
    path = np.stack([xs, np.full_like(xs, 50.0), np.zeros_like(xs)], axis=1)
    z_before = path[:, 2].copy()

    event = gp.inject_blocking_event(path)
    assert event is not None, "expected a blocking event to be injectable on this geometry"
    i, push_m = event
    assert 2 <= i <= 12
    assert push_m > 0.0
    assert prm.clearance_at(path[i]) == 0.0, "the pushed waypoint must land inside an obstacle"
    np.testing.assert_allclose(path[:, 2], z_before, atol=0.0)

    gp.block_event = event
    gp.compute_segment_masks(path)
    assert not gp.seg_passable[i - 1]
    assert not gp.seg_passable[i]
    assert gp.push_per_seg[i - 1] == pytest.approx(push_m)
    assert gp.push_per_seg[i] == pytest.approx(push_m)


def test_noise_keeps_endpoints_and_avoids_narrow_gaps():
    """B9.1 (noise) - interior points are perturbed, endpoints are exact, doorways stay usable."""
    prm = make_prm(make_height_map())
    gp = GlobalPath(v2_cfg(), env_id=0, prm=prm)
    xs = np.linspace(20, 180, 15)
    path = np.stack([xs, np.full_like(xs, 50.0), np.zeros_like(xs)], axis=1)

    noisy = gp.add_shaped_noise_to_path(path)

    np.testing.assert_allclose(noisy[0], path[0])
    np.testing.assert_allclose(noisy[-1], path[-1])
    np.testing.assert_allclose(noisy[:, 2], path[:, 2])
    # open-floor waypoints are allowed to move by up to `noise_max_m`
    max_shift_m = float(np.max(np.linalg.norm((noisy - path)[:, :2], axis=1)) * H_SCALE)
    assert max_shift_m <= 0.351
    # every noisy segment stays passable for the body
    for i in range(len(noisy) - 1):
        assert prm.segment_passable(noisy[i], noisy[i + 1], 0.31)


def test_out_of_map_points_are_rejected_not_crashing():
    """A point outside the tile must be refused, not raise IndexError.

    The clearance map does not taper at the tile border, so noise (or the straight spawn->goal
    fallback used when A* fails) can produce coordinates outside the height map. `line()` then yields
    cells past the array bounds - this crashed a 1046-environment Go2W run.
    """
    prm = make_prm(make_height_map())  # 200 x 200 cells
    p_in = np.array([10.0, 10.0, 0.0])
    p_out = np.array([10.0, 240.0, 0.0])

    assert not prm.in_bounds(p_out)
    assert prm.segment_passable(p_in, p_out, 0.31) is False
    assert prm.segment_min_clearance(p_in, p_out) >= 0.0  # clipped, does not raise


def test_noise_never_leaves_the_map():
    """Waypoints hugging the tile border keep their coordinates inside the map."""
    prm = make_prm(make_height_map())
    gp = GlobalPath(v2_cfg(), env_id=0, prm=prm)
    xs = np.linspace(20, 180, 15)
    path = np.stack([xs, np.full_like(xs, 3.0), np.zeros_like(xs)], axis=1)  # 0.3 m from the edge

    noisy = gp.add_shaped_noise_to_path(path)

    rows, cols = prm._height_np.shape
    assert np.all((noisy[:, 0] >= 0) & (noisy[:, 0] <= rows - 1))
    assert np.all((noisy[:, 1] >= 0) & (noisy[:, 1] <= cols - 1))


def test_relax_mask_is_not_wrapped():
    """B9.5 - an invalid *last* segment must not relax segment 0 (that would be `torch.roll`)."""
    mp = MultiPath.__new__(MultiPath)
    seg_passable = torch.tensor([[True] * 13 + [False]])
    pinch = torch.zeros(1, 14, dtype=torch.bool)
    relax = mp._compute_relax(seg_passable, pinch)
    assert not relax[0, 0], "segment 0 must not be relaxed by the last segment's state"
    assert relax[0, 12] and relax[0, 13]
    assert not relax[0, 11]

    gate = mp._compute_gates(seg_passable, relax, torch.zeros(1, 14), v2_cfg())
    assert gate[0, 0] == pytest.approx(0.5)  # untouched normal segment (tightened 2026-12-18)
    assert gate[0, 12] == pytest.approx(1.2)  # dilated neighbour of an invalid segment
    assert gate[0, 13] == pytest.approx(1.6)  # genuinely infeasible segment
    assert not relax[0, 0]


def test_gate_grows_with_push_distance():
    """The invalid gate is `max(1.6, push + 0.6)`, not a fixed constant."""
    mp = MultiPath.__new__(MultiPath)
    seg_passable = torch.tensor([[False] * 14])
    relax = torch.zeros(1, 14, dtype=torch.bool)
    push = torch.full((1, 14), 1.3)
    gate = mp._compute_gates(seg_passable, relax, push, v2_cfg())
    assert gate[0, 0] == pytest.approx(1.9)


def test_dense_path_is_equal_arc_length_and_locked():
    prm, path = make_optimal_path()
    dense = path.path_dense
    assert dense.shape[0] == 64
    # Same polyline, so the total arc length must match the 15-point path's (z differs by the
    # constant z_offset only, which cancels out of the differences).
    coarse = np.array([p for p in path.path], dtype=np.float64)
    coarse[:, 2] -= 0.5 / V_SCALE
    coarse_len = np.linalg.norm(np.diff(coarse, axis=0), axis=1).sum()
    dense_len = np.linalg.norm(np.diff(dense, axis=0), axis=1).sum()
    assert dense_len == pytest.approx(coarse_len, rel=1e-3)
    # Equal arc-length sampling: consecutive steps vary only around corners, never more than 25%.
    seg = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    assert seg.max() < 1.25 * seg.mean()
    assert dense[0][0] == pytest.approx(path.path[0][0])
    assert dense[-1][0] == pytest.approx(path.path[-1][0])


# ---------------------------------------------------------------------------
# Stage C1: metric progress accounting
# ---------------------------------------------------------------------------


def make_multi_path(points, seg_passable=None, gate=0.8):
    """A `MultiPath` with only the state `_v2_path_metrics` needs."""
    mp = MultiPath.__new__(MultiPath)
    n = len(points)
    mp.num_envs = 1
    mp.device = torch.device("cpu")
    mp.size_path = n
    mp.num_seg = n - 1
    mp.num_dense = 64
    mp.metrics_v2 = True
    mp.detour_reward_enabled = False
    mp.paths_unscaled = torch.zeros(1, n, 3)
    mp.seg_passable = (
        torch.ones(1, n - 1, dtype=torch.bool) if seg_passable is None else torch.tensor([seg_passable], dtype=torch.bool)
    )
    mp.seg_gate = torch.full((1, n - 1), float(gate))
    mp.relax_mask = torch.zeros(1, n - 1, dtype=torch.bool)
    mp.pinch_mask = torch.zeros(1, n - 1, dtype=torch.bool)
    mp.push_per_seg = torch.zeros(1, n - 1)
    mp.world_blocker_mask = torch.zeros(1, n - 1, dtype=torch.bool)
    mp.s_track = torch.zeros(1)
    mp.s_reward = torch.zeros(1)
    mp._last_idx_glob = None
    mp._last_advance = None
    mp.a_star_failed = torch.zeros(1, dtype=torch.bool)
    mp.step_displacement = None
    mp.s1b_displacement_cap = True
    mp._unpaid_disp = torch.zeros(1)
    mp._world_points = np.asarray(points, dtype=np.float64)
    mp._block_vertex_index = torch.full((1,), -1, dtype=torch.long)
    mp._last_block_distance = torch.full((1,), float("inf"))
    mp.blocker_xy_world = torch.zeros(1, 2)
    mp.blocker_valid = torch.zeros(1, dtype=torch.bool)
    mp._current_robot_pos_w = None
    return mp


def place(mp, x, y=0.0):
    """Put the robot at world (x, y): the body-frame path is the world path minus that position."""
    shifted = mp._world_points[:, :2] - np.array([x, y])
    mp.paths_unscaled[0, :, :2] = torch.tensor(shifted, dtype=torch.float32)
    mp.paths_unscaled[0, :, 2] = 0.0
    mp._current_robot_pos_w = torch.tensor([[x, y, 0.0]], dtype=torch.float32)


def straight_points(length_m=14.0, step=1.0):
    xs = np.arange(0.0, length_m + 1e-9, step)
    return np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)


def test_u_shape_jump_pays_nothing():
    """C1.1 - a 16 m projection jump across a U-shaped detour pays 0 (the old rule paid ~16 m)."""
    points = np.array(
        [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 1.0, 0.0], [5.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    )
    mp = make_multi_path(points)
    place(mp, 0.0, 0.0)
    _, paid_start = mp._v2_path_metrics()

    place(mp, 5.0, 1.0)  # teleport onto the opposite arm
    _, paid_jump = mp._v2_path_metrics()
    assert float(paid_start) == pytest.approx(0.0, abs=1e-6)
    assert float(paid_jump) == pytest.approx(0.0, abs=1e-6)


def test_jump_over_invalid_segments_is_capped_at_pay_cap():
    """C1.3 - a 2.6 m projection jump whose interior is entirely invalid pays exactly PAY_CAP."""
    points = straight_points()
    seg_passable = [True, False, False] + [True] * 10
    mp = make_multi_path(points, seg_passable=seg_passable)
    place(mp, 0.2)
    mp._v2_path_metrics()

    place(mp, 3.0)
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(1.5)


def test_payment_is_capped_by_actual_displacement():
    """S1b - a 0.6 m projection advance after a 0.2 m body step pays 0.32 m, not 0.6 m.

    This is the inflated-arc case: a kinked/injected path lets the projection slide farther than
    the robot walks, and the pre-S1b code paid the arc in full (invalid 0.140 m/step vs valid
    0.070 m/step measured on r3, 69% of all paid metres). rev18: the cap is
    `1.5 * displacement + 0.02` and only fires above `2 * displacement` (0.6 > 0.4 here).
    """
    points = straight_points(length_m=20.0)
    mp = make_multi_path(points)
    place(mp, 0.0)
    mp._v2_path_metrics()

    place(mp, 0.6)
    mp.step_displacement = torch.tensor([0.2])
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(0.32, abs=1e-5)


def test_s1b_cap_spares_a_fast_legitimate_advance():
    """rev18 - at 0.3 m/step a 0.5 m projection advance is geometry, not inflation, so it pays.

    The old additive cap (`displacement + 0.05`) would have clipped this to 0.35 m: at speed the
    additive slack shrinks relative to the step, taxing legitimate corner cutting (the suspected
    pits cost in the 5000-iteration A/B).
    """
    points = straight_points(length_m=20.0)
    mp = make_multi_path(points)
    place(mp, 0.0)
    mp._v2_path_metrics()

    place(mp, 0.5)
    mp.step_displacement = torch.tensor([0.3])
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(0.5, abs=1e-5)


def test_s1b_cap_tightens_at_crawl_speed():
    """rev18 - 0.09 m of projection slide against 0.02 m walked pays 0.05, not 0.07.

    The additive +0.05 slack was 2.5x displacement at crawl speed, where the projection sliding
    along a wall is exactly the cheat S1b exists for; the ratio cap binds there instead.
    """
    points = straight_points(length_m=20.0)
    mp = make_multi_path(points)
    place(mp, 0.0)
    mp._v2_path_metrics()

    place(mp, 0.09)
    mp.step_displacement = torch.tensor([0.02])
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(0.05, abs=1e-5)


def test_s1b_can_be_disabled():
    """The A/B knob: with the cap off, the pre-S1b behaviour (0.6 m) is restored exactly."""
    points = straight_points(length_m=20.0)
    mp = make_multi_path(points)
    place(mp, 0.0)
    mp._v2_path_metrics()

    place(mp, 0.6)
    mp.step_displacement = torch.tensor([0.2])
    mp.s1b_displacement_cap = False
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(0.6, abs=1e-5)


def test_phase0_paid_breakdown_is_observational_and_sums_to_progress():
    """The valid/invalid split must describe payment without changing its value."""
    points = straight_points()
    seg_passable = [True, False, False] + [True] * 10
    mp = make_multi_path(points, seg_passable=seg_passable)
    place(mp, 0.2)
    mp._v2_path_metrics()

    place(mp, 1.5)
    mp.step_displacement = torch.tensor([0.2])
    _, paid = mp._v2_path_metrics()
    paid_valid, paid_invalid = mp.get_last_paid_breakdown()

    assert bool(mp.get_nearest_passable()[0]) is False
    torch.testing.assert_close(paid_valid + paid_invalid, paid, rtol=0.0, atol=0.0)
    torch.testing.assert_close(paid_valid, torch.zeros_like(paid), rtol=0.0, atol=0.0)
    torch.testing.assert_close(paid_invalid, paid, rtol=0.0, atol=0.0)

    mp.blocker_xy_world[0] = torch.tensor([3.0, 0.0])
    mp.blocker_valid[0] = True
    place(mp, 0.5)
    _, paid_valid_step = mp._v2_path_metrics()
    paid_valid, paid_invalid = mp.get_last_paid_breakdown()
    assert bool(mp.get_nearest_passable()[0]) is True
    assert float(mp.get_block_distance()[0]) == pytest.approx(2.5)
    torch.testing.assert_close(paid_valid + paid_invalid, paid_valid_step, rtol=0.0, atol=0.0)
    torch.testing.assert_close(paid_invalid, torch.zeros_like(paid_invalid), rtol=0.0, atol=0.0)


def test_r1_disabled_uses_legacy_and_valid_segments_are_bitwise_identical(monkeypatch):
    """R1 default-off and its valid-segment branch must not perturb legacy progress."""
    monkeypatch.delenv("GO2W_DETOUR_REWARD", raising=False)
    points = straight_points(length_m=20.0)
    legacy = make_multi_path(points)
    disabled = make_multi_path(points)
    enabled = make_multi_path(points)
    enabled.detour_reward_enabled = True

    x = 0.0
    for x in (0.0, 0.2, 0.5, 0.9, 1.4, 2.0):
        place(legacy, x)
        place(disabled, x)
        place(enabled, x)
        paid_legacy = legacy._v2_path_metrics()[1]
        paid_disabled = disabled._v2_path_metrics()[1]
        paid_enabled = enabled._v2_path_metrics()[1]
        torch.testing.assert_close(paid_disabled, paid_legacy, rtol=0.0, atol=0.0)
        torch.testing.assert_close(paid_enabled, paid_legacy, rtol=0.0, atol=0.0)
        torch.testing.assert_close(disabled.s_track, legacy.s_track, rtol=0.0, atol=0.0)
        torch.testing.assert_close(enabled.s_reward, legacy.s_reward, rtol=0.0, atol=0.0)
        torch.testing.assert_close(enabled._unpaid_disp, legacy._unpaid_disp, rtol=0.0, atol=0.0)


def test_r1_invalid_segments_stop_realtime_payment_and_settle_after_rejoin():
    points = straight_points()
    seg_passable = [True, False, False] + [True] * 10
    mp = make_multi_path(points, seg_passable=seg_passable)
    mp.detour_reward_enabled = True
    place(mp, 0.2)
    mp._v2_path_metrics()
    paid_frontier_before_invalid = float(mp.s_reward[0])

    place(mp, 1.5)
    mp.step_displacement = torch.tensor([0.3])
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(0.0)
    assert float(mp._unpaid_disp) > 0.0
    # Entering/following the invalid stretch must not advance the paid frontier. Otherwise the
    # later rejoin sees no arc-length gap and cannot settle the metres walked while blocked.
    assert float(mp.s_reward[0]) == pytest.approx(paid_frontier_before_invalid, abs=1e-6)

    place(mp, 3.2)
    mp.step_displacement = torch.tensor([0.2])
    unpaid_before_jump = float(mp._unpaid_disp)
    _, paid = mp._v2_path_metrics()
    assert float(paid) > 0.0
    assert float(paid) <= unpaid_before_jump + 0.1 + 1e-6


def test_r1_lateral_detour_outside_gate_accumulates_without_payment_then_settles():
    points = straight_points()
    seg_passable = [True, False, False] + [True] * 10
    mp = make_multi_path(points, seg_passable=seg_passable, gate=1.6)
    mp.detour_reward_enabled = True
    place(mp, 0.2)
    mp._v2_path_metrics()

    place(mp, 1.5, y=2.0)
    mp.step_displacement = torch.tensor([0.4])
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(0.0)
    unpaid = float(mp._unpaid_disp)
    assert unpaid > 0.0

    place(mp, 3.2, y=0.2)
    mp.step_displacement = torch.tensor([0.3])
    _, paid = mp._v2_path_metrics()
    assert float(paid) > 0.0
    assert float(paid) <= unpaid + 0.1 + 1e-6
    jump, jump_paid, unpaid_left = mp.get_last_settlement_diagnostics()
    assert bool(jump[0])
    assert float(jump_paid[0]) == pytest.approx(float(paid), abs=1e-6)
    assert float(unpaid_left[0]) == pytest.approx(0.0, abs=1e-6)


def test_r1_settlement_triggers_on_gradual_invalid_to_valid_rejoin():
    """A normal gradual rejoin must settle even without a >SYNC_RATE projection jump."""
    points = straight_points()
    seg_passable = [True, False, False] + [True] * 10
    mp = make_multi_path(points, seg_passable=seg_passable, gate=1.6)
    mp.detour_reward_enabled = True
    place(mp, 0.2)
    mp._v2_path_metrics()

    place(mp, 1.5)
    mp.step_displacement = torch.tensor([0.3])
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(0.0)

    place(mp, 2.9)
    mp.step_displacement = torch.tensor([0.3])
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(0.0)
    unpaid_before_rejoin = float(mp._unpaid_disp)
    assert unpaid_before_rejoin > 0.0

    # The final 0.12 m crosses invalid -> valid but is below SYNC_RATE. The old geometric-only
    # condition missed this normal rejoin and stranded the detour credit.
    place(mp, 3.02)
    mp.step_displacement = torch.tensor([0.12])
    _, paid = mp._v2_path_metrics()
    jump, jump_paid, unpaid_left = mp.get_last_settlement_diagnostics()
    assert bool(jump[0])
    assert float(paid) > 0.0
    assert float(paid) <= unpaid_before_rejoin + 0.1 + 1e-6
    assert float(jump_paid[0]) == pytest.approx(float(paid), abs=1e-6)
    assert float(unpaid_left[0]) == pytest.approx(0.0, abs=1e-6)


def test_phase2_plan_can_cross_unmapped_blocker_but_world_cannot():
    plan = np.zeros((200, 200), dtype=np.int16)
    prm = make_prm(plan)
    world = plan.copy()
    world[80:100, 15:25] = WALL
    blocker_cells = np.zeros_like(plan, dtype=bool)
    blocker_cells[80:100, 15:25] = True
    prm.world_height_map = torch.from_numpy(world)
    prm._world_height_np = world
    prm.unmapped_blocker_mask = torch.from_numpy(blocker_cells)
    prm.compute_world_maps()

    p1 = np.array([20.0, 20.0, 0.0])
    p2 = np.array([180.0, 20.0, 0.0])
    assert prm.segment_passable(p1, p2, 0.31)
    assert not prm.world_segment_passable(p1, p2, 0.31)

    detour = np.array([[20.0, 20.0, 0.0], [80.0, 60.0, 0.0], [120.0, 60.0, 0.0]])
    assert prm.segment_passable(detour[0], detour[1], 0.31)
    assert prm.world_segment_passable(detour[0], detour[1], 0.31)
    assert prm.world_segment_passable(detour[1], detour[2], 0.31)


def test_phase2_segment_masks_use_world_not_plan():
    plan = np.zeros((200, 200), dtype=np.int16)
    prm = make_prm(plan)
    world = plan.copy()
    world[80:100, 15:25] = WALL
    prm.world_height_map = torch.from_numpy(world)
    prm._world_height_np = world
    blocker_cells = np.zeros_like(plan, dtype=bool)
    blocker_cells[80:100, 15:25] = True
    prm.unmapped_blocker_mask = torch.from_numpy(blocker_cells)
    prm.compute_world_maps()

    gp = GlobalPath(v2_cfg(), env_id=0, prm=prm)
    xs = np.linspace(20, 180, 15)
    path = np.stack([xs, np.full_like(xs, 20.0), np.zeros_like(xs)], axis=1)
    gp.compute_segment_masks(path)
    assert not gp.seg_passable.all(), "the world blocker must invalidate a path planned on H_plan"
    assert gp.world_blocker_mask.any()


def test_phase2_injected_blocker_anchor_is_pushed_waypoint_not_segment_start():
    plan = np.zeros((200, 200), dtype=np.int16)
    prm = make_prm(plan)
    gp = GlobalPath(v2_cfg(), env_id=0, prm=prm)
    xs = np.linspace(20, 180, 15)
    path = np.stack([xs, np.full_like(xs, 20.0), np.zeros_like(xs)], axis=1)
    pushed = path.copy()
    pushed[6, :2] += np.array([0.0, 1.0])
    gp.block_event = (6, 0.4)
    gp.compute_segment_masks(pushed)
    np.testing.assert_allclose(gp.blocker_anchor_h, pushed[6, :2])


def test_store_path_converts_nonempty_blocker_anchor_with_path_prm():
    n = 15
    seg = n - 1
    mp = MultiPath.__new__(MultiPath)
    mp.num_envs = 1
    mp.device = torch.device("cpu")
    mp.size_path = n
    mp.num_seg = seg
    mp.num_dense = 64
    mp.paths_tensor = torch.zeros(1, n, 4)
    mp.paths_w = torch.zeros(1, n, 3)
    mp.paths_unscaled = torch.zeros(1, n, 3)
    mp.last_best_progress = torch.zeros(1)
    mp.s_track = torch.zeros(1)
    mp.s_reward = torch.zeros(1)
    mp._unpaid_disp = torch.zeros(1)
    mp.a_star_failed = torch.zeros(1, dtype=torch.bool)
    mp.a_star_grid_fallback = torch.zeros(1, dtype=torch.bool)
    mp.seg_passable = torch.ones(1, seg, dtype=torch.bool)
    mp.pinch_mask = torch.zeros(1, seg, dtype=torch.bool)
    mp.push_per_seg = torch.zeros(1, seg)
    mp.world_blocker_mask = torch.zeros(1, seg, dtype=torch.bool)
    mp.blocker_xy_world = torch.zeros(1, 2)
    mp.blocker_valid = torch.zeros(1, dtype=torch.bool)
    mp._block_vertex_index = torch.full((1,), -1, dtype=torch.long)
    mp.relax_mask = torch.zeros(1, seg, dtype=torch.bool)
    mp.seg_gate = torch.zeros(1, seg)
    mp.paths_dense_w = torch.zeros(1, 64, 3)
    mp.cum_dense = torch.zeros(1, 64)
    prm = make_prm(np.zeros((200, 200), dtype=np.int16))
    mp.paths = [
        SimpleNamespace(
            path_b=torch.zeros(n, 4),
            path_w=torch.zeros(n, 3),
            path_b_unscaled=torch.zeros(n, 3),
            a_star_failed=False,
            a_star_grid_fallback=False,
            seg_passable=np.ones(seg, dtype=bool),
            pinch_mask=np.zeros(seg, dtype=bool),
            push_per_seg=np.zeros(seg, dtype=np.float32),
            world_blocker_mask=np.zeros(seg, dtype=bool),
            blocker_anchor_h=np.array([50.0, 60.0]),
            blocker_vertex_index=5,
            path_dense=np.zeros((64, 3)),
            prm=prm,
        )
    ]
    mp._store_path(0, v2_cfg())
    assert bool(mp.blocker_valid[0])
    torch.testing.assert_close(mp.blocker_xy_world[0], torch.tensor([-5.0, -4.0]))


def test_phase2_static_blockers_write_world_only_and_skip_protected_terrains():
    from isaaclab_nav_task.terrains.hf_terrains_maze import TerrainData, _add_unmapped_blockers

    terrain = TerrainData.create(200, 200)
    cfg = SimpleNamespace(
        horizontal_scale=H_SCALE,
        vertical_scale=V_SCALE,
        stairs=False,
        add_stairs_to_maze=False,
        doors=False,
        dynamic_obstacles=False,
        unmapped_blocker_probability=1.0,
        unmapped_blocker_count_min=1,
        unmapped_blocker_count_max=1,
        unmapped_blocker_width_m=(0.4, 0.8),
        unmapped_blocker_length_m=(0.4, 0.8),
        unmapped_blocker_height_m=(0.6, 1.0),
        unmapped_blocker_center_exclusion_m=2.5,
        unmapped_blocker_side_clearance_m=1.2,
    )
    blockers = _add_unmapped_blockers(np.random.default_rng(7), terrain, cfg)
    assert blockers.any()
    assert np.all(terrain.plan_heights == 0)
    assert np.any(terrain.heights[blockers] > 0)
    assert np.all(~terrain.valid_mask[blockers])

    for protected in ("stairs", "doors", "dynamic_obstacles"):
        protected_cfg = SimpleNamespace(**vars(cfg))
        setattr(protected_cfg, protected, True)
        clean = TerrainData.create(200, 200)
        blocked = _add_unmapped_blockers(np.random.default_rng(7), clean, protected_cfg)
        assert not blocked.any(), f"{protected} must never receive unseen blockers"

    maze_with_stairs = TerrainData.create(200, 200)
    maze_with_stairs.stair_mask[:] = True
    stair_cfg = SimpleNamespace(**vars(cfg))
    stair_cfg.add_stairs_to_maze = True
    assert not _add_unmapped_blockers(
        np.random.default_rng(7), maze_with_stairs, stair_cfg
    ).any()


def test_jump_over_invalid_pays_what_the_body_walked_around_the_block():
    """S1b rev18 - the "went around a blocked segment" jump pays the detour metres actually walked.

    The robot covered 1.0 m while the gate was closed, so the 2.8 m projection jump pays
    1.0 + 0.1 slack; before rev18 it paid the full PAY_CAP (1.5 m) regardless.
    """
    points = straight_points()
    seg_passable = [True, False, False] + [True] * 10
    mp = make_multi_path(points, seg_passable=seg_passable)
    place(mp, 0.2)
    mp._v2_path_metrics()

    mp._unpaid_disp = torch.tensor([1.0])
    place(mp, 3.0)
    mp.step_displacement = torch.tensor([0.05])
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(1.1, abs=1e-5)


def test_jump_over_invalid_cannot_bank_metres_the_body_never_walked():
    """S1b rev18 - with no detour walked, the jump exemption pays only the slack (0.1 m).

    This closes the remaining farm: a robot parked next to a blocked segment whose projection
    flips to the far side used to bank up to PAY_CAP in one step.
    """
    points = straight_points()
    seg_passable = [True, False, False] + [True] * 10
    mp = make_multi_path(points, seg_passable=seg_passable)
    place(mp, 0.2)
    mp._v2_path_metrics()

    place(mp, 3.0)
    mp.step_displacement = torch.tensor([0.05])
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(0.1, abs=1e-5)


def test_walking_along_path_pays_every_metre():
    """C1.4 - 100 steps of 0.12 m along a straight path pays ~12 m."""
    points = straight_points(length_m=20.0)
    mp = make_multi_path(points)
    place(mp, 0.0)
    mp._v2_path_metrics()

    total = 0.0
    x = 0.0
    for _ in range(100):
        x += 0.12
        place(mp, x)
        _, paid = mp._v2_path_metrics()
        total += float(paid)
    assert total == pytest.approx(12.0, abs=0.2)


def test_reversing_does_not_re_pay():
    """C1.5 - forward 1 m, back 1 m, forward 1 m pays 1 m in total."""
    points = straight_points()
    mp = make_multi_path(points)
    place(mp, 0.0)
    mp._v2_path_metrics()

    paid = 0.0
    for x in (0.4, 0.8, 1.0):
        place(mp, x)
        paid += float(mp._v2_path_metrics()[1])
    for x in (0.6, 0.2, 0.0):
        place(mp, x)
        paid += float(mp._v2_path_metrics()[1])
    for x in (0.4, 0.8, 1.0):
        place(mp, x)
        paid += float(mp._v2_path_metrics()[1])

    assert paid == pytest.approx(1.0, abs=0.1)


def test_tracker_always_converges():
    """C2 - `|s_track - s_glob|` decreases monotonically, i.e. the gate cannot deadlock."""
    points = straight_points()
    mp = make_multi_path(points)
    place(mp, 0.0)
    mp._v2_path_metrics()
    place(mp, 9.0)
    gaps = []
    for _ in range(12):
        mp._v2_path_metrics()
        gaps.append(abs(float(mp.s_track) - 9.0))
    assert all(b <= a + 1e-6 for a, b in zip(gaps, gaps[1:]))
    assert gaps[-1] < 1.0


def test_corridor_gate_blocks_payment_off_path():
    """Progress is not paid while the robot is outside the segment's gate."""
    points = straight_points()
    mp = make_multi_path(points, gate=0.8)
    place(mp, 0.0)
    mp._v2_path_metrics()

    place(mp, 0.5, y=1.2)  # 1.2 m off the path, outside the 0.8 m gate
    _, paid = mp._v2_path_metrics()
    assert float(paid) == pytest.approx(0.0)


def test_v2_metrics_use_horizontal_distance_not_path_z_offset():
    """A height offset (stair chord / path z_offset) must not consume the payment gate.

    The robot is 0.3 m off the path laterally inside a 0.8 m gate while the path points sit
    0.8 m higher than the robot root (similar to the path-z mismatch on a staircase). The old 3D
    distance was sqrt(0.3^2 + 0.8^2) = 0.854 m and blocked payment; the horizontal distance is
    0.3 m, so the step pays in full.
    """
    points = straight_points(length_m=20.0)
    mp = make_multi_path(points, gate=0.8)
    place(mp, 0.0)
    mp._v2_path_metrics()

    place(mp, 0.5, y=0.3)
    mp.paths_unscaled[0, :, 2] = 0.8
    dist, paid = mp._v2_path_metrics()
    assert float(dist) == pytest.approx(0.3, abs=1e-5)
    assert float(paid) == pytest.approx(0.5, abs=1e-5)


def test_v2_path_z_is_snapped_to_heightfield_on_a_step():
    """Resampled waypoints take their z from the height map, not a linear chord across a step.

    A single 0.20 m step at x=100 is LOS-passable (rise <= max_height_diff); the old linear z
    interpolation put intermediate waypoints on a ramp (e.g. z=20 units at x=100), while snapping
    gives every waypoint the exact height of the cell it sits on ({0, 40} + z_offset).
    """
    height_map = np.zeros((200, 200), dtype=np.int16)
    height_map[100:, :] = 40  # 0.20 m step, within max_height_diff (50 units)
    prm = make_prm(height_map)
    free = height_map >= 0
    prm.free_mask = torch.from_numpy(free)
    prm._free_np = free
    prm._padding_np = np.zeros_like(free)
    prm.compute_clearance_map()
    prm.world_free_mask = prm.free_mask
    prm._world_free_np = free
    prm._world_clearance_np = prm._clearance_np.copy()
    index, nodes = {}, []
    for x in range(0, 200, 10):
        index[(x, 100)] = len(nodes)
        nodes.append((float(x), 100.0, float(height_map[x, 100])))
    prm.nodes = np.array(nodes, dtype=np.float64)
    prm.free_nodes = list(range(len(nodes)))
    prm.roadmap = {i: [] for i in range(len(nodes))}
    for x in range(0, 190, 10):
        i, j = index[(x, 100)], index[(x + 10, 100)]
        prm.roadmap[i].append(j)
        prm.roadmap[j].append(i)
    prm.cfg.start_idx = index[(10, 100)]
    prm.cfg.goal_idx = index[(190, 100)]
    path = GlobalPath(v2_cfg(noise_max_m=0.0, inject_blocking_event=False), env_id=0, prm=prm)
    path.find_path()
    z_offset_units = 0.5 / V_SCALE
    zs = [round(float(p[2]) - z_offset_units, 6) for p in path.path]
    assert set(zs) <= {0.0, 40.0}, f"waypoint z fell off the height field: {zs}"
    assert 0.0 in zs and 40.0 in zs
    # the step is represented: some waypoints before x=100 are at 0 and some after are at 40
    for p, z in zip(path.path, zs):
        expected = 40.0 if p[0] >= 100.0 else 0.0
        assert z == pytest.approx(expected, abs=1e-6)


def _stair_hill_prm():
    """Ground -> 10-step up flight -> 2 m platform -> 10-step down flight -> ground map."""
    h = np.zeros((160, 160), dtype=np.int16)
    h[:, :20] = WALL
    h[:, 140:] = WALL
    for i in range(10):
        h[30 + 3 * i : 33 + 3 * i, 20:140] = 40 * (i + 1)
    h[60:90, 20:140] = 400
    for i in range(10):
        h[90 + 3 * i : 93 + 3 * i, 20:140] = 400 - 40 * (i + 1)
    prm = make_prm_with_obstacle_mask(h, obstacle_mask=(h == WALL))
    # World maps (needed by compute_segment_masks / world_segment_passable).
    prm.world_height_map = prm.height_map.clone()
    prm._world_height_np = prm._height_np.copy()
    prm.world_free_mask = prm.free_mask
    prm._world_free_np = prm._free_np.copy()
    prm._world_clearance_np = prm._clearance_np.copy()
    return prm, h


def test_v2_path_and_dense_z_follow_stair_hill():
    """A long LOS chord over a stair/platform hill must not stay at ground height through it.

    Regression for the Play screenshots: `segment_passable` accepts a straight line over a
    staircase (each tread rise 0.2 m <= max_height_diff 0.25 m), but sparse 15-point z snapping
    left the line at ground z inside the 2 m platform; the dense local-path observation inherited
    the same interpolated z, corrupting dir_z/FiLM context on stairs.
    """
    prm, h = _stair_hill_prm()
    node_xs = list(range(10, 151, 5))
    nodes = [(float(x), 80.0, float(h[x, 80])) for x in node_xs]
    prm.nodes = np.array(nodes, dtype=np.float64)
    prm.free_nodes = list(range(len(nodes)))
    prm.roadmap = {i: [] for i in range(len(nodes))}
    for i in range(len(nodes) - 1):
        prm.roadmap[i].append(i + 1)
        prm.roadmap[i + 1].append(i)
    prm.cfg.start_idx = node_xs.index(20)
    prm.cfg.goal_idx = node_xs.index(130)
    path = GlobalPath(v2_cfg(noise_max_m=0.0, inject_blocking_event=False), env_id=0, prm=prm)
    path.find_path()

    # The 15-point path must represent the hill top (400 units = 2.0 m), not only ground endpoints.
    zs = np.array([p[2] for p in path.path]) - 0.5 / V_SCALE
    assert zs.max() >= 300.0, f"path z never reaches the stair/platform hill: max={zs.max()}"

    # The dense path must follow the terrain cell-by-cell: every dense z is snapped to the height
    # map, and the 3D polyline stays on/above the terrain (not cutting through the stairs).
    dense = path.path_dense
    assert dense.shape[0] == 64
    offset_units = 0.5 / V_SCALE
    dense_h = dense[:, 2] - offset_units
    for (x, y, _z), z_hm in zip(dense[:, :3], dense_h):
        ix = int(np.clip(np.rint(x), 0, h.shape[0] - 1))
        iy = int(np.clip(np.rint(y), 0, h.shape[1] - 1))
        assert z_hm == pytest.approx(float(h[ix, iy]), abs=1e-6)
    # Interpolate each dense segment and compare against the terrain height under it.
    from skimage.draw import line as skline

    max_penetration_units = 0.0
    for i in range(len(dense) - 1):
        x0, y0, z0 = dense[i]
        x1, y1, z1 = dense[i + 1]
        rr, cc = skline(int(round(y0)), int(round(x0)), int(round(y1)), int(round(x1)))
        ok = (cc >= 0) & (rr >= 0) & (cc < h.shape[0]) & (rr < h.shape[1])
        xx, yy = cc[ok], rr[ok]
        dx, dy = x1 - x0, y1 - y0
        d2 = dx * dx + dy * dy
        for x, y in zip(xx, yy):
            t = 0.0 if d2 < 1e-12 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / d2))
            zline = z0 + t * (z1 - z0)
            # zline includes z_offset; subtract it before comparing with terrain height units.
            max_penetration_units = max(max_penetration_units, float(h[x, y]) - zline)
    assert max_penetration_units * V_SCALE < 0.10, (
        f"dense path still cuts through the stair hill by {max_penetration_units * V_SCALE:.2f} m"
    )


def test_v2_terrain_refinement_inserts_a_hill_waypoint_without_breaking_passes():
    """A 15-point path with one ground->ground chord over a stair hill must gain a hill point.

    The extra flat collinear waypoints are removable; the refinement spends one slot on the hill
    peak while keeping every chord passable and within the terrain-cut tolerance.
    """
    prm, h = _stair_hill_prm()
    gp = GlobalPath(v2_cfg(noise_max_m=0.0, inject_blocking_event=False), env_id=0, prm=prm)
    # 14 collinear ground waypoints before the hill + one ground point on the far side: the
    # last segment is a 101-cell LOS chord over the full stair/platform/stair hill.
    flat = [(float(x), 80.0, 0.0) for x in range(15, 29)]
    base = np.array(flat + [(130.0, 80.0, 0.0)], dtype=np.float64)
    assert len(base) == 15
    before_excess, _, _ = gp._segment_worst_cut(base[-2], base[-1])
    assert before_excess * V_SCALE > 0.5, "the constructed chord must cut the hill"
    refined = gp._refine_terrain_waypoints(base)
    assert refined.shape == base.shape
    # Endpoints kept, hill peak inserted (z at least the top platform minus one step).
    assert refined[0, :2] == pytest.approx(base[0, :2])
    assert refined[-1, :2] == pytest.approx(base[-1, :2])
    assert refined[:, 2].max() >= 300.0
    in_hill = (refined[:, 0] >= 30) & (refined[:, 0] <= 120)
    assert bool(in_hill.any()), "no waypoint landed on the hill"
    # Every chord stays passable and within 0.10 m of the terrain profile.
    for i in range(len(refined) - 1):
        assert prm.segment_passable(refined[i], refined[i + 1], gp._plan_padding_m)
        excess, _, _ = gp._segment_worst_cut(refined[i], refined[i + 1])
        assert excess * V_SCALE <= 0.10 + 1e-6


# ---------------------------------------------------------------------------
# Stage A4: goal dwell semantics
# ---------------------------------------------------------------------------


class FakeGoalCommand:
    def __init__(self, required_steps: int = 8):
        self.steps_at_goal = torch.zeros(1)
        self.time_at_goal = torch.zeros(1)
        self.required_steps_at_goal = required_steps
        self.goal_dwell_completed = torch.zeros(1, dtype=torch.bool)
        self.goal_reached_buffer = SimpleNamespace(add=lambda *a, **k: None)
        self.command_body = torch.tensor([[0.0, 0.0, 0.0, 0.0]])

    def _get_unscaled_command(self):
        return self.command_body


def dwell_env(distance: float, goal: FakeGoalCommand):
    return SimpleNamespace(
        scene={"robot": object()},
        command_manager=SimpleNamespace(_terms={"robot_goal": goal}, get_term=lambda name: goal),
        step_dt=0.2,
        max_episode_length=450,
        episode_length_buf=torch.zeros(1, dtype=torch.long),
    )


def set_distance(goal: FakeGoalCommand, distance: float):
    goal.command_body = torch.tensor([[distance, 0.0, 0.0, 0.0]])


def test_dwell_requires_consecutive_steps():
    """A4.1-3 - leaving the radius resets the counter; only 8 consecutive steps terminate."""
    from isaaclab_nav_task.navigation.mdp.terminations import at_goal_navigation

    goal = FakeGoalCommand()
    set_distance(goal, 0.4)
    env = dwell_env(0.4, goal)

    for _ in range(5):
        assert not bool(at_goal_navigation(env, reset_on_exit=True).item())
    assert int(goal.steps_at_goal.item()) == 5

    set_distance(goal, 3.0)  # leave the radius
    assert not bool(at_goal_navigation(env, reset_on_exit=True).item())
    assert int(goal.steps_at_goal.item()) == 0, "counter must reset on exit"

    set_distance(goal, 0.4)
    fired = [bool(at_goal_navigation(env, reset_on_exit=True).item()) for _ in range(8)]
    assert fired == [False] * 7 + [True], "termination must happen exactly on the 8th consecutive step"


def test_v13_dwell_potential_pays_partial_credit_and_never_repays():
    """v1.3 - the dwell pays 25/8 per new step (bounded by 25), and leaving the radius cannot reset it.

    The all-or-nothing pulse made "try to finish" a bet whose break-even success probability was
    0.53; partial credit makes trying worth at least the credit whatever that probability is.
    """
    from isaaclab_nav_task.navigation.mdp.rewards import goal_dwell_progress
    from isaaclab_nav_task.navigation.mdp.terminations import at_goal_navigation

    goal = FakeGoalCommand()
    set_distance(goal, 0.4)
    env = dwell_env(0.4, goal)
    env.episode_length_buf = torch.tensor([10], dtype=torch.long)  # mid-episode, not the anchor step

    paid = []
    for _ in range(8):
        at_goal_navigation(env, reset_on_exit=True)
        paid.append(float(goal_dwell_progress(env)) * 0.2)  # the reward manager multiplies by dt

    assert paid == pytest.approx([3.125] * 8), paid
    assert sum(paid) == pytest.approx(25.0), "the episode total must still be the configured 25"

    # Leaving the radius zeroes the counter but not the high-water mark: no second payout.
    set_distance(goal, 3.0)
    at_goal_navigation(env, reset_on_exit=True)
    assert float(goal_dwell_progress(env)) == pytest.approx(0.0)
    set_distance(goal, 0.4)
    for _ in range(8):
        at_goal_navigation(env, reset_on_exit=True)
        assert float(goal_dwell_progress(env)) == pytest.approx(0.0), (
            "re-entering the radius must not pay again"
        )

    # A new episode starts the mark over.
    env.episode_length_buf = torch.tensor([1], dtype=torch.long)
    goal.steps_at_goal = torch.tensor([1.0])
    assert float(goal_dwell_progress(env)) * 0.2 == pytest.approx(3.125)


def test_v18_dwell_credit_price_follows_the_bar():
    """v1.8 rev 4 - the dwell price is `bonus / required_steps`, so a lower bar pays more per step."""
    from isaaclab_nav_task.navigation.mdp.rewards import goal_dwell_progress

    for bar in (3, 4, 5, 8):
        g = FakeGoalCommand(required_steps=bar)
        set_distance(g, 0.4)
        e = dwell_env(0.4, g)
        e.episode_length_buf = torch.tensor([10], dtype=torch.long)  # mid-episode, not the anchor step
        paid = []
        for k in range(bar):
            g.steps_at_goal = torch.tensor([float(k + 1)])
            paid.append(float(goal_dwell_progress(e)) * 0.2)
        assert paid == pytest.approx([25.0 / bar] * bar), (bar, paid)
        assert sum(paid) == pytest.approx(25.0), "the episode total is the configured 25 at every bar"


# ---------------------------------------------------------------------------
# Stage D4: reward economics
# ---------------------------------------------------------------------------


def test_reward_economics_moving_beats_standing():
    """D4 - completing the path must be worth far more than timing out, and the path must pay more
    than the direct-to-goal term (it paid 22x less before this redesign)."""
    from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import B2WRewardsCfg

    cfg = B2WRewardsCfg()
    dt = 0.2
    weights = {name: term.weight for name, term in cfg.__dict__.items() if hasattr(term, "weight")}

    # The weight is pre-divided by dt: every term is multiplied by dt again, so -250 pays -50.
    standing = weights["time_out_penalty"] * dt  # timeout on the horizon, nothing else happens
    path_reward = weights["progress_along_path"] * 25.0  # per_metre=True: weight * metres
    direct_reward = weights["progress"] * 20.0
    completing = path_reward + cfg.goal_dwell_progress.params["bonus"] + weights["reach_goal"] * dt * 8 + direct_reward

    assert standing == pytest.approx(-50.0), "a horizon timeout must cost the configured -50, not -10"
    assert completing > 50.0, completing
    assert path_reward > 5.0 * direct_reward, "the path term must dominate the direct-goal term"


def test_v13_crash_costs_the_same_as_a_timeout():
    """v1.3 - no exit is cheaper than another, so "give up and crash" stops being an arbitrage.

    `mdp.is_terminated` reads `termination_manager.terminated`, which only holds the `time_out=False`
    terms, so `episode_termination` is the crash/flip price. At -10 against a -50 timeout, "walk the
    path then crash" (+9.7/episode) beat "attempt the dwell" (-11.2) whenever p < 0.53, and v1p2's
    crash rate rose with the success rate falling.
    """
    from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import B2WRewardsCfg

    cfg = B2WRewardsCfg()
    dt = 0.2
    crash = cfg.episode_termination.weight * dt
    timeout = cfg.time_out_penalty.weight * dt
    assert crash == pytest.approx(-50.0), f"a crash must cost -50, got {crash}"
    assert crash == pytest.approx(timeout), "the two exit prices must be identical"


# ---------------------------------------------------------------------------
# Stage E4: the training forward pass and the JIT export must agree
# ---------------------------------------------------------------------------

def test_jit_export_matches_training_forward():
    """E4 - exporting with 30 path waypoints must not silently re-slice the observation.

    The exporter derives `path_length`/`num_waypoints` from the module, so a mismatch can only come
    from the config (60 vs 120) or from the observation layout - exactly what this pins down.
    """
    import os
    import tempfile

    from rsl_rl.modules import ActorCriticSRU

    actor_obs_dim, critic_obs_dim = 2697, 5834  # the B2W v2 dimensions (see the report)
    actor_critic = ActorCriticSRU(
        actor_obs_dim,
        critic_obs_dim,
        3,
        actor_hidden_dims=[64, 32],
        critic_hidden_dims=[64, 32],
        activation="elu",
        rnn_hidden_size=64,
        rnn_type="lstm_sru",
        rnn_num_layers=1,
        dropout=0.0,
        num_cameras=1,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
        path_length=120,
        init_noise_std=1.0,
    )
    actor_critic.eval()
    assert actor_critic.num_waypoints == 30
    assert actor_critic.actor_proprioceptive_input_dim == 17
    assert actor_critic.critic_proprioceptive_input_dim == 17

    # The JIT exporter owns a fixed batch-1 hidden state (it targets single-robot deployment), so the
    # comparison runs one observation at a time - that is a property of the exporter, not of the path
    # observation being checked here.
    obs = torch.randn(1, actor_obs_dim)
    with torch.no_grad():
        reference = actor_critic.act_inference(obs)
        with tempfile.TemporaryDirectory() as tmp:
            actor_critic.export_jit(path=tmp, filename="policy.pt")
            exported = torch.jit.load(os.path.join(tmp, "policy.pt"))
            exported_out = exported(obs)

    torch.testing.assert_close(exported_out, reference, atol=1e-5, rtol=1e-4)


def test_goal_noise_suppression_near_the_goal():
    """2026-12-10 - the action std is scaled down inside the goal radius, and only there.

    The dwell needs 3 consecutive steps below 0.25 m/s while the training noise is ~0.55 m/s per
    step; suppressing the exploration noise near the goal lets the stop be learned. The scale must
    be a deterministic function of the observation so the PPO update rebuilds the same distribution
    (and the log-prob ratio stays consistent), and deterministic inference is untouched.
    """
    import math

    from rsl_rl.modules.actor_critic_sru import ActorCriticSRU, goal_noise_scale_from_log_distance

    logd = torch.log1p(torch.tensor([0.5, 1.0, 2.0]))
    scale = goal_noise_scale_from_log_distance(logd, radius=0.8, ramp=1.5, min_scale=0.05)
    assert float(scale[0]) == pytest.approx(0.05)
    assert float(scale[2]) == pytest.approx(1.0)
    assert 0.05 < float(scale[1]) < 1.0

    actor_critic = ActorCriticSRU(
        2697, 5834, 3,
        actor_hidden_dims=[64, 32], critic_hidden_dims=[64, 32], activation="elu",
        rnn_hidden_size=64, rnn_type="lstm_sru", rnn_num_layers=1, dropout=0.0,
        num_cameras=1, image_input_dims=(64, 5, 8), height_input_dims=(64, 7, 7),
        path_length=120, init_noise_std=1.0,
    )
    # Isolate the std scaling from the full actor MLP: replace the output head with a linear map
    # of the documented `mlp_input_dim_actor` width.
    actor_critic.actor = torch.nn.Linear(actor_critic.mlp_input_dim_actor, 3)
    feats = torch.randn(2, actor_critic.mlp_input_dim_actor)
    actor_critic.update_distribution(feats)
    base_std = actor_critic.action_std.detach().clone()
    actor_critic.update_distribution(feats, noise_scale=torch.tensor([0.05, 1.0]))
    std = actor_critic.action_std.detach()
    torch.testing.assert_close(std[0], base_std[0] * 0.05)
    torch.testing.assert_close(std[1], base_std[1])

    actor_critic.goal_noise_radius = 0.8
    actor_critic.goal_noise_ramp = 1.5
    actor_critic.goal_noise_min = 0.05
    obs = torch.randn(1, 2697)
    obs[0, actor_critic.actor_proprioceptive_input_dim - 1] = math.log1p(0.5)
    assert float(actor_critic._goal_noise_scale(obs)[0]) == pytest.approx(0.05)


def test_goal_noise_is_off_by_default(monkeypatch):
    """v1.8-rev20 - the goal-zone suppression is opt-in, i.e. the r3 training recipe.

    The 500-iter A/B behind rev17 started from r3, where the stop was already learned. A
    from-scratch run with the suppression on settled at ~0.21 m/s against the 0.25 m/s dwell gate
    and timed out at the goal in deterministic eval (2026-12-11). `GO2W_GOAL_NOISE_RADIUS=0.8`
    restores the opt-in behaviour for resume experiments.
    """
    from rsl_rl.modules.actor_critic_sru import ActorCriticSRU

    kwargs = dict(
        actor_hidden_dims=[64, 32], critic_hidden_dims=[64, 32], activation="elu",
        rnn_hidden_size=64, rnn_type="lstm_sru", rnn_num_layers=1, dropout=0.0,
        num_cameras=1, image_input_dims=(64, 5, 8), height_input_dims=(64, 7, 7),
        path_length=120, init_noise_std=1.0,
    )
    for var in ("GO2W_GOAL_NOISE_RADIUS", "GO2W_GOAL_NOISE_RAMP", "GO2W_GOAL_NOISE_MIN"):
        monkeypatch.delenv(var, raising=False)
    ac = ActorCriticSRU(2697, 5834, 3, **kwargs)
    assert ac.goal_noise_radius == 0.0

    monkeypatch.setenv("GO2W_GOAL_NOISE_RADIUS", "0.8")
    ac_on = ActorCriticSRU(2697, 5834, 3, **kwargs)
    assert ac_on.goal_noise_radius == pytest.approx(0.8)
    assert ac_on.goal_noise_ramp == pytest.approx(1.5)
    assert ac_on.goal_noise_min == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# The shared path-aware v2 layer: both robots must get exactly the same setup
# ---------------------------------------------------------------------------


def _obs_term_names(group):
    return [name for name in group.__dict__ if name not in (
        "enable_corruption", "concatenate_terms", "history_length",
        "flatten_history_dim", "concatenate_dim",
    )]


def test_b2w_and_go2w_get_identical_v2_layers():
    """Both tasks go through `apply_path_aware_v2`; assert the resulting layers are identical.

    This is the guard against the failure mode this module exists for: a change applied to one
    robot's config file and forgotten in the other's.
    """
    from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import B2WNavigationEnvCfg
    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV2,
        Go2WNavigationEnvCfg_PathAwareV2_PLAY,
    )

    b2w = B2WNavigationEnvCfg()
    go2w = Go2WNavigationEnvCfg_PathAwareV2()

    for cfg in (b2w, go2w):
        path_cfg = cfg.commands.robot_goal.path_cfg
        assert path_cfg.path_pipeline == "v2"
        assert path_cfg.category_weights == [0.70, 0.30, 0.00, 0.00]
        assert path_cfg.seg_padding_m == pytest.approx(0.31)
        # 2026-12-18: tighten the normal-segment payment gate; the world-path detour gate stays 0.8.
        assert path_cfg.gate_normal_m == pytest.approx(0.5)
        assert path_cfg.gate_world_path_m == pytest.approx(0.8)
        assert cfg.episode_length_s == pytest.approx(90.0)
        assert cfg.terminations.time_out.params["strict_success"] is True
        assert cfg.terminations.early_termination.params["reset_on_exit"] is True
        # v1.5-F: a share of episodes is routed to a focus goal region (stair platform).
        from isaaclab_nav_task.navigation.config import path_aware

        assert cfg.commands.robot_goal.focus_goal_prob == pytest.approx(path_aware.FOCUS_GOAL_PROB)
        # All difficulty rows available from the start (the curriculum manager has no terrain-level
        # term wired), so a run is not silently pinned to the easiest row.
        assert cfg.scene.terrain.terrain_generator.curriculum is False
        assert cfg.scene.terrain.max_init_terrain_level == 10

        # Observation layout: no `distance_to_path` (removed 2026-12-07); target_path_local
        # extends the path block (right after target_path). 2026-12-18: `target_position` is also
        # removed from the policy group (actor follows the path), kept on the critic.
        for group in (cfg.observations.policy, cfg.observations.critic):
            names = _obs_term_names(group)
            assert "distance_to_path" not in names
            assert names.index("target_path_local") == names.index("target_path") + 1
        assert "target_position" not in _obs_term_names(cfg.observations.policy)
        assert "target_position" in _obs_term_names(cfg.observations.critic)

        # The path-aware reward set, not each robot's legacy one.
        weights = {n: t.weight for n, t in cfg.rewards.__dict__.items() if hasattr(t, "weight")}
        assert weights["progress_along_path"] == pytest.approx(1.2)
        assert weights["progress"] == pytest.approx(0.15)
        assert weights["goal_dwell_progress"] == pytest.approx(1.0)
        assert weights["path_deviation_penalty"] == pytest.approx(-0.15)
        # -250, not -50: the reward manager multiplies every term by dt (0.2), so -250 * 0.2 = -50.
        assert weights["time_out_penalty"] == pytest.approx(-250.0)
        assert weights["time_out_penalty"] * 0.2 == pytest.approx(-50.0)
        assert weights["heading_progress_to_path"] == pytest.approx(1.0)
        assert weights["velocity_at_goal"] == pytest.approx(-1.0)  # v1.4: was -0.2, too weak

        # `joint_acc_l2_joint` is inherited from the shared base `RewardsCfg`, whose regexes are the
        # AoW-D ones; every task that adopts the path-aware reward set must re-point them, otherwise
        # env construction dies with "Not all regular expressions are matched".
        joint_names = cfg.rewards.joint_acc_l2_joint.params["asset_cfg"].joint_names
        assert ".*HAA" not in joint_names and ".*WHEEL" not in joint_names
        assert ".*hip_joint" in joint_names and ".*foot_joint" in joint_names

    # Playback keeps the 60 s protocol on both robots.
    from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import B2WNavigationEnvCfg_PLAY

    assert B2WNavigationEnvCfg_PLAY().episode_length_s == pytest.approx(60.0)
    assert Go2WNavigationEnvCfg_PathAwareV2_PLAY().episode_length_s == pytest.approx(60.0)

    # Playback runs the same terrain grid as the clean evaluation (the eval inherits its grid from
    # the Play config now). 2x2 = 4 tiles is fewer than the number of sub-terrains, so a playback
    # session could contain no stairs tile at all - the worst terrain was invisible in playback.
    from isaaclab_nav_task.navigation.config.path_aware import EVAL_TERRAIN_COLS, EVAL_TERRAIN_ROWS

    gen = B2WNavigationEnvCfg_PLAY().scene.terrain.terrain_generator
    assert (gen.num_rows, gen.num_cols) == (EVAL_TERRAIN_ROWS, EVAL_TERRAIN_COLS)
    assert gen.num_rows * gen.num_cols >= 40
    for name, sub in gen.sub_terrains.items():
        # Every sub-terrain gets at least ~5 tiles in the 48-tile playback grid. The v1.6 mix has
        # five sub-terrains (maze .30 / non_maze .20 / stairs .25 / pits .15 / doors .10), so the
        # old ">= 9 tiles" rule (written for four sub-terrains) no longer holds for pits and doors.
        assert gen.num_rows * gen.num_cols * sub.proportion >= 4.5, name
    # The training scene keeps its own (larger) grid - only playback/eval share this one.
    assert b2w.scene.terrain.terrain_generator.num_rows * b2w.scene.terrain.terrain_generator.num_cols > 48


def test_go2w_v2_runners_match_the_b2w_schedule():
    from isaaclab_nav_task.navigation.config.b2w.agents.rsl_rl_cfg import (
        B2WNavMDPORunnerCfg,
        B2WNavPPORunnerCfg,
    )
    from isaaclab_nav_task.navigation.config.go2w.agents.rsl_rl_cfg import (
        Go2WNavMDPORunnerPathAwareV2Cfg,
        Go2WNavPPORunnerPathAwareV2Cfg,
    )

    b2w_mdpo, go2w_mdpo = B2WNavMDPORunnerCfg(), Go2WNavMDPORunnerPathAwareV2Cfg()
    assert go2w_mdpo.policy.path_length == 80 == b2w_mdpo.policy.path_length
    # v1.6: the near/far image attention and path dropout are B2W-only; Go2W keeps the shared
    # 2 m / 5 point observation layout but the single-query module and full path.
    assert b2w_mdpo.policy.near_far_attention is True
    assert b2w_mdpo.policy.local_path_points == 5
    assert b2w_mdpo.algorithm.path_dropout_prob == pytest.approx(0.2)
    assert go2w_mdpo.policy.near_far_attention is False
    assert go2w_mdpo.policy.local_path_points == 0
    assert go2w_mdpo.algorithm.path_dropout_prob == 0.0
    for field in (
        "schedule", "min_learning_rate", "entropy_schedule", "min_entropy_coef",
        "entropy_hold_iters", "entropy_decay_span", "log_std_schedule",
        "log_std_anneal_mid", "log_std_anneal_end",
        "log_std_max_mid", "log_std_max_final",
    ):
        assert getattr(go2w_mdpo.algorithm, field) == getattr(b2w_mdpo.algorithm, field), field
    # v1.6 sigma fix is B2W-only: B2W holds the ceiling at -0.4 from 300; Go2W keeps the pre-v1.6
    # +0.1 / 600 schedule so its path-aware runs stay comparable with earlier Go2W results.
    assert b2w_mdpo.algorithm.log_std_anneal_start == 300
    assert b2w_mdpo.algorithm.log_std_max_initial == pytest.approx(-0.4)
    assert go2w_mdpo.algorithm.log_std_anneal_start == 600
    assert go2w_mdpo.algorithm.log_std_max_initial == pytest.approx(0.1)
    # v1.6 4000→6000 resume tail: B2W lowers the ceiling to ln(0.25) by 5500; Go2W leaves it off.
    assert b2w_mdpo.algorithm.log_std_tail_start == 4000
    assert b2w_mdpo.algorithm.log_std_tail_end == 5500
    assert b2w_mdpo.algorithm.log_std_tail_max == pytest.approx(-1.3862943611198906)
    assert go2w_mdpo.algorithm.log_std_tail_start == 0
    assert go2w_mdpo.algorithm.log_std_tail_end == 0
    assert go2w_mdpo.algorithm.log_std_tail_max == 0.0
    assert go2w_mdpo.algorithm.schedule != "adaptive", "MDPO has no adaptive schedule"

    b2w_ppo, go2w_ppo = B2WNavPPORunnerCfg(), Go2WNavPPORunnerPathAwareV2Cfg()
    assert go2w_ppo.policy.path_length == 80 == b2w_ppo.policy.path_length
    assert go2w_ppo.policy.log_std_max == pytest.approx(b2w_ppo.policy.log_std_max)


def test_go2w_v1p6_runner_matches_b2w_exactly():
    """The v1.6 Go2W run uses the B2W training recipe unchanged, except path dropout is off."""
    from isaaclab_nav_task.navigation.config.b2w.agents.rsl_rl_cfg import B2WNavMDPORunnerCfg
    from isaaclab_nav_task.navigation.config.go2w.agents.rsl_rl_cfg import (
        Go2WNavMDPORunnerPathAwareV1p6Cfg,
    )

    b2w, v16 = B2WNavMDPORunnerCfg(), Go2WNavMDPORunnerPathAwareV1p6Cfg()
    assert v16.seed == b2w.seed == 60
    assert v16.max_iterations == 6000

    # 2026-12-15: Go2W v1.6 turns path dropout off. Under local-only the actor's whole path
    # block is the six local points, so a dropped episode sees a fake straight-ahead route for
    # its entire duration while reward still pays the hidden true path — the policy learned
    # "no path -> stand still" and the dropped episodes produced a ~0.17-0.19 time_out floor.
    # B2W keeps the v1.6 recipe (0.2).
    assert b2w.algorithm.path_dropout_prob == pytest.approx(0.2)
    assert v16.algorithm.path_dropout_prob == 0.0

    for field in (
        "path_length", "near_far_attention", "local_path_points", "local_path_horizon_m",
        "log_std_min", "log_std_max", "num_cameras", "image_input_dims", "height_input_dims",
        "dropout", "rnn_hidden_size", "rnn_type",
    ):
        assert getattr(v16.policy, field) == getattr(b2w.policy, field), field

    for field in (
        "log_std_schedule", "log_std_anneal_start", "log_std_anneal_mid",
        "log_std_anneal_end", "log_std_max_initial", "log_std_max_mid", "log_std_max_final",
        "log_std_tail_start", "log_std_tail_end", "log_std_tail_max", "entropy_coef",
        "entropy_schedule", "min_entropy_coef", "entropy_hold_iters", "entropy_decay_span",
        "learning_rate", "min_learning_rate", "schedule", "gamma", "lam", "desired_kl",
        "max_grad_norm", "clip_param", "value_clip_param", "num_learning_epochs",
        "num_mini_batches", "value_loss_coef",
    ):
        assert getattr(v16.algorithm, field) == getattr(b2w.algorithm, field), field


def test_realsense_deploy_camera_matches_sru_local():
    """The v1.6 Go2W task uses the RealSense D435 range and the measured deployment geometry."""
    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        GO2W_V1P6_CAMERA_CX,
        GO2W_V1P6_CAMERA_CY,
        GO2W_V1P6_CAMERA_FX,
        GO2W_V1P6_CAMERA_FY,
        GO2W_V1P6_CAMERA_POS,
        GO2W_V1P6_CAMERA_ROT,
        Go2WNavigationEnvCfg_PathAwareV1p6,
    )
    from isaaclab_nav_task.navigation.mdp.depth_utils.camera_config import get_camera_config

    camera = get_camera_config("realsense_d435_deploy")
    assert camera.min_depth == pytest.approx(0.15)  # sru_local.launch.py min_depth
    assert camera.max_depth == pytest.approx(10.0)  # sru_local.launch.py max_depth
    assert tuple(camera.resolution) == (64, 40)

    # Measured in ~/nav_logs/session_20261203_103342_stairs_down and derived in
    # sru-pathaware-deploy/analysis/stairs_20261203_run2/report.md (evidence 4):
    # 0.498 m above ground (z = 0.098 over the 0.40 m base), 16 deg down, +3.5 deg roll,
    # 848x480 K resized to 64x40.
    assert GO2W_V1P6_CAMERA_POS == (0.285, 0.0, 0.098)
    assert GO2W_V1P6_CAMERA_ROT == pytest.approx(
        (0.9898061986, 0.0302413145, 0.1391081894, -0.0042501396)
    )
    assert GO2W_V1P6_CAMERA_FX == pytest.approx(32.25380951503538)
    assert GO2W_V1P6_CAMERA_FY == pytest.approx(35.61358133951823)
    assert GO2W_V1P6_CAMERA_CX == pytest.approx(31.826275519604952)
    assert GO2W_V1P6_CAMERA_CY == pytest.approx(20.370235443115234)
    # `@configclass` turns the field into a dataclass default (sometimes via a factory), so read it
    # without instantiating the environment (instantiating would initialise the CUDA depth encoder).
    import dataclasses

    field = Go2WNavigationEnvCfg_PathAwareV1p6.__dataclass_fields__["camera_noise_config"]
    default = field.default
    if default is dataclasses.MISSING:
        default = field.default_factory()
    assert default == "realsense_d435_deploy"

    # v1.6 unification: the env must inherit B2W's terrain, rewards, events and horizon, not
    # Go2W's Phase4 stack.
    from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import B2WNavigationEnvCfg

    assert B2WNavigationEnvCfg in Go2WNavigationEnvCfg_PathAwareV1p6.__mro__
    assert "Go2WNavigationEnvCfg_PathAwareV2" not in {
        c.__name__ for c in Go2WNavigationEnvCfg_PathAwareV1p6.__mro__
    }


def test_go2w_v1p6_task_is_registered():
    """The launcher uses this id; make sure the registration points at the new configs."""
    import gymnasium as gym

    from isaaclab_nav_task.navigation.config import go2w  # noqa: F401  (registers the tasks)

    spec = gym.spec("Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].__name__ == "Go2WNavMDPORunnerPathAwareV1p6Cfg"
    play = gym.spec("Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0")
    assert play.kwargs["env_cfg_entry_point"].__name__ == "Go2WNavigationEnvCfg_PathAwareV1p6_PLAY"

    # Viewing helper used for GUI inspection: maze / long stairs / doors only.
    view = gym.spec("Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-View-v0")
    assert view.kwargs["env_cfg_entry_point"].__name__ == "Go2WNavigationEnvCfg_PathAwareV1p6_VIEW"


def test_go2w_v1p6_ppo_runner_is_registered_and_matches_v1p6_features(monkeypatch):
    """PPO is the preferred v1.6 runner (2026-12-18); it must keep the MDPO v1.6 env/obs flags."""
    for var in (
        "GO2W_NEAR_QUERY_POINTS",
        "GO2W_PATH_CONTEXT_GATE",
        "GO2W_NEAR_FAR_ATTENTION",
        "GO2W_SRULOCAL_FINETUNE",
        "GO2W_NOISE_STD_FLOOR",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GO2W_ACTOR_LOCAL_ONLY", "1")
    import gymnasium as gym

    from isaaclab_nav_task.navigation.config import go2w  # noqa: F401  (registers the tasks)
    from isaaclab_nav_task.navigation.config.go2w.agents.rsl_rl_cfg import (
        Go2WNavMDPORunnerPathAwareV1p6Cfg,
        Go2WNavPPORunnerPathAwareV1p6Cfg,
    )

    mdpo, ppo = Go2WNavMDPORunnerPathAwareV1p6Cfg(), Go2WNavPPORunnerPathAwareV1p6Cfg()
    assert ppo.algorithm.class_name == "PPO"
    assert mdpo.algorithm.class_name == "MDPO"
    # 2026-12-22: the 3e-4 / sigma-0.67-to-iter-300 recipe still suffered an early global
    # conservative collapse (iter ~140-200) and the recovered policy never regained blocker
    # detour (>0.10). The new PPO recipe lowers LR and the initial noise ceiling and anneals
    # earlier: LR 2.5e-4 -> 2.5e-5, log_std wall -0.6 @100 -> -0.7 @1800 -> -1.0 @3200,
    # tail -1.386 @4000-5500 and entropy annealing unchanged.
    assert ppo.algorithm.schedule == "cosine"
    assert ppo.algorithm.learning_rate == pytest.approx(2.5e-4)
    assert ppo.algorithm.min_learning_rate == pytest.approx(2.5e-5)
    assert ppo.algorithm.log_std_schedule == "cosine"
    assert ppo.algorithm.log_std_max_initial == pytest.approx(-0.6)
    assert ppo.algorithm.log_std_anneal_start == 100
    assert ppo.algorithm.log_std_anneal_mid == 1800
    assert ppo.algorithm.log_std_anneal_end == 3200
    assert ppo.algorithm.log_std_max_mid == pytest.approx(-0.7)
    assert ppo.algorithm.log_std_max_final == pytest.approx(-1.0)
    assert ppo.algorithm.log_std_tail_start == 4000
    assert ppo.algorithm.log_std_tail_end == 5500
    assert ppo.algorithm.log_std_tail_max == pytest.approx(-1.3862943611198906)
    assert ppo.algorithm.entropy_schedule == "cosine"
    assert ppo.algorithm.entropy_hold_iters == 400
    assert ppo.algorithm.entropy_decay_span == 2600
    assert ppo.algorithm.min_entropy_coef == pytest.approx(0.0)
    assert ppo.algorithm.value_clip_param == pytest.approx(5.0)
    assert ppo.algorithm.target_kl == pytest.approx(0.03)
    assert ppo.algorithm.path_dropout_prob == 0.0
    assert ppo.algorithm.gamma == pytest.approx(0.999)
    assert ppo.reward_shifting_value == 0.0
    assert ppo.policy.to_dict() == mdpo.policy.to_dict()

    for tid in (
        "Isaac-Nav-PPO-Go2W-PathAware-V1p6-v0",
        "Isaac-Nav-PPO-Go2W-PathAware-V1p6-Play-v0",
        "Isaac-Nav-PPO-Go2W-PathAware-V1p6-Play-View-v0",
    ):
        spec = gym.spec(tid)
        assert spec.kwargs["rsl_rl_cfg_entry_point"].__name__ == "Go2WNavPPORunnerPathAwareV1p6Cfg"
    assert (
        gym.spec("Isaac-Nav-PPO-Go2W-PathAware-V1p6-v0").kwargs["env_cfg_entry_point"].__name__
        == "Go2WNavigationEnvCfg_PathAwareV1p6"
    )
    assert (
        gym.spec("Isaac-Nav-PPO-Go2W-PathAware-V1p6-Play-v0").kwargs["env_cfg_entry_point"].__name__
        == "Go2WNavigationEnvCfg_PathAwareV1p6_PLAY"
    )


def test_ppo_iteration_schedules_match_mdpo_semantics():
    """PPO's cosine LR / entropy / log_std wall advance exactly like MDPO's (2026-12-21)."""
    from types import SimpleNamespace as NS

    import torch

    from rsl_rl.algorithms.ppo import PPO

    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1e-3)
    fake = NS(
        schedule="cosine",
        max_learning_rate=3e-4,
        min_learning_rate=3e-5,
        learning_rate=3e-4,
        optimizer=opt,
        entropy_schedule="cosine",
        initial_entropy_coef=0.001,
        min_entropy_coef=0.0,
        entropy_hold_iters=400,
        entropy_decay_span=2600,
        entropy_coef=0.001,
        log_std_schedule="cosine",
        log_std_anneal_start=300,
        log_std_anneal_mid=2200,
        log_std_anneal_end=3600,
        log_std_max_initial=-0.4,
        log_std_max_mid=-0.6,
        log_std_max_final=-1.0,
        log_std_tail_start=4000,
        log_std_tail_end=5500,
        log_std_tail_max=-1.3862943611198906,
        actor_critic=NS(log_std_max=-0.4),
    )

    PPO._update_learning_rate(fake, 0, 6000)
    assert fake.learning_rate == pytest.approx(3e-4)
    PPO._update_learning_rate(fake, 3000, 6000)
    assert fake.learning_rate == pytest.approx(1.65e-4)
    PPO._update_learning_rate(fake, 6000, 6000)
    assert fake.learning_rate == pytest.approx(3e-5)
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-5)

    PPO._update_log_std_bounds(fake, 0)
    assert fake.actor_critic.log_std_max == pytest.approx(-0.4)
    PPO._update_log_std_bounds(fake, 300)
    assert fake.actor_critic.log_std_max == pytest.approx(-0.4)
    PPO._update_log_std_bounds(fake, 2200)
    assert fake.actor_critic.log_std_max == pytest.approx(-0.6)
    PPO._update_log_std_bounds(fake, 3600)
    assert fake.actor_critic.log_std_max == pytest.approx(-1.0)
    PPO._update_log_std_bounds(fake, 4000)
    assert fake.actor_critic.log_std_max == pytest.approx(-1.0)
    PPO._update_log_std_bounds(fake, 5500)
    assert fake.actor_critic.log_std_max == pytest.approx(-1.3862943611198906)
    PPO._update_log_std_bounds(fake, 6000)
    assert fake.actor_critic.log_std_max == pytest.approx(-1.3862943611198906)

    PPO._update_entropy_coef(fake, 400, 6000)
    assert fake.entropy_coef == pytest.approx(0.001)
    PPO._update_entropy_coef(fake, 1700, 6000)
    assert fake.entropy_coef == pytest.approx(5e-4)
    PPO._update_entropy_coef(fake, 3000, 6000)
    assert fake.entropy_coef == pytest.approx(0.0)


def test_ppo_target_kl_early_stops_update_and_reports_kl():
    """PPO stops an update early when mini-batch approx KL exceeds target_kl and returns KL stats."""
    import torch

    from rsl_rl.algorithms.ppo import PPO

    class FakeAC(torch.nn.Module):
        def __init__(self, new_log_prob):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.is_recurrent = False
            self.log_std_max = -0.6
            self.new_log_prob = new_log_prob
            self.entropy = None
            self.action_mean = None
            self.action_std = None

        def act(self, obs, **kwargs):
            b = obs.shape[0]
            self.action_mean = torch.zeros(b, 3)
            self.action_std = torch.ones(b, 3) * 0.5
            self.entropy = torch.zeros(b)
            return self.action_mean

        def get_actions_log_prob(self, actions):
            return torch.full((actions.shape[0],), self.new_log_prob) + self.p.sum() * 0.0

        def evaluate(self, obs, **kwargs):
            return torch.zeros(obs.shape[0], 1) + self.p.sum() * 0.0

        def get_actor_parameters(self):
            return [self.p]

        def get_critic_parameters(self):
            return [self.p]

    class FakeStorage:
        def __init__(self, n_batches, old_log_prob):
            self.n_batches = n_batches
            self.old_log_prob = old_log_prob
            self.cleared = False

        def mini_batch_generator(self, num_mini_batches, num_learning_epochs):
            del num_mini_batches, num_learning_epochs
            for _ in range(self.n_batches):
                b = 2
                yield (
                    torch.zeros(b, 1), torch.zeros(b, 1), torch.zeros(b, 3), torch.zeros(b, 1),
                    torch.ones(b), torch.zeros(b, 1),
                    torch.full((b,), self.old_log_prob),
                    torch.zeros(b, 3), torch.ones(b, 3),
                    (None, None), None, None, None,
                )

        def clear(self):
            self.cleared = True

    # new/old log-prob difference = -old_log_prob = log(1.5) -> ratio 1.5
    ac = FakeAC(0.0)
    storage = FakeStorage(4, -math.log(1.5))
    alg = PPO(
        ac,
        num_learning_epochs=2,
        num_mini_batches=2,
        clip_param=0.2,
        value_clip_param=5.0,
        gamma=0.999,
        lam=0.95,
        value_loss_coef=0.02,
        entropy_coef=0.0,
        learning_rate=1e-4,
        max_grad_norm=1.0,
        schedule="fixed",
        desired_kl=0.01,
        target_kl=0.03,
        log_std_schedule="fixed",
        device="cpu",
    )
    alg.storage = storage
    value_loss, surrogate_loss, kl = alg.update(0, 10)
    assert alg.last_early_stopped is True
    assert alg.last_update_count == 1
    assert kl == pytest.approx(1.5 - 1.0 - math.log(1.5), rel=1e-4)
    assert alg.last_clip_fraction == pytest.approx(1.0)
    assert storage.cleared
    assert isinstance(value_loss, float) and isinstance(surrogate_loss, float)


def test_go2w_v1p6_ppo_finetune_preset_keeps_fixed_low_lr(monkeypatch):
    monkeypatch.setenv("GO2W_ACTOR_LOCAL_ONLY", "1")
    monkeypatch.setenv("GO2W_SRULOCAL_FINETUNE", "1")
    monkeypatch.delenv("GO2W_NEAR_FAR_ATTENTION", raising=False)
    from isaaclab_nav_task.navigation.config.go2w.agents.rsl_rl_cfg import (
        Go2WNavPPORunnerPathAwareV1p6Cfg,
    )

    cfg = Go2WNavPPORunnerPathAwareV1p6Cfg()
    assert cfg.algorithm.schedule == "fixed", "adaptive LR could raise a warm-started fine-tune LR"
    assert cfg.algorithm.log_std_schedule == "fixed", "the fine-tune keeps the fixed sigma 0.33 wall"
    assert cfg.algorithm.learning_rate == pytest.approx(2.0e-4)
    assert cfg.policy.near_far_attention is False
    assert cfg.policy.log_std_max == pytest.approx(math.log(0.33))


def test_go2w_v1p6_view_task_columns_and_descent():
    """The View task fixes the column -> terrain mapping and can start episodes on a platform."""
    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV1p6_VIEW,
    )

    cfg = Go2WNavigationEnvCfg_PathAwareV1p6_VIEW()
    gen = cfg.scene.terrain.terrain_generator
    assert list(gen.sub_terrains) == ["maze", "stairs", "doors"]
    # Without the curriculum the unified Go2W env draws a random sub-terrain per tile, so a
    # three-tile view can come up as two stairs and no door at all.
    assert gen.curriculum is True
    assert gen.num_rows == 1 and gen.num_cols == 3
    assert cfg.scene.num_envs == 3
    stairs = gen.sub_terrains["stairs"]
    assert stairs.stair_num_steps == 10
    # 2026-12-04: 0.15-0.20 m. Manual teleop with the rl_sar low-level climbs 0.15 and 0.20 m and
    # only struggles at 0.25 m (it was briefly capped at 0.18 m under DreamWaQ).
    assert stairs.stair_step_height_min == pytest.approx(0.15)
    assert stairs.stair_step_height_max == pytest.approx(0.20)
    assert gen.sub_terrains["doors"].doors is True
    assert cfg.commands.robot_goal.descent_goal_prob == pytest.approx(0.4)


def test_go2w_low_level_is_rlsar():
    """v1.7: the Go2W low-level is rl_sar's robot_lab policy, adapter and gains included.

    The cfg cannot be instantiated here (its `__post_init__` initialises the CUDA depth encoder), so
    the wiring is checked statically and the checkpoint is checked by actually running it.
    """
    import inspect
    import os

    from isaaclab_nav_task.navigation.assets import ISAACLAB_NAV_TASKS_ASSETS_DIR
    from isaaclab_nav_task.navigation.config.go2w import navigation_env_cfg as go2w_cfg

    # `@configclass` wraps `__post_init__` in a `_combined` closure, so inspect the class body.
    source = inspect.getsource(go2w_cfg.Go2WNavigationEnvCfg_Paper)
    assert "policy_go2w_rlsar.pt" in source
    assert "policy_go2w_dreamwaq_adapted.pt" not in source
    # rl_sar trains at Kp 20 / Kd 0.5 with the 0.5 / 0.8 / -1.5 stance at 0.38 m; 50 / 1.0 makes the
    # same weights brace instead of stepping (peak climb 0.234 m -> 0.128 m on identical stairs).
    assert "stiffness = 20.0" in source and "damping = 0.5" in source
    assert "(0.0, 0.0, 0.38)" in source
    assert '"F.*thigh_joint": 0.5' in source and '"R.*thigh_joint": 0.8' in source
    # v1.8: 1.5 m/s, not the 1.0 cap v1.7 introduced. The cap did not change the completion collapse
    # (identical at both scales) and it pushed the robot's stopping point out into the 0.5-0.8 m band:
    # "ever came within 0.5 m of the goal" is 0.650 at 1.5 against 0.170 at 1.0 on the same checkpoint.
    assert "policy_scaling = [_vx, 1.0, 1.0]" in source
    assert 'or 1.5)' in source

    path = os.path.join(
        ISAACLAB_NAV_TASKS_ASSETS_DIR, "Policies", "locomotion", "go2w", "policy_go2w_rlsar.pt"
    )
    policy = torch.jit.load(path, map_location="cpu")
    # The adapter, not the bare weights: rl_sar's per-joint action scale and its 57-dim actor.
    assert torch.allclose(
        policy.action_scale,
        torch.tensor([0.125, 0.25, 0.25] * 4 + [5.0] * 4),
    )
    first = dict(policy.named_parameters())["inner_policy.actor.0.weight"]
    assert tuple(first.shape) == (512, 57)  # 57-dim rl_sar observation, no base_lin_vel
    with torch.no_grad():
        out = policy(torch.zeros(2, 57))
    assert out.shape == (2, 16)
    assert torch.isfinite(out).all()


def test_position_sampler_descent_sides():
    """`sample_on_focus` spawns on the platform, `sample_outside_focus` puts the goal outside it."""
    import torch

    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import PositionSampler

    n = 20
    heights = torch.zeros(1, n, n)
    valid = torch.ones(1, n, n, dtype=torch.bool)
    platform = torch.zeros(1, n, n, dtype=torch.bool)
    platform[0, 10:, :] = True
    sampler = PositionSampler(
        heights=heights,
        valid_mask=valid,
        platform_mask=platform,
        terrain_size=n * 0.1,
        horizontal_scale=0.1,
        device=torch.device("cpu"),
        spawn_mask=torch.ones(1, n, n, dtype=torch.bool),
        focus_mask=platform.clone(),
    )
    idx = torch.zeros(8, dtype=torch.long)
    mask = torch.ones(8, dtype=torch.bool)
    spawn_x, _, _ = sampler.sample_on_focus(idx, mask)
    goal_x, _, _ = sampler.sample_outside_focus(idx, mask)
    # Cell i maps to x = (i + border_pixels) * 0.1 - n * 0.1 / 2; border_pixels = 1. The platform
    # starts at cell 10, so platform x >= 0.1 and the outside region is x <= 0.0.
    assert bool((spawn_x >= 0.1 - 1e-6).all())
    assert bool((goal_x <= 0.0 + 1e-6).all())


def test_door_crossing_scenarios_all_four_layouts():
    """v1.6-D: door episodes always cross, and cover straight / turn-before / turn-after / Z.

    Calls `RobotNavigationGoalCommand.sample_door_crossing` on a stub carrying only the state the
    method reads (door centres, device, cfg), so no simulator is needed.
    """
    import torch
    from types import SimpleNamespace

    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        RobotNavigationGoalCommand,
    )

    stub = SimpleNamespace(
        _door_centers=torch.tensor([[0.0, 0.0]]),
        device=torch.device("cpu"),
        cfg=SimpleNamespace(
            door_cross_axial_m=(3.0, 6.0),
            door_cross_lateral_m=(3.0, 6.0),
        ),
    )
    n = 4000
    gx, gy, gz, sx, sy, sz = RobotNavigationGoalCommand.sample_door_crossing(
        stub, torch.zeros(n, dtype=torch.long)
    )

    # Every episode crosses the wall plane (x = 0): opposite sides, on-axis distance 2 * axial.
    assert bool(((sx > 0) != (gx > 0)).all())
    assert bool(((sx - gx).abs() >= 6.0 - 1e-5).all())
    assert bool(((sx - gx).abs() <= 12.0 + 1e-5).all())
    # The door tile is flat: both endpoints sit on ground level.
    assert float(gz.abs().max()) == 0.0
    assert float(sz.abs().max()) == 0.0

    spawn_off = sy.abs() > 1e-6
    goal_off = gy.abs() > 1e-6
    straight = ~spawn_off & ~goal_off
    turn_before = spawn_off & ~goal_off
    turn_after = ~spawn_off & goal_off
    z_shape = spawn_off & goal_off
    # Uniform over the four layouts: each should be near 25% of 4000 draws.
    for name, sel in (
        ("straight", straight),
        ("turn-before", turn_before),
        ("turn-after", turn_after),
        ("Z", z_shape),
    ):
        share = float(sel.float().mean())
        assert 0.17 < share < 0.33, f"{name} share {share:.2f} outside the uniform band"
    # Off-axis offsets are within the configured lateral range, and the two sides both occur.
    for off in (sy[spawn_off], gy[goal_off]):
        assert bool((off.abs() >= 3.0 - 1e-5).all())
        assert bool((off.abs() <= 6.0 + 1e-5).all())
        assert bool((off > 0).any()) and bool((off < 0).any())
    # A Z puts the two endpoints on opposite sides of the door axis.
    assert bool((torch.sign(sy[z_shape]) != torch.sign(gy[z_shape])).all())
    # Both crossing directions occur (spawn on either side of the wall).
    assert bool((sx > 0).any()) and bool((sx < 0).any())


def test_v18_unplannable_episodes_are_resampled_and_capped(monkeypatch):
    """v1.8 - a reset whose A* cannot connect spawn->goal gets a new goal, keeping the spawn.

    Measured 2026-12-07 under difficulty 0.5-1.0: the generator seals parts of a tile's free space
    (stair platforms walled off, ground pockets between structures and the border, unbridged pit
    regions), and the position masks encode obstacle clearance, not connectivity - 6.3 % of stairs
    and 10.5 % of pits episodes were unplannable by construction. They received the straight
    fallback and paid no progress, i.e. they taught nothing. `_resample_command` must re-draw the
    goal for the failed envs only (never the spawn - an awkward but reachable spawn is a situation
    the policy should learn, not one to sample away), stop at `A_STAR_RESAMPLE_TRIES`, and report
    what is still left.

    This is the historical `grid_fallback` path; the default is now `prm_only`, which redraws both
    endpoints and is covered by `test_prm_only_astar_redraws_both_endpoints_and_never_keeps_failures`.
    """
    from types import SimpleNamespace

    import torch

    from isaaclab_nav_task.navigation.mdp.navigation import goal_commands as gc

    monkeypatch.setenv("GO2W_ASTAR_MODE", "grid_fallback")

    def make_command():
        cmd = gc.RobotNavigationGoalCommand.__new__(gc.RobotNavigationGoalCommand)
        # `num_envs` / `device` are read-only properties that proxy the env.
        cmd._env = SimpleNamespace(num_envs=5, device=torch.device("cpu"))
        cmd.metrics = {"a_star_unplannable_frac": torch.zeros(5)}
        cmd._initialize_position_sampling = lambda: None
        cmd._reset_tracking_state = lambda ids: None
        return cmd, []

    # Attempt 1 fails envs 1 and 3; attempt 2 re-draws only their goals, 3 succeeds, 1 fails again.
    cmd, calls = make_command()

    def sample_and_place(ids, resample_spawn=True):
        calls.append((ids.tolist(), resample_spawn))
        fail = {1, 3} if len(calls) == 1 else ({1} if len(calls) == 2 else set())
        return torch.tensor([i in fail for i in ids.tolist()], dtype=torch.bool)

    cmd._sample_and_place = sample_and_place
    cmd._resample_command(torch.arange(5))

    assert calls == [
        ([0, 1, 2, 3, 4], True),
        ([1, 3], False),
        ([1], False),
    ], f"attempts must re-draw only the failing envs, and only their goal, got {calls}"
    assert float(cmd.metrics["a_star_unplannable_frac"].sum()) == 0.0, (
        "a retry that succeeds must leave the episode plannable"
    )

    # An env that keeps failing is retried exactly `A_STAR_RESAMPLE_TRIES` times, then flagged.
    cmd, calls = make_command()
    cmd._sample_and_place = lambda ids, resample_spawn=True: (
        calls.append((ids.tolist(), resample_spawn)) or torch.ones(len(ids), dtype=torch.bool)
    )
    cmd._resample_command(torch.tensor([0, 2, 4]))

    assert len(calls) == gc.A_STAR_RESAMPLE_TRIES, "the retry budget must be bounded"
    assert cmd.metrics["a_star_unplannable_frac"].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0], (
        "only episodes that are still unplannable after the last try may be flagged"
    )


def test_prm_only_astar_redraws_both_endpoints_and_never_keeps_failures(monkeypatch):
    """PRM-only training must not admit an episode with a graph-disconnected endpoint pair.

    The historical retry keeps the spawn and only changes the goal, so a spawn in a sealed component
    remains unplannable forever. In PRM-only mode every attempt redraws both endpoints; exhaustion is
    a hard error so a straight fallback cannot quietly enter the rollout.
    """
    from isaaclab_nav_task.navigation.mdp.navigation import goal_commands as gc

    monkeypatch.setenv("GO2W_ASTAR_MODE", "prm_only")
    monkeypatch.setenv("GO2W_ASTAR_PRM_ONLY_RESAMPLE_TRIES", "4")

    def make_command():
        cmd = gc.RobotNavigationGoalCommand.__new__(gc.RobotNavigationGoalCommand)
        cmd._env = SimpleNamespace(num_envs=5, device=torch.device("cpu"))
        cmd.metrics = {
            "a_star_unplannable_frac": torch.zeros(5),
            "a_star_grid_fallback_frac": torch.zeros(5),
        }
        cmd._initialize_position_sampling = lambda: None
        cmd._reset_tracking_state = lambda ids: None
        return cmd, []

    # The first two paired draws fail for env 1/3; the third succeeds.
    cmd, calls = make_command()

    def sample_and_place(ids, resample_spawn=True):
        calls.append((ids.tolist(), resample_spawn))
        fail = {1, 3} if len(calls) < 3 else set()
        return torch.tensor([i in fail for i in ids.tolist()], dtype=torch.bool)

    cmd._sample_and_place = sample_and_place
    cmd._resample_command(torch.arange(5))
    assert calls == [
        ([0, 1, 2, 3, 4], True),
        ([1, 3], True),
        ([1, 3], True),
    ], f"PRM-only retries must redraw the full endpoint pair, got {calls}"
    assert float(cmd.metrics["a_star_unplannable_frac"].sum()) == 0.0

    # Persistent failure is not converted into a training episode.
    cmd, calls = make_command()
    cmd._sample_and_place = lambda ids, resample_spawn=True: (
        calls.append((ids.tolist(), resample_spawn)) or torch.ones(len(ids), dtype=torch.bool)
    )
    with pytest.raises(RuntimeError, match="PRM-only A\\* could not connect"):
        cmd._resample_command(torch.tensor([0, 2, 4]))
    assert len(calls) == 4
    assert all(resample_spawn for _, resample_spawn in calls)
    assert cmd.metrics["a_star_unplannable_frac"].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0]


def _stairs_tile_reachable(cfg) -> tuple[bool, bool]:
    """(has platforms, every platform cell is in the largest walkable component).

    Walkability mirrors the planner: ``~obstacle_mask`` (the pre-padding snapshot the PRM uses)
    plus the 0.25 m height-step limit. The sampling ``valid_mask`` is deliberately not used - the
    height-transition padding intentionally invalidates cells near the stair edges for spawn/goal
    placement while the planner may still drive there.
    """
    from collections import deque

    heights = cfg.height_field_visual[0].detach().cpu().numpy()
    obstacle = cfg.height_field_obstacle_mask[0].detach().cpu().numpy().astype(bool)
    platform = cfg.height_field_platform_mask[0].detach().cpu().numpy().astype(bool)
    walkable = ~obstacle
    rows, cols = heights.shape
    max_dh = 0.25 / cfg.vertical_scale
    comp = np.full((rows, cols), -1, dtype=np.int32)
    sizes: list[int] = []
    for x in range(rows):
        for y in range(cols):
            if not walkable[x, y] or comp[x, y] >= 0:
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
                        and walkable[nx, ny]
                        and comp[nx, ny] < 0
                        and abs(float(heights[nx, ny]) - float(heights[cx, cy])) <= max_dh
                    ):
                        comp[nx, ny] = cid
                        queue.append((nx, ny))
            sizes.append(n)
    plat_cells = platform.nonzero()
    if len(plat_cells[0]) == 0:
        return False, False
    if not sizes:
        return False, True
    main = int(np.argmax(sizes))
    return True, bool(np.all(comp[plat_cells] == main))


def _make_stairs_tile_cfg(seed: int):
    from isaaclab_nav_task.terrains.hf_terrains_maze_cfg import HfMazeTerrainCfg

    cfg = HfMazeTerrainCfg(
        size=(30.0, 30.0),
        horizontal_scale=0.1,
        vertical_scale=0.005,
        add_goal=True,
        add_noise_to_flat=False,
        randomize_wall=False,
        random_wall_ratio=0.0,
        open_probability=0.9,
        grid_size=(15, 15),
        cell_size=2.0,
        wall_height=1.5,
        stairs=True,
        stair_num_steps=10,
        stair_cell_pixels=30,
        stair_side_walls=True,
        stair_width_m=1.35,
        stair_step_height_min=0.15,
        stair_step_height_max=0.20,
        center_clear_half_cells=0,
    )
    cfg.rng = np.random.default_rng(seed)
    return cfg


def test_v18_stair_platforms_are_reachable_from_the_floor():
    """v1.8-rev13 - a staircase must open into the tile, not into the surrounding wall.

    The platform/stair block descends to its own boundary; the cells outside it are ordinary
    obstacle candidates. Without carving those exits the platform can be sealed (the "walk down
    the stairs into a wall" tiles), which is also why A* failures concentrated on stairs.
    """
    from isaaclab_nav_task.terrains.hf_terrains_maze import maze_terrain

    checked = 0
    for seed in range(8):
        cfg = _make_stairs_tile_cfg(seed)
        maze_terrain(1.0, cfg)
        has_platforms, reachable = _stairs_tile_reachable(cfg)
        if not has_platforms:
            continue
        checked += 1
        assert reachable, f"seed {seed}: a stair platform is not reachable from the tile floor"
    assert checked >= 3, f"only {checked} seeds generated a staircase; test is vacuous"


def test_stair_exit_opening_is_load_bearing(monkeypatch):
    """Without the exit carving at least one seed must produce a sealed platform."""
    import isaaclab_nav_task.terrains.hf_terrains_maze as hfm

    monkeypatch.setattr(hfm, "_open_stair_exits", lambda *args, **kwargs: set())
    monkeypatch.setattr(hfm, "_connect_stair_platforms", lambda *args, **kwargs: None)
    failures = 0
    checked = 0
    for seed in range(8):
        cfg = _make_stairs_tile_cfg(seed)
        hfm.maze_terrain(1.0, cfg)
        has_platforms, reachable = _stairs_tile_reachable(cfg)
        if has_platforms:
            checked += 1
            failures += 0 if reachable else 1
    assert checked >= 3
    assert failures > 0, "the old placement must be shown to seal at least one platform"


def test_long_stair_generator_matches_deployment_length():
    """v1.6 long stairs: 10 x 0.3 m tread (3 m run), 0.15-0.18 m steps, side walls."""
    from isaaclab_nav_task.terrains.hf_terrains_maze import StairGenerator

    gen = StairGenerator(
        wall_height=300,
        vertical_scale=0.005,
        num_steps=10,
        cell_pixels=30,
        step_height=0.18,
        side_walls=True,
        stair_width_m=1.35,
        horizontal_scale=0.1,
    )
    assert gen.num_steps == 10
    assert gen.cell_pixels == 30
    assert gen.step_res == 3  # 30 px / 10 steps = 0.3 m tread
    # 1.35 m requested; the 30 px cell leaves 8 px (0.8 m) walls on each side, 14 px (1.4 m) clear.
    assert gen.wall_thickness == 8
    assert gen.cell_pixels - 2 * gen.wall_thickness == 14
    assert gen.platform_height == int(round(10 * 0.18 / 0.005)) == 360  # 1.8 m
    heights, valid, platform, stairs = gen.generate(np.random.default_rng(0))
    assert heights.shape == (90, 90)  # 3 x 3 cells of 30 px
    assert float(heights.max()) == pytest.approx(360.0)
    assert platform.any()
    # Side walls: invalid cells with wall_top height on both sides of the stair cells.
    assert (~valid).any()
    assert float(heights[~valid].max()) == pytest.approx(float(gen.wall_top))
    assert gen.wall_top >= gen.platform_height
    # The contact termination's tread mask: walkable tread only, never the side walls.
    assert stairs.any()
    assert not (stairs & ~valid).any()

    # The historical default is unchanged for every other task.
    default = StairGenerator(wall_height=300, vertical_scale=0.005)
    assert default.num_steps == 5 and default.cell_pixels == 20
    assert default.platform_height == 200  # 1.0 m
    _, default_valid, _, default_stairs = default.generate(np.random.default_rng(0))
    assert default_valid.all()  # no side walls by default
    assert default_stairs.any() and not (default_stairs & ~default_valid).any()


def test_narrow_door_generator_is_11cm_wide():
    """v1.6 door tile: one wall with a 1.1 m opening and two PRM centerline nodes."""
    from isaaclab_nav_task.terrains.hf_terrains_maze import TerrainData, _add_doors

    cfg = SimpleNamespace(
        horizontal_scale=0.1,
        door_width_m=1.1,
        door_wall_thickness_m=0.2,
    )
    terrain = TerrainData.create(300, 300)
    pts = _add_doors(np.random.default_rng(0), terrain, cfg, wall_height=300, cell_pixels=20)
    assert pts.shape == (2, 4)

    wall_rows = terrain.heights[149:151, :]
    gap = (wall_rows == 0).all(axis=0)
    assert int(gap.sum()) == 11  # 1.1 m at 0.1 m/cell
    assert int((wall_rows == 300).sum()) == 2 * 300 - 2 * 11
    # Only the door gap is valid inside the wall rows.
    assert int(terrain.valid_mask[149:151, :].sum()) == 2 * 11

    # Centerline nodes: 0.5 m clear of each wall face (wall half-thickness 0.1 m + 0.5 m).
    assert pts[0, 0] == pytest.approx(144) and pts[1, 0] == pytest.approx(156)
    assert pts[0, 1] == pytest.approx(150) and pts[1, 1] == pytest.approx(150)


def test_door_tile_prm_connects_through_the_opening():
    """The PRM must have a graph path from one side of the door wall to the other."""
    from isaaclab_nav_task.navigation.mdp.navigation.prm import Prm, PrmConfig
    from isaaclab_nav_task.terrains.hf_terrains_maze import TerrainData, _add_doors

    cfg = SimpleNamespace(horizontal_scale=0.1, door_width_m=1.1, door_wall_thickness_m=0.2)
    terrain = TerrainData.create(300, 300)
    pts = _add_doors(np.random.default_rng(0), terrain, cfg, wall_height=300, cell_pixels=20)

    heights = torch.from_numpy(terrain.heights.copy()).unsqueeze(0)
    obstacle = torch.from_numpy((~terrain.valid_mask).copy()).unsqueeze(0)
    door_points = torch.from_numpy(pts).unsqueeze(0)
    gen = SimpleNamespace(horizontal_scale=0.1, vertical_scale=0.005, size=(30.0, 30.0))
    fake_env = SimpleNamespace(
        scene=SimpleNamespace(
            terrain=SimpleNamespace(
                _height_field_visual=heights,
                _height_field_obstacle_mask=obstacle,
                _height_field_door_points=door_points,
            )
        ),
        cfg=SimpleNamespace(
            scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=gen))
        ),
    )
    prm = Prm(PrmConfig(N=400, k=10, max_height_diff=50.0, padding=4), fake_env, 0, torch.zeros(3))

    left = [i for i in prm.free_nodes if prm.nodes[i, 0] < 145]
    right = [i for i in prm.free_nodes if prm.nodes[i, 0] > 155]
    assert left and right, "the door tile must have free nodes on both sides"

    # BFS on the roadmap; the wall blocks every non-door route. Start from the left door node,
    # which is the second-to-last appended node (the last is its right-side pair).
    import collections

    start = len(prm.nodes) - 2
    seen = {start}
    queue = collections.deque([start])
    while queue:
        i = queue.popleft()
        for j in prm.roadmap[i]:
            if j not in seen:
                seen.add(j)
                queue.append(j)
    assert (len(prm.nodes) - 1) in seen, "the two door-centerline nodes are not connected"
    assert any(j in seen for j in right), "door opening is not connected in the PRM graph"


def test_prm_init_reads_plan_and_unmapped_blocker_fields_from_patches():
    from isaaclab_nav_task.navigation.mdp.navigation.prm import Prm, PrmConfig

    plan = np.zeros((100, 100), dtype=np.int16)
    world = plan.copy()
    world[45:55, 10:20] = WALL
    unmapped = np.zeros_like(plan, dtype=bool)
    unmapped[45:55, 10:20] = True
    gen = SimpleNamespace(horizontal_scale=H_SCALE, vertical_scale=V_SCALE, size=(10.0, 10.0))
    fake_env = SimpleNamespace(
        scene=SimpleNamespace(
            terrain=SimpleNamespace(
                _height_field_visual=torch.from_numpy(world).unsqueeze(0),
                _height_field_plan=torch.from_numpy(plan).unsqueeze(0),
                _height_field_unmapped_blocker_mask=torch.from_numpy(unmapped).unsqueeze(0),
                _height_field_obstacle_mask=torch.zeros((1, 100, 100), dtype=torch.bool),
            )
        ),
        cfg=SimpleNamespace(
            scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=gen))
        ),
    )
    prm = Prm(PrmConfig(N=100, k=8, padding=0), fake_env, 0, torch.zeros(3))
    p1 = np.array([20.0, 15.0, 0.0])
    p2 = np.array([80.0, 15.0, 0.0])
    assert prm.segment_passable(p1, p2, 0.0)
    assert not prm.world_segment_passable(p1, p2, 0.0)
    assert prm.segment_has_unmapped_blocker(p1, p2)
    np.testing.assert_allclose(prm.segment_unmapped_blocker_center(p1, p2), [49.5, 15.0])



# ---------------------------------------------------------------------------
# v1.1 (P1): goal-hotel removal, heading potential, stair free mask, relax semantics
# ---------------------------------------------------------------------------


def test_v11_proximity_rewards_are_zeroed():
    """U1 - no reward may be paid for *occupying* the goal radius any more."""
    from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import B2WRewardsCfg

    cfg = B2WRewardsCfg()
    assert cfg.reach_goal.weight == 0.0
    assert cfg.reach_goal_xy_tight.weight == 0.0
    assert cfg.reach_goal_xy_soft.weight == 0.0
    # the dense brake gradient and the completion bonus are what is left near the goal
    assert cfg.velocity_at_goal.weight == pytest.approx(-1.0)  # v1.4: was -0.2, too weak
    assert cfg.goal_dwell_progress.weight == pytest.approx(1.0)
    assert cfg.goal_dwell_progress.params["bonus"] == pytest.approx(25.0)
    assert cfg.heading_progress_to_path.weight == pytest.approx(1.0)


class FakeRobot:
    def __init__(self, lin=(1.0, 0.0, 0.0), ang=(0.0, 0.0, 0.5)):
        self.data = SimpleNamespace(
            root_lin_vel_b=torch.tensor([list(lin)]),
            root_ang_vel_b=torch.tensor([list(ang)]),
            root_lin_vel_w=torch.tensor([[*lin]]),
        )


def test_v11_velocity_at_goal_penalty_only_inside_the_radius():
    from isaaclab_nav_task.navigation.mdp.rewards import velocity_at_goal_penalty

    goal = FakeGoalCommand()
    env = dwell_env(0.3, goal)
    env.scene = {"robot": FakeRobot(lin=(1.0, 0.0, 0.0), ang=(0.0, 0.0, 0.4))}

    set_distance(goal, 0.3)
    inside = float(velocity_at_goal_penalty(env))
    set_distance(goal, 2.0)
    outside = float(velocity_at_goal_penalty(env))

    assert inside == pytest.approx(1.0 + 0.5 * 0.4), "lin + 0.5*|wz| inside the radius"
    assert outside == 0.0


def test_v11_timeout_never_counts_as_success():
    """U2 - under the dwell rule a completion ends the episode first, so a timeout is a failure."""
    from isaaclab_nav_task.navigation.mdp.terminations import time_out_navigation

    added = []

    goal = FakeGoalCommand()
    goal.was_in_goal_at_timeout = torch.zeros(1)
    goal.goal_reached_buffer = SimpleNamespace(add=lambda value, ids: added.append(value.clone()))
    set_distance(goal, 0.3)  # inside the radius on the timeout step
    env = dwell_env(0.3, goal)
    env.episode_length_buf = torch.tensor([450])  # at the horizon
    env.max_episode_length = 450

    terminated = time_out_navigation(env, strict_success=True)
    assert bool(terminated.item())
    assert added and float(added[-1].sum()) == 0.0, "a timeout must never be credited as success"
    assert float(goal.was_in_goal_at_timeout.item()) == 1.0, "but it is still counted as a metric"


def test_v11_relax_always_includes_invalid_segments():
    """U3 - an invalid segment is infeasible by construction: leaving the path there must be free."""
    mp = MultiPath.__new__(MultiPath)
    # segments 3 and 4 invalid, and the whole neighbourhood 1..6 is a narrow doorway (pinch)
    seg_passable = torch.ones(1, 14, dtype=torch.bool)
    seg_passable[0, 3] = False
    seg_passable[0, 4] = False
    pinch = torch.zeros(1, 14, dtype=torch.bool)
    pinch[0, 1:7] = True

    relax = mp._compute_relax(seg_passable, pinch)
    assert bool(relax[0, 3]) and bool(relax[0, 4]), "invalid segments must be relaxed even inside a pinch"
    # the pinch neighbourhood of those segments is *not* relaxed: a doorway next to a blocked
    # segment must stay strict, otherwise the exemption spills onto the door frame
    assert not bool(relax[0, 2]) and not bool(relax[0, 5])
    assert not bool(relax[0, 0]), "segment 0 must not be relaxed (no wraparound)"

    # outside a pinch, the neighbours of an invalid segment are relaxed (two-sided dilation)
    pinch_free = torch.zeros(1, 14, dtype=torch.bool)
    relax2 = mp._compute_relax(seg_passable, pinch_free)
    assert bool(relax2[0, 2]) and bool(relax2[0, 5])


def make_prm_from_height_map(height_map: np.ndarray) -> Prm:
    """A `Prm` built by the real mask code (not the hand-set masks the other tests use)."""
    prm = Prm.__new__(Prm)
    prm.cfg = PrmConfig(fpr=0.0, fnr=0.0, padding=4, max_height_diff=50.0, N=10)
    prm.height_map = torch.from_numpy(height_map.astype(np.int16))
    prm.compute_free_mask()
    prm.compute_padding_mask()
    prm._height_np = prm.height_map.numpy()
    prm._free_np = prm.free_mask.numpy()
    prm._padding_np = prm.padding_mask.numpy()
    prm.h_scale = H_SCALE
    prm.v_scale = V_SCALE
    prm.size = (height_map.shape[0] * H_SCALE, height_map.shape[1] * H_SCALE)
    prm.terrain_origin = torch.zeros(3)
    prm.compute_clearance_map()
    return prm


def stair_height_map(n: int = 200, x0: int = 90, y0: int = 40, y1: int = 160) -> np.ndarray:
    """5 rises of 0.2 m (40 units) on 0.4 m treads, inside a corridor."""
    h = np.zeros((n, n), dtype=np.int16)
    h[:, :y0] = WALL
    h[:, y1:] = WALL
    for k in range(5):
        h[x0 + 4 * k : x0 + 4 * (k + 1), :] = 40 * (k + 1)
    h[x0 + 20 :, :] = 200
    return h


def test_v11_stairs_are_in_the_free_mask():
    """U4 - the staircase treads must be free, or the clearance map turns the whole flight into an
    obstacle and every path across it is flagged impassable (D3: 8.1/14 segments on stairs tiles)."""
    prm = make_prm_from_height_map(stair_height_map())
    tread = (90 + 8, 100)  # a middle tread, height 80 units
    assert prm._free_np[tread], "stair treads must be free"
    assert prm.clearance_at(tread) > 0.3, f"clearance on a tread was {prm.clearance_at(tread):.2f} m"

    a = np.array([60.0, 100.0, 0.0])
    b = np.array([140.0, 100.0, 0.0])
    assert prm.segment_passable(a, b, 0.31), "a chord across the staircase must be passable"


class FakePathGoal(FakeGoalCommand):
    """A goal command whose local path points in a controllable direction."""

    def __init__(self, direction=(1.0, 0.0)):
        super().__init__()
        self.direction = direction

    def get_path_local(self, horizon_m: float = 1.5):
        d = torch.tensor([[*self.direction, 0.0, 0.0]], dtype=torch.float32)
        return d.unsqueeze(1).repeat(1, 15, 1)

    def get_reward_path_local(self, horizon_m, num_points=None, include_start=True, raw_log_distance=False):
        del num_points, include_start, raw_log_distance
        return self.get_path_local(horizon_m)


def heading_env(distance: float = 5.0) -> tuple:
    from isaaclab_nav_task.navigation.mdp.rewards import heading_progress_to_path

    goal = FakePathGoal()
    set_distance(goal, distance)
    env = dwell_env(distance, goal)
    env.episode_length_buf = torch.tensor([10], dtype=torch.long)
    return env, goal, heading_progress_to_path


def test_v11_heading_potential_totals_the_initial_error():
    """U6 - turning 180 deg pays pi in total; oscillating pays nothing."""
    import math

    env, goal, reward_fn = heading_env()
    steps = 16
    total = 0.0
    for k in range(steps):
        angle = math.pi * (1.0 - k / steps)  # 180 deg -> 0 over 16 steps
        goal.direction = (math.cos(angle), math.sin(angle))
        total += float(reward_fn(env)) * 0.2  # reward manager multiplies by dt
    assert total == pytest.approx(math.pi, rel=0.1), f"180 deg turn paid {total:.2f}, expected ~pi"

    # oscillation: the same error swinging back and forth must net ~0
    env2, goal2, reward_fn2 = heading_env()
    total2 = 0.0
    for k in range(40):
        angle = 0.4 if k % 2 == 0 else 0.2
        goal2.direction = (math.cos(angle), math.sin(angle))
        total2 += float(reward_fn2(env2)) * 0.2
    assert abs(total2) < 0.25, f"oscillation paid {total2:.2f}, expected ~0"


def test_v11_heading_potential_has_no_spike_at_a_corner():
    """U6b - a 90 deg corner swings the carrot; the per-step payment must stay clamped."""
    import math

    env, goal, reward_fn = heading_env()
    goal.direction = (math.cos(math.pi / 2), math.sin(math.pi / 2))
    reward_fn(env)  # seed
    goal.direction = (1.0, 0.0)  # the carrot jumped by 90 deg in one step
    step_reward = float(reward_fn(env)) * 0.2
    assert step_reward <= 0.2 + 1e-6, f"corner produced a spike of {step_reward:.3f}"


def test_v11_heading_potential_is_bounded_under_a_sawtooth():
    """The error jumping up and then recovering slowly must not be a farm.

    The v1.1 run earned 15.4/episode from this term against a theoretical bound of pi, because the
    old version clamped `prev - err` and re-anchored `prev := err`: a big *rise* cost one clamped
    step while the recovery was paid in full. The reference now only moves by what was actually
    paid, so the episode total is `ref_0 - ref_T` with `ref` clamped to [0, pi].
    """
    import math

    env, goal, reward_fn = heading_env()
    reward_fn(env)  # seed
    total = 0.0
    for _ in range(10):
        goal.direction = (math.cos(1.4), math.sin(1.4))  # the error jumps up by ~1.3 in one step
        total += float(reward_fn(env)) * 0.2
        for k in range(13):  # ... and recovers slowly
            angle = 1.4 - 0.1 * (k + 1)
            goal.direction = (math.cos(angle), math.sin(angle))
            total += float(reward_fn(env)) * 0.2
    assert total <= math.pi + 1e-6, f"sawtooth earned {total:.2f} rad, must stay within pi"
    assert total >= -math.pi - 1e-6


def test_v13_heading_potential_is_independent_of_episode_length():
    """v1.3 - `fade` must multiply the integrated state, or the total stops telescoping.

    v1.2 paid `fade * delta` while integrating the unfaded error. The episode total was then
    `sum(fade_t * delta_t)`, which grows with the time spent inside the 1 m fade radius: the v1p2
    log reports 1.19 rad at 84-step episodes and 2.62 at 224-step ones, against a theoretical mean
    of `E[ref_0] = pi/2`. Same start, same end, different length must now pay the same.
    """
    import math

    def episode(wiggle_steps: int) -> float:
        env, goal, reward_fn = heading_env(distance=4.0)
        goal.direction = (math.cos(1.2), math.sin(1.2))
        reward_fn(env)  # seed
        total = 0.0
        for k in range(1, 41):  # approach: err 1.2 -> 0.35, dist 4.0 -> 0.55
            f = k / 40.0
            angle = 1.2 - 0.85 * f
            set_distance(goal, 4.0 - 3.45 * f)
            goal.direction = (math.cos(angle), math.sin(angle))
            total += float(reward_fn(env)) * 0.2
        for k in range(1, wiggle_steps + 1):  # antiphase wiggle inside the fade radius
            s = math.sin(2.0 * math.pi * k / 12.0)
            goal.direction = (math.cos(0.35 + 0.25 * s), math.sin(0.35 + 0.25 * s))
            set_distance(goal, 0.55 - 0.30 * s)
            total += float(reward_fn(env)) * 0.2
        return total

    short, long = episode(60), episode(180)
    assert short == pytest.approx(long, abs=1e-4), (
        f"same start and end paid {short:.3f} over 60 wiggle steps and {long:.3f} over 180"
    )


def test_v13_heading_potential_pays_nothing_for_a_terminal_wiggle():
    """v1.3 - a whole number of antiphase cycles inside the fade radius must net exactly zero."""
    import math

    env, goal, reward_fn = heading_env(distance=0.55)
    goal.direction = (math.cos(0.35), math.sin(0.35))
    reward_fn(env)  # seed at the same state the cycles return to
    total = 0.0
    for k in range(1, 37):  # 3 cycles of 12 steps
        s = math.sin(2.0 * math.pi * k / 12.0)
        goal.direction = (math.cos(0.35 + 0.25 * s), math.sin(0.35 + 0.25 * s))
        set_distance(goal, 0.55 - 0.30 * s)
        total += float(reward_fn(env)) * 0.2
    assert total == pytest.approx(0.0, abs=1e-4), f"a closed wiggle paid {total:+.4f}"


def test_v11_deviation_corridor_is_tightened_now_that_detours_are_rewarded():
    """The dead band is back to 0.5 m: detours use the relax exemption + detour reward."""
    from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import B2WRewardsCfg
    from isaaclab_nav_task.navigation.mdp.rewards import path_deviation_penalty

    cfg = B2WRewardsCfg()
    assert cfg.path_deviation_penalty.params["corridor_radius"] == 0.5

    class _Goal:
        def __init__(self, d):
            self.d = d

        def get_path_metrics(self):
            return torch.tensor([self.d]), None

        def get_relax_at_nearest(self):
            return torch.zeros(1, dtype=torch.bool)

        def get_reward_path_metrics(self):
            return self.get_path_metrics()

        def get_reward_relax_at_nearest(self):
            return self.get_relax_at_nearest()

    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: _Goal(0.5)))
    assert float(path_deviation_penalty(env, corridor_radius=0.5, cap=2.0)) == 0.0
    env.command_manager = SimpleNamespace(get_term=lambda name: _Goal(1.5))
    assert float(path_deviation_penalty(env, corridor_radius=0.5, cap=2.0)) == pytest.approx(1.0)


def test_v11_timeout_penalty_is_what_the_budget_says():
    """Every reward term is multiplied by dt, so a -50 weight paid -10: the budget assumed -50."""
    from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import B2WRewardsCfg

    cfg = B2WRewardsCfg()
    assert cfg.time_out_penalty.weight * 0.2 == pytest.approx(-50.0)


def test_v11_log_std_schedule_reaches_the_final_wall_by_3600():
    """U8 - the compressed schedule must actually reach the final wall inside a 4000-iteration run."""
    from types import SimpleNamespace as NS

    from rsl_rl.algorithms.mdpo import MDPO

    fake = NS(
        log_std_schedule="cosine",
        log_std_anneal_start=600,
        log_std_anneal_mid=2200,
        log_std_anneal_end=3600,
        log_std_max_initial=0.1,
        log_std_max_mid=-0.6,
        log_std_max_final=-1.0,
        actor_critic_1=NS(),
        actor_critic_2=NS(),
    )
    MDPO._update_log_std_bounds(fake, 600)
    assert fake.current_log_std_max == pytest.approx(0.1)
    MDPO._update_log_std_bounds(fake, 2200)
    assert fake.current_log_std_max == pytest.approx(-0.6)
    MDPO._update_log_std_bounds(fake, 3600)
    assert fake.current_log_std_max == pytest.approx(-1.0)
    MDPO._update_log_std_bounds(fake, 4000)
    assert fake.current_log_std_max == pytest.approx(-1.0)


def test_v16_log_std_tail_reaches_sigma_025_at_5500():
    """The 4000→6000 resume tail holds -1.0 to 4000, then lowers to ln(0.25) at 5500."""
    from types import SimpleNamespace as NS

    from rsl_rl.algorithms.mdpo import MDPO

    fake = NS(
        log_std_schedule="cosine",
        log_std_anneal_start=300,
        log_std_anneal_mid=2200,
        log_std_anneal_end=3600,
        log_std_max_initial=-0.4,
        log_std_max_mid=-0.6,
        log_std_max_final=-1.0,
        log_std_tail_start=4000,
        log_std_tail_end=5500,
        log_std_tail_max=-1.3862943611198906,
        actor_critic_1=NS(),
        actor_critic_2=NS(),
    )
    MDPO._update_log_std_bounds(fake, 4000)
    assert fake.current_log_std_max == pytest.approx(-1.0)
    MDPO._update_log_std_bounds(fake, 4750)
    assert -1.3862943611198906 < fake.current_log_std_max < -1.0
    MDPO._update_log_std_bounds(fake, 5500)
    assert fake.current_log_std_max == pytest.approx(-1.3862943611198906)
    MDPO._update_log_std_bounds(fake, 6000)
    assert fake.current_log_std_max == pytest.approx(-1.3862943611198906)


def test_v18_noise_floor_override_lowers_the_ceiling(monkeypatch):
    """`GO2W_NOISE_STD_FLOOR` lowers the v1.6 floor; unset leaves the v1.6 schedule untouched.

    The resumed low-noise arm must see the new ceiling at its very first iteration (the floor is
    also `log_std_max_final`, which is what the main schedule holds past iteration 3600), and the
    tail must be disabled so it cannot ramp back to sigma 0.25.
    """
    import math

    from isaaclab_nav_task.navigation.config.go2w.agents.rsl_rl_cfg import (
        Go2WNavMDPORunnerPathAwareV1p6Cfg,
    )

    monkeypatch.delenv("GO2W_NOISE_STD_FLOOR", raising=False)
    base = Go2WNavMDPORunnerPathAwareV1p6Cfg()
    assert base.algorithm.log_std_max_final == pytest.approx(-1.0)
    assert base.algorithm.log_std_tail_max == pytest.approx(math.log(0.25))
    assert base.algorithm.log_std_tail_start == 4000
    assert base.algorithm.log_std_tail_end == 5500

    monkeypatch.setenv("GO2W_NOISE_STD_FLOOR", "0.15")
    low = Go2WNavMDPORunnerPathAwareV1p6Cfg()
    assert low.policy.log_std_max == pytest.approx(math.log(0.15))
    assert low.algorithm.log_std_max_final == pytest.approx(math.log(0.15))
    assert low.algorithm.log_std_tail_max == pytest.approx(math.log(0.15))
    assert low.algorithm.log_std_tail_start == 0
    assert low.algorithm.log_std_max_initial == base.algorithm.log_std_max_initial
    assert low.algorithm.log_std_anneal_start == base.algorithm.log_std_anneal_start


# ---------------------------------------------------------------------------
# v1.4: the dwell must pay for stopping, not for being there
# ---------------------------------------------------------------------------


def test_v14_dwell_step_requires_a_stopped_robot():
    """v1.4 - "inside the radius" alone is the loophole v1p3 drove through.

    It entered the 0.5 m circle at 1.2-1.7 m/s, braked by commanding reverse, and was carried out
    the far side - a +-0.6 m pendulum with the streak capped at 5-7 of 8. A step spent passing
    through was worth exactly as much as a step spent standing still, so nothing paid for stopping.
    """
    from isaaclab_nav_task.navigation.mdp.terminations import at_goal_navigation

    def fresh(speed: float):
        goal = FakeGoalCommand()
        set_distance(goal, 0.4)  # well inside the radius
        env = dwell_env(0.4, goal)
        env.scene = {"robot": FakeRobot(lin=(speed, 0.0, 0.0))}
        return env, goal

    env, goal = fresh(1.4)
    fired = [bool(at_goal_navigation(env, reset_on_exit=True, speed_threshold=0.25).item()) for _ in range(8)]
    assert fired == [False] * 8
    assert int(goal.steps_at_goal.item()) == 0, "a step taken at 1.4 m/s must not count toward the dwell"

    env, goal = fresh(0.05)
    fired = [bool(at_goal_navigation(env, reset_on_exit=True, speed_threshold=0.25).item()) for _ in range(8)]
    assert fired == [False] * 7 + [True], fired

    # Default (0.0) disables the gate, which is what keeps the Go2W legacy rule unchanged.
    env, goal = fresh(1.4)
    at_goal_navigation(env, reset_on_exit=True)
    assert int(goal.steps_at_goal.item()) == 1


def test_v14_goal_radius_brake_term_and_dwell_agree():
    """The radius the dwell uses, the radius the brake penalty covers and the env wiring must match."""
    from isaaclab_nav_task.navigation.config import path_aware
    from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import (
        B2WNavigationEnvCfg,
        B2WRewardsCfg,
    )

    assert path_aware.GOAL_RADIUS_M == pytest.approx(0.8)
    assert path_aware.GOAL_STOP_SPEED_MPS == pytest.approx(0.25)

    rewards = B2WRewardsCfg()
    assert rewards.velocity_at_goal.weight == pytest.approx(-1.0)
    # v1.5-F3c: freezing costs something. The term only reads the command term's window state, and
    # the window (and its goal-radius exemption) is wired onto the goal command.
    assert rewards.standstill_penalty.weight == pytest.approx(-0.5)
    assert rewards.standstill_penalty.params == {"command_name": "robot_goal"}
    assert rewards.blocked_standstill_penalty.weight == pytest.approx(0.0)
    assert rewards.progress.params["ignore_when_relaxed"] is True
    assert rewards.lateral_movement.params["ignore_when_relaxed"] is True
    assert rewards.velocity_at_goal.params["distance_threshold"] == pytest.approx(path_aware.GOAL_RADIUS_M)

    command_cfg = B2WNavigationEnvCfg().commands.robot_goal
    assert command_cfg.standstill_window_s == pytest.approx(path_aware.STANDSTILL_WINDOW_S)
    assert command_cfg.standstill_displacement_m == pytest.approx(path_aware.STANDSTILL_DISPLACEMENT_M)
    assert command_cfg.standstill_yaw_rad == pytest.approx(path_aware.STANDSTILL_YAW_RAD)
    assert command_cfg.standstill_goal_radius_m == pytest.approx(path_aware.GOAL_RADIUS_M)

    params = B2WNavigationEnvCfg().terminations.early_termination.params
    assert params["distance_threshold"] == pytest.approx(path_aware.GOAL_RADIUS_M)
    assert params["speed_threshold"] == pytest.approx(path_aware.GOAL_STOP_SPEED_MPS)
    assert params["reset_on_exit"] is True


# ---------------------------------------------------------------------------
# v1.5: obstacle-aware free space, focus goals, standstill penalty
# ---------------------------------------------------------------------------


def test_v15_free_mask_excludes_obstacles_that_sit_in_the_walkable_height_band():
    """A 0.75 m pillar is inside [0, 205] height units: only the obstacle mask can exclude it."""
    from isaaclab_nav_task.navigation.mdp.navigation.prm import Prm, PrmConfig

    height = torch.zeros((40, 40))
    height[10:20, 10:20] = 150.0  # 0.75 m, below PLATFORM_MAX (205) - "walkable" by height alone

    prm = Prm.__new__(Prm)
    prm.cfg = PrmConfig()
    prm.height_map = height
    prm.obstacle_mask = None
    prm.compute_free_mask()
    assert bool(prm.free_mask[15, 15]), "height alone calls a 0.75 m pillar walkable"

    obstacle = torch.zeros_like(height, dtype=torch.bool)
    obstacle[10:20, 10:20] = True
    prm.obstacle_mask = obstacle
    prm.compute_free_mask()
    assert not bool(prm.free_mask[15, 15]), "the generator's obstacle mask must exclude it"
    assert bool(prm.free_mask[0, 0]), "and must not touch free ground"


class _StandstillProbe:
    """Stand-in for the goal command: only what `_update_standstill_state` reads."""

    def __init__(self, goal_distance: float = 5.0):
        from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
            RobotNavigationGoalCommand,
        )

        cmd = RobotNavigationGoalCommand.__new__(RobotNavigationGoalCommand)
        # `num_envs` / `device` are read-only properties that proxy the env.
        cmd._env = SimpleNamespace(num_envs=1, device=torch.device("cpu"))
        cmd.cfg = SimpleNamespace(
            standstill_window_s=2.0,
            standstill_displacement_m=0.25,
            standstill_yaw_rad=0.3,
            standstill_goal_radius_m=0.8,
        )
        cmd.env = SimpleNamespace(step_dt=0.2, episode_length_buf=torch.zeros(1, dtype=torch.long))
        cmd.robot = SimpleNamespace(
            data=SimpleNamespace(root_pos_w=torch.zeros(1, 3), root_quat_w=torch.zeros(1, 4))
        )
        cmd.robot.data.root_quat_w[:, 0] = 1.0
        cmd.distance_to_goal = torch.tensor([goal_distance])
        cmd._init_standstill_buffers()
        self.cmd = cmd

    def reset(self, x: float = 0.0, y: float = 0.0) -> float:
        """The reset step: `_reset_idx` zeroes the counter, then the command manager runs."""
        cmd = self.cmd
        cmd.env.episode_length_buf.zero_()
        cmd.standstill_active.zero_()
        cmd._standstill_steps.zero_()
        cmd._standstill_disp.zero_()
        cmd._standstill_dyaw.zero_()
        cmd.robot.data.root_pos_w[:, 0] = x
        cmd.robot.data.root_pos_w[:, 1] = y
        cmd.robot.data.root_quat_w[:] = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        return self._update()

    def step(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> float:
        """One env step: the counter increments, then the command manager updates."""
        import math

        cmd = self.cmd
        cmd.env.episode_length_buf += 1
        cmd.robot.data.root_pos_w[:, 0] = x
        cmd.robot.data.root_pos_w[:, 1] = y
        cmd.robot.data.root_quat_w[:] = torch.tensor(
            [[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]]
        )
        return self._update()

    def _update(self) -> float:
        self.cmd._update_standstill_state()
        return float(self.cmd.standstill_active[0])


def test_v15_standstill_penalty_fires_only_when_a_window_goes_nowhere():
    probe = _StandstillProbe()
    probe.reset(0.0, 0.0)

    # The first window of an episode opens at the spawn; ten steps without net motion is a standstill.
    assert [probe.step(0.0, 0.0) for _ in range(9)] == [0.0] * 9
    assert probe.step(0.0, 0.0) == pytest.approx(1.0)

    # The next window covers 1 m: not a standstill, and the flag clears at its close.
    assert [probe.step(0.1 * k, 0.0) for k in range(1, 11)][-1] == 0.0

    # A reset re-opens the window even if the robot never moved.
    assert probe.reset(0.1, 0.0) == 0.0


def test_v15_standstill_window_sees_the_dither_an_instantaneous_gate_cannot():
    """+-5 cm at 0.25 m/s: every single step looks "fast", yet the robot goes nowhere.

    This is the case v1.5-F3 missed. Its gate demanded 5 consecutive steps under 0.1 m/s; with the
    actions being velocity commands scaled by 1.5 m/s, the sampled command dithers far above that at
    every step and the freeze - a property of the mean policy - was invisible (0.0000 in 1.4M
    env-steps). The window integrates the dither away.
    """
    probe = _StandstillProbe()
    probe.reset(0.0, 0.0)
    xs = [0.05 if k % 2 else 0.0 for k in range(1, 11)]
    assert [probe.step(x, 0.0) for x in xs][-1] == pytest.approx(1.0)


def test_v15_standstill_penalty_spares_the_goal_radius_and_turning_in_place():
    # Stopping inside the goal radius is the terminal, not a freeze.
    at_goal = _StandstillProbe(goal_distance=0.4)
    at_goal.reset(0.0, 0.0)
    assert [at_goal.step(0.0, 0.0) for _ in range(10)][-1] == 0.0

    # Turning in place: 0.5 rad over the window, so the yaw gate keeps it out.
    turning = _StandstillProbe()
    turning.reset(0.0, 0.0)
    assert [turning.step(0.0, 0.0, yaw=0.05 * k) for k in range(11)][-1] == 0.0


def test_v15_standstill_reward_reads_the_command_terms_window_state():
    from isaaclab_nav_task.navigation.mdp.rewards import standstill_penalty

    goal = FakeGoalCommand()
    set_distance(goal, 5.0)
    env = dwell_env(5.0, goal)

    goal.standstill_active = torch.tensor([1.0])
    assert float(standstill_penalty(env)[0]) == pytest.approx(1.0)
    goal.standstill_active = torch.tensor([0.0])
    assert float(standstill_penalty(env)[0]) == 0.0


def test_phase0_command_diagnostics_track_payment_blocking_and_rejoin():
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        RobotNavigationGoalCommand,
    )

    class PathProbe:
        def __init__(self):
            self.valid_paid = torch.zeros(1)
            self.invalid_paid = torch.zeros(1)
            self.passable = torch.ones(1, dtype=torch.bool)
            self.relaxed = torch.zeros(1, dtype=torch.bool)

        def get_last_paid_breakdown(self):
            return self.valid_paid, self.invalid_paid

        def get_nearest_passable(self):
            return self.passable

        def get_relax_at_nearest(self):
            return self.relaxed

        def get_block_distance(self):
            return torch.full((1,), float("inf"))

        def get_last_settlement_diagnostics(self):
            return torch.zeros(1, dtype=torch.bool), torch.zeros(1), torch.zeros(1)

    cmd = RobotNavigationGoalCommand.__new__(RobotNavigationGoalCommand)
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        episode_length_buf=torch.tensor([4.0]),
    )
    cmd._env = env
    cmd.env = env
    cmd._debug_vis_handle = None
    cmd._init_detour_diagnostics()
    cmd.paths_manager = PathProbe()
    cmd.standstill_active = torch.ones(1)
    cmd._cached_path_dist = torch.tensor([1.2])
    cmd.metrics = {
        "paid_m_valid": torch.zeros(1),
        "paid_m_invalid": torch.zeros(1),
        "invalid_nearest_step_frac": torch.zeros(1),
        "paid_m_invalid_per_step": torch.zeros(1),
        "paid_m_valid_per_step": torch.zeros(1),
        "invalid_payment_share": torch.zeros(1),
        "blocked_step_frac": torch.zeros(1),
        "blocked_standstill_frac": torch.zeros(1),
        "detour_distance": torch.zeros(1),
        "rejoin": torch.zeros(1),
        "path_through_blocker_frac": torch.zeros(1),
        "dist_block_min": torch.zeros(1),
        "jump_over_invalid_frac": torch.zeros(1),
        "jump_paid_m": torch.zeros(1),
        "unpaid_disp_m": torch.zeros(1),
    }

    cmd.paths_manager.passable[0] = False
    cmd.paths_manager.relaxed[0] = True
    cmd.paths_manager.invalid_paid[0] = 0.2
    cmd._update_detour_diagnostics()

    cmd.paths_manager.passable[0] = True
    cmd.paths_manager.relaxed[0] = False
    cmd.paths_manager.invalid_paid[0] = 0.0
    cmd.paths_manager.valid_paid[0] = 0.1
    cmd.standstill_active[0] = 0.0
    cmd._cached_path_dist[0] = 0.4
    cmd._update_detour_diagnostics()
    cmd._sync_detour_metrics()

    assert cmd.metrics["rejoin"].item() == pytest.approx(1.0)
    assert cmd.metrics["detour_distance"].item() == pytest.approx(1.2)
    assert cmd.metrics["invalid_payment_share"].item() == pytest.approx(2.0 / 3.0)
    assert cmd.metrics["blocked_step_frac"].item() == pytest.approx(0.25)
    assert cmd.metrics["blocked_standstill_frac"].item() == pytest.approx(1.0)
    assert cmd.metrics["paid_m_valid"].item() == pytest.approx(0.1)
    assert cmd.metrics["paid_m_invalid"].item() == pytest.approx(0.2)
    assert cmd.metrics["paid_m_invalid_per_step"].item() == pytest.approx(0.2)
    assert cmd.metrics["paid_m_valid_per_step"].item() == pytest.approx(0.1)

    cmd._reset_detour_diagnostics(slice(None))
    assert cmd._diag_blocked_steps.item() == 0.0
    assert cmd._diag_rejoined.item() == 0.0
    # Metrics are the reset hook's snapshots, not aliases of the counters it resets.
    assert cmd.metrics["paid_m_valid"].item() == pytest.approx(0.1)
    assert cmd.metrics["paid_m_invalid"].item() == pytest.approx(0.2)


def test_phase0_blocker_probability_overrides_are_opt_in(monkeypatch):
    from isaaclab_nav_task.navigation.config.path_aware import apply_blocker_probability_env

    cfg = SimpleNamespace(
        block_prob_start=0.15,
        block_prob_end=0.30,
        block_prob_ramp_iters=2000,
    )
    for name in (
        "GO2W_BLOCKER_PROB_START",
        "GO2W_BLOCKER_PROB_END",
        "GO2W_BLOCKER_CURRICULUM_ITERS",
    ):
        monkeypatch.delenv(name, raising=False)

    apply_blocker_probability_env(cfg)
    assert (cfg.block_prob_start, cfg.block_prob_end, cfg.block_prob_ramp_iters) == (0.15, 0.30, 2000)

    monkeypatch.setenv("GO2W_BLOCKER_PROB_START", "1.0")
    monkeypatch.setenv("GO2W_BLOCKER_PROB_END", "1.0")
    monkeypatch.setenv("GO2W_BLOCKER_CURRICULUM_ITERS", "1")
    apply_blocker_probability_env(cfg)
    assert (cfg.block_prob_start, cfg.block_prob_end, cfg.block_prob_ramp_iters) == (1.0, 1.0, 1)

    monkeypatch.setenv("GO2W_BLOCKER_PROB_START", "1.5")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        apply_blocker_probability_env(cfg)


def test_phase2_static_mode_switches_path_and_terrain_config_together(monkeypatch):
    from isaaclab_nav_task.navigation.config.path_aware import (
        apply_blocker_probability_env,
        apply_static_blocker_terrain_env,
    )

    path_cfg = SimpleNamespace(
        block_prob_start=0.15,
        block_prob_end=0.30,
        block_prob_ramp_iters=2000,
        inject_blocking_event=True,
    )
    sub = {
        name: SimpleNamespace(
            unmapped_blocker_probability=0.0,
            unmapped_blocker_count_min=1,
            unmapped_blocker_count_max=1,
        )
        for name in ("maze", "non_maze", "stairs", "pits", "doors")
    }
    gen = SimpleNamespace(sub_terrains=sub)

    monkeypatch.setenv("GO2W_BLOCKER_MODE", "static_terrain")
    monkeypatch.setenv("GO2W_DETOUR_REWARD", "1")
    monkeypatch.setenv("GO2W_STATIC_BLOCKER_PROB", "1.0")
    monkeypatch.setenv("GO2W_STATIC_BLOCKER_COUNT_MIN", "1")
    monkeypatch.setenv("GO2W_STATIC_BLOCKER_COUNT_MAX", "2")
    apply_blocker_probability_env(path_cfg)
    apply_static_blocker_terrain_env(gen)

    assert path_cfg.inject_blocking_event is False
    assert sub["maze"].unmapped_blocker_probability == pytest.approx(1.0)
    assert sub["non_maze"].unmapped_blocker_probability == pytest.approx(1.0)
    for protected in ("stairs", "pits", "doors"):
        assert sub[protected].unmapped_blocker_probability == pytest.approx(0.0)

    monkeypatch.delenv("GO2W_DETOUR_REWARD")
    with pytest.raises(ValueError, match="requires GO2W_DETOUR_REWARD=1"):
        apply_blocker_probability_env(path_cfg)


def test_phase3_episode_prop_builds_scene_asset(monkeypatch):
    from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import B2WNavigationEnvCfg

    monkeypatch.setenv("GO2W_DETOUR_REWARD", "1")
    monkeypatch.setenv("GO2W_BLOCKER_MODE", "episode_prop")
    cfg = B2WNavigationEnvCfg()
    from isaaclab_nav_task.navigation.mdp.navigation.detour_reward import (
        blocker_asset_name,
        blocker_size_classes,
    )

    sizes = blocker_size_classes()
    assert len(sizes) >= 2 and sizes[0] < 0.6 and sizes[-1] >= 1.5
    for k in range(len(sizes)):
        asset = getattr(cfg.scene, blocker_asset_name(k))
        assert asset is not None
        assert asset.prim_path.endswith("/" + blocker_asset_name(k))
    assert cfg.scene.episode_blocker is None


def test_phase2_inject_switch_disables_old_block_event_even_for_infeasible(monkeypatch):
    import isaaclab_nav_task.navigation.mdp.navigation.path_generator as pg

    prm = make_prm(make_height_map())
    index = build_grid_roadmap(prm)
    prm.cfg.start_idx = index[(10, 10)]
    prm.cfg.goal_idx = index[(190, 190)]
    gp = GlobalPath(v2_cfg(inject_blocking_event=False, n_waypoints=1), env_id=0, prm=prm)
    monkeypatch.setattr(pg.random, "choices", lambda *args, **kwargs: ["infeasible"])

    def forbidden(*args, **kwargs):
        raise AssertionError("old blocking event must not run in static_terrain mode")

    gp.inject_blocking_event = forbidden
    gp.find_path()
    assert gp.block_event is None


def test_phase3_mark_episode_blocker_updates_segments_relax_and_distance():
    points = straight_points(length_m=20.0)
    mp = make_multi_path(points)
    cfg = v2_cfg()
    mp.paths = [
        SimpleNamespace(
            world_blocker_mask=np.zeros(13, dtype=bool),
            seg_passable=np.ones(13, dtype=bool),
            blocker_vertex_index=None,
            blocker_anchor_h=None,
            prm=make_prm(np.zeros((200, 200), dtype=np.int16)),
        )
    ]
    mp.mark_episode_blocker(torch.tensor([0]), [5], [(5.0, 0.0)], cfg)
    assert bool(mp.world_blocker_mask[0, 4]) and bool(mp.world_blocker_mask[0, 5])
    assert not bool(mp.seg_passable[0, 4]) and not bool(mp.seg_passable[0, 5])
    assert bool(mp.relax_mask[0, 4]) and bool(mp.relax_mask[0, 5])
    assert mp.paths[0].blocker_vertex_index == 5
    assert not bool(mp.paths[0].seg_passable[4]) and not bool(mp.paths[0].seg_passable[5])

    place(mp, 3.0)
    mp._v2_path_metrics()
    assert float(mp.get_block_distance()[0]) == pytest.approx(2.0)


def _corridor_prm(y0: int, y1: int) -> Prm:
    heights = np.full((200, 200), WALL, dtype=np.int16)
    heights[:, y0:y1] = FREE
    prm = make_prm(heights)
    prm.height_map = torch.from_numpy(heights.copy())
    return prm


def test_blocker_size_classes_env_override_and_validation(monkeypatch):
    from isaaclab_nav_task.navigation.mdp.navigation.detour_reward import (
        DEFAULT_BLOCKER_SIZES_M,
        blocker_size_classes,
    )

    monkeypatch.delenv("GO2W_BLOCKER_SIZES", raising=False)
    assert blocker_size_classes() == DEFAULT_BLOCKER_SIZES_M
    assert min(DEFAULT_BLOCKER_SIZES_M) < 0.6 < max(DEFAULT_BLOCKER_SIZES_M)
    assert max(DEFAULT_BLOCKER_SIZES_M) == pytest.approx(2.0)
    monkeypatch.setenv("GO2W_BLOCKER_SIZES", "1.5, 0.3,0.6")
    assert blocker_size_classes() == (0.3, 0.6, 1.5)
    for bad in ("0.5,abc", "0,0.5", ""):
        monkeypatch.setenv("GO2W_BLOCKER_SIZES", bad)
        if bad == "":
            assert blocker_size_classes() == DEFAULT_BLOCKER_SIZES_M
        else:
            with pytest.raises(ValueError):
                blocker_size_classes()


def test_select_episode_blocker_scales_with_size():
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        select_episode_blocker_vertex,
    )

    heights = np.full((200, 200), WALL, dtype=np.int16)
    heights[:, 82:118] = FREE  # 3.6 m corridor
    prm = make_prm(heights)
    xs = np.linspace(20, 180, 15)
    path_h = np.stack([xs, np.full_like(xs, 100.0), np.zeros_like(xs)], axis=1)
    path_w = path_h * np.array([H_SCALE, H_SCALE, 0.0])
    gp = SimpleNamespace(prm=prm)
    small = select_episode_blocker_vertex(gp, path_h, path_w, blocker_size_m=0.6)
    assert small is not None
    idx, route = small
    assert route is not None and route.shape[1] == 3
    # The reference must stay inside the 3.6 m corridor for the small blocker.
    assert route[:, 1].min() > 82 and route[:, 1].max() < 118
    assert select_episode_blocker_vertex(gp, path_h, path_w, blocker_size_m=2.0) is None


def test_place_episode_blocker_uses_chosen_size_class(monkeypatch):
    from isaaclab_nav_task.navigation.mdp.navigation import goal_commands as gc
    from isaaclab_nav_task.navigation.mdp.navigation import path_generator
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        RobotNavigationGoalCommand,
    )

    class AssetProbe:
        def __init__(self):
            self.poses = None

        def write_root_pose_to_sim(self, poses, env_ids):
            self.poses = poses.clone()

        def write_root_velocity_to_sim(self, velocities, env_ids):
            self.velocities = velocities.clone()

    # 3.6 m corridor map: 0.6 m fits, 2.0 m does not.
    heights = np.full((200, 200), WALL, dtype=np.int16)
    heights[:, 82:118] = FREE
    prm = make_prm(heights)
    xs = np.linspace(20, 180, 15)
    path_h = np.stack([xs, np.full_like(xs, 100.0), np.zeros_like(xs)], axis=1)
    path_w = path_h * np.array([H_SCALE, H_SCALE, 0.0])
    gp = SimpleNamespace(prm=prm, path=path_h.tolist())
    assets = [AssetProbe(), AssetProbe()]
    marked = {}
    cmd = RobotNavigationGoalCommand.__new__(RobotNavigationGoalCommand)
    cmd._env = SimpleNamespace(device="cpu")
    cmd.env = cmd._env
    cmd._debug_vis_handle = None
    cmd._episode_blocker_enabled = True
    cmd._blocker_assets = assets
    cmd._blocker_sizes = [0.6, 2.0]
    cmd._episode_blocker_size = torch.zeros(1)
    cmd.metrics = {"blocker_size": torch.zeros(1)}
    cmd.paths_manager = SimpleNamespace(
        paths=[gp],
        paths_w=torch.tensor(path_w[None], dtype=torch.float32),
        mark_episode_blocker=lambda env_ids, vertices, blocker_xy, cfg, blocker_sizes_m=None: marked.update(
            vertices=vertices, blocker_xy=blocker_xy, sizes=blocker_sizes_m
        ),
    )
    terrain = SimpleNamespace(
        _height_field_door_points=torch.full((1, 2, 4), -1.0),
        _height_field_stair_mask=torch.zeros((1, 200, 200), dtype=torch.bool),
        _height_field_visual=torch.zeros((1, 200, 200), dtype=torch.int16),
        _height_field_blocker_eligible=torch.tensor([[True]]),
    )
    cmd.env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain))
    cmd.cfg = SimpleNamespace(
        path_cfg=v2_cfg(block_prob_start=1.0, block_prob_end=1.0, block_prob_ramp_iters=1)
    )
    path_generator.set_path_curriculum_iteration(4000)
    monkeypatch.setattr(path_generator.torch, "rand", lambda shape, device: torch.zeros(shape, device=device))

    def force_class(idx):
        def fake_randint(low, high, size, device=None, dtype=torch.long):
            return torch.full(size, int(idx), dtype=dtype, device=device)
        monkeypatch.setattr(gc.torch, "randint", fake_randint)

    force_class(0)
    cmd._place_episode_blocker(torch.tensor([0]), torch.tensor([0]))
    assert marked.get("vertices", [None])[0] is not None
    assert float(cmd._episode_blocker_size[0]) == pytest.approx(0.6)
    assert float(cmd.metrics["blocker_size"][0]) == pytest.approx(0.6)
    assert float(assets[0].poses[0, 2]) > 0.0
    assert float(assets[1].poses[0, 2]) < -10.0
    # Blocker centre height tracks the size class: 0.8/0.6 * 0.6 = 0.8 -> z = ground + 0.41.
    assert float(assets[0].poses[0, 2]) == pytest.approx(0.41, abs=0.02)

    force_class(1)
    marked.clear()
    cmd._place_episode_blocker(torch.tensor([0]), torch.tensor([0]))
    assert marked.get("vertices", [None])[0] is None
    assert float(cmd._episode_blocker_size[0]) == pytest.approx(0.0)
    assert float(assets[0].poses[0, 2]) < -10.0
    assert float(assets[1].poses[0, 2]) < -10.0


def test_place_episode_blocker_falls_back_to_next_size_class(monkeypatch):
    """With attempts>1, a rejected size class retries the next class instead of giving up."""
    from isaaclab_nav_task.navigation.mdp.navigation import goal_commands as gc
    from isaaclab_nav_task.navigation.mdp.navigation import path_generator
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        RobotNavigationGoalCommand,
    )

    class AssetProbe:
        def __init__(self):
            self.poses = None

        def write_root_pose_to_sim(self, poses, env_ids):
            self.poses = poses.clone()

        def write_root_velocity_to_sim(self, velocities, env_ids):
            self.velocities = velocities.clone()

    # 3.6 m corridor: 0.6 m fits, 2.0 m is rejected.
    heights = np.full((200, 200), WALL, dtype=np.int16)
    heights[:, 82:118] = FREE
    prm = make_prm(heights)
    xs = np.linspace(20, 180, 15)
    path_h = np.stack([xs, np.full_like(xs, 100.0), np.zeros_like(xs)], axis=1)
    path_w = path_h * np.array([H_SCALE, H_SCALE, 0.0])
    gp = SimpleNamespace(prm=prm, path=path_h.tolist())
    assets = [AssetProbe(), AssetProbe()]
    marked = {}
    cmd = RobotNavigationGoalCommand.__new__(RobotNavigationGoalCommand)
    cmd._env = SimpleNamespace(device="cpu")
    cmd.env = cmd._env
    cmd._debug_vis_handle = None
    cmd._episode_blocker_enabled = True
    cmd._blocker_assets = assets
    cmd._blocker_sizes = [0.6, 2.0]
    cmd._episode_blocker_size = torch.zeros(1)
    cmd.metrics = {"blocker_size": torch.zeros(1)}
    cmd.paths_manager = SimpleNamespace(
        paths=[gp],
        paths_w=torch.tensor(path_w[None], dtype=torch.float32),
        mark_episode_blocker=lambda env_ids, vertices, blocker_xy, cfg, blocker_sizes_m=None: marked.update(
            vertices=vertices, blocker_xy=blocker_xy, sizes=blocker_sizes_m
        ),
    )
    terrain = SimpleNamespace(
        _height_field_door_points=torch.full((1, 2, 4), -1.0),
        _height_field_stair_mask=torch.zeros((1, 200, 200), dtype=torch.bool),
        _height_field_visual=torch.zeros((1, 200, 200), dtype=torch.int16),
        _height_field_blocker_eligible=torch.tensor([[True]]),
    )
    cmd.env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain))
    cmd.cfg = SimpleNamespace(
        path_cfg=v2_cfg(block_prob_start=1.0, block_prob_end=1.0, block_prob_ramp_iters=1)
    )
    path_generator.set_path_curriculum_iteration(4000)
    monkeypatch.setattr(path_generator.torch, "rand", lambda shape, device: torch.zeros(shape, device=device))
    monkeypatch.setattr(
        gc.torch, "randint",
        lambda low, high, size, device=None, dtype=torch.long: torch.full(size, 1, dtype=dtype, device=device),
    )
    monkeypatch.setenv("GO2W_BLOCKER_PLACEMENT_ATTEMPTS", "2")
    cmd._place_episode_blocker(torch.tensor([0]), torch.tensor([0]))
    assert marked.get("vertices", [None])[0] is not None
    assert float(cmd._episode_blocker_size[0]) == pytest.approx(0.6)
    assert float(assets[0].poses[0, 2]) > 0.0
    assert float(assets[1].poses[0, 2]) < -10.0
    monkeypatch.delenv("GO2W_BLOCKER_PLACEMENT_ATTEMPTS")


def test_phase3_episode_blocker_requires_a_wide_world_detour():
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        select_episode_blocker_vertex,
    )

    xs = np.linspace(20, 180, 15)
    path_h = np.stack([xs, np.full_like(xs, 20.0), np.zeros_like(xs)], axis=1)
    path_w = path_h * np.array([H_SCALE, H_SCALE, 0.0])

    narrow = SimpleNamespace(prm=_corridor_prm(15, 25))  # 1.0 m corridor
    assert select_episode_blocker_vertex(narrow, path_h, path_w) is None

    wide = SimpleNamespace(prm=_corridor_prm(5, 35))  # 3.0 m corridor
    assert select_episode_blocker_vertex(wide, path_h, path_w) is not None


def _dist_to_polyline(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    d = np.full(len(points), np.inf)
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        l2 = float(ab @ ab)
        if l2 < 1e-12:
            continue
        t = np.clip(((points - a) @ ab) / l2, 0.0, 1.0)
        proj = a + t[:, None] * ab
        d = np.minimum(d, np.linalg.norm(points - proj, axis=1))
    return d


def _densify_polyline(vertices, step_cells: float = 10.0) -> np.ndarray:
    pts = []
    for a, b in zip(vertices[:-1], vertices[1:]):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        n = max(1, int(round(np.hypot(*(b - a)) / step_cells)))
        for k in range(n):
            pts.append(a + (k / n) * (b - a))
    pts.append(np.asarray(vertices[-1], dtype=np.float64))
    return np.column_stack([np.asarray(pts), np.zeros(len(pts))])


def test_local_world_reference_stays_on_nominal_route_and_bypasses_prop():
    """H_world reference must keep the nominal route and only bend around the prop.

    2026-12-16 trace: the old full spawn->goal grid A* returned an 18.4 m shortcut 9.9 m away from
    a 30.5 m nominal loop because the PRM nominal route is not grid-optimal; the actor only sees
    the nominal local path, so the critic/reward pointed at a route the policy cannot follow.
    """
    heights = np.full((240, 240), WALL, dtype=np.int16)
    heights[10:230, 10:230] = FREE
    prm = make_prm(heights)
    path_h = _densify_polyline([(30, 30), (30, 150), (150, 150), (150, 30)])
    idx = int(np.argmin(np.linalg.norm(path_h[:, :2] - np.array([90.0, 150.0]), axis=1)))
    bx, by = int(round(path_h[idx, 0])), int(round(path_h[idx, 1]))
    foot = np.zeros_like(prm._world_free_np, dtype=bool)
    foot[bx - 3 : bx + 4, by - 3 : by + 4] = True

    route = prm.local_world_reference_path(path_h, foot, clearance_m=0.31, tube_radius_m=2.0)
    assert route is not None and route.shape[1] == 3
    dev_m = _dist_to_polyline(route[:, :2], path_h[:, :2]) * H_SCALE
    assert dev_m.max() <= 2.2, f"reference left the 2 m tube: {dev_m.max():.2f} m"
    d_block_m = float(np.linalg.norm(route[:, :2] - path_h[idx, :2], axis=1).min() * H_SCALE)
    assert 0.5 <= d_block_m <= 1.4, f"reference should hug the prop at 0.5-1.4 m, got {d_block_m:.2f} m"
    ri = np.rint(route[:, :2]).astype(int)
    assert not foot[ri[:, 0], ri[:, 1]].any(), "reference crosses the prop footprint"
    assert np.linalg.norm(route[0, :2] - path_h[0, :2]) <= 1.0
    assert np.linalg.norm(route[-1, :2] - path_h[-1, :2]) <= 1.0
    nom_len = float(np.linalg.norm(np.diff(path_h[:, :2], axis=0), axis=1).sum())
    route_len = float(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1).sum())
    assert route_len <= nom_len + 30.0, "detour should be local, not a re-route"

    # The old full spawn->goal grid A* ignores the nominal route and cuts across the map.
    shortcut = prm.world_astar_path(np.array([30.0, 30.0]), np.array([150.0, 30.0]), foot, clearance_m=0.31)
    assert shortcut is not None
    shortcut_dev_m = _dist_to_polyline(shortcut[:, :2], path_h[:, :2]) * H_SCALE
    assert shortcut_dev_m.max() > 5.0


def test_local_world_reference_rejects_global_only_reroute():
    """If the prop seals the local corridor, reject instead of accepting a far-away loop."""
    heights = np.full((200, 200), WALL, dtype=np.int16)
    heights[10:191, 10:22] = FREE      # 1.2 m main corridor
    heights[10:191, 100:112] = FREE    # distant parallel corridor
    heights[5:16, 10:112] = FREE       # west connector
    heights[185:196, 10:112] = FREE    # east connector
    prm = make_prm(heights)
    xs = np.linspace(25.0, 175.0, 15)
    path_h = np.stack([xs, np.full_like(xs, 15.0), np.zeros_like(xs)], axis=1)
    idx = 7
    bx, by = int(round(path_h[idx, 0])), int(round(path_h[idx, 1]))
    foot = np.zeros_like(prm._world_free_np, dtype=bool)
    foot[bx - 3 : bx + 4, by - 3 : by + 4] = True

    # A far route through the connectors exists on H_world ...
    assert prm.world_astar_path(path_h[0, :2], path_h[-1, :2], foot, clearance_m=0.31) is not None
    # ... but no local detour inside the tube does, so the reference must be rejected.
    assert prm.local_world_reference_path(path_h, foot, clearance_m=0.31, tube_radius_m=2.0) is None


def test_select_episode_blocker_vertex_returns_local_reference():
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        select_episode_blocker_vertex,
    )

    heights = np.full((240, 240), WALL, dtype=np.int16)
    heights[10:230, 10:230] = FREE
    prm = make_prm(heights)
    path_h = _densify_polyline([(30, 30), (30, 150), (150, 150), (150, 30)])
    path_w = path_h * np.array([H_SCALE, H_SCALE, H_SCALE])

    selected = select_episode_blocker_vertex(SimpleNamespace(prm=prm), path_h, path_w)
    assert selected is not None
    idx, world_path = selected
    dev_m = _dist_to_polyline(world_path[:, :2], path_h[:, :2]) * H_SCALE
    assert dev_m.max() <= 2.2
    d_block_m = float(np.linalg.norm(world_path[:, :2] - path_h[idx, :2], axis=1).min() * H_SCALE)
    assert 0.5 <= d_block_m <= 1.4


def _resample_polyline(vertices, npts: int = 15) -> np.ndarray:
    verts = [np.asarray(v, dtype=np.float64) for v in vertices]
    seg = [float(np.linalg.norm(verts[i + 1] - verts[i])) for i in range(len(verts) - 1)]
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    out = []
    for s in np.linspace(0.0, total, npts):
        i = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
        t = 0.0 if seg[i] < 1e-12 else float((s - cum[i]) / seg[i])
        out.append(verts[i] + t * (verts[i + 1] - verts[i]))
    return np.column_stack([np.asarray(out), np.zeros(npts)])


def test_local_world_reference_sparse_15pt_anchors_and_z_offset():
    """Dense run boundaries keep the bend 0.5-1 m from the prop even on a sparse 15-pt nominal
    path, and unchanged nominal points keep their z_offset (0.5 m = 100 height units)."""
    heights = np.full((240, 240), WALL, dtype=np.int16)
    heights[10:230, 10:230] = FREE
    prm = make_prm(heights)
    verts = [(30, 30), (30, 150), (150, 150), (150, 30)]  # long sparse path: spacing ~2.5 m
    path_h = _resample_polyline(verts, 15)
    path_h[:, 2] = 100.0  # GlobalPath z_offset=0.5 m in height-map units
    idx = int(np.argmin(np.linalg.norm(path_h[:, :2] - np.array([90.0, 150.0]), axis=1)))
    bx, by = int(round(path_h[idx, 0])), int(round(path_h[idx, 1]))
    foot = np.zeros_like(prm._world_free_np, dtype=bool)
    foot[bx - 3 : bx + 4, by - 3 : by + 4] = True
    route = prm.local_world_reference_path(path_h, foot, clearance_m=0.31, tube_radius_m=2.0)
    assert route is not None and route.shape[1] == 3
    dev = _dist_to_polyline(route[:, :2], path_h[:, :2]) * H_SCALE
    off = np.where(dev > 0.10)[0]
    assert len(off) > 0
    d_from_block = np.linalg.norm(route[:, :2] - path_h[idx, :2], axis=1) * H_SCALE
    # first/last non-nominal point must be within 1.2 m of the prop (old sparse-vertex anchors
    # left/rejoined ~1.7-2.2 m away on this 2.5 m-spaced path)
    assert d_from_block[off[0]] <= 1.2 and d_from_block[off[-1]] <= 1.2
    assert 0.5 <= float(d_from_block.min()) <= 1.1
    # nominal prefix/suffix keep their z_offset; patch points too
    assert np.allclose(route[:, 2], 100.0), f"z_offset lost: {route[:, 2].min()}..{route[:, 2].max()}"
    assert np.allclose(route[0, :2], path_h[0, :2]) and np.allclose(route[-1, :2], path_h[-1, :2])


def test_local_world_reference_uses_nominal_clearance_not_prm_padding():
    """A nominally valid near-wall segment must not be flagged blocked by PRM cliff padding."""
    from scipy.ndimage import binary_dilation

    heights = np.full((240, 240), WALL, dtype=np.int16)
    heights[:, 40:200] = FREE  # 16 m wide free strip, walls on both sides in y
    prm = make_prm(heights)
    # Real Prm.compute_padding_mask dilates cliffs by 4 cells; make the padding deliberately
    # wide so the nominal path (0.4 m clearance from the wall) is inside it.
    prm._padding_np = binary_dilation(~prm._world_free_np, iterations=10)
    path_h = _resample_polyline([(30, 44), (210, 44)], 15)  # y=44 -> 0.4 m from wall y=40
    path_h[:, 2] = 100.0
    assert _dist_to_polyline(path_h[:, :2], path_h[:, :2]).max() == 0.0
    assert prm.world_segment_passable(path_h[0], path_h[-1], 0.31)
    out = prm.local_world_reference_path(path_h, None, clearance_m=0.31, tube_radius_m=2.0)
    assert out is not None
    assert np.allclose(out[:, :2], path_h[:, :2]), "valid near-wall nominal path must stay unchanged"
    assert np.allclose(out[:, 2], 100.0)


def test_phase3_place_episode_blocker_excludes_stairs_pits_and_doors():
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        RobotNavigationGoalCommand,
    )

    class AssetProbe:
        def write_root_pose_to_sim(self, poses, env_ids):
            self.poses = poses.clone()

        def write_root_velocity_to_sim(self, velocities, env_ids):
            self.velocities = velocities.clone()

    class SceneProbe:
        def __init__(self, terrain, asset):
            self.terrain = terrain
            self.asset = asset

        def __getitem__(self, name):
            assert name == "episode_blocker"
            return self.asset

    xs = np.linspace(20, 180, 15)
    path_h = np.stack([xs, np.full_like(xs, 20.0), np.zeros_like(xs)], axis=1)
    path_w = path_h * np.array([H_SCALE, H_SCALE, 0.0])
    gp = SimpleNamespace(prm=_corridor_prm(5, 35), path=path_h.tolist())
    asset = AssetProbe()
    marked = {}
    cmd = RobotNavigationGoalCommand.__new__(RobotNavigationGoalCommand)
    cmd._env = SimpleNamespace(device="cpu")
    cmd.env = cmd._env
    cmd._debug_vis_handle = None
    cmd._episode_blocker_enabled = True
    cmd.paths_manager = SimpleNamespace(
        paths=[gp],
        paths_w=torch.tensor(path_w[None], dtype=torch.float32),
        mark_episode_blocker=lambda env_ids, vertices, blocker_xy, cfg, blocker_sizes_m=None: marked.update(
            vertices=vertices, blocker_xy=blocker_xy
        ),
    )
    cmd.cfg = SimpleNamespace(
        path_cfg=v2_cfg(block_prob_start=1.0, block_prob_end=1.0, block_prob_ramp_iters=1)
    )

    def run_tile(**terrain_overrides):
        terrain_data = {
            "_height_field_door_points": torch.full((1, 2, 4), -1.0),
            "_height_field_stair_mask": torch.zeros((1, 200, 200), dtype=torch.bool),
            "_height_field_visual": torch.zeros((1, 200, 200), dtype=torch.int16),
            "_height_field_blocker_eligible": torch.tensor([[True]]),
        }
        terrain_data.update(terrain_overrides)
        terrain = SimpleNamespace(**terrain_data)
        cmd.env = SimpleNamespace(scene=SceneProbe(terrain, asset))
        marked.clear()
        cmd._place_episode_blocker(torch.tensor([0]), torch.tensor([0]))
        return marked.get("vertices", [None])[0]

    assert run_tile() is not None
    assert run_tile(_height_field_stair_mask=torch.ones((1, 200, 200), dtype=torch.bool)) is None
    assert run_tile(_height_field_blocker_eligible=torch.tensor([[False]])) is None
    door = torch.full((1, 2, 4), -1.0)
    door[0, 0, 0] = 50.0
    assert run_tile(_height_field_door_points=door) is None


def test_phase3_episode_prop_obeys_ramped_blocker_probability(monkeypatch):
    from isaaclab_nav_task.navigation.mdp.navigation import path_generator
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        RobotNavigationGoalCommand,
    )

    class AssetProbe:
        def write_root_pose_to_sim(self, poses, env_ids):
            pass

        def write_root_velocity_to_sim(self, velocities, env_ids):
            pass

    class SceneProbe:
        def __init__(self, terrain):
            self.terrain = terrain

        def __getitem__(self, name):
            assert name == "episode_blocker"
            return AssetProbe()

    xs = np.linspace(20, 180, 15)
    path_h = np.stack([xs, np.full_like(xs, 20.0), np.zeros_like(xs)], axis=1)
    path_w = path_h * np.array([H_SCALE, H_SCALE, 0.0])
    gp = SimpleNamespace(prm=_corridor_prm(5, 35), path=path_h.tolist())
    marked = {}
    cmd = RobotNavigationGoalCommand.__new__(RobotNavigationGoalCommand)
    cmd._env = SimpleNamespace(device="cpu")
    cmd.env = cmd._env
    cmd._debug_vis_handle = None
    cmd._episode_blocker_enabled = True
    cmd.paths_manager = SimpleNamespace(
        paths=[gp],
        paths_w=torch.tensor(path_w[None], dtype=torch.float32),
        mark_episode_blocker=lambda env_ids, vertices, blocker_xy, cfg, blocker_sizes_m=None: marked.update(
            vertices=vertices
        ),
    )
    terrain = SimpleNamespace(
        _height_field_door_points=torch.full((1, 2, 4), -1.0),
        _height_field_stair_mask=torch.zeros((1, 200, 200), dtype=torch.bool),
        _height_field_visual=torch.zeros((1, 200, 200), dtype=torch.int16),
        _height_field_blocker_eligible=torch.tensor([[True]]),
    )
    cmd.env = SimpleNamespace(scene=SceneProbe(terrain))
    cmd.cfg = SimpleNamespace(
        path_cfg=v2_cfg(
            block_prob_start=0.00,
            block_prob_end=0.50,
            block_prob_ramp_iters=4000,
        )
    )

    path_generator.set_path_curriculum_iteration(0)
    monkeypatch.setattr(path_generator.torch, "rand", lambda shape, device: torch.zeros(shape))
    marked.clear()
    cmd._place_episode_blocker(torch.tensor([0]), torch.tensor([0]))
    assert marked.get("vertices", [None])[0] is None

    path_generator.set_path_curriculum_iteration(4000)
    monkeypatch.setattr(path_generator.torch, "rand", lambda shape, device: torch.zeros(shape))
    marked.clear()
    cmd._place_episode_blocker(torch.tensor([0]), torch.tensor([0]))
    assert marked.get("vertices", [None])[0] is not None


def test_r2_heading_is_bitwise_legacy_off_and_freezes_in_relax(monkeypatch):
    from isaaclab_nav_task.navigation.mdp import rewards

    class HeadingGoal:
        def __init__(self):
            self.relaxed = torch.zeros(1, dtype=torch.bool)
            self.direction = torch.tensor([1.0, 0.0])

        def get_path_local(self, lookahead_m):
            del lookahead_m
            return torch.tensor([[[*self.direction.tolist(), 0.0, 0.0]]])

        def get_reward_path_local(self, horizon_m, num_points=None, include_start=True, raw_log_distance=False):
            del num_points, include_start, raw_log_distance
            return self.get_path_local(horizon_m)

        def _get_unscaled_command(self):
            return torch.tensor([[5.0, 0.0, 0.0, 1.8]])

        def get_relax_at_nearest(self):
            return self.relaxed

        def get_reward_relax_at_nearest(self):
            return self.relaxed

    def make_env(goal):
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda name: goal),
            step_dt=0.2,
            episode_length_buf=torch.tensor([3]),
        )
        env._prev_path_heading_err = torch.tensor([0.5])
        return env

    monkeypatch.delenv("GO2W_DETOUR_REWARD", raising=False)
    goal_a = HeadingGoal()
    goal_b = HeadingGoal()
    legacy_env = make_env(goal_a)
    disabled_env = make_env(goal_b)
    legacy = rewards._heading_progress_to_path_legacy(legacy_env, "robot_goal", 1.5, 1.0, 0.2)
    disabled = rewards.heading_progress_to_path(disabled_env, "robot_goal", 1.5, 1.0, 0.2)
    torch.testing.assert_close(disabled, legacy, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        disabled_env._prev_path_heading_err,
        legacy_env._prev_path_heading_err,
        rtol=0.0,
        atol=0.0,
    )

    monkeypatch.setenv("GO2W_DETOUR_REWARD", "1")
    goal_a = HeadingGoal()
    goal_b = HeadingGoal()
    legacy_env = make_env(goal_a)
    enabled_env = make_env(goal_b)
    legacy = rewards._heading_progress_to_path_legacy(legacy_env, "robot_goal", 1.5, 1.0, 0.2)
    enabled = rewards.heading_progress_to_path(enabled_env, "robot_goal", 1.5, 1.0, 0.2)
    torch.testing.assert_close(enabled, legacy, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        enabled_env._prev_path_heading_err,
        legacy_env._prev_path_heading_err,
        rtol=0.0,
        atol=0.0,
    )

    goal_b.relaxed[0] = True
    goal_b.direction = torch.tensor([math.cos(1.0), math.sin(1.0)])
    frozen = rewards.heading_progress_to_path(enabled_env, "robot_goal", 1.5, 1.0, 0.2)
    assert float(frozen[0]) == pytest.approx(0.0)
    assert float(enabled_env._prev_path_heading_err[0]) == pytest.approx(1.0)

    goal_b.relaxed[0] = False
    goal_b.direction = torch.tensor([1.0, 0.0])
    switched = rewards.heading_progress_to_path(enabled_env, "robot_goal", 1.5, 1.0, 0.2)
    assert float(switched[0]) == pytest.approx(0.0), "relax→strict must not back-pay or charge"
    assert float(enabled_env._prev_path_heading_err[0]) == pytest.approx(0.0)


def test_r3_progress_lateral_and_blocked_standstill_are_gated(monkeypatch):
    from isaaclab_nav_task.navigation.mdp import rewards

    class RelaxGoal:
        def __init__(self):
            self.relaxed = torch.zeros(1, dtype=torch.bool)
            self.command_body = torch.tensor([[2.0, 0.0, 0.0, 1.1]])
            self.standstill_active = torch.tensor([1.0])

        def _get_unscaled_command(self):
            return self.command_body

        def get_relax_at_nearest(self):
            return self.relaxed

        def get_reward_path_local(self, horizon_m, num_points=None, include_start=True, raw_log_distance=False):
            del horizon_m, num_points, include_start, raw_log_distance
            return torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])

        def get_reward_relax_at_nearest(self):
            return self.relaxed

    goal = RelaxGoal()
    robot = SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=torch.tensor([[0.0, 0.8, 0.0]])))
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        scene={"robot": robot},
        command_manager=SimpleNamespace(get_term=lambda name: goal),
        step_dt=0.2,
        episode_length_buf=torch.tensor([3]),
    )

    monkeypatch.delenv("GO2W_DETOUR_REWARD", raising=False)
    rewards.progress_to_goal(env)
    goal.command_body = torch.tensor([[1.0, 0.0, 0.0, 0.7]])
    assert float(rewards.progress_to_goal(env)[0]) == pytest.approx(5.0)
    assert float(rewards.lateral_movement(env, ignore_when_relaxed=True)[0]) == pytest.approx(0.8)
    assert float(rewards.blocked_standstill_penalty(env)[0]) == pytest.approx(0.0)

    monkeypatch.setenv("GO2W_DETOUR_REWARD", "1")
    goal.relaxed[0] = True
    goal.command_body = torch.tensor([[0.5, 0.0, 0.0, 0.4]])
    assert float(rewards.progress_to_goal(env, ignore_when_relaxed=True)[0]) == pytest.approx(0.0)
    assert float(rewards.lateral_movement(env, ignore_when_relaxed=True)[0]) == pytest.approx(0.0)
    assert float(rewards.blocked_standstill_penalty(env)[0]) == pytest.approx(1.0)


def test_r4_rejoin_bonus_pays_once_after_advancing_past_a_block(monkeypatch):
    from isaaclab_nav_task.navigation.mdp import rewards

    class Pm:
        def __init__(self):
            self.passable = torch.tensor([False, False, True, True, False, True])
            self.s_track = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.2])

        def get_nearest_passable(self):
            return self.passable

    pm = Pm()
    pass_seq = pm.passable.clone()
    s_seq = pm.s_track.clone()
    goal = SimpleNamespace(paths_manager=pm)
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        step_dt=0.2,
        episode_length_buf=torch.tensor([5]),
        command_manager=SimpleNamespace(get_term=lambda name: goal),
    )
    monkeypatch.setenv("GO2W_DETOUR_REWARD", "1")
    # Drive the per-step state in order; only the third call (invalid -> valid, s_track advanced)
    # should pay. The fifth/sixth calls are an oscillation after payment and must not pay twice.
    for idx in range(6):
        pm.passable = pass_seq[idx : idx + 1]
        pm.s_track = s_seq[idx : idx + 1]
        out = rewards.rejoin_bonus(env, "robot_goal", bonus=0.5, min_block_steps=2, min_advance_m=0.1)
        if idx == 2:
            assert float(out[0]) == pytest.approx(0.5 / 0.2)
        else:
            assert float(out[0]) == pytest.approx(0.0)

    monkeypatch.delenv("GO2W_DETOUR_REWARD")
    pm.passable = torch.tensor([False])
    pm.s_track = torch.tensor([0.0])
    assert float(rewards.rejoin_bonus(env, "robot_goal")[0]) == pytest.approx(0.0)


def test_r4_rejoin_bonus_is_suppressed_when_r1_settlement_already_paid(monkeypatch):
    from isaaclab_nav_task.navigation.mdp import rewards

    class Pm:
        def __init__(self):
            self.jump_paid = torch.zeros(1)
            self.s_track = torch.zeros(1)

        def get_nearest_passable(self):
            return self.passable

        def get_last_settlement_diagnostics(self):
            return torch.tensor([False]), self.jump_paid, torch.zeros(1)

    def run_case(jump_paid_value):
        pm = Pm()
        goal = SimpleNamespace(paths_manager=pm)
        env = SimpleNamespace(
            num_envs=1,
            device="cpu",
            step_dt=0.2,
            episode_length_buf=torch.tensor([5]),
            command_manager=SimpleNamespace(get_term=lambda name: goal),
        )
        outs = []
        for passable, s_track, paid in (
            (False, 0.0, 0.0),
            (False, 0.0, 0.0),
            (True, 1.0, jump_paid_value),
        ):
            pm.passable = torch.tensor([passable])
            pm.s_track = torch.tensor([s_track])
            pm.jump_paid = torch.tensor([paid])
            outs.append(float(rewards.rejoin_bonus(env, "robot_goal", bonus=0.5, min_block_steps=2, min_advance_m=0.1)[0]))
        return outs

    monkeypatch.setenv("GO2W_DETOUR_REWARD", "1")
    assert run_case(1.0)[-1] == pytest.approx(0.0)
    assert run_case(0.0)[-1] == pytest.approx(0.5 / 0.2)
    monkeypatch.delenv("GO2W_DETOUR_REWARD")


def test_r4_rejoin_bonus_pays_on_world_path_active_episode(monkeypatch):
    """World-path active episodes get R4 as completion signal (continuous progress pays detour)."""
    from isaaclab_nav_task.navigation.mdp import rewards

    class Pm:
        def __init__(self):
            self.passable = torch.tensor([False])
            self.s_track = torch.tensor([0.0])

        def get_nearest_passable(self):
            return self.passable

        def get_last_settlement_diagnostics(self):
            return torch.tensor([True]), torch.tensor([1.0]), torch.zeros(1)

    pm = Pm()
    goal = SimpleNamespace(paths_manager=pm, world_path_active=lambda: torch.tensor([True]))
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        step_dt=0.2,
        episode_length_buf=torch.tensor([5]),
        command_manager=SimpleNamespace(get_term=lambda name: goal),
    )
    monkeypatch.setenv("GO2W_DETOUR_REWARD", "1")
    outs = []
    for passable, s_track in ((False, 0.0), (False, 0.0), (True, 1.0)):
        pm.passable = torch.tensor([passable])
        pm.s_track = torch.tensor([s_track])
        outs.append(float(rewards.rejoin_bonus(env, "robot_goal", bonus=0.5, min_block_steps=2, min_advance_m=0.1)[0]))
    assert outs[-1] == pytest.approx(0.5 / 0.2)
    assert outs[0] == pytest.approx(0.0) and outs[1] == pytest.approx(0.0)
    monkeypatch.delenv("GO2W_DETOUR_REWARD")


def test_v15_focus_goals_are_drawn_from_the_focus_region_and_spawns_from_outside():
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import PositionSampler

    n = 60
    valid = torch.ones(2, n, n, dtype=torch.bool)
    focus = torch.zeros(2, n, n, dtype=torch.bool)
    focus[0, 5:10, 5:10] = True  # terrain 0 has a focus region, terrain 1 does not

    sampler = PositionSampler(
        heights=torch.zeros(2, n, n),
        valid_mask=valid,
        platform_mask=torch.zeros_like(valid),
        terrain_size=n * 0.1,
        horizontal_scale=0.1,
        device=torch.device("cpu"),
        spawn_mask=valid,
        focus_mask=focus,
    )

    idx = torch.zeros(200, dtype=torch.long)
    gx, gy, _ = sampler.sample(idx, focus=torch.ones(200, dtype=torch.bool))
    # cells 5..9 map to [(i + 1) * 0.1 - n * 0.1 / 2] = [-2.4, -2.0]
    assert float(gx.min()) >= -2.45 and float(gx.max()) <= -1.95
    assert float(gy.min()) >= -2.45 and float(gy.max()) <= -1.95

    sx, sy, _ = sampler.sample_spawn(idx, focus=torch.ones(200, dtype=torch.bool))
    outside = ~((sx >= -2.45) & (sx <= -1.95) & (sy >= -2.45) & (sy <= -1.95))
    assert bool(outside.all()), "a focus episode must not spawn inside the pocket"

    # A tile without focus cells falls back to the ordinary table.
    idx1 = torch.ones(50, dtype=torch.long)
    gx1, _, _ = sampler.sample(idx1, focus=torch.ones(50, dtype=torch.bool))
    assert float(gx1.min()) < -2.45, "no focus cells -> ordinary goal sampling"



# ---------------------------------------------------------------------------
# v1.8: staged goal-dwell requirement
# ---------------------------------------------------------------------------


def test_v18_dwell_curriculum_raises_the_bar_only_after_the_policy_meets_it():
    """The bar starts at 3 steps, rises to 5 and 8, and never falls back or overshoots.

    Motivation (measured 2026-12-04): the final rule - inside the goal radius, body speed below
    0.25 m/s, 8 consecutive steps - was reachable by accident on the DreamWaQ low-level, whose
    low-command deadband (0.4 m/s commanded -> 0.014 m/s realised) made "nearly standing still" a
    wide slice of the action space. The rl_sar low-level tracks the command linearly, so the streak
    has to be *learned*; the v1.7 run sat at 0.018 completions for 200 iterations. Starting the bar
    low restores the discovery path without weakening what the policy is finally judged on.
    """
    from isaaclab_nav_task.navigation.mdp.curriculums import dwell_steps_curriculum

    class FakeTerm:
        required_steps_at_goal = 8
        dwell_stage_idx = None
        dwell_stage_episodes = 0
        dwell_run_ema = 0.0

    class FakeEnv:
        step_dt = 0.2
        device = "cpu"

        def __init__(self, term):
            self.command_manager = SimpleNamespace(get_term=lambda name: term)

    term = FakeTerm()
    env = FakeEnv(term)

    state = dwell_steps_curriculum(env, None)
    assert term.required_steps_at_goal == 3, "stage 1 must replace the fixed 8-step bar"
    assert state["dwell_stage"] == 1.0
    assert state["dwell_required_steps"] == 3.0

    # A policy that cannot hold the current bar must never be promoted, however long it trains.
    term.dwell_stage_episodes = 50_000
    term.dwell_run_ema = 0.30
    assert dwell_steps_curriculum(env, None)["dwell_stage"] == 1.0
    assert term.required_steps_at_goal == 3

    # Meeting the bar for long enough promotes exactly one stage and resets the episode budget.
    term.dwell_run_ema = 0.75
    state = dwell_steps_curriculum(env, None)
    assert state["dwell_stage"] == 2.0 and term.required_steps_at_goal == 5
    assert term.dwell_stage_episodes == 0
    assert dwell_steps_curriculum(env, None)["dwell_stage"] == 2.0, "no double promotion"

    term.dwell_stage_episodes = 50_000
    term.dwell_run_ema = 0.90
    state = dwell_steps_curriculum(env, None)
    assert state["dwell_stage"] == 3.0 and term.required_steps_at_goal == 8

    # The final bar is the historical rule and cannot be exceeded.
    term.dwell_stage_episodes = 50_000
    assert dwell_steps_curriculum(env, None)["dwell_stage"] == 3.0
    assert term.required_steps_at_goal == 8


def test_v18_dwell_bar_is_staged_by_hand_and_never_leaks_into_eval(monkeypatch):
    """v1.8 rev 4 - `GO2W_DWELL_STEPS` sets the training bar by hand; Play judges 3 steps (rev 8).

    Automatic promotion was measured to be a price cut, not a difficulty step: `goal_dwell_progress`
    pays `bonus / required_steps_at_goal` per new dwell step, so 3 -> 5 takes 8.33 -> 5.0 and the
    run collapsed (success 0.43 -> 0.07 within ~200 iterations). The promotion signal cannot be read
    under exploration noise either - at sigma ~0.6 an 8-step dwell completes in ~0.002 of sampled
    episodes, so the EMA stays low however good the mean policy is (deterministic: SR 0.530).
    """
    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV1p6,
        Go2WNavigationEnvCfg_PathAwareV1p6_PLAY,
    )
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import GOAL_DWELL_TIME_S

    monkeypatch.delenv("GO2W_DWELL_STEPS", raising=False)
    train = Go2WNavigationEnvCfg_PathAwareV1p6()
    assert train.commands.robot_goal.required_steps_at_goal is None, (
        "unset means the spec bar, derived from GOAL_DWELL_TIME_S"
    )
    assert int(round(GOAL_DWELL_TIME_S / (train.decimation * train.sim.dt))) == 8, (
        "the default dwell bar must stay the spec's 8 steps (1.5 s at 0.2 s/step)"
    )
    assert train.curriculum.dwell_steps_curriculum is None, "no automatic promotion"

    monkeypatch.setenv("GO2W_DWELL_STEPS", "4")
    staged = Go2WNavigationEnvCfg_PathAwareV1p6()
    assert staged.commands.robot_goal.required_steps_at_goal == 4, (
        "GO2W_DWELL_STEPS stages the training bar by hand"
    )

    play = Go2WNavigationEnvCfg_PathAwareV1p6_PLAY()
    assert play.commands.robot_goal.required_steps_at_goal == 3, (
        "evaluation judges the 3-step bar (rev 8); a staged training bar must not leak into it"
    )
    assert play.curriculum.dwell_steps_curriculum is None

    # The dwell price is back to `bonus / required_steps`; the piecewise variant was reverted.
    assert "shape_steps" not in staged.rewards.goal_dwell_progress.params
    assert staged.rewards.goal_dwell_progress.params["bonus"] == pytest.approx(25.0)

    # ...and the command term actually reads the override when it builds its counters.
    import inspect
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    src = inspect.getsource(RobotNavigationGoalCommand._init_tracking_buffers)
    assert 'getattr(self.cfg, "required_steps_at_goal", None)' in src, (
        "the bar override must reach `required_steps_at_goal` at env construction"
    )


def test_v18_stair_width_is_staged_by_hand_and_never_leaks_into_eval(monkeypatch):
    """v1.8 rev 6 - `GO2W_STAIR_WIDTH` widens the training staircase; Play always judges 1.35 m.

    The 1.35 m corridor is the deployment width, but with the PRM's 4-cell (0.4 m) padding it
    leaves only ~0.55 m of padded-free width. The measured stairs-only SR is 0.22, and 58 % of
    episodes time out with the robot frozen ~5.4 m short; widening to 2.0 m moves the failures
    from stalls to falls without solving them. A wider staircase first lets the policy learn a
    climbing gait, then the width is narrowed back to deployment by hand - exactly the same
    staging discipline as the dwell bar.
    """
    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV1p6,
        Go2WNavigationEnvCfg_PathAwareV1p6_PLAY,
    )

    monkeypatch.delenv("GO2W_STAIR_WIDTH", raising=False)
    train = Go2WNavigationEnvCfg_PathAwareV1p6()
    stairs = train.scene.terrain.terrain_generator.sub_terrains["stairs"]
    assert stairs.stair_width_m == pytest.approx(1.35)

    monkeypatch.setenv("GO2W_STAIR_WIDTH", "2.0")
    wide = Go2WNavigationEnvCfg_PathAwareV1p6()
    stairs = wide.scene.terrain.terrain_generator.sub_terrains["stairs"]
    assert stairs.stair_width_m == pytest.approx(2.0)

    play = Go2WNavigationEnvCfg_PathAwareV1p6_PLAY()
    play_stairs = play.scene.terrain.terrain_generator.sub_terrains["stairs"]
    assert play_stairs.stair_width_m == pytest.approx(1.35), (
        "a staged training width must never leak into evaluation"
    )


def test_v18_dwell_streak_includes_the_step_that_completes_it():
    """The streak must count the terminating step, or the promotion fraction caps at (bar-1)/bar.

    `at_goal_navigation` runs before `command_manager.compute` in `ManagerBasedRLEnv.step` (and
    `_reset_idx` runs between them), so at reset time `Metrics/robot_goal/dwell_run_max` is one step
    behind the live `steps_at_goal`. Reading the metric alone recorded every completing episode as
    `bar - 1`: measured on the v1.8 run at iteration 1000, the curriculum EMA read 0.37 at a 3-step
    bar while `early_termination` reported 48 % of episodes completing, so `promote_frac` was
    effectively 90 % and stage 1 never advanced.
    """
    import inspect

    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    src = inspect.getsource(RobotNavigationGoalCommand.reset)
    assert 'torch.maximum(self.metrics["dwell_run_max"], self.steps_at_goal)' in src, (
        "the episode's streak must take the max with the live counter"
    )
    assert src.index("self.steps_at_goal") < src.index("_resample(env_ids)"), (
        "the streak must be captured before `_resample` zeroes `steps_at_goal`"
    )
    assert "episode_length_buf[env_ids] > 0" in src, (
        "the startup `env.reset()` has not run a step and must not count toward `min_episodes`"
    )


def ten_step_stair_height_map(n: int = 200, x0: int = 60, y0: int = 40, y1: int = 160) -> np.ndarray:
    """Go2W v1.6 stairs: 10 rises of 0.2 m (40 units) on 0.3 m treads, platform at 2.0 m (400).

    Corridor walls sit at 300 units (1.5 m) - deliberately *below* the platform, because that is the
    real geometry: the stairway tops out higher than the walls beside it.
    """
    h = np.zeros((n, n), dtype=np.int16)
    h[:, :y0] = WALL
    h[:, y1:] = WALL
    for k in range(10):
        h[x0 + 3 * k : x0 + 3 * (k + 1), :] = 40 * (k + 1)
    h[x0 + 30 :, :] = 400
    return h


def make_prm_with_obstacle_mask(height_map: np.ndarray, obstacle_mask: np.ndarray) -> Prm:
    """`make_prm_from_height_map`, but with the generator's obstacle mask (the real code path)."""
    prm = make_prm_from_height_map(height_map)
    prm.obstacle_mask = torch.from_numpy(obstacle_mask.astype(bool))
    prm.compute_free_mask()
    prm._free_np = prm.free_mask.numpy()
    prm.compute_clearance_map()
    return prm


def test_v18_ten_step_stair_platform_is_free_and_reachable():
    """v1.8 - a 10-step Go2W staircase tops out at 1.55-1.98 m, above `PLATFORM_MAX` (1.025 m).

    The free mask used to cap every tile at `THRESHOLDS.PLATFORM_MAX`, which is the height of the
    *5-step* staircase the constant was written for. On the real Go2W terrain 100 % of platform
    cells and 74 % of the walkable stair cells therefore fell outside the free mask (2026-12-07):
    the roadmap sampled no nodes above 1.025 m, A* could not connect the ground to a platform goal,
    `GlobalPath` fell back to a straight start->goal segment (the "straight line through the
    staircase" seen in the viewer) and every segment up there was flagged invalid/relaxed (the
    stairs `invalid_frac` of 0.64). With the generator's obstacle mask present the mask is the
    authority on what blocks, so no absolute height ceiling may be applied.
    """
    h = ten_step_stair_height_map()
    prm = make_prm_with_obstacle_mask(h, obstacle_mask=(h == WALL))

    platform = (h == 400)[30:180, 50:150]
    assert platform.any()
    assert prm._free_np[30:180, 50:150][platform].all(), (
        "every platform cell must be free - the platform is walkable, only walls block"
    )
    assert prm.clearance_at((120, 100)) > 0.3, (
        f"platform clearance was {prm.clearance_at((120, 100)):.2f} m"
    )
    # The whole flight, ground -> platform, must be passable for the 0.31 m body radius.
    assert prm.segment_passable(np.array([20.0, 100.0, 0.0]), np.array([160.0, 100.0, 0.0]), 0.31)


def test_v18_stairs_tiles_never_get_pits():
    """v1.8 - `_add_stairs` used `make_random_obstacle`, which picks a pit 15 % of the time.

    Result on the real generator: 20/20 stairs tiles contained a 0.75-2.25 m deep hole, one of them
    0.1 m from the platform edge (2026-12-07). A stairs tile is for the staircase; pits belong to
    the `pits` sub-terrain.
    """
    from isaaclab_nav_task.terrains.hf_terrains_maze import StairGenerator, TerrainData, _add_stairs

    cfg = SimpleNamespace(grid_size=(15, 15), center_clear_half_cells=0)
    gen = StairGenerator(
        wall_height=300,
        vertical_scale=0.005,
        num_steps=10,
        cell_pixels=30,
        step_height=0.18,
        side_walls=True,
        stair_width_m=1.35,
        horizontal_scale=0.1,
    )
    for seed in range(20):
        terrain = TerrainData.create(300, 300)
        _add_stairs(
            np.random.default_rng(seed),
            terrain,
            cfg,
            difficulty=0.8,
            wall_height=300,
            cell_pixels=20,
            stair_gen=gen,
        )
        assert int((terrain.heights < 0).sum()) == 0, (
            f"seed {seed}: stairs tile contains a pit ({int((terrain.heights < 0).sum())} cells)"
        )


def test_v18_a_star_failure_path_pays_no_progress():
    """v1.8 - when A* cannot connect spawn and goal the path is a straight fallback.

    Following that line is exactly what walks the robot into a wall or off a stair platform, and the
    policy has no way to tell the fallback from a real plan. Measured 2026-12-07: on stairs tiles the
    free mask cut every walkable cell above 1.025 m, so A* failed constantly and the "path" was a
    straight line through the staircase. Such a path may not pay progress at all.
    """
    points = straight_points(length_m=20.0)

    def walk(mp, a_star_failed: bool) -> float:
        """Ten 0.3 m steps (the tracker's sync rate is 1 m/step, so a single 3 m jump pays nothing)."""
        mp.a_star_failed[:] = a_star_failed
        place(mp, 0.0)
        mp._v2_path_metrics()
        total = 0.0
        for k in range(1, 11):
            place(mp, 0.3 * k)
            _, paid = mp._v2_path_metrics()
            total += float(paid)
        return total

    assert walk(make_multi_path(points), False) == pytest.approx(3.0, abs=0.2), (
        "the walk must pay on a real path"
    )
    assert walk(make_multi_path(points), True) == pytest.approx(0.0), (
        "a straight fallback path must not pay progress"
    )


def test_v18_grid_astar_fallback_when_prm_disconnects(monkeypatch):
    """v1.8-rev12 - a narrow gap the sparse PRM missed must get a real path, not a straight line.

    With 1.5 m node spacing no roadmap node lands in the 0.8 m doorway, so PRM A* cannot cross the
    wall even though the free grid can. The grid A* fallback must find the doorway route instead of
    handing the policy a straight segment through the wall.
    """
    monkeypatch.setenv("GO2W_ASTAR_MODE", "grid_fallback")
    prm = make_prm(make_height_map())
    index = build_grid_roadmap(prm, spacing=15)
    prm.cfg.start_idx = index[(15, 15)]
    prm.cfg.goal_idx = index[(60, 180)]  # opposite sides of the wall at y=100
    path = GlobalPath(v2_cfg(), env_id=0, prm=prm)
    path.find_path()

    assert path.a_star_failed is False
    assert path.a_star_grid_fallback is True
    pts = np.array([(p[0], p[1]) for p in path.path])
    cross = pts[np.argmin(np.abs(pts[:, 1] - 100))]  # wall row
    assert 96 <= cross[0] <= 104, f"the fallback must use the doorway, crossed the wall at x={cross[0]:.1f}"
    # the route detours to the door instead of following the straight start->goal chord
    straight_x = 15 + (pts[:, 1] - 15) * (60 - 15) / (180 - 15)
    assert np.max(np.abs(pts[:, 0] - straight_x)) > 2.0


def test_astar_mode_defaults_to_prm_only(monkeypatch):
    from isaaclab_nav_task.navigation.mdp.navigation.path_generator import astar_mode

    monkeypatch.delenv("GO2W_ASTAR_MODE", raising=False)
    assert astar_mode() == "prm_only"
    monkeypatch.setenv("GO2W_ASTAR_MODE", "grid_fallback")
    assert astar_mode() == "grid_fallback"


def test_prm_only_mode_disables_grid_astar_fallback(monkeypatch):
    """`GO2W_ASTAR_MODE=prm_only` must leave a failed PRM search as failed.

    This is the isolation arm for the path-distribution experiment: the cell-grid repair is useful
    for general training, but it creates a different episode set. PRM-only must not silently turn a
    failed PRM search into a paid path.
    """
    monkeypatch.setenv("GO2W_ASTAR_MODE", "prm_only")
    prm = make_prm(make_height_map())
    index = build_grid_roadmap(prm, spacing=15)
    prm.cfg.start_idx = index[(15, 15)]
    prm.cfg.goal_idx = index[(60, 180)]
    path = GlobalPath(v2_cfg(), env_id=0, prm=prm)
    path.find_path()

    assert path.a_star_failed is True
    assert path.a_star_grid_fallback is False


def test_v18_straight_fallback_only_for_sealed_pockets(monkeypatch):
    """v1.8-rev12 - when the free grid is disconnected too, the straight fallback stays."""
    monkeypatch.setenv("GO2W_ASTAR_MODE", "grid_fallback")
    height = make_height_map()
    height[:, height.shape[1] // 2] = WALL  # seal the doorway (the wall is the y=100 row)
    prm = make_prm(height)
    index = build_grid_roadmap(prm, spacing=15)
    prm.cfg.start_idx = index[(15, 15)]
    prm.cfg.goal_idx = index[(60, 180)]
    path = GlobalPath(v2_cfg(), env_id=0, prm=prm)
    path.find_path()

    assert path.a_star_failed is True
    assert path.a_star_grid_fallback is False


def test_v18_stair_height_is_staged_by_hand_and_never_leaks_into_eval(monkeypatch):
    """v1.8 rev 7 - the step height can be lowered for training, but Play keeps 0.15-0.20 m.

    Deployment has 0.15-0.20 m steps. Training can start on a lower band (`GO2W_STAIR_STEP_MIN` /
    `_MAX`, e.g. 0.10-0.12 m) to find out whether the policy can learn a climbing gait at all; the
    width stays at deployment (1.35 m). A staged shell must not make the evaluation staircase
    easier than the one the robot will meet.
    """
    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV1p6,
        Go2WNavigationEnvCfg_PathAwareV1p6_PLAY,
    )

    monkeypatch.delenv("GO2W_STAIR_STEP_MIN", raising=False)
    monkeypatch.delenv("GO2W_STAIR_STEP_MAX", raising=False)
    stairs = Go2WNavigationEnvCfg_PathAwareV1p6().scene.terrain.terrain_generator.sub_terrains["stairs"]
    assert stairs.stair_step_height_min == pytest.approx(0.15)
    assert stairs.stair_step_height_max == pytest.approx(0.20)

    monkeypatch.setenv("GO2W_STAIR_STEP_MIN", "0.10")
    monkeypatch.setenv("GO2W_STAIR_STEP_MAX", "0.12")
    easy = Go2WNavigationEnvCfg_PathAwareV1p6().scene.terrain.terrain_generator.sub_terrains["stairs"]
    assert easy.stair_step_height_min == pytest.approx(0.10)
    assert easy.stair_step_height_max == pytest.approx(0.12)
    assert easy.stair_width_m == pytest.approx(1.35), "height staging must not widen the corridor"

    play_stairs = (
        Go2WNavigationEnvCfg_PathAwareV1p6_PLAY().scene.terrain.terrain_generator.sub_terrains["stairs"]
    )
    assert play_stairs.stair_step_height_min == pytest.approx(0.15)
    assert play_stairs.stair_step_height_max == pytest.approx(0.20), (
        "a staged training height must never leak into evaluation"
    )


def test_play_stair_step_height_override_is_explicit():
    """play.py --stair_step_min/--stair_step_max is the only way to move Play off deployment."""
    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV1p6_VIEW,
        apply_stair_step_height_override,
    )

    view = Go2WNavigationEnvCfg_PathAwareV1p6_VIEW()
    stairs = apply_stair_step_height_override(view, step_min=0.10, step_max=0.12)
    assert stairs.stair_step_height_min == pytest.approx(0.10)
    assert stairs.stair_step_height_max == pytest.approx(0.12)
    assert stairs.stair_width_m == pytest.approx(1.35), "the override only touches step height"

    default_view = Go2WNavigationEnvCfg_PathAwareV1p6_VIEW()
    default_stairs = apply_stair_step_height_override(default_view)
    assert default_stairs.stair_step_height_min == pytest.approx(0.15)
    assert default_stairs.stair_step_height_max == pytest.approx(0.20)

    with pytest.raises(ValueError):
        apply_stair_step_height_override(
            Go2WNavigationEnvCfg_PathAwareV1p6_VIEW(), step_min=0.20, step_max=0.10
        )


def test_v18_play_judges_the_three_step_bar(monkeypatch):
    """v1.8 rev 8 - Play/Eval judge 3 steps; deployment hard-stops on localization.

    The 8-step (1.5 s) dwell was a stand-in for "the robot really arrived". Deployment stops the
    policy from the localization estimate instead, so the bar is parked at 3 steps in both training
    and evaluation. A shell that still exports `GO2W_DWELL_STEPS` must not leak into Play.
    """
    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV1p6_PLAY,
    )

    monkeypatch.setenv("GO2W_DWELL_STEPS", "6")
    play = Go2WNavigationEnvCfg_PathAwareV1p6_PLAY()
    assert play.commands.robot_goal.required_steps_at_goal == 3


def test_phase3_episode_blocker_requires_a_full_world_route():
    """2026-12-14: the local detour is not enough - the whole spawn->goal route must be passable.

    A wide corridor at the prop location, with a 0.4 m pinch elsewhere on the nominal line: the
    local H_world A* passes, the full-route one does not, so no prop may be placed.
    """
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        select_episode_blocker_vertex,
    )

    xs = np.linspace(20, 180, 15)
    path_h = np.stack([xs, np.full_like(xs, 20.0), np.zeros_like(xs)], axis=1)
    path_w = path_h * np.array([H_SCALE, H_SCALE, 0.0])

    heights = np.full((200, 200), WALL, dtype=np.int16)
    heights[:, 5:35] = FREE  # 3.0 m corridor, wide enough for the local side detour
    heights[30:40, :] = WALL  # pinch wall across the only corridor
    heights[30:40, 19:23] = FREE  # 0.4 m gap: connected at 0 m, impassable at body clearance
    prm = make_prm(heights)
    prm.height_map = torch.from_numpy(heights.copy())

    assert select_episode_blocker_vertex(SimpleNamespace(prm=prm), path_h, path_w) is None


def test_world_astar_path_returns_a_route():
    prm = _corridor_prm(5, 35)
    foot = np.zeros_like(prm._world_free_np, dtype=bool)
    foot[95:105, 15:25] = True
    path = prm.world_astar_path(
        np.array([20.0, 20.0]), np.array([180.0, 20.0]), foot, clearance_m=0.31
    )
    assert path is not None
    assert path.shape[1] == 3
    assert np.allclose(path[0, :2], [20.0, 20.0], atol=1.0)
    assert np.allclose(path[-1, :2], [180.0, 20.0], atol=1.0)


def _world_path_cost_m(cells) -> float:
    arr = np.asarray(cells, dtype=np.float64)[:, :2]
    return float(np.hypot(*np.diff(arr, axis=0).T).sum() * H_SCALE)


def _assert_world_path_valid(prm: Prm, cells, start, goal, clearance_m: float = 0.31) -> None:
    """Every step of a full cell path must satisfy the exact `Prm.world_astar_path` constraints."""
    free = prm._world_free_np & ~prm._padding_np
    clear_distance = getattr(prm, "_world_padded_clearance_m", None)
    if clear_distance is None or clear_distance.shape != free.shape:
        from scipy.ndimage import distance_transform_edt

        clear_distance = distance_transform_edt(free) * prm.h_scale
    clear = clear_distance >= clearance_m
    rows, cols = prm._world_height_np.shape
    s = (int(round(float(start[0]))), int(round(float(start[1]))))
    g = (int(round(float(goal[0]))), int(round(float(goal[1]))))

    def ok(cell):
        x, y = cell
        if x < 0 or y < 0 or x >= rows or y >= cols or not free[x, y]:
            return False
        return bool(clear[x, y]) or cell == s or cell == g

    cells = [(int(c[0]), int(c[1])) for c in cells]
    assert cells[0] == s and cells[-1] == g
    assert ok(cells[0]) and ok(cells[-1])
    max_dh = float(prm.cfg.max_height_diff)
    for i in range(1, len(cells)):
        px, py = cells[i - 1]
        x, y = cells[i]
        assert ok((x, y))
        assert abs(float(prm._world_height_np[px, py]) - float(prm._world_height_np[x, y])) <= max_dh
        if x != px and y != py:
            assert ok((x, py)) and ok((px, y)), "diagonal step cuts a non-passable corner"


def test_world_astar_fast_path_matches_python_cost_and_constraints():
    """The numba fast path must keep the exact no-footprint cost and feasibility contract."""
    from isaaclab_nav_task.navigation.mdp.navigation import prm as prm_module

    if prm_module._get_numba_world_astar() is None:
        pytest.skip("numba unavailable; P/world_astar_path uses the Python fallback")
    prm = make_prm(make_height_map())
    start, goal = np.array([10.0, 10.0]), np.array([190.0, 190.0])
    ref_cells = prm._world_astar_python(start, goal, None, clearance_m=0.31, decimate=False)
    fast_cells = prm._world_astar_fast_raw(start, goal, clearance_m=0.31)
    assert isinstance(ref_cells, list), type(ref_cells)
    assert isinstance(fast_cells, list), (type(fast_cells), fast_cells)
    assert _world_path_cost_m(fast_cells) == pytest.approx(_world_path_cost_m(ref_cells), abs=1e-6)
    _assert_world_path_valid(prm, ref_cells, start, goal)
    _assert_world_path_valid(prm, fast_cells, start, goal)
    fast = prm.world_astar_path(start, goal, None, clearance_m=0.31)
    assert fast is not None and fast.shape[1] == 3
    assert np.allclose(fast[0, :2], start) and np.allclose(fast[-1, :2], goal)


def test_world_astar_falls_back_to_python_without_numba(monkeypatch):
    from isaaclab_nav_task.navigation.mdp.navigation import prm as prm_module

    prm = make_prm(make_height_map())
    start, goal = np.array([10.0, 10.0]), np.array([190.0, 190.0])
    ref = prm._world_astar_python(start, goal, None, clearance_m=0.31)
    assert ref is not None
    monkeypatch.setattr(prm_module, "_NUMBA_WORLD_ASTAR_TRIED", True)
    monkeypatch.setattr(prm_module, "_NUMBA_WORLD_ASTAR", None)
    path = prm.world_astar_path(start, goal, None, clearance_m=0.31)
    assert path is not None
    assert np.array_equal(path, ref)
    _assert_world_path_valid(prm, prm._world_astar_python(start, goal, None, clearance_m=0.31, decimate=False), start, goal)


def test_world_path_tracker_tracks_progress_and_encodes():
    from isaaclab_nav_task.navigation.mdp.navigation.path_generator import WorldPathTracker

    device = torch.device("cpu")
    tracker = WorldPathTracker(2, 64, device)
    xs = torch.linspace(0.0, 10.0, 41)
    points = torch.stack([xs, torch.zeros_like(xs), torch.zeros_like(xs)], dim=-1)
    tracker.set(0, points)
    assert bool(tracker.active[0]) and not bool(tracker.active[1])

    def update(x: float, inactive_xy=(5.0, 5.0)):
        robot = torch.tensor([[x, 0.0, 0.0], [inactive_xy[0], inactive_xy[1], 0.0]])
        inv_pos = -robot.clone()
        inv_rot = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
        tracker.update(inv_pos, inv_rot, robot)

    update(0.0)
    assert float(tracker.distance[0]) < 1e-3
    assert float(tracker.progress[0]) == pytest.approx(0.0, abs=1e-6)

    update(1.0)
    assert float(tracker.progress[0]) == pytest.approx(1.0, abs=1e-3)
    update(2.0)
    assert float(tracker.progress[0]) == pytest.approx(1.0, abs=1e-3)

    glob = tracker.encode_global(15)
    assert glob.shape == (2, 15, 4)
    # The route starts behind the robot (x=0 vs x=2), so only the end point must point +x; all
    # directions are unit vectors and the straight line has zero y/z.
    assert torch.allclose(glob[0, -1, :2], torch.tensor([1.0, 0.0]), atol=1e-2)
    assert torch.allclose(glob[0, :, :3].norm(dim=-1), torch.ones(15), atol=1e-3)
    assert torch.allclose(glob[0, :, 1:3], torch.zeros(15, 2), atol=1e-2)

    local = tracker.encode_local(2.0, 5, False, raw_log_distance=True)
    assert local.shape == (2, 5, 4)
    distances = local[0, :, 3].exp() - 1.0
    assert torch.allclose(distances, torch.tensor([0.4, 0.8, 1.2, 1.6, 2.0]), atol=1e-3)


# ---------------------------------------------------------------------------
# World-path tracker: step timing, payment gate, CONT_TOL and S1b (2026-12-15)
# ---------------------------------------------------------------------------


def _world_tracker(monkeypatch=None, gate_m=0.8, **kwargs):
    from isaaclab_nav_task.navigation.mdp.navigation.path_generator import WorldPathTracker

    if monkeypatch is not None:
        monkeypatch.delenv("GO2W_S1B_DISPLACEMENT_CAP", raising=False)
    return WorldPathTracker(1, 64, torch.device("cpu"), gate_m=gate_m, **kwargs)


def _straight_10m():
    xs = torch.linspace(0.0, 10.0, 41)
    return torch.stack([xs, torch.zeros_like(xs), torch.zeros_like(xs)], dim=-1)


def _wp_update(tracker, x, y=0.0):
    robot = torch.tensor([[x, y, 0.0]])
    inv_pos = -robot.clone()
    inv_rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    tracker.update(inv_pos, inv_rot, robot)


def _wp_refresh(tracker, x, y=0.0):
    robot = torch.tensor([[x, y, 0.0]])
    inv_pos = -robot.clone()
    inv_rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    tracker.refresh_frame(inv_pos, inv_rot)


def test_world_path_refresh_frame_does_not_consume_step_progress():
    """The reset-placement frame refresh must not zero or advance the per-step progress.

    Regression: `_sample_and_place` called the stateful `update` on the whole batch and
    `_update_command` called it again later in the same step. The second call saw zero movement
    and overwrote `progress` with 0 for every active env whenever any env reset (~every step at
    1046 envs), so the world-path progress reward was effectively always zero.
    """
    tracker = _world_tracker()
    tracker.set(0, _straight_10m())
    _wp_update(tracker, 0.2)
    assert float(tracker.progress[0]) == pytest.approx(0.2, abs=1e-5)

    # A reset of another env happens mid-step: only the body-frame transform is refreshed.
    _wp_refresh(tracker, 0.3)
    assert float(tracker.progress[0]) == pytest.approx(0.2, abs=1e-5)
    assert float(tracker.s_track[0]) == pytest.approx(0.2, abs=1e-5)

    # The single stateful update at the end of the step pays the new advance.
    _wp_update(tracker, 0.3)
    assert float(tracker.progress[0]) == pytest.approx(0.1, abs=1e-5)


def test_world_path_payment_respects_the_gate_and_contact_tolerance():
    tracker = _world_tracker(gate_m=0.8)
    tracker.set(0, _straight_10m())
    # Far outside the 0.8 m corridor: projection progresses but no metres are paid, and the
    # reward frontier ratchets (leaving the path never earns retroactive credit).
    _wp_update(tracker, 1.0, y=2.0)
    assert float(tracker.progress[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(tracker.s_track[0]) == pytest.approx(1.0, abs=1e-5)

    # A 1.6 m projection jump in one step exceeds CONT_TOL (0.5 m): no payment.
    tracker2 = _world_tracker(gate_m=0.8)
    tracker2.set(0, _straight_10m())
    _wp_update(tracker2, 0.0)
    _wp_update(tracker2, 1.6)
    assert float(tracker2.progress[0]) == pytest.approx(0.0, abs=1e-6)


def test_world_path_payment_uses_the_s1b_displacement_cap(monkeypatch):
    """A U-shaped route folded into 2 cm: a 2 cm body step must not pay 1 m of projection arc."""
    u_path = torch.tensor(
        [[0.0, 0.0, 0.0], [0.7, 0.0, 0.0], [0.7, 0.02, 0.0], [0.0, 0.02, 0.0]],
        dtype=torch.float32,
    )
    tracker = _world_tracker(monkeypatch)
    tracker.set(0, u_path)
    _wp_update(tracker, 0.0, 0.0)
    _wp_update(tracker, 0.0, 0.02)
    assert float(tracker.progress[0]) == pytest.approx(0.05, abs=1e-5)

    monkeypatch.setenv("GO2W_S1B_DISPLACEMENT_CAP", "0")
    from isaaclab_nav_task.navigation.mdp.navigation.path_generator import WorldPathTracker

    off = WorldPathTracker(1, 64, torch.device("cpu"))
    off.set(0, u_path)
    _wp_update(off, 0.0, 0.0)
    _wp_update(off, 0.0, 0.02)
    assert float(off.progress[0]) == pytest.approx(1.0, abs=1e-5)


def test_world_path_is_cleared_on_every_placement_attempt(monkeypatch):
    """A failed placement attempt must not leave its H_world route active for a retry."""
    from types import SimpleNamespace

    from isaaclab_nav_task.navigation.mdp.navigation import path_generator
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        RobotNavigationGoalCommand,
    )
    from isaaclab_nav_task.navigation.mdp.navigation.path_generator import WorldPathTracker

    class AssetProbe:
        def write_root_pose_to_sim(self, poses, env_ids):
            pass

        def write_root_velocity_to_sim(self, velocities, env_ids):
            pass

    class SceneProbe:
        def __init__(self, terrain):
            self.terrain = terrain

        def __getitem__(self, name):
            assert name == "episode_blocker"
            return AssetProbe()

    xs = np.linspace(20, 180, 15)
    path_h = np.stack([xs, np.full_like(xs, 20.0), np.zeros_like(xs)], axis=1)
    path_w = path_h * np.array([H_SCALE, H_SCALE, 0.0])
    gp = SimpleNamespace(prm=_corridor_prm(5, 35), path=path_h.tolist())
    tracker = WorldPathTracker(1, 16, torch.device("cpu"))
    tracker.set(0, torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))
    assert bool(tracker.active[0])

    cmd = RobotNavigationGoalCommand.__new__(RobotNavigationGoalCommand)
    cmd._env = SimpleNamespace(device="cpu")
    cmd._debug_vis_handle = None
    cmd._episode_blocker_enabled = True
    cmd.world_paths = tracker
    cmd.paths_manager = SimpleNamespace(
        paths=[gp],
        paths_w=torch.tensor(path_w[None], dtype=torch.float32),
        mark_episode_blocker=lambda env_ids, vertices, blocker_xy, cfg, blocker_sizes_m=None: None,
    )
    terrain = SimpleNamespace(
        _height_field_door_points=torch.full((1, 2, 4), -1.0),
        # Stairs tile -> ineligible for a blocker; this attempt places nothing.
        _height_field_stair_mask=torch.ones((1, 200, 200), dtype=torch.bool),
        _height_field_visual=torch.zeros((1, 200, 200), dtype=torch.int16),
        _height_field_blocker_eligible=torch.tensor([[True]]),
    )
    cmd.env = SimpleNamespace(scene=SceneProbe(terrain))
    cmd.cfg = SimpleNamespace(
        path_cfg=v2_cfg(block_prob_start=1.0, block_prob_end=1.0, block_prob_ramp_iters=1)
    )
    path_generator.set_path_curriculum_iteration(4000)
    monkeypatch.setattr(path_generator.torch, "rand", lambda shape, device: torch.zeros(shape))

    cmd._place_episode_blocker(torch.tensor([0]), torch.tensor([0]))
    assert not bool(tracker.active[0])


# ---------------------------------------------------------------------------
# Training-side per-terrain / per-blocker success buckets
# ---------------------------------------------------------------------------


def test_bucket_success_tracker_uses_a_fixed_rolling_window():
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import BucketSuccessTracker

    tracker = BucketSuccessTracker(window_episodes=4)
    assert tracker.count("stairs") == 0
    assert tracker.rate("stairs") == 0.0, "empty bucket reports 0 rate with n=0"
    assert tracker.count("blocker_near") == 0

    for outcome in (True, False, True, True, False):
        tracker.record("stairs", outcome)
    # Window 4 keeps the last four: [False, True, True, False] -> 0.5
    assert tracker.count("stairs") == 4
    assert tracker.rate("stairs") == pytest.approx(0.5)
    # Buckets are independent.
    tracker.record("blocker", True)
    assert tracker.rate("blocker") == pytest.approx(1.0)
    assert tracker.rate("stairs") == pytest.approx(0.5)


def test_classify_terrain_tiles_matches_the_eval_bucket_rules():
    from types import SimpleNamespace

    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import classify_terrain_tiles

    heights = torch.zeros((5, 20, 20), dtype=torch.int16)
    heights[2] = -5          # pits: below ground
    heights[3, :, :10] = 50  # maze: 50 % wall cells (> 10)
    platform = torch.zeros((5, 20, 20), dtype=torch.bool)
    platform[1, :5, :2] = True  # 10/400 = 0.025 -> stairs
    door = torch.full((5, 2, 2), -1.0)
    door[0, 0, 0] = 5
    terrain = SimpleNamespace(
        _height_field_visual=heights,
        _height_field_platform_mask=platform,
        _height_field_door_points=door,
    )
    assert classify_terrain_tiles(terrain) == ["doors", "stairs", "pits", "maze", "non_maze"]
    assert classify_terrain_tiles(SimpleNamespace()) == ["all"]


def test_goal_command_assigns_and_records_terrain_and_blocker_success_buckets():
    from types import SimpleNamespace

    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        BucketSuccessTracker,
        RobotNavigationGoalCommand,
        SuccessRateTracker,
    )

    cmd = RobotNavigationGoalCommand.__new__(RobotNavigationGoalCommand)
    cmd._env = SimpleNamespace(num_envs=5, device=torch.device("cpu"))
    cmd._debug_vis_handle = None
    cmd._terrain_class_labels = ["stairs", "stairs", "maze", "non_maze", "non_maze"]

    # Stairs classification + flat/up/down elevation split + blocker path mask.
    paths_w = torch.zeros((5, 15, 3))
    paths_w[1, -1, 2] = 1.5   # env1 stairs up
    paths_w[3, -1, 2] = -0.8  # env3 stairs down; env0 stairs flat
    blocker_mask = torch.zeros((5, 14), dtype=torch.bool)
    blocker_mask[1, 3] = True
    blocker_mask[3, 4] = True
    blocker_mask[4, 5] = True
    cmd.paths_manager = SimpleNamespace(paths_w=paths_w, world_blocker_mask=blocker_mask)
    cmd._episode_is_stairs = torch.zeros(5, dtype=torch.bool)
    cmd._episode_stairs_dir = torch.zeros(5, dtype=torch.long)
    cmd._episode_has_blocker = torch.zeros(5, dtype=torch.bool)
    cmd._episode_has_invalid_path = torch.zeros(5, dtype=torch.bool)
    cmd._episode_case_b_teacher = torch.zeros(5, dtype=torch.bool)
    cmd._assign_success_buckets(torch.arange(5), torch.tensor([0, 0, 2, 1, 4]))
    assert cmd._episode_is_stairs.tolist() == [True, True, False, True, False]
    assert cmd._episode_stairs_dir.tolist() == [0, 1, 0, 2, 0]
    assert cmd._episode_has_blocker.tolist() == [False, True, False, True, True]

    # Record finished episodes: outcome comes from SuccessRateTracker, startup env (buf 0) skipped.
    cmd.env = SimpleNamespace(episode_length_buf=torch.tensor([10.0, 20.0, 0.0, 5.0, 7.0]))
    cmd.success_tracker = SuccessRateTracker(5, torch.device("cpu"), buffer_size=3)
    cmd.success_tracker.record_result(
        torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0]), torch.tensor([0, 1, 3, 4])
    )
    cmd._success_buckets = BucketSuccessTracker(window_episodes=10)
    cmd.metrics = {}
    for bucket in BucketSuccessTracker.BUCKETS:
        cmd.metrics[f"success_{bucket}"] = torch.zeros(5)
        cmd.metrics[f"n_{bucket}"] = torch.zeros(5)
    cmd._diag_blocked_steps = torch.tensor([0.0, 4.0, 0.0, 2.0, 1.0])
    cmd._diag_block_dist_min = torch.tensor([float("inf"), 1.5, float("inf"), 3.0, 0.5])
    cmd._episode_has_invalid_path = torch.zeros(5, dtype=torch.bool)

    cmd._record_success_buckets(torch.arange(5))
    # stairs: env0 flat success, env1 up fail, env3 down success; startup env2 (maze) skipped.
    assert cmd._success_buckets.count("stairs") == 3
    assert cmd._success_buckets.rate("stairs") == pytest.approx(2.0 / 3.0)
    assert cmd._success_buckets.count("stairs_flat") == 1
    assert cmd._success_buckets.rate("stairs_flat") == pytest.approx(1.0)
    assert cmd._success_buckets.count("stairs_up") == 1
    assert cmd._success_buckets.rate("stairs_up") == pytest.approx(0.0)
    assert cmd._success_buckets.count("stairs_down") == 1
    assert cmd._success_buckets.rate("stairs_down") == pytest.approx(1.0)
    # blocker: env1 fail, env3 success, env4 fail -> 1/3; near requires dist<2 m (env1, env4)
    assert cmd._success_buckets.count("blocker") == 3
    assert cmd._success_buckets.rate("blocker") == pytest.approx(1.0 / 3.0)
    assert cmd._success_buckets.count("blocker_near") == 2
    assert cmd._success_buckets.rate("blocker_near") == pytest.approx(0.0)
    # no_blocker: env0 success only (startup env2 skipped; env1/3/4 have blocker paths)
    assert cmd._success_buckets.count("no_blocker") == 1
    assert cmd._success_buckets.rate("no_blocker") == pytest.approx(1.0)
    assert cmd.metrics["success_stairs"][0].item() == pytest.approx(2.0 / 3.0)
    assert cmd.metrics["n_blocker"][4].item() == pytest.approx(3.0)


def test_case_b_teacher_seeds_clean_world_route_for_invalid_paths():
    """Case B invalid/noisy nominal paths get a clean world A* teacher route; case A is untouched."""
    from types import SimpleNamespace

    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand
    from isaaclab_nav_task.navigation.mdp.navigation.path_generator import WorldPathTracker

    class PrmProbe:
        def __init__(self):
            self.calls = []

        def local_world_reference_path(self, path_h, extra_obstacle_mask=None, clearance_m=0.31, tube_radius_m=2.0):
            self.calls.append((np.asarray(path_h, dtype=np.float64), extra_obstacle_mask, clearance_m, tube_radius_m))
            # clean route with a bend around a wall
            return np.array([[20.0, 20.0, 0.0], [20.0, 40.0, 0.0], [180.0, 40.0, 0.0], [180.0, 20.0, 0.0]])

        def rescale_points_to_world(self, points):
            return points * torch.tensor([[H_SCALE, H_SCALE, V_SCALE]])

    prm = PrmProbe()
    gp = SimpleNamespace(prm=prm, path=np.array([[20.0, 20.0, 0.0], [180.0, 20.0, 0.0]]))
    tracker = WorldPathTracker(2, 64, torch.device("cpu"))
    cmd = RobotNavigationGoalCommand.__new__(RobotNavigationGoalCommand)
    cmd._env = SimpleNamespace(num_envs=2, device=torch.device("cpu"))
    cmd.paths_manager = SimpleNamespace(paths=[gp, gp])
    cmd.world_paths = tracker
    cmd._episode_case_b_teacher = torch.zeros(2, dtype=torch.bool)
    cmd._episode_has_invalid_path = torch.tensor([True, False])

    # env0 is case B; env1 is not invalid and must stay inactive.
    cmd._seed_case_b_world_paths(torch.tensor([0, 1]))
    assert bool(tracker.active[0]) and not bool(tracker.active[1])
    assert cmd._episode_case_b_teacher.tolist() == [True, False]
    path_arg, extra, clearance, tube = prm.calls[0]
    assert extra is None, "case B must repair on the clean world map without an extra footprint"
    assert np.allclose(path_arg[:, :2], [[20.0, 20.0], [180.0, 20.0]])
    assert clearance == pytest.approx(0.31)
    assert tube == pytest.approx(2.0)

    # An already-active case-A route is never overwritten.
    prm.calls.clear()
    tracker.set(1, torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    cmd._seed_case_b_world_paths(torch.tensor([1]))
    assert prm.calls == []
    assert bool(tracker.active[1]) is True


def test_detour_path_progress_pays_only_on_world_path_active_episodes():
    from types import SimpleNamespace

    from isaaclab_nav_task.navigation.mdp.rewards import detour_path_progress

    class GoalProbe:
        def world_path_active(self):
            return torch.tensor([True, False], dtype=torch.bool)

        def get_reward_path_metrics(self):
            return torch.tensor([0.0, 0.0]), torch.tensor([0.2, 0.9])

    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        step_dt=0.2,
        command_manager=SimpleNamespace(get_term=lambda name: GoalProbe()),
    )
    out = detour_path_progress(env, command_name="robot_goal", per_metre=True)
    assert out.tolist() == pytest.approx([1.0, 0.0])


# ---------------------------------------------------------------------------
# Symmetric two-side local detours (2026-12-16)
# ---------------------------------------------------------------------------


def test_local_world_reference_paths_returns_symmetric_pair_when_both_sides_pass():
    heights = np.full((240, 240), WALL, dtype=np.int16)
    heights[10:230, 10:230] = FREE
    prm = make_prm(heights)
    xs = np.linspace(30.0, 210.0, 15)
    path_h = np.stack([xs, np.full_like(xs, 100.0), np.full_like(xs, 100.0)], axis=1)
    bx, by = 120, 100
    foot = np.zeros_like(prm._world_free_np, dtype=bool)
    foot[bx - 3 : bx + 4, by - 3 : by + 4] = True

    routes = prm.local_world_reference_paths(
        path_h, foot, clearance_m=0.31, tube_radius_m=2.0, both_sides=True
    )
    assert len(routes) == 2
    above, below = routes
    assert above[:, 1].max() > 100.0 and above[:, 1].min() >= 100.0
    assert below[:, 1].min() < 100.0 and below[:, 1].max() <= 100.0
    for route in routes:
        assert np.allclose(route[0, :2], path_h[0, :2])
        assert np.allclose(route[-1, :2], path_h[-1, :2])
        assert np.allclose(route[:, 2], 100.0)
        ri = np.rint(route[:, :2]).astype(int)
        assert not foot[ri[:, 0], ri[:, 1]].any()
    len_above = float(np.linalg.norm(np.diff(above[:, :2], axis=0), axis=1).sum())
    len_below = float(np.linalg.norm(np.diff(below[:, :2], axis=0), axis=1).sum())
    assert len_above == pytest.approx(len_below, rel=0.02)
    dev_above = _dist_to_polyline(above[:, :2], path_h[:, :2]).max()
    dev_below = _dist_to_polyline(below[:, :2], path_h[:, :2]).max()
    assert dev_above == pytest.approx(dev_below, abs=1.0)

    # One side walled off: only the open side remains, and the default single-route API agrees.
    heights2 = heights.copy()
    heights2[:, :96] = WALL
    prm2 = make_prm(heights2)
    routes_one = prm2.local_world_reference_paths(
        path_h, foot, clearance_m=0.31, tube_radius_m=2.0, both_sides=True
    )
    assert len(routes_one) == 1
    assert routes_one[0][:, 1].max() > 100.0 and routes_one[0][:, 1].min() >= 100.0


def test_select_episode_blocker_vertex_returns_alternative_only_when_two_sides():
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        select_episode_blocker_vertex,
    )

    xs = np.linspace(20.0, 180.0, 15)
    path_h = np.stack([xs, np.full_like(xs, 100.0), np.zeros_like(xs)], axis=1)
    path_w = path_h * np.array([H_SCALE, H_SCALE, 0.0])

    open_room = np.full((200, 200), WALL, dtype=np.int16)
    open_room[5:195, 5:195] = FREE
    selected_open = select_episode_blocker_vertex(
        SimpleNamespace(prm=make_prm(open_room)), path_h, path_w,
        blocker_size_m=0.6, with_alternative=True,
    )
    assert selected_open is not None and len(selected_open) == 3
    idx, primary, alt = selected_open
    assert primary is not None and alt is not None
    assert primary[:, 1].max() > 100.0 and alt[:, 1].min() < 100.0

    one_side = np.full((200, 200), WALL, dtype=np.int16)
    one_side[:, 96:145] = FREE  # corridor y=96..144; below has <1.2 m side margin
    selected_one = select_episode_blocker_vertex(
        SimpleNamespace(prm=make_prm(one_side)), path_h, path_w,
        blocker_size_m=0.6, with_alternative=True,
    )
    assert selected_one is not None and len(selected_one) == 3
    _, primary_one, alt_one = selected_one
    assert primary_one is not None and alt_one is None


def test_world_path_tracker_pays_either_side_and_locks_committed_side():
    from isaaclab_nav_task.navigation.mdp.navigation.path_generator import WorldPathTracker

    device = torch.device("cpu")
    side_a = torch.tensor(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [5.0, 1.0, 0.0],
         [6.0, 1.0, 0.0], [7.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    side_b = torch.tensor(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [5.0, -1.0, 0.0],
         [6.0, -1.0, 0.0], [7.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        dtype=torch.float32,
    )

    def update(tracker, x, y):
        robot = torch.tensor([[x, y, 0.0]])
        tracker.update(-robot.clone(), torch.tensor([[1.0, 0.0, 0.0, 0.0]]), robot)

    # Following side A locks A after the shared prefix and pays along A.
    ta = WorldPathTracker(1, 64, device, gate_m=0.8)
    ta.set_pair(0, side_a, side_b)
    assert bool(ta.has_alt[0])
    for x, y in ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (4.5, 0.5)):
        update(ta, x, y)
    assert bool(ta.side_locked[0]) and int(ta.selected_side[0]) == 0
    paid_a = float(ta.s_reward[0])
    assert paid_a > 4.5

    # Crossing to side B after locking must not pay the B bypass.
    update(ta, 5.0, -1.0)
    assert float(ta.progress[0]) == pytest.approx(0.0, abs=1e-6)
    assert int(ta.selected_side[0]) == 0

    # Following side B from the start locks B and encodes/pays that side.
    tb = WorldPathTracker(1, 64, device, gate_m=0.8)
    tb.set_pair(0, side_a, side_b)
    for x, y in ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (4.5, -0.5)):
        update(tb, x, y)
    assert bool(tb.side_locked[0]) and int(tb.selected_side[0]) == 1
    assert float(tb.s_reward[0]) > 4.5
    selected_points, _, _ = tb._selected_route()
    assert torch.allclose(selected_points[0, : len(side_b), :2], side_b[:, :2])

    # A normal single-route set clears the alternative.
    tb.set(0, side_b)
    assert not bool(tb.has_alt[0]) and int(tb.selected_side[0]) == 0


def test_place_episode_blocker_stores_both_sides_in_world_tracker(monkeypatch):
    from isaaclab_nav_task.navigation.mdp.navigation import goal_commands as gc
    from isaaclab_nav_task.navigation.mdp.navigation import path_generator
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import (
        RobotNavigationGoalCommand,
    )
    from isaaclab_nav_task.navigation.mdp.navigation.path_generator import WorldPathTracker

    class AssetProbe:
        def write_root_pose_to_sim(self, poses, env_ids):
            self.poses = poses.clone()

        def write_root_velocity_to_sim(self, velocities, env_ids):
            self.velocities = velocities.clone()

    heights = np.full((240, 240), WALL, dtype=np.int16)
    heights[10:230, 10:230] = FREE
    prm = make_prm(heights)
    xs = np.linspace(40.0, 200.0, 15)
    path_h = np.stack([xs, np.full_like(xs, 120.0), np.full_like(xs, 100.0)], axis=1)
    path_w = path_h * np.array([H_SCALE, H_SCALE, H_SCALE])
    gp = SimpleNamespace(prm=prm, path=path_h.tolist())
    asset = AssetProbe()
    tracker = WorldPathTracker(1, 64, torch.device("cpu"))
    marked = {}

    cmd = RobotNavigationGoalCommand.__new__(RobotNavigationGoalCommand)
    cmd._env = SimpleNamespace(device="cpu")
    cmd._debug_vis_handle = None
    cmd._episode_blocker_enabled = True
    cmd._blocker_assets = [asset]
    cmd._blocker_sizes = [0.6]
    cmd._episode_blocker_size = torch.zeros(1)
    cmd.metrics = {"blocker_size": torch.zeros(1)}
    cmd.world_paths = tracker
    cmd.paths_manager = SimpleNamespace(
        paths=[gp],
        paths_w=torch.tensor(path_w[None], dtype=torch.float32),
        mark_episode_blocker=lambda env_ids, vertices, blocker_xy, cfg, blocker_sizes_m=None: marked.update(
            vertices=vertices, blocker_xy=blocker_xy
        ),
    )
    terrain = SimpleNamespace(
        _height_field_door_points=torch.full((1, 2, 4), -1.0),
        _height_field_stair_mask=torch.zeros((1, 240, 240), dtype=torch.bool),
        _height_field_visual=torch.zeros((1, 240, 240), dtype=torch.int16),
        _height_field_blocker_eligible=torch.tensor([[True]]),
    )
    cmd.env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain))
    cmd.cfg = SimpleNamespace(
        path_cfg=v2_cfg(block_prob_start=1.0, block_prob_end=1.0, block_prob_ramp_iters=1)
    )
    path_generator.set_path_curriculum_iteration(4000)
    monkeypatch.setattr(path_generator.torch, "rand", lambda shape, device: torch.zeros(shape, device=device))
    monkeypatch.setattr(
        gc.torch, "randint",
        lambda low, high, size, device=None, dtype=torch.long: torch.zeros(size, dtype=dtype, device=device),
    )
    cmd._place_episode_blocker(torch.tensor([0]), torch.tensor([0]))
    assert marked.get("vertices", [None])[0] is not None
    assert bool(tracker.active[0]) and bool(tracker.has_alt[0])
    route_a = tracker.points_w[0, : int(tracker.mask[0].sum())]
    route_b = tracker.alt_points_w[0, : int(tracker.alt_mask[0].sum())]
    assert np.allclose(route_a[0, :2], route_b[0, :2])
    assert float(route_a[:, 1].min()) != float(route_b[:, 1].min()) or float(route_a[:, 1].max()) != float(route_b[:, 1].max())


def test_local_world_reference_chords_respect_clearance():
    """Simplified detour segments must stay in allowed cells (no corner-cutting chords).

    Synthetic maze-like map found to reproduce the old ``cells[::3]`` decimation bug: the old
    route had a straight segment whose rasterised cells dipped to 0.283 m clearance (<0.31 m).
    """
    heights = np.full((120, 120), WALL, dtype=np.int16)
    heights[5:115, 5:115] = FREE
    for x0, x1, y0, y1 in (
        (28, 33, 61, 64),
        (58, 60, 44, 49),
        (87, 92, 27, 32),
        (95, 100, 49, 51),
        (103, 108, 89, 92),
    ):
        heights[x0:x1, y0:y1] = WALL
    prm = make_prm(heights)
    path_h = _densify_polyline([(15, 60), (60, 60), (80, 80), (105, 80)], step_cells=10.0)
    free = prm._world_free_np
    foot = np.zeros_like(free, dtype=bool)
    foot[64:71, 64:71] = True
    routes = prm.local_world_reference_paths(
        path_h, foot, clearance_m=0.31, tube_radius_m=2.0, both_sides=True
    )
    assert routes
    dfp = (distance_transform_edt(~foot) * H_SCALE).astype(np.float32)
    combined = np.minimum(prm._world_clearance_np, dfp)
    for route in routes:
        assert route.shape[1] == 3
        ri = np.rint(route[:, :2]).astype(int)
        assert not foot[ri[:, 0], ri[:, 1]].any()
        for p1, p2 in zip(route[:-1], route[1:]):
            assert prm.in_bounds(p1) and prm.in_bounds(p2)
            cc, rr = prm._segment_cells(p1, p2)
            assert free[cc, rr].all(), "reference chord leaves free space"
            assert not foot[cc, rr].any(), "reference chord crosses blocker footprint"
            assert float(combined[cc, rr].min()) >= 0.31 - 1e-6, "reference chord cuts below clearance"
            h = prm._world_height_np[cc, rr]
            if len(h) > 1:
                assert float(np.abs(np.diff(h)).max()) <= prm.cfg.max_height_diff


def test_local_world_reference_two_sides_ignores_non_blocker_blocked_runs():
    """Only the footprint-touching run may split into two sides.

    The nominal path here also crosses a free-standing wall whose two-side bypass is open, while
    the blocker itself sits against a wall so only one side is passable. Old code split every
    blocked run and returned a spurious pair; fixed code must return a single route.
    """
    heights = np.full((240, 240), WALL, dtype=np.int16)
    heights[10:230, 10:230] = FREE
    heights[80:83, 90:111] = WALL   # non-blocker blocked run; both sides open
    heights[140:180, 85:97] = WALL  # wall under the path near blocker (160, 100)
    prm = make_prm(heights)
    xs = np.linspace(30.0, 210.0, 15)
    path_h = np.stack([xs, np.full_like(xs, 100.0), np.full_like(xs, 100.0)], axis=1)
    free = prm._world_free_np
    foot = np.zeros_like(free, dtype=bool)
    foot[98:103, 158:163] = True  # blocker footprint (size 0.4 m at x=160, y=100)
    assert free[foot].all()
    routes = prm.local_world_reference_paths(
        path_h, foot, clearance_m=0.31, tube_radius_m=2.0, both_sides=True
    )
    assert len(routes) == 1
    route = routes[0]
    # The single route must bypass the one-sided blocker footprint.
    ri = np.rint(route[:, :2]).astype(int)
    assert not foot[ri[:, 0], ri[:, 1]].any()
