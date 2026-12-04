"""Unit tests for `path_obs` -- pure NumPy, no Isaac Sim, no ROS.

Run:
    ~/miniforge3/envs/sru-pathaware/bin/python -m pytest sru-pathaware-deploy/tests/test_path_obs.py -q
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import path_obs
from path_obs import (
    LOCAL_HORIZON_M,
    OBS_DIM,
    Z_OFFSET_M,
    advance_s_track,
    assemble_policy_obs,
    build_path,
    cumulative_length,
    encode_global,
    encode_local,
    goal_vector,
    project_to_path,
    resample_polyline,
    world_to_base,
)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def pitch_quat(pitch: float) -> np.ndarray:
    return np.array([math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def straight_path(length: float = 10.0, n: int = 8, axis: int = 0) -> np.ndarray:
    p = np.zeros((n, 3))
    p[:, axis] = np.linspace(0.0, length, n)
    return p


# ------------------------------------------------------------------------------------------------
# rigid transform
# ------------------------------------------------------------------------------------------------


def test_world_to_base_matches_rotation_matrix():
    rng = np.random.default_rng(0)
    position = rng.normal(size=3)
    quat = quat_mul(yaw_quat(0.7), pitch_quat(-0.2))
    points = rng.normal(size=(10, 3))

    got = world_to_base(points, position, quat)
    expected = (quat_to_matrix(quat).T @ (points - position).T).T
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_world_to_base_roundtrip():
    rng = np.random.default_rng(1)
    position = rng.normal(size=3)
    quat = quat_mul(yaw_quat(-1.1), pitch_quat(0.3))
    points = rng.normal(size=(7, 3))

    base = world_to_base(points, position, quat)
    world = (quat_to_matrix(quat) @ base.T).T + position
    np.testing.assert_allclose(world, points, atol=1e-12)


def test_world_to_base_rejects_zero_quaternion():
    with pytest.raises(ValueError):
        world_to_base(np.zeros((1, 3)), np.zeros(3), np.zeros(4))


# ------------------------------------------------------------------------------------------------
# resampling
# ------------------------------------------------------------------------------------------------


def test_resample_uniform_arc_length():
    out = resample_polyline(straight_path(10.0, n=2), 15)
    np.testing.assert_allclose(out[:, 0], np.linspace(0.0, 10.0, 15), atol=1e-12)
    assert np.allclose(out[:, 1:], 0.0)


def test_resample_preserves_endpoints():
    path = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 5.0, 0.0]])
    out = resample_polyline(path, 15)
    np.testing.assert_allclose(out[0], path[0])
    np.testing.assert_allclose(out[-1], path[-1])


def test_cumulative_length():
    path = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [3.0, 4.0, 12.0]])
    np.testing.assert_allclose(cumulative_length(path), [0.0, 5.0, 17.0])


# ------------------------------------------------------------------------------------------------
# build_path
# ------------------------------------------------------------------------------------------------


def test_build_path_resamples_coarse_then_dense():
    """The dense path must be a resample of the 15-point path, not of the raw planner polyline."""
    raw = np.array(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0], [8.0, 4.0, 0.0], [8.0, 8.0, 0.0]]
    )
    geom = build_path(raw)

    coarse = resample_polyline(raw + [0.0, 0.0, Z_OFFSET_M], 15)
    dense = resample_polyline(coarse, 64)
    np.testing.assert_allclose(geom.points_w, coarse)
    np.testing.assert_allclose(geom.dense_w, dense)
    np.testing.assert_allclose(geom.points_w[:, 2], Z_OFFSET_M)
    np.testing.assert_allclose(geom.dense_w[:, 2], Z_OFFSET_M)


def test_build_path_keeps_vertical_structure():
    raw = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.2], [4.0, 0.0, 0.4]])
    geom = build_path(raw, z_offset=0.0)
    assert geom.points_w[:, 2].max() == pytest.approx(0.4)
    assert geom.points_w[0, 2] == pytest.approx(0.0)


def test_build_path_can_disable_the_z_offset():
    geom = build_path(straight_path(4.0), z_offset=0.0)
    np.testing.assert_allclose(geom.points_w[:, 2], 0.0)


def test_build_path_rejects_degenerate_input():
    with pytest.raises(ValueError):
        build_path(np.array([[0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError):
        build_path(np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]]))


def test_build_path_drops_duplicate_points():
    geom = build_path(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]))
    assert geom.length == pytest.approx(4.0)


# ------------------------------------------------------------------------------------------------
# projection + s_track
# ------------------------------------------------------------------------------------------------


def test_projection_at_the_path_start():
    path = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    proj = project_to_path(path, cumulative_length(path))
    np.testing.assert_allclose(proj.closest_point, [0.0, 0.0, 0.0])
    assert proj.s_glob == pytest.approx(0.0)
    assert proj.distance == pytest.approx(0.0)


def test_projection_onto_a_shifted_segment():
    # A line 2 m to the side: the origin projects onto the 3 m mark.
    path = np.array([[-3.0, 2.0, 0.0], [7.0, 2.0, 0.0]])
    proj = project_to_path(path, cumulative_length(path))
    assert proj.s_glob == pytest.approx(3.0)
    assert proj.distance == pytest.approx(2.0)
    np.testing.assert_allclose(proj.closest_point, [0.0, 2.0, 0.0], atol=1e-9)


def test_projection_clamps_past_both_ends():
    path = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    cum = cumulative_length(path)

    # Shift so the origin sits 3 m past the far end (path now runs -13 .. -3).
    ahead = project_to_path(path + [-13.0, 0.0, 0.0], cum)
    assert ahead.s_glob == pytest.approx(10.0)
    assert ahead.distance == pytest.approx(3.0)

    # Shift so the origin sits 3 m before the near end (path now runs 3 .. 13).
    behind = project_to_path(path + [3.0, 0.0, 0.0], cum)
    assert behind.s_glob == pytest.approx(0.0)
    assert behind.distance == pytest.approx(3.0)


def test_projection_uses_3d_distance():
    # A path 0.3 m above the origin, running along y: the closest point is directly overhead.
    path = np.array([[0.0, 0.0, 0.3], [0.0, 10.0, 0.3]])
    proj = project_to_path(path, cumulative_length(path))
    assert proj.distance == pytest.approx(0.3)
    assert proj.s_glob == pytest.approx(0.0)


def test_advance_s_track_is_rate_limited_both_ways():
    assert advance_s_track(0.0, 5.0) == pytest.approx(1.0)
    assert advance_s_track(5.0, 0.0) == pytest.approx(4.0)
    assert advance_s_track(2.0, 2.3) == pytest.approx(2.3)
    assert advance_s_track(2.0, 2.3, rate=0.1) == pytest.approx(2.1)


# ------------------------------------------------------------------------------------------------
# encoding
# ------------------------------------------------------------------------------------------------


def test_encode_global_known_values():
    points = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    out = encode_global(points).reshape(3, 4)

    np.testing.assert_allclose(out[:, :3], [[1.0, 0.0, 0.0]] * 3)
    np.testing.assert_allclose(out[:, 3], np.log([2.0, 3.0, 5.0]) / np.log(5.0))


def test_encode_global_is_normalised_by_the_farthest_point():
    points = np.array([[2.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
    out = encode_global(points).reshape(2, 4)
    assert out[-1, 3] == pytest.approx(1.0)
    assert out[0, 3] == pytest.approx(np.log(3.0) / np.log(9.0))


def test_encode_local_samples_the_next_two_metres():
    dense = straight_path(20.0, n=64)
    cum = cumulative_length(dense)

    out = encode_local(dense, cum, s_track=0.0).reshape(5, 4)
    # v1.6 excludes the point on the robot: targets are 0.4, 0.8, 1.2, 1.6, 2.0 m.
    np.testing.assert_allclose(out[:, :3], [[1.0, 0.0, 0.0]] * 5)
    sampled = np.arange(1, 6) / 5.0 * LOCAL_HORIZON_M
    # The local block keeps raw log(1 + d); no row normalisation.
    np.testing.assert_allclose(out[:, 3], np.log(sampled + 1.0), atol=1e-9)

    out5 = encode_local(dense, cum, s_track=5.0).reshape(5, 4)
    sampled5 = 5.0 + sampled
    np.testing.assert_allclose(out5[:, 3], np.log(sampled5 + 1.0))


def test_encode_local_clamps_past_the_path_end():
    dense = straight_path(3.0, n=64)
    cum = cumulative_length(dense)
    out = encode_local(dense, cum, s_track=2.5).reshape(5, 4)

    # Targets at 2.9, 3.3, 3.7, 4.1, 4.5 m; everything past 3 m collapses onto the last point.
    np.testing.assert_allclose(out[0, 3], np.log(3.9))
    np.testing.assert_allclose(out[1:], np.tile(out[1], (4, 1)))
    np.testing.assert_allclose(out[-1, :3], [1.0, 0.0, 0.0])


def test_encode_local_uses_the_dense_polyline_geometry():
    # An L-shaped route: the 2 m window from 0 m passes the corner, so directions rotate.
    dense = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 4.0, 0.0]])
    dense = resample_polyline(dense, 64)
    cum = cumulative_length(dense)
    out = encode_local(dense, cum, s_track=0.0).reshape(5, 4)
    assert out[0, 0] > 0.99  # 0.4 m point still straight ahead
    assert abs(out[-1, 2]) < 1e-6  # planar
    assert out[-1, 1] > 0.0  # the 2.0 m point is to the left after the corner


def test_goal_vector_known_values():
    out = goal_vector(np.array([3.0, 4.0, 0.0]), np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(out[:3], [0.6, 0.8, 0.0])
    assert out[3] == pytest.approx(np.log(6.0))


def test_goal_vector_is_in_the_base_frame():
    yaw = math.pi / 2.0
    out = goal_vector(np.array([3.0, 4.0, 0.0]), np.zeros(3), yaw_quat(yaw))
    # R_yaw(90 deg)^T @ [3, 4, 0] = [4, -3, 0]
    np.testing.assert_allclose(out[:3], [0.8, -0.6, 0.0], atol=1e-12)


def test_goal_vector_handles_the_origin():
    out = goal_vector(np.zeros(3), np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(out[:3], [0.0, 0.0, 0.0])
    assert out[3] == pytest.approx(0.0)


# ------------------------------------------------------------------------------------------------
# assembly + builder
# ------------------------------------------------------------------------------------------------


def test_assemble_policy_obs_layout():
    # `proprio` is the 12-dim block: lin vel, ang vel, gravity, last action. The goal (4) and
    # the path distance (1) complete the 17 proprio values.
    proprio = np.arange(12, dtype=np.float64)
    goal = np.array([1.0, 2.0, 3.0, 4.0])
    path = np.arange(60, dtype=np.float64)
    local = np.arange(20, dtype=np.float64) + 60.0
    depth = np.arange(2560, dtype=np.float64)
    obs = assemble_policy_obs(proprio, goal, 0.42, path, local, depth)

    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    np.testing.assert_allclose(obs[:12], proprio)
    np.testing.assert_allclose(obs[12:16], goal)
    assert obs[16] == pytest.approx(np.float32(0.42))
    np.testing.assert_allclose(obs[17:77], path)
    np.testing.assert_allclose(obs[77:97], local)
    np.testing.assert_allclose(obs[97:], depth)


def test_assemble_policy_obs_rejects_wrong_sizes():
    path = np.zeros(60)
    local = np.zeros(20)
    with pytest.raises(ValueError):
        assemble_policy_obs(np.zeros(12), np.zeros(4), 0.0, path[:-1], local, np.zeros(2560))
    with pytest.raises(ValueError):
        assemble_policy_obs(np.zeros(12), np.zeros(4), 0.0, path, local[:-1], np.zeros(2560))


def test_builder_initialises_s_track_from_the_first_projection():
    builder = path_obs.PathObsBuilder(z_offset=0.0)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    builder.set_path(straight_path(10.0), pose=(np.array([4.0, 0.0, 0.0]), identity))

    assert builder.s_track == pytest.approx(4.0)
    step = builder.step(np.array([4.0, 0.0, 0.0]), identity)
    assert step.s_track == pytest.approx(4.0)
    assert step.distance_to_path == pytest.approx(0.0, abs=1e-6)
    assert step.target_path.shape == (60,)
    assert step.target_path_local.shape == (20,)


def test_builder_ratchets_and_encodes_the_updated_window():
    builder = path_obs.PathObsBuilder(z_offset=0.0)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    builder.set_path(straight_path(10.0), pose=(np.zeros(3), identity))
    assert builder.s_track == pytest.approx(0.0)

    step = builder.step(np.array([2.5, 0.0, 0.0]), identity)
    assert step.s_track == pytest.approx(1.0)

    # v1.6 window: s_track + [0.4, 0.8, 1.2, 1.6, 2.0] = 1.4 .. 3.0 m along the path, measured
    # from the robot at 2.5 m: the first three are behind it, the last two ahead.
    local = step.target_path_local.reshape(5, 4)
    np.testing.assert_allclose(local[0, :3], [-1.0, 0.0, 0.0], atol=1e-9)
    assert local[0, 3] == pytest.approx(np.log(2.1))  # |1.4 - 2.5| = 1.1 m behind
    np.testing.assert_allclose(local[3, :3], [1.0, 0.0, 0.0], atol=1e-9)
    assert local[3, 3] == pytest.approx(np.log(1.1))  # 0.1 m ahead
    assert local[-1, 3] == pytest.approx(np.log(1.5))  # 0.5 m ahead, raw log


def test_builder_keeps_the_latched_path_between_steps():
    builder = path_obs.PathObsBuilder(z_offset=0.0)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    builder.set_path(straight_path(10.0), pose=(np.zeros(3), identity))
    first = builder.geometry
    builder.step(np.array([0.5, 0.0, 0.0]), identity)
    assert builder.geometry is first


def test_builder_requires_a_path():
    builder = path_obs.PathObsBuilder()
    with pytest.raises(RuntimeError):
        builder.step(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))


def test_builder_realigns_the_tracker_after_a_pause():
    builder = path_obs.PathObsBuilder(z_offset=0.0)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    builder.set_path(straight_path(10.0), pose=(np.zeros(3), identity))
    builder.step(np.array([0.2, 0.0, 0.0]), identity)
    assert builder.s_track == pytest.approx(0.2)

    # While paused the robot is carried forward; resuming must not leave the 6 m window behind it.
    s = builder.realign(np.array([5.0, 0.0, 0.0]), identity)
    assert s == pytest.approx(5.0)
    assert builder.s_track == pytest.approx(5.0)

    step = builder.step(np.array([5.0, 0.0, 0.0]), identity)
    assert step.s_track == pytest.approx(5.0)
    np.testing.assert_allclose(step.target_path_local.reshape(5, 4)[0, :3], [1.0, 0.0, 0.0], atol=1e-9)


def test_builder_realign_requires_a_path():
    builder = path_obs.PathObsBuilder()
    with pytest.raises(RuntimeError):
        builder.realign(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
