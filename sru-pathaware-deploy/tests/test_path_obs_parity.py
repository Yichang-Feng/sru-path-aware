"""Parity test: the NumPy deployment encoder against the real simulation implementation.

Loads ``sru-navigation-sim``'s ``prm.py`` / ``path_generator.py`` directly by file path with the
same lightweight ``isaaclab`` stubs the simulation's own tests use (``test_prm.py`` /
``test_path_generator.py``), so **no Isaac Sim app is started** and no GPU is touched.

Every comparison is against the shipped torch code:

* `build_path` vs ``GlobalPath.resample_path`` (coarse and dense);
* `world_to_base` vs ``transform_points(points, *subtract_frame_transforms(...))``;
* `encode_global` vs ``MultiPath.update``'s ``paths_tensor``;
* `project_to_path` / `advance_s_track` vs ``MultiPath._v2_path_metrics``;
* `encode_local` vs ``MultiPath.get_path_local``;
* `goal_vector` vs `transform_points` plus the four lines of body-frame goal maths in
  ``RobotNavigationGoalCommand._update_command`` (transcribed here: constructing the command term
  needs a full environment, while the transform is the part that could actually differ).

Run:
    ~/miniforge3/envs/sru-pathaware/bin/python -m pytest sru-pathaware-deploy/tests/test_path_obs_parity.py -q

Skipped when the ``sru-navigation-sim`` checkout is not next to this folder (e.g. once this
folder lives in the ``sru-local`` repository on its own).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

DEPLOY_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DEPLOY_DIR.parent
SIM_TESTS = REPO_ROOT / "sru-navigation-sim" / "tests"

sys.path.insert(0, str(DEPLOY_DIR))

import path_obs  # noqa: E402

pytestmark = pytest.mark.skipif(
    not SIM_TESTS.is_dir(),
    reason=f"sru-navigation-sim tests not found at {SIM_TESTS}",
)

if SIM_TESTS.is_dir():
    sys.path.insert(0, str(SIM_TESTS))
    from test_path_generator import load_path_generator_module, transform_points  # noqa: E402
    from test_prm import load_prm_module  # noqa: E402

ATOL = 3e-5


# ------------------------------------------------------------------------------------------------
# simulation harness
# ------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pg():
    """The real ``path_generator`` module, loaded without Isaac Sim."""
    load_prm_module()
    return load_path_generator_module()


def make_multi(pg):
    cfg = pg.GlobalPathConfig(
        n_waypoints=0,
        num_smooth_points=path_obs.NUM_COARSE_POINTS,
        path_categories=["optimal"],
        category_weights=[1.0],
        path_pipeline="v2",
        num_dense_points=path_obs.NUM_DENSE_POINTS,
    )
    # `prm_manager` is only touched by `rebuild(tile_ids=...)`; `build_all` with no tile ids
    # leaves every path at its zero default, which we overwrite right after.
    return pg.MultiPath(num_envs=1, cfg_path=cfg, prm_manager=None, device=torch.device("cpu"))


def inverse_pose(position: np.ndarray, quat: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """IsaacLab's ``subtract_frame_transforms``: the inverse pose expressed as (pos, quat)."""
    t = torch.as_tensor(position, dtype=torch.float32).reshape(1, 3)
    q = torch.as_tensor(quat, dtype=torch.float32).reshape(1, 4)
    q_inv = torch.cat([q[:, :1], -q[:, 1:]], dim=-1)
    inv_pos = transform_points(-t, torch.zeros(1, 3), q_inv)
    return inv_pos, q_inv


def latch(multi, geom: "path_obs.PathGeometry") -> None:
    """Feed our geometry into the batched simulation tensors."""
    multi.paths_w[0] = torch.as_tensor(geom.points_w, dtype=torch.float32)
    multi.paths_dense_w[0] = torch.as_tensor(geom.dense_w, dtype=torch.float32)
    multi.cum_dense[0] = torch.as_tensor(geom.cum_dense, dtype=torch.float32)
    multi.seg_passable[0] = True  # a deployed planner path is passable; no jump-over-invalid
    multi.seg_gate[0] = 1.0e6
    multi.s_track[0] = 0.0
    multi.s_reward[0] = 0.0


def sim_update(multi, position: np.ndarray, quat: np.ndarray) -> None:
    inv_pos, inv_rot = inverse_pose(position, quat)
    multi.update(
        inv_pos,
        inv_rot,
        robot_pos_w=torch.as_tensor(position, dtype=torch.float32).reshape(1, 3),
        robot_quat_w=torch.as_tensor(quat, dtype=torch.float32).reshape(1, 4),
    )


# ------------------------------------------------------------------------------------------------
# path samples
# ------------------------------------------------------------------------------------------------


def make_paths() -> dict[str, np.ndarray]:
    return {
        "straight": np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
        "L_shape": np.array(
            [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 5.0, 0.0], [8.0, 5.0, 0.0]]
        ),
        "stairs": np.array(
            [
                [0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [3.0, 0.0, 0.2],
                [6.0, 0.0, 0.2],
                [6.0, 0.0, 0.4],
                [9.0, 0.0, 0.4],
            ]
        ),
        "curve": np.stack(
            [
                np.linspace(0.0, 12.0, 40),
                2.0 * np.sin(np.linspace(0.0, 1.5 * np.pi, 40)),
                np.linspace(0.0, 0.6, 40),
            ],
            axis=-1,
        ),
    }


def sample_dense(dense: np.ndarray, cum: np.ndarray, s: float) -> np.ndarray:
    idx = int(np.clip(np.searchsorted(cum, s), 1, len(dense) - 1))
    i0, i1 = idx - 1, idx
    w = float(np.clip((s - cum[i0]) / max(cum[i1] - cum[i0], 1e-9), 0.0, 1.0))
    return dense[i0] + w * (dense[i1] - dense[i0])


def poses_along(geom: "path_obs.PathGeometry", count: int = 8, step: float = 0.4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Walk the robot along the route; 0.4 m per tick keeps the projection inside the ratchet."""
    rng = np.random.default_rng(7)
    poses = []
    for k in range(count):
        s = 0.1 + step * k
        point = sample_dense(geom.dense_w, geom.cum_dense, s)
        ahead = sample_dense(geom.dense_w, geom.cum_dense, s + 0.2)
        yaw = math.atan2(ahead[1] - point[1], ahead[0] - point[0])
        # Small, deterministic mounting error: 4 deg of pitch, a little lateral offset.
        half = yaw / 2.0
        q_yaw = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
        pitch = math.radians(4.0)
        q_pitch = np.array([math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0])
        w1, x1, y1, z1 = q_yaw
        w2, x2, y2, z2 = q_pitch
        quat = np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ]
        )
        offset = np.array([0.02 * rng.standard_normal(), 0.02 * rng.standard_normal(), -0.15])
        poses.append((point + offset, quat / np.linalg.norm(quat)))
    return poses


# ------------------------------------------------------------------------------------------------
# tests
# ------------------------------------------------------------------------------------------------


def test_build_path_matches_sim_resample(pg):
    cfg = pg.GlobalPathConfig(
        n_waypoints=0,
        num_smooth_points=path_obs.NUM_COARSE_POINTS,
        num_dense_points=path_obs.NUM_DENSE_POINTS,
    )
    path_obj = pg.GlobalPath(cfg, 0)

    for name, raw in make_paths().items():
        geom = path_obs.build_path(raw)

        ref_coarse = path_obj.resample_path(raw, path_obs.NUM_COARSE_POINTS)
        ref_dense = path_obj.resample_path(ref_coarse, path_obs.NUM_DENSE_POINTS)
        lift = np.array([0.0, 0.0, path_obs.Z_OFFSET_M])

        np.testing.assert_allclose(geom.points_w, ref_coarse + lift, atol=1e-12, err_msg=name)
        np.testing.assert_allclose(geom.dense_w, ref_dense + lift, atol=1e-12, err_msg=name)
        np.testing.assert_allclose(geom.cum_dense, path_obs.cumulative_length(geom.dense_w))


def test_world_to_base_matches_sim_transform():
    rng = np.random.default_rng(3)
    for _ in range(20):
        position = rng.normal(size=3) * 5.0
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        points = rng.normal(size=(12, 3)) * 5.0

        inv_pos, inv_rot = inverse_pose(position, quat)
        ref = transform_points(
            torch.as_tensor(points, dtype=torch.float32), inv_pos, inv_rot
        ).numpy()
        got = path_obs.world_to_base(points, position, quat)
        np.testing.assert_allclose(got, ref, atol=ATOL)


def test_goal_vector_matches_sim_goal_maths():
    rng = np.random.default_rng(4)
    for _ in range(20):
        position = rng.normal(size=3) * 3.0
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        goal = rng.normal(size=3) * 10.0

        inv_pos, inv_rot = inverse_pose(position, quat)
        body = transform_points(
            torch.as_tensor(goal, dtype=torch.float32).reshape(1, 3), inv_pos, inv_rot
        )[0]
        distance = float(torch.linalg.norm(body))
        ref = np.concatenate(
            [
                (body / max(distance, 1e-6)).numpy(),
                [np.log(distance + 1.0)],
            ]
        )
        np.testing.assert_allclose(path_obs.goal_vector(goal, position, quat), ref, atol=ATOL)


@pytest.mark.parametrize("name", ["straight", "L_shape", "stairs", "curve"])
def test_per_tick_observations_match_the_simulation(pg, name):
    raw = make_paths()[name]
    geom = path_obs.build_path(raw)
    multi = make_multi(pg)
    latch(multi, geom)

    s_track = 0.0
    for position, quat in poses_along(geom):
        # --- the simulation's step: update -> metrics -> local window ---
        sim_update(multi, position, quat)
        ref_global = multi.paths_tensor[0].numpy().reshape(-1)
        d_ref, _ = multi.get_all_path_metrics()
        s_ref = float(multi.s_track[0])
        ref_local = multi.get_path_local(
            path_obs.LOCAL_HORIZON_M,
            path_obs.NUM_LOCAL_POINTS,
            path_obs.LOCAL_INCLUDE_START,
            path_obs.LOCAL_RAW_LOG_DISTANCE,
        )[0].numpy().reshape(-1)

        # --- ours ---
        coarse_b, dense_b = geom.to_base(position, quat)
        projection = path_obs.project_to_path(coarse_b, geom.cum_coarse)
        s_track = path_obs.advance_s_track(s_track, projection.s_glob)
        our_global = path_obs.encode_global(coarse_b)
        our_local = path_obs.encode_local(dense_b, geom.cum_dense, s_track)

        np.testing.assert_allclose(our_global, ref_global, atol=ATOL, err_msg=f"{name} global")
        np.testing.assert_allclose(float(d_ref[0]), projection.distance, atol=ATOL, err_msg=f"{name} distance")
        np.testing.assert_allclose(s_track, s_ref, atol=ATOL, err_msg=f"{name} s_track")
        np.testing.assert_allclose(our_local, ref_local, atol=ATOL, err_msg=f"{name} local")


def test_builder_matches_the_simulation_over_a_route(pg):
    """End-to-end: the node-facing `PathObsBuilder` vs update/metrics/get_path_local."""
    geom = path_obs.build_path(make_paths()["L_shape"])
    multi = make_multi(pg)
    latch(multi, geom)

    builder = path_obs.PathObsBuilder()
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    builder.set_path(make_paths()["L_shape"], pose=(np.zeros(3), identity))

    for position, quat in poses_along(geom):
        step = builder.step(position, quat)

        sim_update(multi, position, quat)
        ref_global = multi.paths_tensor[0].numpy().reshape(-1)
        d_ref, _ = multi.get_all_path_metrics()
        s_ref = float(multi.s_track[0])
        ref_local = multi.get_path_local(
            path_obs.LOCAL_HORIZON_M,
            path_obs.NUM_LOCAL_POINTS,
            path_obs.LOCAL_INCLUDE_START,
            path_obs.LOCAL_RAW_LOG_DISTANCE,
        )[0].numpy().reshape(-1)

        # `set_path(..., pose=...)` starts both trackers from the first projection.
        np.testing.assert_allclose(step.target_path, ref_global, atol=ATOL)
        np.testing.assert_allclose(step.distance_to_path, float(d_ref[0]), atol=ATOL)
        np.testing.assert_allclose(step.s_track, s_ref, atol=ATOL)
        np.testing.assert_allclose(step.target_path_local, ref_local, atol=ATOL)
