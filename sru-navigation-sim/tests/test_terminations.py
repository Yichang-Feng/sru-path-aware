"""Contact-termination tests: the stair-tread exemption for the chassis (v1.8 rev 10/rev 20).

The base is exempted only while it is over a walkable stair tread AND standing above it.
Hips/thighs always terminate by default (the r3 rule); the vertical extension is opt-in via
`stair_vertical_exempt=True` / `GO2W_STAIR_VERTICAL_EXEMPT=1`. Terrain without a stair mask keeps
the old behaviour, and a collapsed base on the stairs still terminates.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from isaaclab_nav_task.navigation.mdp.terminations import illegal_contact_navigation

N = 1
H = 3
BODIES = ["base", "FL_hip", "FL_thigh"]


class _Sensor:
    def __init__(self, forces: torch.Tensor):
        self.body_names = BODIES
        self.data = SimpleNamespace(net_forces_w_history=forces)


class _Goal:
    def __init__(self):
        self.goal_reached_buffer = SimpleNamespace(
            add=lambda values, env_ids: None,
        )


class _Scene:
    def __init__(self, sensor, robot, terrain):
        self.sensors = {"contact_forces": sensor}
        self.terrain = terrain
        self._robot = robot

    def __getitem__(self, _name):
        return self._robot


class _Env:
    def __init__(self, forces: torch.Tensor, root_z: float, terrain):
        self.sensor = _Sensor(forces)
        self.robot = SimpleNamespace(
            device=torch.device("cpu"),
            num_instances=N,
            data=SimpleNamespace(root_pos_w=torch.tensor([[0.0, 0.0, root_z]])),
        )
        self.scene = _Scene(self.sensor, self.robot, terrain)
        self.command_manager = SimpleNamespace(_terms={"robot_goal": _Goal()})


def make_terrain(with_mask: bool = True) -> SimpleNamespace:
    """One 10x10 m tile; the tread block is x,y in [4,6) m at 1.0 m height."""
    gen = SimpleNamespace(
        curriculum=False,
        num_rows=1,
        num_cols=1,
        size=(10.0, 10.0),
        horizontal_scale=0.1,
        vertical_scale=0.05,
    )
    mask = torch.zeros(1, 100, 100, dtype=torch.bool)
    mask[0, 40:60, 40:60] = True
    height = torch.zeros(1, 100, 100)
    height[0, 40:60, 40:60] = 1.0 / gen.vertical_scale  # 1.0 m tread
    return SimpleNamespace(
        cfg=SimpleNamespace(terrain_generator=gen),
        _height_field_stair_mask=mask if with_mask else None,
        _height_field_visual=height,
        terrain_levels=torch.zeros(N, dtype=torch.long),
        terrain_types=torch.zeros(N, dtype=torch.long),
        terrain_origins=torch.zeros(1, 1, 3),
    )


def make_forces(base_n: float = 0.0, hip_n: float = 0.0) -> torch.Tensor:
    forces = torch.zeros(N, H, len(BODIES), 3)
    forces[:, :, 0, 2] = base_n  # base: vertical belly scrape
    forces[:, :, 1, 0] = hip_n  # hip: horizontal wall hit
    return forces


def make_forces_vec(base=(0.0, 0.0, 0.0), hip=(0.0, 0.0, 0.0), thigh=(0.0, 0.0, 0.0)) -> torch.Tensor:
    forces = torch.zeros(N, H, len(BODIES), 3)
    for k, vec in enumerate((base, hip, thigh)):
        forces[:, :, k, :] = torch.tensor(vec, dtype=torch.float32)
    return forces


def cfg():
    return SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2])


def test_no_stair_mask_keeps_old_behaviour():
    env = _Env(make_forces(base_n=200.0), root_z=1.35, terrain=make_terrain(with_mask=False))
    assert illegal_contact_navigation(env, 1.0, cfg()).tolist() == [True]


def test_base_exempt_on_tread_at_standing_height():
    env = _Env(make_forces(base_n=200.0), root_z=1.35, terrain=make_terrain())
    assert illegal_contact_navigation(env, 1.0, cfg()).tolist() == [False]


def test_hip_still_terminates_on_tread():
    env = _Env(make_forces(hip_n=200.0), root_z=1.35, terrain=make_terrain())
    assert illegal_contact_navigation(env, 1.0, cfg()).tolist() == [True]


def test_base_terminates_when_collapsed_on_tread():
    env = _Env(make_forces(base_n=200.0), root_z=1.05, terrain=make_terrain())  # 0.05 m clearance
    assert illegal_contact_navigation(env, 1.0, cfg()).tolist() == [True]


def test_base_terminates_off_tread():
    env = _Env(make_forces(base_n=200.0), root_z=1.35, terrain=make_terrain())
    env.robot.data.root_pos_w[0, :2] = torch.tensor([2.0, 0.0])  # outside the tread block
    assert illegal_contact_navigation(env, 1.0, cfg()).tolist() == [True]


def test_exemption_is_the_only_difference_from_old_behaviour():
    """The pre-change code path (no exempt bodies) terminates on the state the exemption forgives."""
    env = _Env(make_forces(base_n=200.0), root_z=1.35, terrain=make_terrain())
    assert illegal_contact_navigation(env, 1.0, cfg(), stair_exempt_bodies=()).tolist() == [True]


def test_hip_vertical_scrape_on_tread_is_exempt():
    env = _Env(make_forces_vec(hip=(0.0, 0.0, 200.0)), root_z=1.2, terrain=make_terrain())  # 0.2 m
    assert illegal_contact_navigation(env, 1.0, cfg(), stair_vertical_exempt=True).tolist() == [False]


def test_hip_horizontal_hit_on_tread_still_terminates():
    env = _Env(make_forces_vec(hip=(200.0, 0.0, 0.0)), root_z=1.2, terrain=make_terrain())
    assert illegal_contact_navigation(env, 1.0, cfg(), stair_vertical_exempt=True).tolist() == [True]


def test_vertical_scrape_below_clearance_terminates():
    env = _Env(make_forces_vec(hip=(0.0, 0.0, 200.0)), root_z=1.05, terrain=make_terrain())  # 0.05 m
    assert illegal_contact_navigation(env, 1.0, cfg(), stair_vertical_exempt=True).tolist() == [True]


def test_base_vertical_scrape_at_low_clearance_is_exempt_when_enabled():
    env = _Env(make_forces_vec(base=(0.0, 0.0, 200.0)), root_z=1.2, terrain=make_terrain())  # 0.2 m
    assert illegal_contact_navigation(env, 1.0, cfg(), stair_vertical_exempt=True).tolist() == [False]


def test_thigh_vertical_scrape_is_exempt_when_enabled():
    env = _Env(make_forces_vec(thigh=(0.0, 0.0, 200.0)), root_z=1.35, terrain=make_terrain())
    assert illegal_contact_navigation(env, 1.0, cfg(), stair_vertical_exempt=True).tolist() == [False]


def test_vertical_exemption_is_off_by_default():
    """v1.8-rev20 - the r3 training rule is base-only; hips/thighs always terminate.

    r3 learned its stair gait without the vertical extension, and training from scratch with the
    extension on relaxed the gait (2026-12-11 evals: stairs failures shifted from freeze to
    early contact/falls). `GO2W_STAIR_VERTICAL_EXEMPT=1` restores the opt-in behaviour.
    """
    hip = _Env(make_forces_vec(hip=(0.0, 0.0, 200.0)), root_z=1.2, terrain=make_terrain())
    assert illegal_contact_navigation(hip, 1.0, cfg()).tolist() == [True]
    base = _Env(make_forces_vec(base=(0.0, 0.0, 200.0)), root_z=1.2, terrain=make_terrain())
    assert illegal_contact_navigation(base, 1.0, cfg()).tolist() == [True]
    # The base-only exemption above 0.25 m clearance still applies.
    base_high = _Env(make_forces_vec(base=(0.0, 0.0, 200.0)), root_z=1.35, terrain=make_terrain())
    assert illegal_contact_navigation(base_high, 1.0, cfg()).tolist() == [False]


def test_vertical_rule_is_what_changes_the_low_clearance_outcome():
    """Pre-change path (no exempt bodies at all): the same low-clearance vertical contact terminates."""
    env = _Env(make_forces_vec(base=(0.0, 0.0, 200.0)), root_z=1.2, terrain=make_terrain())
    assert illegal_contact_navigation(
        env, 1.0, cfg(), stair_exempt_bodies=(), stair_vertical_bodies=(), stair_vertical_exempt=True
    ).tolist() == [True]


def test_below_threshold_never_terminates():
    env = _Env(make_forces(base_n=0.5, hip_n=0.5), root_z=0.3, terrain=make_terrain())
    assert illegal_contact_navigation(env, 1.0, cfg()).tolist() == [False]
