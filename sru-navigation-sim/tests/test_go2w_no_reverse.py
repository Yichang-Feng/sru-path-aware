"""Forward-only action parameterization for Go2W path-aware V1.6 (2026-12-21).

The V1.6 reward set inherits B2W's zero-weight `backward_movement_penalty`, and recent
phase4/PPO/MDPO checkpoints learned to reverse away from blockers / staircase entrances when a
detour failed. These tests lock in the default non-negative vx parameterization
`vx = v_max * max(tanh(a_vx), 0)` on the Go2W V1p6 task, the env-var escape hatch, and the
clamp semantics in the navigation action term.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch


def _make_term(
    *,
    min_forward_velocity,
    nonnegative_vx: bool = False,
    enable_low_pass_filter: bool = True,
    policy_bias=None,
):
    from isaaclab_nav_task.navigation.mdp.navigation.actions.navigation_se2_actions import (
        PerceptiveNavigationSE2Action,
    )

    class _ObsManager:
        def compute_group(self, group_name):
            return torch.zeros((2, 3))

    term = PerceptiveNavigationSE2Action.__new__(PerceptiveNavigationSE2Action)
    term.cfg = SimpleNamespace(
        use_raw_actions=True,
        policy_distr_type="gaussian",
        observation_group="policy",
        min_forward_velocity=min_forward_velocity,
        nonnegative_vx=nonnegative_vx,
    )
    term._raw_navigation_velocity_actions = torch.zeros((2, 3))
    term._processed_navigation_velocity_actions = torch.zeros((2, 3))
    term._prev_filtered_velocity_commands = torch.zeros((2, 3))
    term._policy_scaling = torch.tensor([[1.5, 1.0, 1.0], [1.5, 1.0, 1.0]])
    term._policy_bias = (
        torch.as_tensor(policy_bias, dtype=torch.float32)
        if policy_bias is not None
        else torch.zeros((2, 3))
    )
    term._per_env_per_dim_low_pass_alpha = torch.full((2, 3), 0.5)
    term._enable_low_pass_filter = enable_low_pass_filter
    term._env = SimpleNamespace(observation_manager=_ObsManager())
    return term


def test_go2w_v1p6_forbids_reverse_by_default_and_env_can_restore(monkeypatch):
    for var in (
        "GO2W_BLOCKER_MODE",
        "GO2W_WORLD_PATH",
        "GO2W_DETOUR_REWARD",
        "GO2W_ACTOR_LOCAL_ONLY",
        "GO2W_MIN_FORWARD_VELOCITY",
    ):
        monkeypatch.delenv(var, raising=False)
    from isaaclab_nav_task.navigation.config.go2w import navigation_env_cfg as go2w_cfg

    for cls in (
        go2w_cfg.Go2WNavigationEnvCfg_PathAwareV1p6,
        go2w_cfg.Go2WNavigationEnvCfg_PathAwareV1p6_PLAY,
    ):
        cfg = cls()
        assert cfg.actions.velocity_command.min_forward_velocity == 0.0, cls.__name__
        assert cfg.actions.velocity_command.nonnegative_vx is True, cls.__name__

    monkeypatch.setenv("GO2W_MIN_FORWARD_VELOCITY", "-1.5")
    cfg = go2w_cfg.Go2WNavigationEnvCfg_PathAwareV1p6()
    assert cfg.actions.velocity_command.min_forward_velocity == -1.5
    assert cfg.actions.velocity_command.nonnegative_vx is False


def test_nonnegative_vx_uses_relu_tanh_and_ignores_vx_bias():
    term = _make_term(
        min_forward_velocity=0.0,
        nonnegative_vx=True,
        enable_low_pass_filter=False,
        policy_bias=[[0.2, 0.0, 0.0], [0.2, 0.0, 0.0]],
    )
    term.process_actions(torch.tensor([[-2.0, -1.0, -1.0], [0.5, -1.0, -1.0]]))
    out = term.processed_actions
    # vx = v_max * max(tanh(a), 0): negative raw -> exact 0 even with positive x bias;
    # positive raw -> tanh(a) * scaling without the additive bias.
    assert out[0, 0].item() == 0.0
    assert math.isclose(out[1, 0].item(), 1.5 * math.tanh(0.5), rel_tol=1e-5)
    assert torch.all(out[:, 0] >= 0.0)
    # vy / omega still carry the bias/scaling path.
    assert math.isclose(out[0, 1].item(), math.tanh(-1.0), rel_tol=1e-5)
    assert math.isclose(out[0, 2].item(), math.tanh(-1.0), rel_tol=1e-5)
    # Raw actions are preserved for the policy's `last_action` observation.
    assert torch.allclose(term.raw_actions[:, 0], torch.tensor([-2.0, 0.5]))


def test_nonnegative_vx_low_pass_stays_stopped():
    term = _make_term(min_forward_velocity=0.0, nonnegative_vx=True)
    term.process_actions(torch.tensor([[-2.0, -1.0, -1.0], [0.5, -1.0, -1.0]]))
    out = term.processed_actions
    assert out[0, 0].item() == 0.0
    assert math.isclose(out[1, 0].item(), 0.5 * 1.5 * math.tanh(0.5), rel_tol=1e-5)
    term.process_actions(torch.tensor([[-2.0, -1.0, -1.0], [-2.0, -1.0, -1.0]]))
    out = term.processed_actions
    assert torch.all(out[:, 0] >= 0.0)
    assert torch.all(term.filtered_velocity_commands[:, 0] >= 0.0)


def test_forward_only_clamps_negative_vx_and_filter_state():
    term = _make_term(min_forward_velocity=0.0)
    # raw -2.0 -> tanh(-2)*1.5 < 0 must become 0; positive env1 vx stays positive.
    term.process_actions(torch.tensor([[-2.0, -1.0, -1.0], [1.0, -1.0, -1.0]]))
    out = term.processed_actions
    assert torch.all(out[:, 0] >= 0.0)
    assert torch.all(term.filtered_velocity_commands[:, 0] >= 0.0)
    assert out[0, 0].item() == 0.0
    assert math.isclose(out[1, 0].item(), 0.5 * math.tanh(1.0) * 1.5, rel_tol=1e-5)
    # vy / omega are not clamped.
    assert math.isclose(out[1, 1].item(), 0.5 * math.tanh(-1.0), rel_tol=1e-5)
    assert math.isclose(out[1, 2].item(), 0.5 * math.tanh(-1.0), rel_tol=1e-5)

    # Repeated reverse commands keep both output and filter state non-negative.
    term.process_actions(torch.tensor([[-2.0, -1.0, -1.0], [-2.0, -1.0, -1.0]]))
    out = term.processed_actions
    assert torch.all(out[:, 0] >= 0.0)
    assert torch.all(term.filtered_velocity_commands[:, 0] >= 0.0)
    assert term.filtered_velocity_commands[1, 0].item() > 0.0
    # Raw actions are preserved for the policy's `last_action` observation.
    assert torch.all(term.raw_actions[:, 0] < 0.0)


def test_min_forward_velocity_none_keeps_original_reverse_action_space():
    term = _make_term(min_forward_velocity=None, enable_low_pass_filter=False)
    term.process_actions(torch.tensor([[-2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    out = term.processed_actions
    assert math.isclose(out[0, 0].item(), math.tanh(-2.0) * 1.5, rel_tol=1e-5)
    assert out[0, 0].item() < 0.0
    assert out[1, 0].item() > 0.0
