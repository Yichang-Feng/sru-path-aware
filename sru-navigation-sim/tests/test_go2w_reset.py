"""Regression tests for the Go2W episode-reset fix (2026-12-18).

Previously Go2W configs set `events.reset_robot_joints = None`, so episode resets never restored
the joint state (IsaacLab's `Articulation.reset` only resets actuators/wrenches) and the navigation
action term carried its filtered/low-level action buffers across episodes. These tests lock in the
fixed-stance joint reset event and the action-term reset hook.
"""

from __future__ import annotations

import torch


def test_go2w_configs_reset_joints_to_fixed_default_stance(monkeypatch):
    for var in ("GO2W_BLOCKER_MODE", "GO2W_WORLD_PATH", "GO2W_DETOUR_REWARD", "GO2W_ACTOR_LOCAL_ONLY"):
        monkeypatch.delenv(var, raising=False)
    from isaaclab_nav_task.navigation.config.go2w import navigation_env_cfg as go2w_cfg

    for cls in (
        go2w_cfg.Go2WNavigationEnvCfg_PathAwareV1p6,
        go2w_cfg.Go2WNavigationEnvCfg_PathAwareV1p6_PLAY,
    ):
        cfg = cls()
        event = cfg.events.reset_robot_joints
        assert event is not None, f"{cls.__name__} disabled the joint reset event"
        assert event.params["position_range"] == (1.0, 1.0)
        assert event.params["velocity_range"] == (0.0, 0.0)


def test_navigation_action_reset_clears_per_episode_buffers():
    from isaaclab_nav_task.navigation.mdp.navigation.actions.navigation_se2_actions import (
        PerceptiveNavigationSE2Action,
    )

    term = PerceptiveNavigationSE2Action.__new__(PerceptiveNavigationSE2Action)
    n = 4
    term._raw_navigation_velocity_actions = torch.ones((n, 3))
    term._processed_navigation_velocity_actions = torch.ones((n, 3))
    term._prev_filtered_velocity_commands = torch.ones((n, 3))
    term._low_level_position_actions = torch.ones((n, 12))
    term._prev_low_level_position_actions = torch.ones((n, 12))
    term._low_level_velocity_actions = torch.ones((n, 4))
    term._prev_low_level_velocity_actions = torch.ones((n, 4))

    term.reset(env_ids=torch.tensor([1, 3]))
    for name in (
        "_raw_navigation_velocity_actions",
        "_processed_navigation_velocity_actions",
        "_prev_filtered_velocity_commands",
        "_low_level_position_actions",
        "_prev_low_level_position_actions",
        "_low_level_velocity_actions",
        "_prev_low_level_velocity_actions",
    ):
        buf = getattr(term, name)
        assert torch.all(buf[[1, 3]] == 0.0), name
        assert torch.all(buf[[0, 2]] == 1.0), name

    term.reset()  # whole batch
    for name in (
        "_raw_navigation_velocity_actions",
        "_processed_navigation_velocity_actions",
        "_prev_filtered_velocity_commands",
        "_low_level_position_actions",
        "_prev_low_level_position_actions",
        "_low_level_velocity_actions",
        "_prev_low_level_velocity_actions",
    ):
        assert torch.all(getattr(term, name) == 0.0), name
