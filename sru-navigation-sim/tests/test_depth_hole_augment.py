"""Unit tests for the real depth-hole replay (v1.6)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from isaaclab_nav_task.navigation.mdp.depth_utils.hole_augment import (
    DepthHoleAugment,
    DepthHoleAugmentCfg,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIBRARY = os.path.join(
    ROOT, "sru-navigation-sim", "isaaclab_nav_task", "navigation", "assets", "data",
    "depth_masks", "hole_masks_64x40.npz",
)


@pytest.mark.skipif(not os.path.isfile(LIBRARY), reason="hole mask library not built")
def test_mask_library_and_replay_shapes():
    cfg = DepthHoleAugmentCfg(
        library_path=LIBRARY,
        p_active=1.0,
        p_stairs=1.0,
        p_severe=1.0,
        max_advance=1,
        flip_prob=0.0,
        shift_px=0,
    )
    aug = DepthHoleAugment(cfg, torch.device("cpu"))
    assert aug.masks.ndim == 3 and aug.masks.shape[1:] == (40, 64)
    assert aug.masks.dtype == torch.bool

    b = 8
    env = SimpleNamespace(episode_length_buf=torch.ones(b, dtype=torch.long))
    depth = torch.ones(b, 1, 40, 64)
    mask = aug.mask_for(depth, env)
    assert mask is not None and mask.shape == (b, 1, 40, 64)
    assert mask.dtype == torch.bool
    # p_active=1, stairs group masks always have holes.
    assert mask.any()
    assert mask.float().mean().item() > 0.02

    # Masking is exactly `depth[mask] = 0` on the caller side.
    masked = depth.masked_fill(mask, 0.0)
    assert torch.equal(masked, torch.where(mask, torch.zeros_like(depth), depth))
    assert (masked <= 0).float().mean().item() > 0.02


@pytest.mark.skipif(not os.path.isfile(LIBRARY), reason="hole mask library not built")
def test_inactive_episodes_return_no_mask():
    cfg = DepthHoleAugmentCfg(library_path=LIBRARY, p_active=0.0)
    aug = DepthHoleAugment(cfg, torch.device("cpu"))
    env = SimpleNamespace(episode_length_buf=torch.ones(4, dtype=torch.long))
    depth = torch.ones(4, 1, 40, 64)
    assert aug.mask_for(depth, env) is None


@pytest.mark.skipif(not os.path.isfile(LIBRARY), reason="hole mask library not built")
def test_temporal_advance_stays_inside_session():
    cfg = DepthHoleAugmentCfg(
        library_path=LIBRARY,
        p_active=1.0,
        p_stairs=1.0,
        p_severe=0.0,
        max_advance=1,
        advance_every_steps=1,
        flip_prob=0.0,
        shift_px=0,
    )
    aug = DepthHoleAugment(cfg, torch.device("cpu"))
    b = 2
    env = SimpleNamespace(episode_length_buf=torch.ones(b, dtype=torch.long))
    depth = torch.ones(b, 1, 40, 64)
    aug.mask_for(depth, env)
    first = aug.cursor.clone()
    # Leave the reset state: `episode_length_buf <= 1` would resample the mask on every call.
    env.episode_length_buf = torch.full((b,), 10, dtype=torch.long)
    for _ in range(3):
        mask = aug.mask_for(depth, env)
        assert mask is not None
        assert bool((aug.cursor >= aug.env_sess_start).all())
        assert bool((aug.cursor < aug.env_sess_end).all())
    assert bool((aug.cursor != first).any())


@pytest.mark.skipif(not os.path.isfile(LIBRARY), reason="hole mask library not built")
def test_frames_advance_once_per_second_of_sim_time():
    """The recordings are 1 Hz and the policy steps at 5 Hz: one frame per 5 steps."""
    cfg = DepthHoleAugmentCfg(
        library_path=LIBRARY,
        p_active=1.0,
        p_stairs=1.0,
        p_severe=0.0,
        max_advance=1,
        advance_every_steps=5,
        flip_prob=0.0,
        shift_px=0,
    )
    aug = DepthHoleAugment(cfg, torch.device("cpu"))
    b = 2
    env = SimpleNamespace(episode_length_buf=torch.ones(b, dtype=torch.long))
    depth = torch.ones(b, 1, 40, 64)
    aug.mask_for(depth, env)  # reset; tick 1
    start = aug.cursor.clone()
    env.episode_length_buf = torch.full((b,), 10, dtype=torch.long)
    for _ in range(3):  # ticks 2, 3, 4 - still on the same recorded frame
        aug.mask_for(depth, env)
    assert torch.equal(aug.cursor, start)
    aug.mask_for(depth, env)  # tick 5 - advance
    assert bool((aug.cursor != start).any())
