"""Tests for the sru-local path-encoder fine-tuning plumbing (2026-12-18)."""

from __future__ import annotations

import math

import pytest
import torch


def _small_actor():
    from rsl_rl.modules import ActorCriticSRU

    return ActorCriticSRU(
        2596,
        5793,
        3,
        actor_hidden_dims=[32, 16],
        critic_hidden_dims=[32, 16],
        activation="elu",
        init_noise_std=1.0,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
        rnn_type="lstm_sru",
        dropout=0.2,
        rnn_hidden_size=32,
        rnn_num_layers=1,
        num_cameras=1,
        path_length=24,
        path_embed_dim=32,
        path_input_dim=4,
        near_far_attention=False,
        local_path_points=6,
        near_query_points=0,
        local_path_horizon_m=4.5,
        local_path_distances_m=[0.4, 0.8, 1.2, 2.0, 3.0, 4.5],
        critic_path_length=80,
        log_std_min=-2.5,
        log_std_max=-0.4,
    )


def test_freeze_actor_modules_marks_requires_grad_and_optimizer_excludes_them(monkeypatch):
    monkeypatch.setenv("GO2W_FREEZE_ACTOR_MODULES", "attn_image_net,memory_a")
    actor = _small_actor()
    assert all(not p.requires_grad for p in actor.attn_image_net.parameters())
    assert all(not p.requires_grad for p in actor.memory_a.parameters())
    assert all(p.requires_grad for p in actor.attn_path_net.parameters())
    assert all(p.requires_grad for p in actor.actor.parameters())
    assert all(p.requires_grad for p in actor.critic.parameters())

    # MDPO's parameter split must exclude frozen tensors: the Muon step cannot take None grads.
    from rsl_rl.algorithms.mdpo import MDPO

    mdpo = MDPO.__new__(MDPO)
    hidden, nonhidden = mdpo._separate_parameters(actor)
    selected = {id(p) for p in hidden + nonhidden}
    frozen = {id(p) for p in actor.attn_image_net.parameters()} | {
        id(p) for p in actor.memory_a.parameters()
    }
    assert selected.isdisjoint(frozen)
    trainable = {id(p) for p in actor.parameters() if p.requires_grad}
    assert selected == trainable


def test_freeze_actor_modules_rejects_unknown_name(monkeypatch):
    monkeypatch.setenv("GO2W_FREEZE_ACTOR_MODULES", "does_not_exist")
    with pytest.raises(ValueError, match="not a module of ActorCriticSRU"):
        _small_actor()


def test_v1p6_finetune_preset_sets_single_attention_low_lr_and_fixed_noise(monkeypatch):
    monkeypatch.setenv("GO2W_ACTOR_LOCAL_ONLY", "1")
    monkeypatch.setenv("GO2W_SRULOCAL_FINETUNE", "1")
    monkeypatch.delenv("GO2W_NEAR_FAR_ATTENTION", raising=False)
    from isaaclab_nav_task.navigation.config.go2w.agents.rsl_rl_cfg import (
        Go2WNavMDPORunnerPathAwareV1p6Cfg,
    )

    cfg = Go2WNavMDPORunnerPathAwareV1p6Cfg()
    assert cfg.policy.path_length == 24
    assert cfg.policy.local_path_points == 6
    assert cfg.policy.near_far_attention is False
    assert cfg.algorithm.learning_rate == pytest.approx(2.0e-4)
    assert cfg.algorithm.min_learning_rate == pytest.approx(2.0e-5)
    assert cfg.algorithm.log_std_schedule == "fixed"
    assert cfg.algorithm.log_std_tail_start == 0
    assert cfg.policy.log_std_max == pytest.approx(math.log(0.33))


def test_v1p6_near_far_attention_override(monkeypatch):
    monkeypatch.delenv("GO2W_ACTOR_LOCAL_ONLY", raising=False)
    monkeypatch.delenv("GO2W_SRULOCAL_FINETUNE", raising=False)
    monkeypatch.setenv("GO2W_NEAR_FAR_ATTENTION", "0")
    from isaaclab_nav_task.navigation.config.go2w.agents.rsl_rl_cfg import (
        Go2WNavMDPORunnerPathAwareV1p6Cfg,
    )

    assert Go2WNavMDPORunnerPathAwareV1p6Cfg().policy.near_far_attention is False
    monkeypatch.setenv("GO2W_NEAR_FAR_ATTENTION", "bogus")
    with pytest.raises(ValueError, match="GO2W_NEAR_FAR_ATTENTION"):
        Go2WNavMDPORunnerPathAwareV1p6Cfg()
