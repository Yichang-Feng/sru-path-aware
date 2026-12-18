"""v1.6 near-query acceptance tests.

Covers the parts that do not need an Isaac app:
- the 2 m / 5 point local path sampling;
- the observation layout contract (80-float path block, 2 m term, no start point, raw log);
- the exact near/far surgery identity and the near-pool mean initialisation;
- the actor forward, path-dropout masking and the legacy single-query path.
"""

from __future__ import annotations

import math

import pytest
import torch

from isaaclab_nav_task.navigation.mdp.navigation.path_generator import MultiPath


# ---------------------------------------------------------------------------
# Local path sampling
# ---------------------------------------------------------------------------


def make_straight_multi_path() -> MultiPath:
    """A 10 m straight path along +x with the robot at the origin, in one env."""
    mp = MultiPath.__new__(MultiPath)
    mp.num_envs = 1
    mp.device = torch.device("cpu")
    mp.size_path = 15
    mp.num_dense = 101
    x = torch.linspace(0.0, 10.0, mp.num_dense)
    zeros = torch.zeros_like(x)
    mp.paths_dense_w = torch.stack([x, zeros, zeros], dim=-1).unsqueeze(0)
    mp.cum_dense = x.unsqueeze(0)
    mp.s_track = torch.zeros(1)
    mp._last_inv_pos = torch.zeros(1, 3)
    mp._last_inv_rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]])  # w, x, y, z
    return mp


def test_v16_local_path_samples_0p4_to_2m_without_the_robot():
    mp = make_straight_multi_path()
    local = mp.get_path_local(horizon_m=2.0, num_points=5, include_start=False, raw_log_distance=True)

    assert local.shape == (1, 5, 4)
    distances = local[0, :, 3].exp() - 1.0
    assert torch.allclose(distances, torch.tensor([0.4, 0.8, 1.2, 1.6, 2.0]), atol=1e-5)
    # Straight ahead in the body frame, and the raw log distance is not row-normalised.
    assert torch.allclose(local[0, :, 0], torch.ones(5))
    assert torch.allclose(local[0, :, 1:3], torch.zeros(5, 2))
    # The last sample stays at the horizon, which the heading reward relies on.
    assert local[0, -1, 3].item() == pytest.approx(math.log(3.0), rel=1e-5)


def test_v16_local_path_old_sampling_is_unchanged():
    mp = make_straight_multi_path()
    local = mp.get_path_local(horizon_m=2.0)  # old defaults: 15 points, includes the robot

    assert local.shape == (1, 15, 4)
    assert local[0, 0, 3].item() == pytest.approx(0.0, abs=1e-6)
    assert local[0, -1, 3].item() == pytest.approx(1.0, rel=1e-5)  # normalised: max log is 1.0


def test_v16_local_path_is_zero_without_a_robot_pose():
    mp = make_straight_multi_path()
    mp._last_inv_pos = None
    local = mp.get_path_local(horizon_m=2.0, num_points=5, include_start=False, raw_log_distance=True)
    assert local.shape == (1, 5, 4)
    assert torch.count_nonzero(local) == 0


# ---------------------------------------------------------------------------
# Observation / config contract
# ---------------------------------------------------------------------------


def test_v16_b2w_observation_term_is_2m5_points():
    from isaaclab_nav_task.navigation.config.b2w.agents.rsl_rl_cfg import B2WNavMDPORunnerCfg
    from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import B2WNavigationEnvCfg

    # The proprioceptive block, in concatenation order, with the dimension each term emits.
    # v1.8 rev 9 (2026-12-07): `distance_to_path` is no longer an observation.
    # 2026-12-18: the policy (actor) no longer carries `target_position`; the critic keeps it.
    policy_proprio_terms = {
        "base_lin_vel": 3,
        "base_ang_vel": 3,
        "projected_gravity": 3,
        "last_action": 3,
    }
    critic_proprio_terms = {
        **policy_proprio_terms,
        "target_position": 4,
    }
    env_cfg = B2WNavigationEnvCfg()
    for group, expected_terms in (
        (env_cfg.observations.policy, policy_proprio_terms),
        (env_cfg.observations.critic, critic_proprio_terms),
    ):
        # `ObservationManager` enumerates `group.__dict__`, which also holds the group flags; keep
        # only the term entries, whose order is the concatenation order.
        names = [n for n, v in group.__dict__.items() if hasattr(v, "func")]
        assert "distance_to_path" not in names
        assert names.index("target_path_local") == names.index("target_path") + 1
        # The proprio terms must be exactly this prefix, in this order.
        assert names[: len(expected_terms)] == list(expected_terms)
        term = group.__dict__["target_path_local"]
        assert term.params["horizon_m"] == pytest.approx(2.0)
        assert term.params["num_points"] == 5
        assert term.params["include_start"] is False
        assert term.params["raw_log_distance"] is True
        assert term.noise.translation == pytest.approx(0.15)
    assert "target_position" not in [
        n for n, v in env_cfg.observations.policy.__dict__.items() if hasattr(v, "func")
    ]
    assert "target_position" in [
        n for n, v in env_cfg.observations.critic.__dict__.items() if hasattr(v, "func")
    ]

    agent_cfg = B2WNavMDPORunnerCfg()
    assert agent_cfg.policy.path_length == 80
    assert agent_cfg.policy.near_far_attention is True
    assert agent_cfg.policy.local_path_points == 5
    assert agent_cfg.algorithm.path_dropout_prob == pytest.approx(0.2)

    # Actor and critic proprioceptive dims now differ: actor 12, critic 16. The actor query token
    # is the full 12-dim proprio plus one local path point (16 wide, matching `info_proj`), and the
    # goal query branch gets the same 16-wide token with the 4 path-point slots zeroed.
    from rsl_rl.modules import ActorCriticSRU

    actor_proprio_dim = sum(policy_proprio_terms.values())
    critic_proprio_dim = sum(critic_proprio_terms.values())
    model = ActorCriticSRU(
        num_actor_obs=actor_proprio_dim + 80 + 2560,
        num_critic_obs=critic_proprio_dim + 80 + 1 + 3136 + 2560,
        num_actions=3,
        actor_hidden_dims=[64, 32],
        critic_hidden_dims=[64, 32],
        activation="elu",
        rnn_hidden_size=32,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
        path_length=80,
        path_input_dim=4,
        near_far_attention=True,
        local_path_points=5,
        log_std_min=-2.5,
        log_std_max=0.1,
    )
    assert model.actor_proprioceptive_input_dim == actor_proprio_dim == 12
    assert model.critic_proprioceptive_input_dim == critic_proprio_dim == 16
    assert model.actor_has_target_position is False
    assert model.near_info_prefix_dim == actor_proprio_dim == 12
    assert model.attn_info_dim == model.near_info_prefix_dim + model.path_input_dim == 16
    assert model.goal_pad_width == 4


# ---------------------------------------------------------------------------
# Near/far attention surgery
# ---------------------------------------------------------------------------


def _split_into_far_near(old, new) -> None:
    wq, wk, wv = old.cross_attn.in_proj_weight.chunk(3)
    bq, bk, bv = old.cross_attn.in_proj_bias.chunk(3)
    with torch.no_grad():
        for group, sl in ((new.far_attn, slice(0, 32)), (new.near_attn, slice(32, 64))):
            group.q_proj.weight.copy_(wq[sl])
            group.q_proj.bias.copy_(bq[sl])
            group.k_proj.weight.copy_(wk[sl])
            group.k_proj.bias.copy_(bk[sl])
            group.v_proj.weight.copy_(wv[sl])
            group.v_proj.bias.copy_(bv[sl])
        new.far_attn.out_proj.weight.copy_(old.cross_attn.out_proj.weight[:, :32])
        new.far_attn.out_proj.bias.copy_(old.cross_attn.out_proj.bias)
        new.near_attn.out_proj.weight.copy_(old.cross_attn.out_proj.weight[:, 32:])
        new.near_attn.out_proj.bias.zero_()


def test_v16_near_far_split_is_exact_when_both_queries_agree():
    from rsl_rl.networks.sru_memory.attention import (
        CrossAttentionFuseModule,
        NearFarCrossAttentionFuseModule,
    )

    torch.manual_seed(0)
    old = CrossAttentionFuseModule(64, 17, 4, (1, 5, 8)).eval()
    new = NearFarCrossAttentionFuseModule(64, 17, 4, (1, 5, 8), near_num_tokens=5).eval()
    new.load_state_dict(
        {k: v for k, v in old.state_dict().items() if not k.startswith("cross_attn")}, strict=False
    )
    _split_into_far_near(old, new)

    img = torch.randn(3, 64, 5, 8)
    info = torch.randn(3, 17)
    with torch.inference_mode():
        expected = old(img, info)
        actual = new(img, info, info.unsqueeze(1).expand(-1, 5, -1))
    assert torch.allclose(actual, expected, atol=1e-6)


def test_v16_near_pool_starts_as_a_mean():
    from rsl_rl.networks.sru_memory.attention import NearFarCrossAttentionFuseModule

    module = NearFarCrossAttentionFuseModule(64, 17, 4, (1, 5, 8), near_num_tokens=5)
    weight = module.near_pool.weight.detach()
    assert weight.shape == (32, 160)
    for token in range(5):
        block = weight[:, token * 32 : (token + 1) * 32]
        assert torch.allclose(block, torch.eye(32) / 5)
    assert torch.count_nonzero(module.near_pool.bias) == 0


# ---------------------------------------------------------------------------
# Actor, path dropout, legacy path
# ---------------------------------------------------------------------------


def make_actor(near_far: bool = True):
    from rsl_rl.modules.actor_critic_sru import ActorCriticSRU

    return ActorCriticSRU(
        num_actor_obs=2652,
        num_critic_obs=5793,
        num_actions=3,
        actor_hidden_dims=[64, 32],
        critic_hidden_dims=[64, 32],
        activation="elu",
        dropout=0.2,
        rnn_hidden_size=32,
        rnn_num_layers=1,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
        path_length=80,
        path_input_dim=4,
        near_far_attention=near_far,
        local_path_points=5 if near_far else 0,
        log_std_min=-2.5,
        log_std_max=0.1,
    )


def test_v16_actor_forward_and_batch_shapes():
    actor = make_actor().eval()
    obs = torch.randn(4, 2652)
    critic_obs = torch.randn(4, 5793)
    with torch.inference_mode():
        assert actor.act_inference(obs).shape == (4, 3)
        assert actor.evaluate(critic_obs).shape == (4, 1)

    # Batch mode reshapes path observations to (-1, path_length); the near tokens must survive it.
    actor.train()
    seq_len, batch = 3, 2
    batch_obs = torch.randn(seq_len, batch, 2652)
    batch_critic_obs = torch.randn(seq_len, batch, 5793)
    masks = torch.ones(seq_len, batch, dtype=torch.bool)
    hidden = (torch.zeros(1, batch, 32), torch.zeros(1, batch, 32))
    with torch.no_grad():
        out = actor.process_actor_input(batch_obs, masks, hidden)
    assert out.shape == (seq_len, batch, 32 + 32)  # RNN hidden + path embedding


def test_v16_jit_exporter_reproduces_the_near_query():
    """The exporter rebuilds the near token from its own copy of the layout.

    A drift between that copy and `ActorCriticSRU.process_actor_input` is invisible in training and
    only shows up as a wrong query on the robot, so pin the two together numerically.
    """
    import os
    import tempfile

    actor = make_actor().eval()
    obs = torch.randn(1, 2652)
    with torch.no_grad():
        reference = actor.act_inference(obs)
        with tempfile.TemporaryDirectory() as tmp:
            actor.export_jit(path=tmp, filename="policy.pt")
            exported = torch.jit.load(os.path.join(tmp, "policy.pt"))
            exported_out = exported(obs)
    assert torch.allclose(exported_out, reference, atol=1e-5)


def test_v16_path_dropout_mask_semantics():
    actor = make_actor().eval()
    obs = torch.randn(4, 2652)
    mask = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
    masked = actor.apply_path_dropout(obs, mask)

    dropped = masked[[0, 2]]
    kept = masked[[1, 3]]
    # proprio [0:12], global path [12:72], local path [72:92], image [92:]
    assert torch.count_nonzero(dropped[:, 12:72]) == 0
    assert torch.allclose(kept[:, 12:92], obs[[1, 3], 12:92])
    # The local block is the forward anchor, not zeros: direction (1,0,0) + log(1+d).
    anchor = dropped[0, 72:92].reshape(5, 4)
    assert torch.allclose(anchor[:, 0], torch.ones(5))
    assert torch.allclose(anchor[:, 1:3], torch.zeros(5, 2))
    assert torch.allclose(anchor[:, 3].exp() - 1.0, torch.tensor([0.4, 0.8, 1.2, 1.6, 2.0]), atol=1e-5)
    # The proprioceptive block is untouched: dropout removes the path, not the body state.
    assert torch.allclose(dropped[:, :12], obs[[0, 2], :12])


def test_v16_ppo_sets_and_resamples_the_mask():
    from rsl_rl.algorithms.ppo import PPO

    actor = make_actor().eval()
    algo = PPO(actor, path_dropout_prob=1.0, device="cpu")
    obs = torch.randn(3, 2652)
    masked = algo._apply_path_dropout(obs)
    assert torch.count_nonzero(masked[:, 12:72]) == 0
    assert (algo._path_dropout_mask == 1).all()

    algo._path_dropout_mask = torch.zeros(3, 1)
    algo._resample_path_dropout(torch.ones(3, 1))
    assert (algo._path_dropout_mask == 1).all()

    # p = 0 is a no-op (the Go2W / legacy path).
    algo.zero = PPO(actor, path_dropout_prob=0.0, device="cpu")
    assert torch.equal(algo.zero._apply_path_dropout(obs), obs)


def test_v16_legacy_single_query_actor_still_runs_with_the_80_float_path():
    actor = make_actor(near_far=False).eval()
    obs = torch.randn(3, 2652)
    with torch.inference_mode():
        assert actor.act_inference(obs).shape == (3, 3)
    assert not hasattr(actor.attn_image_net, "far_attn")


# ---------------------------------------------------------------------------
# Actor-local-only layout (2026-12-14, opt-in `GO2W_ACTOR_LOCAL_ONLY=1`)
# ---------------------------------------------------------------------------


def test_actor_local_only_local_path_uses_explicit_distances():
    mp = make_straight_multi_path()
    local = mp.get_path_local(
        distances_m=[0.4, 0.8, 1.2, 2.0, 3.0, 4.5], raw_log_distance=True
    )
    assert local.shape == (1, 6, 4)
    assert torch.allclose(
        local[0, :, 3].exp() - 1.0,
        torch.tensor([0.4, 0.8, 1.2, 2.0, 3.0, 4.5]),
        atol=1e-5,
    )
    assert torch.allclose(local[0, :, 0], torch.ones(6))
    assert torch.allclose(local[0, :, 1:3], torch.zeros(6, 2))


def test_actor_local_only_config_layout(monkeypatch):
    monkeypatch.setenv("GO2W_ACTOR_LOCAL_ONLY", "1")

    from isaaclab_nav_task.navigation.config.go2w.agents.rsl_rl_cfg import (
        Go2WNavMDPORunnerPathAwareV1p6Cfg,
    )
    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV1p6,
    )

    cfg = Go2WNavigationEnvCfg_PathAwareV1p6()

    def terms(group):
        return [name for name, value in group.__dict__.items() if hasattr(value, "func")]

    policy_terms = terms(cfg.observations.policy)
    critic_terms = terms(cfg.observations.critic)
    # Actor: no global path, no target_position; the local block sits directly after last_action.
    assert "target_path" not in policy_terms
    assert "target_position" not in policy_terms
    assert policy_terms.index("target_path_local") == policy_terms.index("last_action") + 1
    local = cfg.observations.policy.target_path_local
    assert local.params["distances_m"] == [0.4, 0.8, 1.2, 2.0, 3.0, 4.5]
    assert local.noise is not None
    # Critic: keeps the global path, target_position, and its local block is noise-free.
    assert "target_path" in critic_terms
    assert "target_position" in critic_terms
    critic_local = cfg.observations.critic.target_path_local
    assert critic_local.noise is None
    assert critic_local.params["num_points"] == 5

    agent = Go2WNavMDPORunnerPathAwareV1p6Cfg()
    assert agent.policy.path_length == 24
    assert agent.policy.local_path_points == 6
    assert agent.policy.critic_path_length == 80
    assert agent.policy.local_path_distances_m == [0.4, 0.8, 1.2, 2.0, 3.0, 4.5]
    assert agent.policy.near_far_attention is True


def test_actor_local_only_is_off_by_default(monkeypatch):
    monkeypatch.delenv("GO2W_ACTOR_LOCAL_ONLY", raising=False)

    from isaaclab_nav_task.navigation.config.go2w.agents.rsl_rl_cfg import (
        Go2WNavMDPORunnerPathAwareV1p6Cfg,
    )
    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV1p6,
    )

    cfg = Go2WNavigationEnvCfg_PathAwareV1p6()
    assert hasattr(cfg.observations.policy, "target_path")
    assert cfg.observations.policy.target_path_local.noise is not None

    agent = Go2WNavMDPORunnerPathAwareV1p6Cfg()
    assert agent.policy.path_length == 80
    assert agent.policy.local_path_points == 5
    assert agent.policy.critic_path_length is None


def test_actor_local_only_network_slices_and_forward(monkeypatch):
    from rsl_rl.modules import ActorCriticSRU

    distances = [0.4, 0.8, 1.2, 2.0, 3.0, 4.5]
    actor_critic = ActorCriticSRU(
        2596,
        5793,
        3,
        actor_hidden_dims=[32, 16],
        critic_hidden_dims=[32, 16],
        activation="elu",
        rnn_hidden_size=32,
        rnn_type="lstm_sru",
        rnn_num_layers=1,
        dropout=0.0,
        num_cameras=1,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
        path_length=24,
        near_far_attention=True,
        local_path_points=6,
        local_path_horizon_m=4.5,
        local_path_distances_m=distances,
        critic_path_length=80,
        init_noise_std=1.0,
    )
    actor_critic.eval()
    assert actor_critic.actor_proprioceptive_input_dim == 12
    assert actor_critic.critic_proprioceptive_input_dim == 16
    assert actor_critic.num_waypoints == 6
    assert actor_critic.critic_num_waypoints == 20

    obs = torch.randn(2, 2596)
    with torch.inference_mode():
        actor_critic.memory_a.hidden_states = None
        assert actor_critic.act_inference(obs).shape == (2, 3)
        actor_critic.memory_c.hidden_states = None
        actor_critic.process_critic_input(torch.randn(2, 5793), None, None)

    # Path dropout replaces the 24-float local block with the explicit-distance anchors.
    masked = actor_critic.apply_path_dropout(obs, torch.ones(2, 1))
    anchor = masked[0, 12:36].reshape(6, 4)
    assert torch.allclose(anchor[:, 0], torch.ones(6))
    assert torch.allclose(
        anchor[:, 3].exp() - 1.0, torch.tensor(distances), atol=1e-5
    )


def test_actor_obs_without_target_position_feeds_no_goal_info_to_query_or_sru():
    """2026-12-18: actor proprio is 12 dims; no target_position reaches query or SRU.

    With target_position removed from the policy observation group, every cross-attention query
    token is `[proprio 12 | local point 4]` (16 wide). The state/goal query branch receives the
    same 12-dim proprio padded with four zeros (the path-point slots), and the SRU input is
    `img_feat 64 + proprio 12 = 76` (was 80 with target_position).
    """
    from rsl_rl.modules import ActorCriticSRU

    actor = ActorCriticSRU(
        12 + 24 + 2560,
        5793,
        3,
        actor_hidden_dims=[32, 16],
        critic_hidden_dims=[32, 16],
        activation="elu",
        dropout=0.0,
        rnn_hidden_size=32,
        rnn_num_layers=1,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
        path_length=24,
        near_far_attention=True,
        local_path_points=6,
        near_query_points=4,
        local_path_horizon_m=4.5,
        local_path_distances_m=[0.4, 0.8, 1.2, 2.0, 3.0, 4.5],
        critic_path_length=80,
        init_noise_std=1.0,
    ).eval()
    assert actor.actor_proprioceptive_input_dim == 12
    assert actor.critic_proprioceptive_input_dim == 16
    assert actor.actor_has_target_position is False
    assert actor.near_info_prefix_dim == 12
    assert actor.attn_info_dim == 16
    assert actor.mlp_input_dim_actor == 64 + 12
    cell = actor.memory_a.rnn.cells[0]
    assert cell.linear_all.in_features == 76 + 32
    assert cell.transform_gate.in_features == 76

    captured = {}
    hook = actor.attn_image_net.register_forward_pre_hook(
        lambda mod, args: captured.setdefault("attn", args)
    )
    rnn_cap = {}
    hook_rnn = cell.transform_gate.register_forward_pre_hook(
        lambda mod, args: rnn_cap.setdefault("x", args[0])
    )
    obs = torch.randn(2, 12 + 24 + 2560)
    with torch.inference_mode():
        actor.memory_a.hidden_states = None
        actor.act_inference(obs)
    hook.remove()
    hook_rnn.remove()

    img, info, near_info, far_info = captured["attn"]
    assert img.shape[1:] == (64, 5, 8)
    assert info.shape == (2, 16)
    torch.testing.assert_close(info[:, :12], obs[:, :12])
    assert torch.count_nonzero(info[:, 12:]) == 0
    assert near_info.shape == (2, 4, 16)
    assert far_info.shape == (2, 2, 16)
    torch.testing.assert_close(near_info[:, :, :12], obs[:, None, :12].expand(-1, 4, -1))
    local = obs[:, 12:36].reshape(2, 6, 4)
    torch.testing.assert_close(near_info[:, :, 12:], local[:, :4])
    torch.testing.assert_close(far_info[:, :, 12:], local[:, 4:])
    assert rnn_cap["x"].shape == (2, 76)


def test_world_path_switch_points_critic_terms_at_the_world_route(monkeypatch):
    monkeypatch.setenv("GO2W_WORLD_PATH", "1")
    monkeypatch.delenv("GO2W_ACTOR_LOCAL_ONLY", raising=False)

    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV1p6,
    )

    cfg = Go2WNavigationEnvCfg_PathAwareV1p6()
    critic = cfg.observations.critic
    assert critic.target_path.func.__name__ == "generated_path_world_reshaped"
    assert critic.target_path_local.func.__name__ == "generated_path_local_world_reshaped"
    assert critic.target_path.noise is None
    assert critic.target_path_local.noise is None
    # The actor keeps the nominal stale path; only the critic gets the privileged route.
    assert cfg.observations.policy.target_path_local.func.__name__ == "generated_path_local_reshaped"


def test_world_path_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv("GO2W_WORLD_PATH", raising=False)
    monkeypatch.delenv("GO2W_ACTOR_LOCAL_ONLY", raising=False)

    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV1p6,
    )

    cfg = Go2WNavigationEnvCfg_PathAwareV1p6()
    critic = cfg.observations.critic
    assert critic.target_path.func.__name__ == "generated_path_reshaped"
    assert critic.target_path_local.func.__name__ == "generated_path_local_reshaped"


def test_episode_prop_depth_camera_raycasts_the_kinematic_blocker(monkeypatch):
    """The depth camera must see the episode_prop cube, not only `/World/ground`.

    Plain `RayCaster` only supports a single static mesh, so before this the actor's depth image
    contained zero pixels of the kinematic blocker (the policy drove straight into it). The
    episode_prop config switches the sensor to `MultiMeshRayCasterCamera` with the blocker prim
    as a second, transform-tracked target while preserving pose/intrinsics/noise settings.
    """
    monkeypatch.setenv("GO2W_BLOCKER_MODE", "episode_prop")
    monkeypatch.setenv("GO2W_DETOUR_REWARD", "1")
    monkeypatch.setenv("GO2W_BLOCKER_SIZES", "0.4,1.2")
    monkeypatch.delenv("GO2W_ACTOR_LOCAL_ONLY", raising=False)
    monkeypatch.delenv("GO2W_WORLD_PATH", raising=False)

    from isaaclab.sensors import MultiMeshRayCasterCameraCfg

    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        GO2W_V1P6_CAMERA_FX,
        GO2W_V1P6_CAMERA_POS,
        Go2WNavigationEnvCfg_PathAwareV1p6,
    )

    cfg = Go2WNavigationEnvCfg_PathAwareV1p6()
    cam = cfg.scene.raycast_camera
    assert isinstance(cam, MultiMeshRayCasterCameraCfg)
    assert list(cam.mesh_prim_paths[:1]) == ["/World/ground"]
    targets = [t for t in cam.mesh_prim_paths[1:] if not isinstance(t, str)]
    assert len(targets) == 2
    assert [t.prim_expr for t in targets] == [
        "{ENV_REGEX_NS}/episode_blocker_s0",
        "{ENV_REGEX_NS}/episode_blocker_s1",
    ]
    for target in targets:
        assert target.track_mesh_transforms is True
        assert target.is_shared is True
    # Go2W v1p6's pose/intrinsics/period overrides must apply to the converted config.
    assert tuple(cam.offset.pos) == tuple(GO2W_V1P6_CAMERA_POS)
    assert (cam.pattern_cfg.width, cam.pattern_cfg.height) == (64, 40)
    assert cam.pattern_cfg.horizontal_aperture == pytest.approx(64 * 1.0 / GO2W_V1P6_CAMERA_FX)
    assert cam.update_period == cfg.decimation * cfg.sim.dt
    assert list(cam.data_types) == ["distance_to_image_plane"]


def test_blocker_off_keeps_the_plain_static_raycast_camera(monkeypatch):
    monkeypatch.delenv("GO2W_BLOCKER_MODE", raising=False)
    monkeypatch.delenv("GO2W_ACTOR_LOCAL_ONLY", raising=False)
    monkeypatch.delenv("GO2W_WORLD_PATH", raising=False)

    from isaaclab.sensors import MultiMeshRayCasterCameraCfg, RayCasterCameraCfg

    from isaaclab_nav_task.navigation.config.go2w.navigation_env_cfg import (
        Go2WNavigationEnvCfg_PathAwareV1p6,
    )

    cfg = Go2WNavigationEnvCfg_PathAwareV1p6()
    cam = cfg.scene.raycast_camera
    assert not isinstance(cam, MultiMeshRayCasterCameraCfg)
    assert isinstance(cam, RayCasterCameraCfg)
    assert list(cam.mesh_prim_paths) == ["/World/ground"]

# ---------------------------------------------------------------------------
# Near/far path-query split (GO2W_NEAR_QUERY_POINTS)
# ---------------------------------------------------------------------------


def test_near_far_path_group_module_splits_queries_and_mean_pools():
    from rsl_rl.networks.sru_memory.attention import (
        NearFarCrossAttentionFuseModule,
        NearFarPathGroupCrossAttentionFuseModule,
    )

    torch.manual_seed(0)
    old = NearFarCrossAttentionFuseModule(64, 16, 4, (1, 5, 8), near_num_tokens=6).eval()
    new = NearFarPathGroupCrossAttentionFuseModule(
        64, 16, 4, (1, 5, 8), near_num_tokens=4, far_num_tokens=2
    ).eval()
    assert new.near_pool.weight.shape == (32, 128)
    assert new.far_path_pool.weight.shape == (32, 64)
    far_w = new.far_path_pool.weight.detach()
    for token in range(2):
        assert torch.allclose(far_w[:, token * 32 : (token + 1) * 32], torch.eye(32) / 2)
    assert torch.count_nonzero(new.far_path_pool.bias) == 0

    # Exact equivalence with the unsplit module when the old near_attn is reused for both groups
    # and its pool weights are partitioned by token (near_pool bias on the near group only).
    with torch.no_grad():
        old_sd = old.state_dict()
        new_sd = new.state_dict()
        for key, value in old_sd.items():
            if key.startswith("near_pool."):
                continue
            new_sd[key].copy_(value)
        for key, value in old.near_attn.state_dict().items():
            new.far_path_attn.state_dict()[key].copy_(value)
        # Keep the old out_proj bias once on the near group; the far group adds zero bias.
        new.far_path_attn.out_proj.bias.zero_()
        old_pool_w = old.near_pool.weight.detach()
        new.near_pool.weight.copy_(old_pool_w[:, :128])
        new.near_pool.bias.copy_(old.near_pool.bias)
        new.far_path_pool.weight.copy_(old_pool_w[:, 128:])
        new.far_path_pool.bias.zero_()

    img = torch.randn(2, 64, 5, 8)
    info = torch.randn(2, 16)
    near_info = torch.randn(2, 6, 16)
    with torch.inference_mode():
        expected = old(img, info, near_info)
        actual = new(img, info, near_info[:, :4], near_info[:, 4:])
    assert torch.allclose(actual, expected, atol=1e-6)


def test_actor_near_far_path_query_split_and_jit_exporter():
    import os
    import tempfile

    from rsl_rl.modules import ActorCriticSRU

    distances = [0.4, 0.8, 1.2, 2.0, 3.0, 4.5]
    actor_critic = ActorCriticSRU(
        2596,
        5793,
        3,
        actor_hidden_dims=[32, 16],
        critic_hidden_dims=[32, 16],
        activation="elu",
        rnn_hidden_size=32,
        rnn_num_layers=1,
        dropout=0.0,
        num_cameras=1,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
        path_length=24,
        near_far_attention=True,
        local_path_points=6,
        near_query_points=4,
        local_path_horizon_m=4.5,
        local_path_distances_m=distances,
        critic_path_length=80,
        init_noise_std=1.0,
    ).eval()
    assert actor_critic.near_query_points == 4
    assert actor_critic.far_query_points == 2
    assert hasattr(actor_critic.attn_image_net, "far_path_attn")
    obs = torch.randn(1, 2596)
    with torch.inference_mode():
        assert actor_critic.act_inference(obs).shape == (1, 3)
        with tempfile.TemporaryDirectory() as tmp:
            actor_critic.memory_a.hidden_states = None
            reference = actor_critic.act_inference(obs)
            actor_critic.export_jit(path=tmp, filename="policy.pt")
            exported = torch.jit.load(os.path.join(tmp, "policy.pt"))
            assert torch.allclose(exported(obs), reference, atol=1e-5)

    # Path dropout still replaces all six local anchors, independent of the query split.
    masked = actor_critic.apply_path_dropout(torch.randn(2, 2596), torch.ones(2, 1))
    anchor = masked[0, 12:36].reshape(6, 4)
    assert torch.allclose(anchor[:, 3].exp() - 1.0, torch.tensor(distances), atol=1e-5)


def test_actor_local_only_near_query_split_config(monkeypatch):
    from isaaclab_nav_task.navigation.config.go2w.agents.rsl_rl_cfg import (
        Go2WNavMDPORunnerPathAwareV1p6Cfg,
    )
    from isaaclab_nav_task.navigation.config.path_aware import ACTOR_NEAR_QUERY_POINTS_DEFAULT

    monkeypatch.setenv("GO2W_ACTOR_LOCAL_ONLY", "1")
    monkeypatch.setenv("GO2W_NEAR_QUERY_POINTS", str(ACTOR_NEAR_QUERY_POINTS_DEFAULT))
    agent = Go2WNavMDPORunnerPathAwareV1p6Cfg()
    assert agent.policy.near_query_points == 4
    assert agent.policy.local_path_points == 6

    monkeypatch.delenv("GO2W_NEAR_QUERY_POINTS", raising=False)
    assert Go2WNavMDPORunnerPathAwareV1p6Cfg().policy.near_query_points == 0

    monkeypatch.setenv("GO2W_NEAR_QUERY_POINTS", "6")
    with pytest.raises(ValueError, match="must be < number of local points"):
        Go2WNavMDPORunnerPathAwareV1p6Cfg()

# ---------------------------------------------------------------------------
# Path-context FiLM gate (GO2W_PATH_CONTEXT_GATE, 2026-12-17)
# ---------------------------------------------------------------------------


def test_path_context_film_zero_init_is_identity_and_context_sensitive():
    from rsl_rl.networks.sru_memory.attention import PathContextFiLM

    torch.manual_seed(0)
    film = PathContextFiLM(context_dim=24, feature_dim=64, hidden_dim=16).eval()
    x = torch.randn(3, 64)
    ctx_a = torch.randn(3, 24)
    ctx_b = torch.randn(3, 24)
    with torch.inference_mode():
        # Zero-initialised last layer: exact identity at init.
        assert torch.equal(film(x, ctx_a), x)
        # Non-zero gate: same features with different path context must differ.
        with torch.no_grad():
            film.net[-1].weight.fill_(0.05)
        out_a = film(x, ctx_a)
        out_b = film(x, ctx_b)
    assert not torch.allclose(out_a, out_b)
    # Scale is bounded in (0, 2) per element; beta offset is finite here.
    assert torch.isfinite(out_a).all()


def test_actor_path_context_gate_config_and_validation(monkeypatch):
    from isaaclab_nav_task.navigation.config.go2w.agents.rsl_rl_cfg import (
        Go2WNavMDPORunnerPathAwareV1p6Cfg,
    )
    from rsl_rl.modules import ActorCriticSRU

    monkeypatch.setenv("GO2W_ACTOR_LOCAL_ONLY", "1")
    monkeypatch.delenv("GO2W_PATH_CONTEXT_GATE", raising=False)
    assert Go2WNavMDPORunnerPathAwareV1p6Cfg().policy.path_context_gate is False
    monkeypatch.setenv("GO2W_PATH_CONTEXT_GATE", "1")
    cfg = Go2WNavMDPORunnerPathAwareV1p6Cfg()
    assert cfg.policy.path_context_gate is True
    assert cfg.policy.local_path_points == 6

    # Requires local path tokens.
    with pytest.raises(ValueError, match="path_context_gate requires local_path_points"):
        ActorCriticSRU(
            12 + 24 + 2560,
            5793,
            3,
            actor_hidden_dims=[32, 16],
            critic_hidden_dims=[32, 16],
            rnn_hidden_size=32,
            image_input_dims=(64, 5, 8),
            height_input_dims=(64, 7, 7),
            path_length=24,
            near_far_attention=False,
            local_path_points=0,
            path_context_gate=True,
        )


def _make_local_actor(**extra):
    from rsl_rl.modules import ActorCriticSRU

    return ActorCriticSRU(
        2596,
        5793,
        3,
        actor_hidden_dims=[32, 16],
        critic_hidden_dims=[32, 16],
        activation="elu",
        dropout=0.0,
        rnn_hidden_size=32,
        rnn_num_layers=1,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
        path_length=24,
        near_far_attention=True,
        local_path_points=6,
        near_query_points=4,
        local_path_horizon_m=4.5,
        local_path_distances_m=[0.4, 0.8, 1.2, 2.0, 3.0, 4.5],
        critic_path_length=80,
        init_noise_std=1.0,
        **extra,
    )


def test_actor_path_context_gate_is_identity_at_init_and_uses_path_z():
    torch.manual_seed(0)
    base = _make_local_actor().eval()
    gated = _make_local_actor(path_context_gate=True).eval()
    missing, unexpected = gated.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert sorted(missing) == sorted(
        [f"path_context_film_{name}.net.{layer}.{param}" for name in ("img", "head")
         for layer in (0, 2) for param in ("weight", "bias")]
    )
    assert len(gated.get_actor_parameters()) > len(base.get_actor_parameters())

    obs = torch.randn(4, 2596)
    with torch.inference_mode():
        base.memory_a.hidden_states = None
        gated.memory_a.hidden_states = None
        # Zero-initialised FiLM is the exact identity in single-step and batch modes.
        assert torch.equal(gated.act_inference(obs), base.act_inference(obs))
    seq_len, batch = 3, 2
    batch_obs = torch.randn(seq_len, batch, 2596)
    masks = torch.ones(seq_len, batch, dtype=torch.bool)
    hidden = (torch.zeros(1, batch, 32), torch.zeros(1, batch, 32))
    with torch.no_grad():
        assert torch.equal(
            gated.process_actor_input(batch_obs, masks, hidden),
            base.process_actor_input(batch_obs, masks, hidden),
        )

    # With a non-zero gate, changing only the local-path z directions must change the action
    # while the depth and proprioceptive blocks stay identical.
    with torch.no_grad():
        for module in (gated.path_context_film_img, gated.path_context_film_head):
            module.net[-1].weight.fill_(0.05)
        obs_z = obs.clone()
        for token in range(6):
            obs_z[:, 12 + 4 * token + 2] = 0.4
        gated.memory_a.hidden_states = None
        act_a = gated.act_inference(obs)
        gated.memory_a.hidden_states = None
        act_b = gated.act_inference(obs_z)
    assert not torch.allclose(act_a, act_b)


def test_actor_path_context_gate_jit_and_onnx_exporter():
    import os
    import tempfile

    torch.manual_seed(0)
    actor = _make_local_actor(path_context_gate=True).eval()
    with torch.no_grad():
        for module in (actor.path_context_film_img, actor.path_context_film_head):
            module.net[-1].weight.fill_(0.05)
    obs = torch.randn(1, 2596)
    with torch.no_grad():
        actor.memory_a.hidden_states = None
        reference = actor.act_inference(obs)
        with tempfile.TemporaryDirectory() as tmp:
            actor.export_jit(path=tmp, filename="policy.pt")
            exported = torch.jit.load(os.path.join(tmp, "policy.pt"))
            jit_out = exported(obs)
    assert torch.allclose(jit_out, reference, atol=1e-5)

    # The ONNX wrapper duplicates the same layout; compare it directly with eager inference
    # (full `torch.onnx.export` hits an unrelated unsupported native-MHA symbol on this torch).
    from rsl_rl.modules.actor_critic_sru import _ActorCriticSRUONNXExporterSingleCam

    exporter = _ActorCriticSRUONNXExporterSingleCam(
        attn_image_net=actor.attn_image_net,
        attn_path_net=actor.attn_path_net,
        memory_a=actor.memory_a,
        linear_dropout_actor=actor.linear_dropout_actor,
        actor=actor.actor,
        image_input_dims=actor.image_input_dims,
        num_image_features=actor.num_image_features,
        actor_proprioceptive_input_dim=actor.actor_proprioceptive_input_dim,
        path_length=actor.path_length,
        num_waypoints=actor.num_waypoints,
        path_input_dim=actor.path_input_dim,
        near_far_attention=actor.near_far_attention,
        local_path_points=actor.local_path_points,
        near_query_points=actor.near_query_points,
        actor_has_target_position=actor.actor_has_target_position,
        path_context_film_img=actor.path_context_film_img,
        path_context_film_head=actor.path_context_film_head,
    ).eval()
    rnn = actor.memory_a.rnn
    h0 = torch.zeros(rnn.num_layers, 1, rnn.hidden_size)
    c0 = torch.zeros(rnn.num_layers, 1, rnn.hidden_size)
    with torch.no_grad():
        actor.memory_a.hidden_states = None
        reference = actor.act_inference(obs)
        onnx_like, _, _ = exporter(obs, h0, c0)
    assert torch.allclose(onnx_like, reference, atol=1e-5)
