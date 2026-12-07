#!/usr/bin/env python3
"""Which actor layer turns "stairs ahead" into "do not move"? Offline attribution on model_3500.

Loads the real `2026-12-01_09-06-58_b2w_pathfix_v1p5d/model_3500.pt`, builds synthetic but
geometry-faithful observations, and patches each stage of the actor in turn:

    depth latent -> attn_image_net (cross-attention, 64-d) -> concat with proprio
                 -> memory_a (LSTM_SRU, 512-d) -> concat with attn_path_net (32-d)
                 -> linear_dropout_actor (512-d) -> actor MLP (512-256-128-3)

The observation layout is the env's exact order (17 proprio + 120 path + 2560 depth latent), and
the depth latent comes from the real VAE on an analytic staircase render (with the training stereo
noise). A 2x2 grid separates the two inputs: {ground, stairs} x {flat path, climbing path}. Then
activation patching replaces one stage with the value it has under the other condition; the change
in the raw forward action (vx = 1.5 * tanh(a0)) says how much that stage contributes to the stop.

Caveat (read before trusting any number): the observations are synthetic (zero SRU history, a
hand-built path, no sim rollouts), so this is a functional attribution of the *network at that
input*, not a replay of the deployment state. It is a diagnostic, not a verdict on OOD inputs.

No Isaac Sim, CPU only.

Usage:
    ~/miniforge3/envs/sru-pathaware/bin/python \
        sru-navigation-sim/scripts/probe_v1p5_layer_attribution.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_v1p5_stairs_vs_wall as lat  # VAE + analytic renderer + depth noise

LEARNING = os.path.join(os.path.dirname(os.path.dirname(HERE)), "sru-navigation-learning")
sys.path.insert(0, LEARNING)

from rsl_rl.modules import ActorCriticSRU  # noqa: E402

CKPT = os.path.join(
    os.path.dirname(os.path.dirname(HERE)),
    "IsaacLab", "logs", "rsl_rl", "b2w_navigation_mdpo",
    "2026-12-01_09-06-58_b2w_pathfix_v1p5d", "model_3500.pt",
)

N_PROPRIO = 17
N_PATH = 120
N_DEPTH = 64 * 5 * 8
N_ACTOR_OBS = N_PROPRIO + N_PATH + N_DEPTH  # 2697
N_CRITIC_OBS = N_PROPRIO + N_PATH + 1 + 64 * 7 * 7 + N_DEPTH  # 5834
CAM_HEIGHT = 1.0
MAX_RANGE = 10.0


def make_vae():
    vae = lat._enc.VAENet(64)
    state = torch.load(
        os.path.join(lat.ASSETS, "Policies", "depth_encoder", "vae_pretrain_new.pth"),
        map_location="cpu",
    )
    vae.load_state_dict(state, strict=True)
    vae.eval()
    return vae


def depth_latent(vae, noise, scene: str, d0: float) -> torch.Tensor:
    origin, dirs = lat.camera_rays((0.0, 0.0, CAM_HEIGHT), 0.0, lat.CAM_PITCH_DEG)
    if scene == "ground":
        boxes = ()
    elif scene == "stairs":
        boxes = lat.stair_boxes(d0)
    elif scene == "wall":
        boxes = lat.wall_boxes(d0, 1.0)
    else:
        raise ValueError(scene)
    return lat.encode(vae, lat.render(origin, dirs, boxes), noise).flatten()


def stair_height(x: float, start: float = 2.0) -> float:
    """Staircase profile used by the path: 5 x (0.2 rise / 0.4 tread) starting at `start`."""
    if x < start:
        return 0.0
    step = int((x - start) // 0.4)
    return min(1.0, 0.2 * (step + 1))


def encode_path(points: np.ndarray) -> np.ndarray:
    """`(direction_xyz, log_distance / max_log_distance)` per waypoint, as `MultiPath.update`."""
    d = np.linalg.norm(points, axis=1, keepdims=True) + 1e-9
    logd = np.log(d + 1.0)
    logd = logd / max(float(logd.max()), 1e-9)
    return np.concatenate([points / d, logd], axis=1)


def make_path(climb: bool, goal_dist: float = 8.0) -> np.ndarray:
    """15 global + 15 local waypoints in body frame (robot at origin, heading +x)."""
    local_x = np.linspace(0.4, 0.4 + 6.0, 15)
    global_x = np.linspace(1.0, goal_dist + 2.0, 15)
    def pts(xs):
        return np.stack([xs, np.zeros_like(xs), np.array([stair_height(x) if climb else 0.0 for x in xs])], axis=1)
    return np.concatenate([encode_path(pts(global_x)), encode_path(pts(local_x))], axis=0).reshape(-1)


def make_obs(depth: torch.Tensor, climb: bool, vx: float = 0.5, last_action: float = 0.3) -> torch.Tensor:
    proprio = np.zeros(N_PROPRIO, dtype=np.float32)
    proprio[0:3] = (vx, 0.0, 0.0)           # base_lin_vel: rolling toward the stairs
    proprio[3:6] = (0.0, 0.0, 0.0)          # base_ang_vel
    proprio[6:9] = (0.0, 0.0, -1.0)         # projected_gravity, upright
    proprio[9:12] = (last_action, 0.0, 0.0) # last_action (raw policy units)
    goal = np.array([8.0, 0.0, 1.0 if climb else 0.0])
    dist = np.linalg.norm(goal)
    proprio[12:15] = goal / dist            # target_position: unit direction
    proprio[15] = math.log(dist + 1.0)      # target_position: log distance
    proprio[16] = 0.2                       # distance_to_path (m)
    return torch.from_numpy(
        np.concatenate([proprio, make_path(climb), depth.numpy()]).astype(np.float32)
    )


@torch.no_grad()
def forward(model, obs: torch.Tensor, patch: dict | None = None, reset: bool = True) -> dict:
    """Actor forward, split at every boundary so a stage can be replaced."""
    patch = patch or {}
    other = obs[..., :-N_DEPTH]
    image = obs[..., -N_DEPTH:].reshape(-1, *model.image_input_dims)
    path = other[..., -model.path_length:]
    proprio = other[..., :-model.path_length].reshape(-1, model.actor_proprioceptive_input_dim)

    if getattr(model, "near_far_attention", False):
        local = path[:, -model.local_path_length :].reshape(
            -1, model.local_path_points, model.path_input_dim
        )
        # Same near token as `ActorCriticSRU.process_actor_input`: the proprio prefix before the
        # goal block plus this local point. (`distance_to_path` is not an observation any more;
        # this probe's v1.5 checkpoint keeps it as the last proprio slot, but the branch below is
        # only reached with near/far attention, which a v1.5 checkpoint does not have.)
        prefix = proprio[:, : model.near_info_prefix_dim]
        near_info = torch.cat(
            [
                prefix.unsqueeze(1).expand(-1, model.local_path_points, -1),
                local,
            ],
            dim=-1,
        )
        img_feat = model.attn_image_net(image, proprio, near_info)
    else:
        img_feat = model.attn_image_net(image, proprio)
    if "img_feat" in patch:
        img_feat = patch["img_feat"]
    comb = torch.cat([img_feat, proprio], dim=-1)

    if "rnn_out" in patch:
        rnn_out = patch["rnn_out"]
    else:
        if reset:
            model.memory_a.hidden_states = None  # zero history, like a fresh episode
        rnn_out = model.memory_a(comb, None, None).squeeze(0)

    path_embed = model._encode_path(model.attn_path_net, path, False, None)
    if "path_embed" in patch:
        path_embed = patch["path_embed"]

    feat = torch.cat([rnn_out, path_embed], dim=-1)
    if "feat" in patch:
        feat = patch["feat"]
    head = model.linear_dropout_actor(feat, None)
    if "head" in patch:
        head = patch["head"]
    act = model.actor(head)
    return dict(img_feat=img_feat, rnn_out=rnn_out, path_embed=path_embed, feat=feat, head=head, act=act)


def vx(act: torch.Tensor) -> float:
    """Raw policy output -> commanded forward speed (tanh -> policy_scaling 1.5, `process_actions`)."""
    return float(1.5 * torch.tanh(act[0, 0]))


def main() -> None:
    torch.manual_seed(0)
    model = ActorCriticSRU(
        N_ACTOR_OBS, N_CRITIC_OBS, 3,
        actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128],
        activation="elu", init_noise_std=1.0,
        image_input_dims=(64, 5, 8), height_input_dims=(64, 7, 7),
        rnn_type="lstm_sru", dropout=0.2, rnn_hidden_size=512, rnn_num_layers=1,
        num_cameras=1, path_length=N_PATH, log_std_min=-2.5, log_std_max=0.1,
    )
    state = torch.load(CKPT, map_location="cpu", weights_only=False)["model_state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()

    vae = make_vae()
    noise = lat._enc.DepthNoise(25.0, 0.12, 0.25, MAX_RANGE)
    noise.eval()

    d_ground = depth_latent(vae, noise, "ground", 0.0)
    d_stairs2 = depth_latent(vae, noise, "stairs", 2.0)
    d_stairs3 = depth_latent(vae, noise, "stairs", 3.0)
    d_stairs4 = depth_latent(vae, noise, "stairs", 4.0)
    d_wall2 = depth_latent(vae, noise, "wall", 2.0)

    obs_gf = make_obs(d_ground, climb=False)
    obs_gc = make_obs(d_ground, climb=True)
    obs_sf = make_obs(d_stairs3, climb=False)
    obs_sc = make_obs(d_stairs3, climb=True)

    print("== condition grid (raw vx = 1.5*tanh(a0), m/s) ==")
    for name, obs in [
        ("ground + flat path", obs_gf),
        ("stairs3 + flat path", obs_sf),
        ("ground + climb path", obs_gc),
        ("stairs3 + climb path", obs_sc),
    ]:
        out = forward(model, obs)
        print(f"  {name:24s}  vx={vx(out['act']):+.3f}  "
              f"vy={float(torch.tanh(out['act'][0, 1])):+.3f}  "
              f"wz={float(torch.tanh(out['act'][0, 2])):+.3f}")

    print("\n== depth sweep, flat path (does the policy read the depth branch?) ==")
    for name, d in [("ground", d_ground), ("stairs 2 m", d_stairs2), ("stairs 3 m", d_stairs3),
                    ("stairs 4 m", d_stairs4), ("wall 2 m", d_wall2)]:
        out = forward(model, make_obs(d, climb=False))
        print(f"  {name:12s}  vx={vx(out['act']):+.3f}")

    print("\n== activation patching: stairs3 + climb path, one stage replaced by ground + climb path ==")
    base = forward(model, obs_sc)
    donor = forward(model, obs_gc)
    print(f"  original (stairs depth)                    vx={vx(base['act']):+.3f}")
    for stage in ("img_feat", "rnn_out", "feat", "head"):
        patched = forward(model, obs_sc, {stage: donor[stage]})
        print(f"  patch {stage:10s} <- ground               vx={vx(patched['act']):+.3f}  "
              f"(delta {vx(patched['act']) - vx(base['act']):+.3f})")

    print("\n== same, path branch: stairs3 + climb path, path replaced by the flat path ==")
    donor_path = forward(model, obs_sf)
    print(f"  original (climb path)                      vx={vx(base['act']):+.3f}")
    patched = forward(model, obs_sc, {"path_embed": donor_path["path_embed"]})
    print(f"  patch path_embed <- flat path              vx={vx(patched['act']):+.3f}  "
          f"(delta {vx(patched['act']) - vx(base['act']):+.3f})")

    print("\n== activation patching: ground + climb path (the 'climb without seeing stairs' state) ==")
    base_g = forward(model, obs_gc)
    donor_g = forward(model, obs_gf)
    print(f"  original (ground + climb path)             vx={vx(base_g['act']):+.3f}")
    for stage in ("img_feat", "rnn_out", "feat", "head"):
        patched = forward(model, obs_gc, {stage: donor_g[stage]})
        print(f"  patch {stage:10s} <- ground+flat          vx={vx(patched['act']):+.3f}  "
              f"(delta {vx(patched['act']) - vx(base_g['act']):+.3f})")
    patched = forward(model, obs_gc, {"path_embed": donor_g["path_embed"]})
    print(f"  patch path_embed <- flat path              vx={vx(patched['act']):+.3f}  "
          f"(delta {vx(patched['act']) - vx(base_g['act']):+.3f})")

    print("\n== proprio sweep, stairs3 + climb path (is the action proprio-driven?) ==")
    for vx_p in (0.0, 0.2, 0.5, 0.8):
        for la in (0.0, 0.3, 1.0):
            out = forward(model, make_obs(d_stairs3, True, vx=vx_p, last_action=la))
            print(f"  base_vx={vx_p:.1f} last_action={la:.1f}  ->  vx={vx(out['act']):+.3f}")

    print("\n== closed-loop approach: stairs 6 -> 2 m, vx follows the previous command, SRU state carried ==")
    dists = [6.0, 5.0, 4.0, 3.5, 3.0, 2.5, 2.0] + [2.0] * 13
    latents = {d: depth_latent(vae, noise, "stairs", d) for d in sorted(set(dists))}
    for climb in (False, True):
        model.memory_a.hidden_states = None
        last = 0.0
        vxs = []
        for t, d in enumerate(dists):
            vx_actual = 1.5 * math.tanh(last) if t else 0.8
            out = forward(model, make_obs(latents[d], climb, vx=vx_actual, last_action=last), reset=False)
            last = float(out["act"][0, 0])
            vxs.append(1.5 * math.tanh(last))
        print(f"  climb={int(climb)}: " + " ".join(f"{v:+.2f}" for v in vxs))

    print("\n== stage norms (L2) ==")
    for name, out in [("ground+flat", forward(model, obs_gf)), ("ground+climb", base_g),
                      ("stairs+climb", base), ("stairs+flat", forward(model, obs_sf))]:
        print(f"  {name:13s} img={out['img_feat'].norm():7.2f}  rnn={out['rnn_out'].norm():8.2f}  "
              f"path={out['path_embed'].norm():6.2f}  feat={out['feat'].norm():8.2f}")


if __name__ == "__main__":
    main()
