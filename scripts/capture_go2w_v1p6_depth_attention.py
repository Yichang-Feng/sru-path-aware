#!/usr/bin/env python3
"""Capture the depth the Go2W v1.6 actor actually sees at the foot of a long staircase.

The training environment applies, in this order, `DepthNoise` (stereo noise) and then the replay of
recorded RealSense invalid-depth masks, before the VAE encoder. The observation only stores the
encoded latent, so this script hooks `DepthNoiseEncoder.forward` to also keep the raw camera depth
and the noisy depth, then teleports a few environments to 1.6 m / 3.0 m in front of a staircase and
records both.

It also runs `model_4000.pt` on the captured policy observations and stores the far/near
cross-attention maps, so the query behaviour can be inspected offline without a simulator.

Output `.npz` keys:
    raw, noisy, hole          (N, 40, 64)   camera depth, noisy depth, applied hole mask
    obs_policy, obs_critic    (N, D)         observation vectors of the two groups
    far_attn, near_attn       (N, 40)        head/token-averaged attention over the 5x8 latent
    near_attn_tokens          (N, 5, 40)     per near-query-token attention
    actions                   (N, 3)         actor mean action on that observation
    env_ids, dist_m, zero_frac (N,)          placement metadata

Usage:
    CONDA_ENV_DIR=~/miniforge3/envs/sru-pathaware \
    ./isaaclab.sh -p scripts/capture_go2w_v1p6_depth_attention.py --headless
"""

from __future__ import annotations

import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Capture Go2W v1.6 depth + attention at staircases.")
parser.add_argument("--task", type=str, default="Isaac-Nav-MDPO-Go2W-PathAware-V1p6-v0")
parser.add_argument("--num_envs", type=int, default=48)
parser.add_argument("--views", type=int, default=6)
parser.add_argument("--terrain_rows", type=int, default=4)
parser.add_argument("--terrain_cols", type=int, default=12)
parser.add_argument("--settle_steps", type=int, default=15)
parser.add_argument(
    "--checkpoint",
    type=str,
    default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "IsaacLab", "logs", "rsl_rl", "go2w_navigation_mdpo_pathaware_v1p6",
        "2026-12-03_16-31-03_go2w_pathaware_v1p6_unified_longstairs_doors", "model_4000.pt",
    ),
)
parser.add_argument(
    "--out",
    type=str,
    default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs", "evals", "go2w_v1p6_depth_attention.npz",
    ),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
import isaaclab_nav_task  # noqa: F401,E402
import isaaclab_nav_task.navigation.mdp.depth_utils.depth_noise_encoder as dne  # noqa: E402

# Every call to the encoder (policy: noisy + hole mask; critic: noisy, no hole mask) is recorded.
CAP: list[dict] = []
_ORIG_FORWARD = dne.DepthNoiseEncoder.forward


def _patched_forward(self, depth, add_noise=True, hole_mask=None):
    out = _ORIG_FORWARD(self, depth, add_noise, hole_mask)
    CAP.append(
        {
            "raw": depth.detach().cpu().clone(),
            "noisy": out[1].detach().cpu().clone(),
            "hole": None if hole_mask is None else hole_mask.detach().cpu().clone(),
        }
    )
    return out


dne.DepthNoiseEncoder.forward = _patched_forward


def find_staircase(h: np.ndarray, platform: np.ndarray):
    """Pick a bottom-edge cell of a staircase and return (x, y, out_dx, out_dy).

    A bottom edge is a tread (10 < h <= 80, i.e. the first one or two risers - walls are >= 300)
    with a ground (h < 10) 4-neighbour. The outward direction points from the tread to that ground
    cell. Returns None when the tile has no staircase.
    """
    ground = h < 10
    tread = (h > 10) & ~platform & (h <= 80)
    cands = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        g = np.roll(ground, (dx, dy), axis=(0, 1))
        m = tread & g
        xs, ys = np.nonzero(m)
        for x, y in zip(xs, ys):
            if 5 <= x < h.shape[0] - 5 and 5 <= y < h.shape[1] - 5:
                cands.append((int(x), int(y), dx, dy))
    if not cands:
        return None
    arr = np.array(cands, dtype=np.float64)
    centre = arr[:, :2].mean(axis=0)
    k = int(np.argmin(((arr[:, :2] - centre) ** 2).sum(axis=1)))
    return cands[k]


def main():
    spec = gym.spec(args_cli.task)
    env_cfg = spec.kwargs["env_cfg_entry_point"]()
    env_cfg.scene.num_envs = args_cli.num_envs
    tg = env_cfg.scene.terrain.terrain_generator
    tg.num_rows, tg.num_cols = args_cli.terrain_rows, args_cli.terrain_cols
    # The capture is about the camera, not the perturbation: drop pushes.
    env_cfg.events.push_robot = None
    env_cfg.events.base_external_force_torque = None
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()

    terrain = env.scene.terrain
    H = terrain._height_field_visual.cpu().numpy().astype(np.int32)
    P = terrain._height_field_platform_mask.cpu().numpy().astype(bool)
    levels = getattr(terrain, "terrain_levels", None)
    types = getattr(terrain, "terrain_types", None)
    ncols = tg.num_cols
    if levels is not None and types is not None:
        tile_ids = (levels.cpu().numpy() * ncols + types.cpu().numpy()).astype(int)
    else:
        tile_ids = np.arange(len(H)) % len(H)

    h_scale = float(getattr(tg, "horizontal_scale", 0.1))
    size = np.asarray(getattr(tg, "size", (30.0, 30.0)), dtype=np.float64)
    origins = env.scene.env_origins.cpu().numpy()

    # Environments whose tile is a stairs tile (platform mask present and some structure).
    stair_envs = [
        i for i in range(len(tile_ids))
        if 0 <= tile_ids[i] < len(H) and P[tile_ids[i]].any() and float((H[tile_ids[i]] > 10).mean()) > 0.02
    ]
    print(f"[capture] {len(H)} tiles, stairs envs: {stair_envs[:12]}", flush=True)

    views = []
    seen_tiles = set()
    for env_id in stair_envs:
        tile = int(tile_ids[env_id])
        if tile in seen_tiles:
            continue
        found = find_staircase(H[tile], P[tile])
        if found is None:
            continue
        x, y, dx, dy = found
        h = H[tile]
        placed = False
        for dist_px in (16, 20, 24, 28):
            rx, ry = x - dx * dist_px, y - dy * dist_px
            if 0 <= rx < h.shape[0] and 0 <= ry < h.shape[1] and h[rx, ry] < 10:
                placed = True
                break
        if not placed:
            continue
        seen_tiles.add(tile)
        world = origins[env_id]
        wx = world[0] + rx * h_scale - size[0] / 2.0
        wy = world[1] + ry * h_scale - size[1] / 2.0
        wz = world[2] + 0.5
        yaw = math.atan2(dy, dx)
        q = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
        pose = torch.tensor([[wx, wy, wz, *q]], dtype=torch.float32, device=env.device)
        ids = torch.tensor([env_id], dtype=torch.long, device=env.device)
        env.scene["robot"].write_root_pose_to_sim(pose, ids)
        env.scene["robot"].write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), ids
        )
        views.append(
            {
                "env_id": env_id,
                "tile": tile,
                "dist_m": dist_px * h_scale,
                "edge_cell": (x, y),
                "robot_cell": (rx, ry),
                "world": (float(wx), float(wy)),
            }
        )
        print(
            f"[capture] env {env_id} tile {tile}: edge {x},{y} h={int(h[x, y])} -> robot {rx},{ry} "
            f"h={int(h[rx, ry])} dist={dist_px * h_scale:.1f} m",
            flush=True,
        )
        if len(views) >= args_cli.views:
            break

    if not views:
        print("[capture] no staircase found - aborting", flush=True)
        env.close()
        return

    zero = torch.zeros(env.num_envs, 3, device=env.device)
    for _ in range(args_cli.settle_steps):
        env.step(zero)

    obs = env.observation_manager.compute()
    policy_obs = obs["policy"].detach().cpu()
    critic_obs = obs["critic"].detach().cpu()

    # The last two encoder calls belong to this compute(): the policy one carries a hole mask.
    policy_cap = None
    for entry in reversed(CAP):
        if entry["hole"] is not None:
            policy_cap = entry
            break
    if policy_cap is None and CAP:
        policy_cap = CAP[-1]
    if policy_cap is None:
        print("[capture] no encoder call captured", flush=True)
        env.close()
        return

    env_ids = [v["env_id"] for v in views]
    raw = policy_cap["raw"][env_ids].squeeze(1).numpy() if policy_cap["raw"].dim() == 4 else policy_cap["raw"][env_ids].numpy()
    noisy = policy_cap["noisy"][env_ids].squeeze(1).numpy() if policy_cap["noisy"].dim() == 4 else policy_cap["noisy"][env_ids].numpy()
    hole = None
    if policy_cap["hole"] is not None:
        hm = policy_cap["hole"][env_ids]
        hole = hm.squeeze(1).numpy() if hm.dim() == 4 else hm.numpy()
    zero_frac = (noisy <= 0).mean(axis=(1, 2))

    # --- attention maps on the captured observations (offline forward) -------------------------
    Himg, Wimg = 40, 64
    far_attn = near_attn = None
    near_tokens = None
    actions = None
    ckpt = args_cli.checkpoint
    if os.path.isfile(ckpt):
        from rsl_rl.modules import ActorCriticSRU
        from rsl_rl.networks.sru_memory.attention import HeadGroupCrossAttention

        runner_cfg = spec.kwargs["rsl_rl_cfg_entry_point"]()
        pc = runner_cfg.policy
        kwargs = {k: v for k, v in pc.__dict__.items() if k != "class_name"}
        dims = env.observation_manager.group_obs_dim
        n_actor = int(np.prod(dims["policy"]))
        n_critic = int(np.prod(dims["critic"]))
        model = ActorCriticSRU(n_actor, n_critic, 3, **kwargs)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
        model.load_state_dict(state, strict=True)
        model.eval()

        captured: dict[str, list] = {}
        orig_attend = HeadGroupCrossAttention.attend

        def attend_patched(self, q, x, key_padding_mask=None):
            heads, weights = orig_attend(self, q, x, key_padding_mask)
            captured.setdefault(getattr(self, "_tag", "?"), []).append(weights.detach().cpu())
            return heads, weights

        HeadGroupCrossAttention.attend = attend_patched
        model.attn_image_net.far_attn._tag = "far"
        model.attn_image_net.near_attn._tag = "near"
        with torch.no_grad():
            actions = model.act_inference(policy_obs).detach().cpu().numpy()
        HeadGroupCrossAttention.attend = orig_attend

        if "far" in captured:
            far = captured["far"][-1]  # (B, heads, 1, N)
            far_attn = far.mean(dim=1)[:, 0, :][env_ids].numpy()
        if "near" in captured:
            near = captured["near"][-1]  # (B, heads, K, N)
            near_attn = near.mean(dim=1).mean(dim=1)[env_ids].numpy()
            near_tokens = near.mean(dim=1)[env_ids].numpy()

    out_dir = os.path.dirname(args_cli.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez(
        args_cli.out,
        raw=raw.astype(np.float32),
        noisy=noisy.astype(np.float32),
        hole=np.zeros_like(noisy, dtype=bool) if hole is None else hole.astype(bool),
        obs_policy=policy_obs[env_ids].numpy(),
        obs_critic=critic_obs[env_ids].numpy(),
        far_attn=far_attn if far_attn is not None else np.zeros((len(views), Himg * Wimg // 8), np.float32),
        near_attn=near_attn if near_attn is not None else np.zeros((len(views), Himg * Wimg // 8), np.float32),
        near_attn_tokens=near_tokens if near_tokens is not None else np.zeros((len(views), 5, Himg * Wimg // 8), np.float32),
        actions=actions[env_ids] if actions is not None else np.zeros((len(views), 3), np.float32),
        env_ids=np.asarray(env_ids, dtype=np.int64),
        tiles=np.asarray([v["tile"] for v in views], dtype=np.int64),
        dist_m=np.asarray([v["dist_m"] for v in views], dtype=np.float32),
        zero_frac=zero_frac.astype(np.float32),
    )
    print(f"[capture] saved {len(views)} views -> {args_cli.out}", flush=True)
    print(f"[capture] zero fraction per view: {np.round(zero_frac, 3).tolist()}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
