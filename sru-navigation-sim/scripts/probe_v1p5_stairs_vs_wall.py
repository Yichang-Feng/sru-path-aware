#!/usr/bin/env python3
"""Probe: can the pretrained depth VAE tell a staircase from a wall?

The policy never sees the 64x40 depth image; it sees the `vae_pretrain_new.pth` latent
(64x5x8 = 2560 floats). This probe renders depth analytically (same pinhole / ground-plane /
axis-aligned-box convention as `probe_v1p4_latent_sensitivity.py`), feeds it through the real
`VAENet(64)` - with and without the stereo depth noise the training observations actually get -
and asks three questions at typical approach distances (2-8 m):

  1. how large is the latent change between a staircase and a wall of the same silhouette height,
     relative to the two training augmentations the policy must ignore (0.1 rad yaw, 0.5 m);
  2. how large is it between a staircase and a solid 1.0 m block (the "stair block seen from far"
     control);
  3. can a linear classifier on the 2560-d latent separate staircase from wall, held out by
     distance (so the answer is not "it memorised the distance").

Staircase geometry matches `terrains/terrain_constants.py`: 5 steps, 0.2 m rise, 0.4 m tread,
2.0 m wide, 1.0 m platform behind. Wall heights are the stair top (1.0 m) and the maze wall (1.5 m).

No Isaac Sim: numpy rays + torch VAE on CPU.

Usage:
    ~/miniforge3/envs/sru-pathaware/bin/python \
        sru-navigation-sim/scripts/probe_v1p5_stairs_vs_wall.py
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import os
import sys
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "isaaclab_nav_task")
ASSETS = os.path.join(PKG, "navigation", "assets", "data")

# --- import the encoder without booting Isaac Sim (same shim as the v1.4 probe) -------------------
for name, rel in [
    ("isaaclab_nav_task", ""),
    ("isaaclab_nav_task.navigation", "navigation"),
    ("isaaclab_nav_task.navigation.mdp", "navigation/mdp"),
    ("isaaclab_nav_task.navigation.mdp.depth_utils", "navigation/mdp/depth_utils"),
]:
    module = types.ModuleType(name)
    module.__path__ = [os.path.join(PKG, rel)]
    sys.modules[name] = module

for name in ("isaaclab", "isaaclab.utils", "isaaclab_assets"):
    module = types.ModuleType(name)
    module.__path__ = []
    sys.modules[name] = module
sys.modules["isaaclab.utils"].configclass = lambda cls: dataclasses.dataclass(cls)
sys.modules["isaaclab_assets"].ISAACLAB_ASSETS_DATA_DIR = ASSETS
sys.path.insert(0, ROOT)

_enc = importlib.import_module("isaaclab_nav_task.navigation.mdp.depth_utils.depth_noise_encoder")

# --- camera (RayCasterCamera in the env: 192x120 downsampled 3, 20 deg down) ----------------------
FX = FY = 72.7025
CX, CY = 94.4457, 62.5424
W_RAW, H_RAW = 192, 120
DOWNSAMPLE = 3
MAX_DISTANCE = 11.0
W_IMG, H_IMG = W_RAW // DOWNSAMPLE, H_RAW // DOWNSAMPLE  # 64 x 40
CAM_PITCH_DEG = 20.0

# Staircase / wall geometry (metres)
RISE, TREAD, N_STEPS = 0.2, 0.4, 5
STAIR_WIDTH = 2.0
WALL_THICK = 0.2


def camera_rays(cam_pos, yaw, pitch_deg):
    """Ray directions in world frame (camera forward has unit length along z_cam)."""
    u = (np.arange(W_IMG) * DOWNSAMPLE - CX) / FX
    v = (np.arange(H_IMG) * DOWNSAMPLE - CY) / FY
    uu, vv = np.meshgrid(u, v)  # (H, W); v > 0 is down in image space

    theta = math.radians(pitch_deg)
    ct, st = math.cos(theta), math.sin(theta)
    x_w = ct - vv * st
    y_w = -uu
    z_w = -st - vv * ct
    cp, sp = math.cos(yaw), math.sin(yaw)
    dirs = np.stack([x_w * cp - y_w * sp, x_w * sp + y_w * cp, z_w], axis=-1)
    return np.asarray(cam_pos, dtype=float), dirs


def _slab(o, d, box):
    """Entry distance of a ray into an axis-aligned box (inf when missed)."""
    c, he = box
    tmin = np.full(d.shape[0], -np.inf)
    tmax = np.full(d.shape[0], np.inf)
    for axis in range(3):
        lo, hi = c[axis] - he[axis], c[axis] + he[axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o[axis]) / d[:, axis]
            t2 = (hi - o[axis]) / d[:, axis]
        near = np.nanmin(np.stack([t1, t2]), axis=0)
        far = np.nanmax(np.stack([t1, t2]), axis=0)
        tmin = np.maximum(tmin, near)
        tmax = np.minimum(tmax, far)
    hit = (tmax >= tmin) & (tmax > 0)
    return np.where(hit, np.maximum(tmin, 0.0), np.inf)


def render(origin, dirs, boxes=()):
    """`distance_to_image_plane` depth (metres): ground plane + any number of boxes."""
    d = dirs.reshape(-1, 3)
    t_hit = np.full(d.shape[0], MAX_DISTANCE, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_ground = -origin[2] / d[:, 2]
    ok = (d[:, 2] < -1e-6) & (t_ground > 0)
    t_hit[ok] = np.minimum(t_hit[ok], t_ground[ok])

    for box in boxes:
        t_hit = np.minimum(t_hit, _slab(origin, d, box))

    return np.clip(t_hit, 0.0, MAX_DISTANCE).reshape(H_IMG, W_IMG)


def wall_boxes(d0, height, y0=0.0, width=STAIR_WIDTH):
    return [((d0 + 0.5 * WALL_THICK, y0, 0.5 * height), (0.5 * WALL_THICK, 0.5 * width, 0.5 * height))]


def stair_boxes(d0, y0=0.0, width=STAIR_WIDTH):
    boxes = []
    for i in range(N_STEPS):
        top = (i + 1) * RISE
        x0 = d0 + i * TREAD
        boxes.append(((x0 + 0.5 * TREAD, y0, 0.5 * top), (0.5 * TREAD, 0.5 * width, 0.5 * top)))
    run = N_STEPS * TREAD
    boxes.append(((d0 + run + 1.0, y0, 0.5 * run), (1.0, 0.5 * width, 0.5 * run)))
    return boxes


def block_boxes(d0, height=1.0, y0=0.0, width=STAIR_WIDTH):
    """Solid platform block: the silhouette a staircase has if its steps are not resolved."""
    return [((d0 + 1.0, y0, 0.5 * height), (1.0, 0.5 * width, 0.5 * height))]


@torch.no_grad()
def encode(model, depth, noise=None):
    x = torch.from_numpy(depth).float().view(1, 1, H_IMG, W_IMG)
    x = torch.nan_to_num(x, nan=50.0, posinf=50.0, neginf=0.0)
    x[x > 10.0] = 0.0  # `depth_image_prefect` zeroes anything past max_depth
    if noise is not None:
        x = noise(x, add_noise=True)  # the stereo model `depth_image_noisy_delayed` applies
    out = model(x)
    return out[0] if isinstance(out, tuple) else out


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp(min=1e-9))


def cosine(a, b):
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def linear_probe(X, y, dists, holds):
    """Logistic regression on the latent, trained on all distances but `hold`, tested on it."""
    rows = []
    for hold in holds:
        test = dists == hold
        train = ~test
        if train.sum() < 20 or test.sum() < 5:
            continue
        mu, sd = X[train].mean(0), X[train].std(0).clamp_min(1e-6)
        Xtr, Xte = (X[train] - mu) / sd, (X[test] - mu) / sd
        w = torch.zeros(X.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.02)
        for _ in range(400):
            logits = Xtr @ w + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[train])
            loss = loss + 1e-4 * w.square().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = ((Xte @ w + b > 0).float() == y[test]).float().mean().item()
        rows.append((hold, int(test.sum()), acc))
    return rows


def main() -> None:
    torch.manual_seed(0)
    model = _enc.VAENet(64)
    state = torch.load(
        os.path.join(ASSETS, "Policies", "depth_encoder", "vae_pretrain_new.pth"),
        map_location="cpu",
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    # Same stereo model `depth_image_noisy_delayed` uses (CameraConfig ZEDX values).
    noise = _enc.DepthNoise(25.0, 0.12, 0.25, 10.0)
    noise.eval()

    holds = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)
    for cam_height in (0.5, 1.0):
        for noise_mode in (False, True):
            nz = noise if noise_mode else None
            tag = "stereo noise" if noise_mode else "clean depth"
            origin, dirs = camera_rays((0.0, 0.0, cam_height), 0.0, CAM_PITCH_DEG)
            ground = encode(model, render(origin, dirs), nz)

            # Noise floor: yaw / translation augmentation on a walled scene (same convention as v1.4).
            wall6 = wall_boxes(6.2, 1.5)
            wall6_lat = encode(model, render(origin, dirs, wall6), nz)
            o_r, d_r = camera_rays((0.0, 0.0, cam_height), 0.10, CAM_PITCH_DEG)
            o_t, d_t = camera_rays((0.5, 0.0, cam_height), 0.0, CAM_PITCH_DEG)
            yaw_floor = rel(encode(model, render(o_r, d_r, wall6), nz), wall6_lat)
            trans_floor = rel(encode(model, render(o_t, d_t, wall6), nz), wall6_lat)

            print(f"\n=== camera height {cam_height:.1f} m, {tag} ===")
            print(f"noise floor (3 m x 1.5 m wall at 6 m): yaw 0.1 rad = {yaw_floor:.3f}, "
                  f"translation 0.5 m = {trans_floor:.3f}")

            print("\nrelative latent change  ||L_a - L_b|| / ||L_b||")
            print("  d0      stairs-vs-ground  stairs-vs-wall1.0  stairs-vs-wall1.5  cos(stairs,wall1.0)")
            for d0 in (2.0, 3.0, 4.0, 6.0, 8.0):
                st = encode(model, render(origin, dirs, stair_boxes(d0)), nz)
                w10 = encode(model, render(origin, dirs, wall_boxes(d0, 1.0)), nz)
                w15 = encode(model, render(origin, dirs, wall_boxes(d0, 1.5)), nz)
                print(f"  {d0:4.1f} m {rel(st, ground):>16.3f} {rel(st, w10):>19.3f} "
                      f"{rel(st, w15):>19.3f} {cosine(st, w10):>18.3f}")

            samples = []  # (distance, label, latent); 0 = wall, 1 = stairs
            for d0 in holds:
                for y0 in (-1.0, -0.5, 0.0, 0.5, 1.0):
                    for yaw in (-0.2, -0.1, 0.0, 0.1, 0.2):
                        o, d = camera_rays((0.0, 0.0, cam_height), yaw, CAM_PITCH_DEG)
                        for label, boxes in (
                            (0, wall_boxes(d0, 1.0, y0)),
                            (1, stair_boxes(d0, y0)),
                        ):
                            samples.append((d0, label, encode(model, render(o, d, boxes), nz).flatten()))

            X = torch.stack([s[2] for s in samples])
            y = torch.tensor([s[1] for s in samples], dtype=torch.float32)
            dists = np.array([s[0] for s in samples])

            print("\nlinear probe on the 2560-d latent (logistic regression, held-out distance)")
            print("  held-out distance   n_test   accuracy")
            for hold, n_test, acc in linear_probe(X, y, dists, holds):
                print(f"  {hold:8.1f} m        {n_test:4d}     {acc:.3f}")


if __name__ == "__main__":
    main()
