#!/usr/bin/env python3
"""Probe B for the v1.4 obstacle plan: can the depth encoder still see a small obstacle at range?

The policy never sees the 64x40 depth image. `depth_image_prefect` reshapes it to `[B, 1, H, W]` and
passes it through a pretrained VAE (`vae_pretrain_new.pth`, an FPN encoder + sampler); the actor
consumes `image_input_dims = (64, 5, 8)`, i.e. the latent of a ~1/8 spatial downsample. A 0.5 m box
at 3 m covers about 4 raw pixels - less than one latent cell - so "how big does the obstacle have to
be, and how close, before the latent changes meaningfully" is an empirical question.

This script renders the depth image **analytically** (pinhole rays against a ground plane and one
box), encodes with and without the box, and reports the relative latent change, calibrated against
the two perturbations the policy is trained to ignore: a 0.1 rad yaw and a 0.5 m translation
(`DeltaTransform*Noise`, architecture §3.3).

Usage:
    python sru-navigation-sim/scripts/probe_v1p4_latent_sensitivity.py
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

# --- import the encoder without booting Isaac Sim -------------------------------------------------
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

# --- camera (architecture §3.2) -------------------------------------------------------------------
FX = FY = 72.7025
CX, CY = 94.4457, 62.5424
W_RAW, H_RAW = 192, 120
DOWNSAMPLE = 3
MAX_DISTANCE = 11.0
CAM_HEIGHT = 0.5  # base_link ~0.35-0.4 m + camera offset 0.1055 m
CAM_PITCH_DEG = 20.0

W_IMG, H_IMG = W_RAW // DOWNSAMPLE, H_RAW // DOWNSAMPLE  # 64 x 40


def camera_rays(cam_pos, yaw, pitch_deg):
    """Ray directions in world frame (unnormalised: camera forward is the z axis of length 1)."""
    u = (np.arange(W_IMG) * DOWNSAMPLE - CX) / FX
    v = (np.arange(H_IMG) * DOWNSAMPLE - CY) / FY
    uu, vv = np.meshgrid(u, v)  # (H, W); v > 0 is *down* in image space

    theta, psi = math.radians(pitch_deg), yaw
    ct, st = math.cos(theta), math.sin(theta)
    # camera basis in world: right, down, forward; forward tilted `theta` below the horizon
    x_w = ct - vv * st
    y_w = -uu
    z_w = -st - vv * ct
    # yaw about world z
    cp, sp = math.cos(psi), math.sin(psi)
    dirs = np.stack([x_w * cp - y_w * sp, x_w * sp + y_w * cp, z_w], axis=-1)
    return np.asarray(cam_pos, dtype=float), dirs


def render(origin, dirs, box=None):
    """Distance to the image plane (the `distance_to_image_plane` convention), metres."""
    d = dirs.reshape(-1, 3)
    o = origin
    t_hit = np.full(d.shape[0], MAX_DISTANCE, dtype=float)

    # ground plane z = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ground = -o[2] / d[:, 2]
    ok = (d[:, 2] < -1e-6) & (t_ground > 0)
    t_hit[ok] = np.minimum(t_hit[ok], t_ground[ok])

    # axis-aligned box: centre (cx, cy, cz), half extents (hx, hy, hz)
    if box is not None:
        c, (hx, hy, hz) = box
        tmin = np.full(d.shape[0], -np.inf)
        tmax = np.full(d.shape[0], np.inf)
        for axis in range(3):
            lo, hi = c[axis] - (hx, hy, hz)[axis], c[axis] + (hx, hy, hz)[axis]
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo - o[axis]) / d[:, axis]
                t2 = (hi - o[axis]) / d[:, axis]
            near = np.nanmin(np.stack([t1, t2]), axis=0)
            far = np.nanmax(np.stack([t1, t2]), axis=0)
            tmin = np.maximum(tmin, near)
            tmax = np.minimum(tmax, far)
        hit = (tmax >= tmin) & (tmax > 0)
        t_box = np.where(hit, np.maximum(tmin, 0.0), np.inf)
        t_hit = np.minimum(t_hit, t_box)

    return np.clip(t_hit, 0.0, MAX_DISTANCE).reshape(H_IMG, W_IMG)


@torch.no_grad()
def encode(model, depth):
    x = torch.from_numpy(depth).float().view(1, 1, H_IMG, W_IMG)
    x = torch.nan_to_num(x, nan=50.0, posinf=50.0, neginf=0.0)
    x[x > 10.0] = 0.0  # `depth_image_prefect` zeroes out anything past max_depth
    out = model(x)
    return out[0] if isinstance(out, tuple) else out


def relative_change(a, b):
    return float((a - b).norm() / b.norm().clamp(min=1e-9))


def main() -> None:
    torch.manual_seed(0)
    model = _enc.VAENet(64)
    state = torch.load(os.path.join(ASSETS, "Policies", "depth_encoder", "vae_pretrain_new.pth"),
                       map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    lat = encode(model, np.zeros((H_IMG, W_IMG), dtype=float))
    print(f"VAE loaded strict=True; latent shape {tuple(lat.shape)} = {lat.numel()} floats")
    print()

    origin, dirs = camera_rays((0.0, 0.0, CAM_HEIGHT), 0.0, CAM_PITCH_DEG)
    base_depth = render(origin, dirs)
    base = encode(model, base_depth)

    # Calibration. On a featureless ground plane a yaw or a translation changes *nothing* (the plane
    # is translation- and yaw-invariant), so the noise floor has to be measured in a scene that has
    # some structure: a 3 m wide, 1.5 m tall wall at 6 m stands in for a maze wall.
    wall = ((6.2, 0.0, 0.75), (0.2, 1.5, 0.75))
    wall_depth = render(origin, dirs, wall)
    base_wall = encode(model, wall_depth)
    o_r, d_r = camera_rays((0.0, 0.0, CAM_HEIGHT), 0.10, CAM_PITCH_DEG)
    o_t, d_t = camera_rays((0.5, 0.0, CAM_HEIGHT), 0.0, CAM_PITCH_DEG)
    print("noise floor, measured against a walled scene (3 m x 1.5 m wall at 6 m):")
    print(f"  yaw 0.10 rad     -> {relative_change(encode(model, render(o_r, d_r, wall)), base_wall):.3f}")
    print(f"  translation 0.5 m-> {relative_change(encode(model, render(o_t, d_t, wall)), base_wall):.3f}")
    print()

    widths = (0.3, 0.5, 0.8, 1.5, 3.0)
    dists = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
    print("relative latent change ||L_on - L_off|| / ||L_off||   (box height = width, depth 0.4 m)")
    print("  w \\ R   " + "".join(f"{r:>8.1f}m" for r in dists))
    for w in widths:
        row = []
        for r in dists:
            box = ((r + 0.2, 0.0, w / 2), (0.2, w / 2, w / 2))
            row.append(relative_change(encode(model, render(origin, dirs, box)), base))
        print(f"  {w:4.1f} m " + "".join(f"{v:9.3f}" for v in row))

    print()
    print("same, but the box is only 0.5 m tall (a low obstacle)")
    print("  w \\ R   " + "".join(f"{r:>8.1f}m" for r in dists))
    for w in widths:
        row = []
        for r in dists:
            box = ((r + 0.2, 0.0, 0.25), (0.2, w / 2, 0.25))
            row.append(relative_change(encode(model, render(origin, dirs, box)), base))
        print(f"  {w:4.1f} m " + "".join(f"{v:9.3f}" for v in row))


if __name__ == "__main__":
    main()
