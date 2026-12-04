#!/usr/bin/env python3
"""Plot the Go2W v1.6 training-time depth (clean vs stereo noise + real hole replay) next to the
real RealSense frames that produced the hole masks, and the far/near cross-attention maps.

CPU only. Run after `scripts/capture_go2w_v1p6_depth_attention.py`.

Usage:
    ~/miniforge3/envs/sru-pathaware/bin/python scripts/plot_depth_sim_vs_real.py
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAIRS_NPZ = os.path.join(
    ROOT, "sru-pathaware-deploy", "analysis", "stairs_20261203_run2", "depth64.npz"
)
DOOR_DIR = os.path.expanduser(
    "~/sru-navigation-learning/door_diagnostics/session_20261119_110508_realsense/depth"
)


def load_real_stairs(n=4):
    data = np.load(STAIRS_NPZ)
    frames = np.stack([data[k] for k in data.files]).astype(np.float32)
    zero = (frames <= 0).mean(axis=(1, 2))
    # One frame near each of the interesting hole levels, sampled by rank.
    order = np.argsort(zero)
    picks = [order[int(q * (len(order) - 1))] for q in (0.45, 0.8, 0.93, 1.0)][:n]
    return frames[picks], picks, zero[picks]


def load_real_doors(n=4):
    import glob

    files = sorted(glob.glob(os.path.join(DOOR_DIR, "*.npy")))
    frames = np.stack([np.load(f) for f in files]).astype(np.float32)
    zero = (frames <= 0).mean(axis=(1, 2))
    order = np.argsort(zero)
    picks = [order[int(q * (len(order) - 1))] for q in (0.5, 0.85, 0.97, 1.0)][:n]
    return frames[picks], picks, zero[picks]


def show(ax, img, title, vmax=6.0):
    masked = np.ma.masked_where(img <= 0, img)
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("white")
    im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=vmax, interpolation="nearest", aspect="auto")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default=os.path.join(ROOT, "docs", "evals", "go2w_v1p6_depth_attention.npz"))
    parser.add_argument("--out", default=os.path.join(ROOT, "docs", "reports", "go2w_v1p6_depth_sim_vs_real_2026-12-04.png"))
    args = parser.parse_args()

    d = np.load(args.npz)
    raw, noisy = d["raw"], d["noisy"]
    zero_sim = (noisy <= 0).mean(axis=(1, 2))
    dist = d["dist_m"]
    actions = d["actions"]

    # Four views spanning the recorded hole levels.
    order = np.argsort(zero_sim)
    picks = [order[int(q * (len(order) - 1))] for q in (0.0, 0.35, 0.7, 1.0)]

    stairs, stairs_idx, stairs_zero = load_real_stairs(4)
    doors, door_idx, door_zero = load_real_doors(4)
    # Full sessions, for the distribution statistics (the display picks the four extreme frames).
    stairs_all = np.stack([np.load(STAIRS_NPZ)[k] for k in np.load(STAIRS_NPZ).files]).astype(np.float32)
    import glob as _glob

    door_files = sorted(_glob.glob(os.path.join(DOOR_DIR, "*.npy")))
    doors_all = np.stack([np.load(f) for f in door_files]).astype(np.float32)

    fig, axes = plt.subplots(4, 4, figsize=(15, 8.4), constrained_layout=True)
    row_titles = [
        "SIM raw depth (before stereo noise)",
        "SIM actor depth (stereo noise + real-mask hole replay)",
        "REAL RealSense 2026-12-03 stairs-down (64x40)",
        "REAL RealSense 2026-11-19 door session (64x40)",
    ]
    for col, i in enumerate(picks):
        show(axes[0, col], raw[i], f"view {i}  d={dist[i]:.1f} m  zero=0.0%")
        show(
            axes[1, col],
            noisy[i],
            f"same view  zero={zero_sim[i]*100:.1f}%  act_vx={actions[i][0]:+.2f}",
        )
    for col in range(4):
        show(axes[2, col], stairs[col], f"frame {stairs_idx[col]}  zero={stairs_zero[col]*100:.1f}%")
        show(axes[3, col], doors[col], f"frame {door_idx[col]}  zero={door_zero[col]*100:.1f}%")
    for row, title in enumerate(row_titles):
        axes[row, 0].set_ylabel(title, fontsize=9)
    cax = fig.add_axes([0.995, 0.15, 0.006, 0.7])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(0, 6)), cax=cax)
    cb.set_label("depth [m] (white = invalid/0)", fontsize=8)
    fig.suptitle(
        "Go2W v1.6 training depth vs real deployment depth  (act_vx = policy mean action on the sim view)",
        fontsize=11,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=170)
    print(f"[plot] {args.out}")

    # --- attention maps ------------------------------------------------------------------------
    # The capture stores the attention of the whole environment batch; keep only the picked views
    # when the arrays are still batch-shaped (older captures) or already view-shaped.
    env_ids = d["env_ids"]

    def _view_sel(a):
        return a[env_ids] if a.shape[0] > len(env_ids) else a

    far = _view_sel(d["far_attn"])
    near = _view_sel(d["near_attn"])
    tokens = _view_sel(d["near_attn_tokens"])
    fig2, axes2 = plt.subplots(2, len(picks), figsize=(3.4 * len(picks), 6.2), constrained_layout=True)
    for col, i in enumerate(picks):
        f = far[i].reshape(5, 8)
        n = near[i].reshape(5, 8)
        vmax = max(float(f.max()), float(n.max()), 1e-6)
        for row, (m, name) in enumerate(((f, "far (goal query)"), (n, "near (5 local points)"))):
            ax = axes2[row, col]
            im = ax.imshow(m, cmap="magma", vmin=0.0, vmax=vmax, aspect="auto")
            ax.set_title(f"view {i}: {name}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        cos = float(
            (f.flatten() @ n.flatten()) / (np.linalg.norm(f) * np.linalg.norm(n) + 1e-9)
        )
        axes2[0, col].set_xlabel(f"cos(far,near)={cos:.3f}", fontsize=8)
    fig2.suptitle("Actor cross-attention over the 5x8 depth latent (top row = far, bottom = near)", fontsize=11)
    out2 = os.path.join(os.path.dirname(args.out), "go2w_v1p6_attention_maps_2026-12-04.png")
    fig2.savefig(out2, dpi=170)
    print(f"[plot] {out2}")

    # --- statistics -----------------------------------------------------------------------------
    def stats(name, frames):
        z = (frames <= 0).mean(axis=(1, 2))
        valid = frames[frames > 0]
        print(
            f"{name:34s} zero mean={z.mean()*100:5.1f}%  p90={np.percentile(z,90)*100:5.1f}%  "
            f"max={z.max()*100:5.1f}%  valid depth p50={np.median(valid):.2f} m "
            f"p95={np.percentile(valid,95):.2f} m"
        )

    stats("sim actor (noise+holes, 6 views)", noisy)
    stats("real stairs (2026-12-03, 147 fr)", stairs_all)
    stats("real doors (2026-11-19, 914 fr)", doors_all)
    if tokens is not None and tokens.size:
        print("[attn] near-token attention on latent rows 0..4 (row 0 = top / far, row 4 = bottom / near):")
        for i, p in enumerate(picks):
            rows = tokens[p].reshape(5, 5, 8).mean(axis=2)  # (5 tokens, 5 latent rows)
            print(
                f"  view {p}: mean={np.round(rows.mean(axis=0), 3).tolist()} "
                f"argmax_row_per_token={rows.argmax(axis=1).tolist()}"
            )
    print("[actions] mean action per picked view:", np.round(actions[picks], 3).tolist())


if __name__ == "__main__":
    main()
