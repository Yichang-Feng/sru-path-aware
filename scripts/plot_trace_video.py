#!/usr/bin/env python3
"""Render an episode trace .npy (from trace_episodes.py) into a top-down mp4."""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio


def draw(ax, ep, k):
    xy = ep["xy"]
    goal = ep["goal"]
    path = ep["path"]
    wp = ep["world_path"]
    blocker = ep["blocker"]
    ax.clear()
    ax.plot(path[:, 0], path[:, 1], "--", color="0.6", lw=1.2, label="nominal path")
    if wp is not None:
        ax.plot(wp[:, 0], wp[:, 1], "-", color="tab:blue", lw=1.5, alpha=0.7, label="H_world path")
    if blocker is not None:
        ax.scatter([blocker[0]], [blocker[1]], marker="s", s=130, color="tab:orange", label="blocker", zorder=3)
    ax.scatter([goal[0]], [goal[1]], marker="*", s=180, color="tab:green", label="goal", zorder=4)
    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(goal[0] + 0.8 * np.cos(theta), goal[1] + 0.8 * np.sin(theta), "-", color="tab:green", lw=0.8, alpha=0.5)
    upto = xy[: k + 1]
    ax.plot(upto[:, 0], upto[:, 1], "-", color="tab:red", lw=2.0, label="robot trail")
    ax.scatter([xy[k, 0]], [xy[k, 1]], color="tab:red", s=60, zorder=5)
    yaw = float(ep["yaw"][k])
    ax.arrow(xy[k, 0], xy[k, 1], 0.5 * np.cos(yaw), 0.5 * np.sin(yaw), head_width=0.18,
             head_length=0.25, fc="tab:red", ec="tab:red", zorder=6)
    all_pts = np.vstack([xy, path, goal[None, :]] + ([wp] if wp is not None else []) + ([blocker[None, :]] if blocker is not None else []))
    cx, cy = all_pts.mean(axis=0)
    radius = max(6.0, 0.55 * max(np.ptp(all_pts[:, 0]), np.ptp(all_pts[:, 1]))) + 1.5
    ax.set_xlim(cx - radius, cx + radius)
    ax.set_ylim(cy - radius, cy + radius)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.set_xlabel("world x [m]")
    ax.set_ylabel("world y [m]")
    ax.set_title(f"step {k + 1}/{len(xy)}  |  H_world active={bool(ep['world_active'])}  |  blocker={'yes' if blocker is not None else 'no'}")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    episodes = np.load(args.trace, allow_pickle=True)
    writer = imageio.get_writer(args.out, fps=args.fps, macro_block_size=None)
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=100)
    for idx, ep in enumerate(episodes):
        n = len(ep["xy"])
        for k in range(0, n, args.stride):
            draw(ax, ep, k)
            fig.canvas.draw()
            frame = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            writer.append_data(frame)
    writer.close()
    plt.close(fig)
    print(f"wrote {args.out}: {len(episodes)} episode(s)")


if __name__ == "__main__":
    main()
