#!/usr/bin/env python3
"""Can the Go2W low-level controller climb / descend the v1.6 long staircase?

Bypasses the navigation policy: the 3-dim action is the velocity command the low-level tracks
(`policy_scaling=[1.5, 1.0, 1.0]`), so writing it directly asks "can the legs do this at all".

The v1.6 staircase is 10 steps x 0.30 m tread, step height 0.15-0.25 m, 1.35 m clear width with
side walls; the old `p0_low_level_probe.find_stairs_tile` template `[0,40,80,120,160,200]` only
matches the 5-step 1 m geometry, so this script detects the bottom edge from the height field
instead: a tread at 10 < h <= 80 with a ground (h < 10) neighbour.

For each staircase it runs constant-forward commands at several speeds, once facing up from the
bottom and once facing down from the platform, and reports the achieved height change.

Usage:
    CONDA_ENV_DIR=~/miniforge3/envs/sru-pathaware ./isaaclab.sh -p \
        scripts/probe_go2w_v1p6_stairs_lowlevel.py --headless
"""

from __future__ import annotations

import argparse
import json
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Go2W low-level climb/descend probe on v1.6 stairs.")
parser.add_argument("--task", type=str, default="Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--terrain_rows", type=int, default=4)
parser.add_argument("--terrain_cols", type=int, default=12)
parser.add_argument(
    "--terrain_seed",
    type=int,
    default=None,
    help="Pin the terrain generator seed so every policy is probed on the SAME staircases.",
)
parser.add_argument("--steps", type=int, default=75)  # 15 s at 5 Hz
parser.add_argument("--speeds", type=float, nargs="+", default=[0.6, 0.8, 1.0, 1.2])
parser.add_argument(
    "--action_noise",
    type=float,
    nargs="+",
    default=[0.0],
    help="Per-step command noise std in raw pre-tanh action units (the policy's exploration units). "
    "The nav policy trains with sigma 0.67 -> 0.25, so 0.25 / 0.5 bracket its range. 0.0 = clean.",
)
parser.add_argument(
    "--repeats",
    type=int,
    default=1,
    help="Repeat each (staircase, direction, speed, noise) cell this many times; with noise the "
    "repeats are what turn the probe into a success FRACTION instead of a single draw.",
)
parser.add_argument(
    "--yaw_offsets_deg",
    type=float,
    nargs="+",
    default=[0.0],
    help="Heading offsets (deg) relative to the staircase axis. The 2026-12-04 report warns that an "
    "open-loop constant-vx probe with a fixed heading can read 'body yawed on the risers, slides "
    "along the side wall' as 'cannot climb the first step', so sweep this before blaming the stairs.",
)
parser.add_argument(
    "--directions",
    nargs="+",
    default=["up", "down"],
    choices=["up", "down"],
    help="Which directions to probe (descending is known-good at every speed; 'up' is the question).",
)
parser.add_argument("--staircases", type=int, default=2)
parser.add_argument("--stair_num_steps", type=int, default=None)
parser.add_argument("--stair_cell_pixels", type=int, default=None)
parser.add_argument("--stair_step_min", type=float, default=None)
parser.add_argument("--stair_step_max", type=float, default=None)
parser.add_argument("--stair_side_walls", action="store_true", default=False)
parser.add_argument("--stair_width_m", type=float, default=None)
parser.add_argument(
    "--low_level_policy",
    type=str,
    default=None,
    help="Override the locomotion checkpoint (default: whatever the env cfg loads).",
)
parser.add_argument(
    "--legacy_stairs",
    action="store_true",
    default=False,
    help="Override the stairs sub-terrain with the old 5 x 0.20 m / 2 m-cell geometry (0.4 m tread, no walls).",
)
parser.add_argument(
    "--rlsar_native",
    action="store_true",
    default=False,
    help=(
        "Restore rl_sar's native contract before running an rl_sar-family checkpoint: Kp 20 / Kd 0.5 on the "
        "legs and the 0.5/0.8/-1.5 stance at 0.38 m, instead of the DreamWaQ 50/1.0 + 0.67/-1.30 + 0.40 m "
        "override the env cfg applies."
    ),
)
parser.add_argument(
    "--out",
    type=str,
    default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs", "evals", "go2w_v1p6_stairs_lowlevel.json",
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

STEP_DT = 0.2


def yaw_of(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def command(vx: float, vy: float = 0.0, omega: float = 0.0, scale=(1.5, 1.0, 1.0)):
    raw = [max(-0.999, min(0.999, v / s)) for v, s in zip((vx, vy, omega), scale)]
    one = torch.tensor([[math.atanh(r) for r in raw]], dtype=torch.float32)
    return one  # broadcast later


def make_env():
    spec = gym.spec(args_cli.task)
    cfg = spec.kwargs["env_cfg_entry_point"]()
    cfg.scene.num_envs = args_cli.num_envs
    tg = cfg.scene.terrain.terrain_generator
    tg.num_rows, tg.num_cols = args_cli.terrain_rows, args_cli.terrain_cols
    if args_cli.terrain_seed is not None:
        tg.seed = args_cli.terrain_seed
        print(f"[stairs-probe] terrain seed -> {args_cli.terrain_seed}", flush=True)
    if args_cli.low_level_policy:
        cfg.actions.velocity_command.low_level_policy_file = args_cli.low_level_policy
        print(f"[stairs-probe] low-level policy -> {args_cli.low_level_policy}", flush=True)
    if args_cli.rlsar_native:
        # The Go2W asset's own defaults ARE rl_sar's contract; the env cfg overrides them for DreamWaQ.
        cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.38)
        cfg.scene.robot.init_state.joint_pos = {
            ".*hip_joint": 0.0,
            "F.*thigh_joint": 0.5,
            "R.*thigh_joint": 0.8,
            ".*calf_joint": -1.5,
            ".*foot_joint": 0.0,
        }
        for name, kp in (("legs", 20.0), ("legs_calf", 20.0), ("wheels", 0.0)):
            act = cfg.scene.robot.actuators.get(name)
            if act is not None:
                act.stiffness = kp
                act.damping = 0.5
        print("[stairs-probe] rl_sar native contract: Kp 20 / Kd 0.5, stance 0.5/0.8/-1.5 @ 0.38 m", flush=True)
    if any(
        v is not None
        for v in (
            args_cli.stair_num_steps, args_cli.stair_cell_pixels,
            args_cli.stair_step_min, args_cli.stair_step_max, args_cli.stair_width_m,
        )
    ) or args_cli.stair_side_walls:
        stairs = tg.sub_terrains.get("stairs")
        if stairs is not None:
            if args_cli.stair_num_steps is not None:
                stairs.stair_num_steps = args_cli.stair_num_steps
            if args_cli.stair_cell_pixels is not None:
                stairs.stair_cell_pixels = args_cli.stair_cell_pixels
            if args_cli.stair_step_min is not None:
                stairs.stair_step_height_min = args_cli.stair_step_min
            if args_cli.stair_step_max is not None:
                stairs.stair_step_height_max = args_cli.stair_step_max
            if args_cli.stair_side_walls:
                stairs.stair_side_walls = True
            if args_cli.stair_width_m is not None:
                stairs.stair_width_m = args_cli.stair_width_m
            print(
                f"[stairs-probe] stairs override: steps={stairs.stair_num_steps} cell={stairs.stair_cell_pixels} "
                f"h=[{stairs.stair_step_height_min}, {stairs.stair_step_height_max}] "
                f"walls={stairs.stair_side_walls} width={stairs.stair_width_m}",
                flush=True,
            )
    if args_cli.legacy_stairs:
        stairs = tg.sub_terrains.get("stairs")
        if stairs is not None:
            stairs.stair_num_steps = 5
            stairs.stair_cell_pixels = 20
            stairs.stair_step_height_min = 0.2
            stairs.stair_step_height_max = 0.2
            stairs.stair_side_walls = False
            stairs.stair_width_m = 0.0
            stairs.center_clear_half_cells = 1
            print("[stairs-probe] legacy stairs: 5 x 0.20 m, 0.4 m tread, no walls", flush=True)
    for name in ("time_out", "base_contact", "large_pitch_angle", "early_termination", "terrain_fall"):
        if getattr(cfg.terminations, name, None) is not None:
            setattr(cfg.terminations, name, None)
    for term_cfg in cfg.commands.__dict__.values():
        if getattr(term_cfg, "debug_vis", False):
            term_cfg.debug_vis = False
    return gym.make(args_cli.task, cfg=cfg).unwrapped


def find_bottom_edges(h: np.ndarray, platform: np.ndarray):
    """Bottom-edge cells of the staircases in one tile: tread cell with a ground 4-neighbour."""
    ground = h < 10
    tread = (h > 10) & ~platform & (h <= 80)
    out = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        g = np.roll(ground, (dx, dy), axis=(0, 1))
        m = tread & g
        xs, ys = np.nonzero(m)
        for x, y in zip(xs, ys):
            if 5 <= x < h.shape[0] - 5 and 5 <= y < h.shape[1] - 5:
                out.append((int(x), int(y), dx, dy))
    return out


def climb_path(h: np.ndarray, platform: np.ndarray, x: int, y: int, dx: int, dy: int, max_px: int = 60):
    """March from a bottom edge into the staircase and return a platform cell ~1.5 m in from the top."""
    top_cell = None
    for k in range(1, max_px):
        cx, cy = x + dx * k, y + dy * k
        if not (0 <= cx < h.shape[0] and 0 <= cy < h.shape[1]):
            return None
        if platform[cx, cy]:
            top_cell = (cx, cy)
            break
    if top_cell is None:
        return None
    px, py = top_cell
    for k in range(1, 20):
        cx, cy = px + dx * k, py + dy * k
        if not (0 <= cx < h.shape[0] and 0 <= cy < h.shape[1]) or not platform[cx, cy]:
            break
        px, py = cx, cy
    return px, py


def place(env, env_id: int, world, z: float, yaw: float):
    q = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
    pose = torch.tensor([[world[0], world[1], z, *q]], dtype=torch.float32, device=env.device)
    ids = torch.tensor([env_id], dtype=torch.long, device=env.device)
    robot = env.scene["robot"]
    robot.write_root_pose_to_sim(pose, ids)
    robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device), ids)


def run_command(env, env_id: int, act_base: torch.Tensor, steps: int, action_noise: float = 0.0):
    robot = env.scene["robot"]
    z0 = float(robot.data.root_pos_w[env_id, 2])
    p0 = robot.data.root_pos_w[env_id, :2].clone()
    zs = [z0]
    traveled = 0.0
    prev = p0.clone()
    for _ in range(steps):
        act = act_base.repeat(env.num_envs, 1).to(env.device)
        # v1.8 rev 5: per-step command noise, in the SAME units the policy's exploration noise lives
        # in (raw pre-tanh action, std = exp(log_std)). The nav policy's sigma decays 0.67 -> 0.25,
        # so 0.25 and 0.5 bracket the range it actually trains at.
        if action_noise > 0.0:
            act = act + action_noise * torch.randn_like(act)
        env.step(act)
        z = float(robot.data.root_pos_w[env_id, 2])
        p = robot.data.root_pos_w[env_id, :2].clone()
        zs.append(z)
        traveled += float(torch.norm(p - prev))
        prev = p
    return {
        "z_start": z0,
        "z_end": zs[-1],
        "z_max": max(zs),
        "z_min": min(zs),
        "dz_net": zs[-1] - z0,
        "dz_max": max(zs) - z0,
        "traveled": traveled,
        "stuck": traveled < 0.5,
    }


def main():
    env = make_env()
    env.reset()
    terrain = env.scene.terrain
    H = terrain._height_field_visual.cpu().numpy().astype(np.int32)
    P = terrain._height_field_platform_mask.cpu().numpy().astype(bool)
    tg = env.cfg.scene.terrain.terrain_generator
    h_scale = float(getattr(tg, "horizontal_scale", 0.1))
    v_scale = float(getattr(tg, "vertical_scale", 0.005))
    size = np.asarray(getattr(tg, "size", (30.0, 30.0)), dtype=np.float64)
    origins = terrain.terrain_origins.cpu().numpy()  # (rows, cols, 3)
    ncols = tg.num_cols

    def world_of(tile, cx, cy):
        row, col = divmod(int(tile), ncols)
        o = origins[row, col]
        return (o[0] + cx * h_scale - size[0] / 2.0, o[1] + cy * h_scale - size[1] / 2.0, o[2])

    # Pick staircases with a clean bottom edge and a platform.
    staircases = []
    for tile in range(len(H)):
        if not P[tile].any():
            continue
        edges = find_bottom_edges(H[tile], P[tile])
        if not edges:
            continue
        # Keep one edge per tile (the median candidate) and verify the climb path exists.
        arr = np.array(edges, dtype=np.float64)
        centre = arr[:, :2].mean(axis=0)
        x, y, dx, dy = edges[int(np.argmin(((arr[:, :2] - centre) ** 2).sum(axis=1)))]
        top = climb_path(H[tile], P[tile], x, y, dx, dy)
        if top is None:
            continue
        # 1.2-2.8 m in front of the first riser, on ground.
        rx = ry = None
        for px_dist in (16, 12, 20, 24, 28):
            cx, cy = x - dx * px_dist, y - dy * px_dist
            if 0 <= cx < H[tile].shape[0] and 0 <= cy < H[tile].shape[1] and H[tile][cx, cy] < 10:
                rx, ry = cx, cy
                break
        if rx is None:
            continue
        plat_h = float(H[tile][top].item()) * v_scale
        staircases.append(
            {"tile": int(tile), "edge": (x, y, dx, dy), "robot_up": (rx, ry), "robot_down": top,
             "platform_h": plat_h}
        )
    # Keep the flattest and the steepest staircase so the probe brackets the sampled step heights.
    staircases.sort(key=lambda s: s["platform_h"])
    if len(staircases) > args_cli.staircases:
        low = staircases[0]
        high = staircases[-1]
        staircases = [low, high] if args_cli.staircases >= 2 else [low]

    print(f"[stairs-probe] staircases found: {[(s['tile'], round(s['platform_h'],2)) for s in staircases]}", flush=True)
    results = []
    env_id = 0
    for sc in staircases:
        tile = sc["tile"]
        x, y, dx, dy = sc["edge"]
        # ascend: robot 1.6 m out, facing the risers (direction -out)
        wx, wy, wz = world_of(tile, *sc["robot_up"])
        yaw_up = math.atan2(dy, dx)
        # descend: robot on the platform, facing down the stairs (+out)
        px, py = sc["robot_down"]
        wx2, wy2, wz2 = world_of(tile, px, py)
        yaw_down = math.atan2(-dy, -dx)
        z_plat = float(H[tile][px, py] * v_scale) + 0.5

        for direction in args_cli.directions:
            for vx in args_cli.speeds:
                for noise in args_cli.action_noise:
                    for yaw_off in args_cli.yaw_offsets_deg:
                        for rep in range(args_cli.repeats):
                            yaw_shift = math.radians(yaw_off)
                            if direction == "up":
                                place(env, env_id, (wx, wy), 0.5, yaw_up + yaw_shift)
                            else:
                                place(env, env_id, (wx2, wy2), z_plat, yaw_down + yaw_shift)
                            zero = torch.zeros(env.num_envs, 3, device=env.device)
                            for _ in range(10):
                                env.step(zero)
                            act = command(vx)
                            rec = run_command(env, env_id, act, args_cli.steps, noise)
                            rec.update(
                                {
                                    "tile": tile,
                                    "direction": direction,
                                    "vx_cmd": vx,
                                    "action_noise": noise,
                                    "yaw_offset_deg": yaw_off,
                                    "rep": rep,
                                    "platform_h": sc["platform_h"],
                                    "climbed": rec["dz_max"] >= 0.8,
                                    "descended": rec["dz_net"] <= -0.8,
                                }
                            )
                            results.append(rec)
                            print(
                                f"[stairs-probe] tile {tile} {direction:4s} vx={vx:.1f} noise={noise:.2f} "
                                f"yaw={yaw_off:+.1f} rep={rep}: dz_net={rec['dz_net']:+.2f} "
                                f"dz_max={rec['dz_max']:+.2f} z_min={rec['z_min']:+.2f} "
                                f"traveled={rec['traveled']:.1f} stuck={rec['stuck']}",
                                flush=True,
                            )

    out = {"task": args_cli.task, "staircases": staircases, "results": results}
    os.makedirs(os.path.dirname(args_cli.out), exist_ok=True)
    with open(args_cli.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[stairs-probe] written to {args_cli.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
