#!/usr/bin/env python3
"""Drive the robot up a staircase by hand, gamepad-style: W = forward 0.8 m/s, A/D = turn, release = stop.

This bypasses the navigation policy entirely. The keys write the [vx, vy, omega] velocity command that the
navigation actor would normally output, so whatever you feel here is the LOW-LEVEL locomotion policy on the
v1.6 staircase geometry - the same thing `probe_go2w_v1p6_stairs_lowlevel.py` measures with a constant
command, but under your fingers.

Keys
    W / S           forward / backward at the current speed (default 0.8 m/s)
    A / D           turn left / right (yaw, default 1.0 rad/s)
    Q / E           strafe left / right (rarely useful on stairs)
    - / =           speed down / up   (0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5 m/s)
    R               teleport to the next staircase (also a flip/crash recovery)
    L               zero the command

Click the Isaac Sim window first - the keyboard is only read while it has focus.

Examples
    python scripts/teleop_stairs.py                                   # Go2W, env's DreamWaQ low-level
    python scripts/teleop_stairs.py --low_level rlsar                 # rl_sar locomotion + its Kp20 contract
    python scripts/teleop_stairs.py --task Isaac-Nav-MDPO-B2W-Play-v0 # B2W
"""

from __future__ import annotations

import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Keyboard teleop on the v1.6 staircase geometry.")
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-View-v0",
    help="Defaults to the 1x3 maze/stairs/doors View task: 3 tiles, ~6 s to generate.",
)
parser.add_argument("--speed", type=float, default=0.8, help="Forward speed for W, m/s.")
parser.add_argument("--omega", type=float, default=1.0, help="Yaw rate for A/D, rad/s.")
parser.add_argument(
    "--low_level",
    choices=("env", "rlsar"),
    default="env",
    help="'env' = whatever the task loads (DreamWaQ for Go2W); 'rlsar' = rl_sar weights + their Kp20 contract.",
)
parser.add_argument("--terrain_seed", type=int, default=7, help="Pins the stair geometry (0.15-0.18 m in v1.6).")
parser.add_argument("--terrain_rows", type=int, default=None, help="Override the task's terrain grid rows.")
parser.add_argument("--terrain_cols", type=int, default=None, help="Override the task's terrain grid columns.")
parser.add_argument("--num_envs", type=int, default=None, help="Override the task's env count (default: grid-driven).")
parser.add_argument("--stair_num_steps", type=int, default=None)
parser.add_argument("--stair_cell_pixels", type=int, default=None)
parser.add_argument("--stair_step_min", type=float, default=None)
parser.add_argument("--stair_step_max", type=float, default=None)
parser.add_argument("--stair_width_m", type=float, default=None)
parser.add_argument("--stair_side_walls", action="store_true")
parser.add_argument("--standoff", type=float, default=1.6, help="Metres in front of the first riser at spawn.")
parser.add_argument(
    "--auto_drive",
    type=float,
    default=None,
    help="Self-test: drive forward at this vx with no keyboard (headless-safe) for --auto_steps steps, then exit.",
)
parser.add_argument("--auto_steps", type=int, default=75)
parser.add_argument("--debug_terrain", action="store_true", default=False,
                    help="Print per-tile height/platform/edge counts when scanning for staircases.")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_nav_task  # noqa: F401,E402
import isaaclab_tasks  # noqa: F401,E402
from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg  # noqa: E402

SPEEDS = (0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5)
POLICY_SCALING = (1.5, 1.0, 1.0)  # velocity_command.policy_scaling; the action is atanh(v / scaling)


class WasdKeyboard(Se2Keyboard):
    """Se2Keyboard with WASD yaw bindings instead of the numpad ones."""

    def _create_key_bindings(self):
        self._INPUT_KEY_MAPPING = {
            "W": np.array([1.0, 0.0, 0.0]),
            "UP": np.array([1.0, 0.0, 0.0]),
            "S": np.array([-1.0, 0.0, 0.0]),
            "DOWN": np.array([-1.0, 0.0, 0.0]),
            "A": np.array([0.0, 0.0, 1.0]),
            "LEFT": np.array([0.0, 0.0, 1.0]),
            "D": np.array([0.0, 0.0, -1.0]),
            "RIGHT": np.array([0.0, 0.0, -1.0]),
            "Q": np.array([0.0, 1.0, 0.0]),
            "E": np.array([0.0, -1.0, 0.0]),
        }

    def __str__(self) -> str:
        return "WASD teleop: W/S forward-back, A/D yaw, Q/E strafe, -/= speed, R next staircase, L stop"


def find_bottom_edges(h: np.ndarray, platform: np.ndarray):
    """Bottom-edge cells: a tread cell (above the ground) with a ground 4-neighbour, plus the outward edge."""
    ground = h < 10
    tread = (h > 10) & ~platform & (h <= 80)
    edges = []
    nx, ny = h.shape
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        shifted_ground = np.zeros_like(ground)
        sx = slice(max(0, dx), nx + min(0, dx))
        sy = slice(max(0, dy), ny + min(0, dy))
        tx = slice(max(0, -dx), nx + min(0, -dx))
        ty = slice(max(0, -dy), ny + min(0, -dy))
        shifted_ground[tx, ty] = ground[sx, sy]
        hit = tread & shifted_ground
        for cx, cy in np.argwhere(hit):
            edges.append((int(cx), int(cy), int(dx), int(dy)))
    return edges


def climb_path(h: np.ndarray, platform: np.ndarray, x: int, y: int, dx: int, dy: int):
    """Walk outward->inward along -(dx, dy) until the platform, then return a cell on it."""
    top_cell = None
    for k in range(1, 80):
        cx, cy = x - dx * k, y - dy * k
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


def make_env():
    spec = gym.spec(args_cli.task)
    cfg = spec.kwargs["env_cfg_entry_point"]()
    cfg.scene.num_envs = 1

    tg = cfg.scene.terrain.terrain_generator
    if args_cli.terrain_rows is not None:
        tg.num_rows = args_cli.terrain_rows
    if args_cli.terrain_cols is not None:
        tg.num_cols = args_cli.terrain_cols
    if args_cli.terrain_seed is not None:
        tg.seed = args_cli.terrain_seed
    # Keep whatever grid the task ships with (the View task is a 1 x 3 maze/stairs/doors map).
    # A 1-row grid maps env i to column i, so spawning one env per column is the only way to have
    # an environment standing on the stairs tile; a normal grid only needs one env, which is
    # teleported to a staircase anyway.
    if args_cli.num_envs is not None:
        cfg.scene.num_envs = args_cli.num_envs
    elif tg.num_rows == 1:
        cfg.scene.num_envs = tg.num_cols
    else:
        cfg.scene.num_envs = 1

    stairs = tg.sub_terrains.get("stairs")
    if stairs is not None:
        for attr, value in (
            ("stair_num_steps", args_cli.stair_num_steps),
            ("stair_cell_pixels", args_cli.stair_cell_pixels),
            ("stair_step_height_min", args_cli.stair_step_min),
            ("stair_step_height_max", args_cli.stair_step_max),
            ("stair_width_m", args_cli.stair_width_m),
        ):
            if value is not None:
                setattr(stairs, attr, value)
        if args_cli.stair_side_walls:
            stairs.stair_side_walls = True

    if args_cli.low_level == "rlsar":
        if "Go2W" not in args_cli.task:
            raise SystemExit("--low_level rlsar is wired for the Go2W task only.")
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pol = os.path.join(
            here, "sru-navigation-sim", "isaaclab_nav_task", "navigation", "assets", "data",
            "Policies", "locomotion", "go2w", "policy_go2w_adapted.pt.bak_rl_sar",
        )
        cfg.actions.velocity_command.low_level_policy_file = pol
        # rl_sar was trained at Kp 20 / Kd 0.5 with the 0.5/0.8/-1.5 stance; the Go2W env overrides both
        # for DreamWaQ. Without this the same weights only "hold" the legs and never step up.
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
        print(f"[teleop] rl_sar low-level: {os.path.basename(pol)} @ Kp 20 / Kd 0.5", flush=True)

    # Manual driving: no episode ends under you, and no first-order lag on the command ("release = stop").
    for name in ("time_out", "base_contact", "large_pitch_angle", "early_termination", "terrain_fall"):
        if getattr(cfg.terminations, name, None) is not None:
            setattr(cfg.terminations, name, None)
    cfg.events.randomize_low_pass_filter_alpha = None

    print("[teleop] building env ...", flush=True)
    env = gym.make(args_cli.task, cfg=cfg).unwrapped
    print("[teleop] env built", flush=True)
    # alpha = 0 -> the command passes straight through instead of easing in over ~0.5 s.
    env.action_manager.get_term("velocity_command")._per_env_per_dim_low_pass_alpha.zero_()
    return env


def staircases_of(env):
    terrain = env.scene.terrain
    H = terrain._height_field_visual.cpu().numpy().astype(np.int32)
    P = terrain._height_field_platform_mask.cpu().numpy().astype(bool)
    tg = env.cfg.scene.terrain.terrain_generator
    h_scale = float(getattr(tg, "horizontal_scale", 0.1))
    v_scale = float(getattr(tg, "vertical_scale", 0.005))
    size = np.asarray(getattr(tg, "size", (30.0, 30.0)), dtype=np.float64)
    origins = terrain.terrain_origins.cpu().numpy()
    ncols = tg.num_cols

    def world_of(tile, cx, cy):
        row, col = divmod(int(tile), ncols)
        o = origins[row, col]
        return (o[0] + cx * h_scale - size[0] / 2.0, o[1] + cy * h_scale - size[1] / 2.0)

    found = []
    if args_cli.debug_terrain:
        for t in range(len(H)):
            has_plat = bool(P[t].any())
            edges = find_bottom_edges(H[t], P[t]) if has_plat else []
            print(
                f"[terrain] tile {t}: h_max={float(H[t].max()) * v_scale:.2f} m, "
                f"platform_cells={int(P[t].sum())}, bottom_edges={len(edges)}",
                flush=True,
            )
    for tile in range(len(H)):
        if not P[tile].any():
            continue
        edges = find_bottom_edges(H[tile], P[tile])
        if not edges:
            continue
        # Hundreds of cells share one riser face, and the side walls produce edges of their own whose
        # inward direction dead-ends. Walk a spread-out sample of them and take the first that yields
        # both a climb path to the platform and a ground cell for the standoff.
        stride = max(1, len(edges) // 64)
        for x, y, dx, dy in edges[::stride]:
            top = climb_path(H[tile], P[tile], x, y, dx, dy)
            if top is None:
                continue
            rx = ry = None
            for dist_px in (int(args_cli.standoff / h_scale), 16, 12, 20, 24, 28):
                cx, cy = x - dx * dist_px, y - dy * dist_px
                if 0 <= cx < H[tile].shape[0] and 0 <= cy < H[tile].shape[1] and H[tile][cx, cy] < 10:
                    rx, ry = cx, cy
                    break
            if rx is None:
                continue
            platform_h = float(H[tile][top].item()) * v_scale
            if platform_h < 0.8:  # a single stray block, not a staircase
                continue
            found.append(
                {
                    "tile": int(tile),
                    "world": world_of(tile, rx, ry),
                    "yaw": math.atan2(dy, dx),
                    "platform_h": platform_h,
                    "standoff_cells": (x, y),
                }
            )
            break
    found.sort(key=lambda s: s["platform_h"])
    return found


def place(env, sc):
    q = [math.cos(sc["yaw"] / 2.0), 0.0, 0.0, math.sin(sc["yaw"] / 2.0)]
    wx, wy = sc["world"]
    pose = torch.tensor([[wx, wy, 0.5, *q]], dtype=torch.float32, device=env.device)
    ids = torch.zeros(1, dtype=torch.long, device=env.device)
    robot = env.scene["robot"]
    robot.write_root_pose_to_sim(pose, ids)
    robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device), ids)
    zero = torch.zeros(env.num_envs, 3, device=env.device)
    for _ in range(10):
        env.step(zero)


def main():
    env = make_env()
    print("[teleop] resetting ...", flush=True)
    env.reset()
    print("[teleop] scanning terrain for staircases ...", flush=True)
    stairs = staircases_of(env)
    print(f"[teleop] {len(stairs)} staircases found", flush=True)
    if not stairs:
        raise SystemExit("No staircase found in the generated terrain - try another --terrain_seed.")

    if args_cli.auto_drive is not None:
        # Headless self-test of the whole pipeline (env, staircase search, placement, action math).
        sc = stairs[0]
        place(env, sc)
        print(
            f"[teleop] auto self-test on tile {sc['tile']} platform {sc['platform_h']:.2f} m, "
            f"vx={args_cli.auto_drive:.1f} m/s",
            flush=True,
        )
        scale = torch.tensor(POLICY_SCALING, dtype=torch.float32, device=env.device)
        v = torch.tensor([args_cli.auto_drive, 0.0, 0.0], dtype=torch.float32, device=env.device)
        action = torch.zeros(env.num_envs, 3, device=env.device)
        action[0] = torch.atanh(torch.clamp(v / scale, -0.999, 0.999))
        robot = env.scene["robot"]
        z0 = float(robot.data.root_pos_w[0, 2])
        for i in range(args_cli.auto_steps):
            env.step(action)
            if (i + 1) % 15 == 0:
                z = float(robot.data.root_pos_w[0, 2])
                print(f"  [auto] step {i + 1}: z={z:.2f} (dz={z - z0:+.2f})", flush=True)
        print(f"[teleop] auto_drive self-test done: dz={float(robot.data.root_pos_w[0, 2]) - z0:+.2f} m", flush=True)
        # Isaac Sim's teardown spins for minutes in headless mode; the self-test has nothing left to do.
        os._exit(0)

    kb = WasdKeyboard(Se2KeyboardCfg(v_x_sensitivity=1.0, v_y_sensitivity=1.0, omega_z_sensitivity=1.0,
                                    sim_device=str(env.device)))
    state = {"idx": -1, "speed": args_cli.speed}

    def next_staircase():
        state["idx"] = (state["idx"] + 1) % len(stairs)
        sc = stairs[state["idx"]]
        place(env, sc)
        print(
            f"[teleop] staircase {state['idx'] + 1}/{len(stairs)}  tile {sc['tile']}  "
            f"platform {sc['platform_h']:.2f} m  ({sc['platform_h'] / 10:.3f} m/step at 10 steps)",
            flush=True,
        )

    def slower():
        i = SPEEDS.index(state["speed"]) if state["speed"] in SPEEDS else 3
        state["speed"] = SPEEDS[max(0, i - 1)]
        print(f"[teleop] speed {state['speed']:.1f} m/s", flush=True)

    def faster():
        i = SPEEDS.index(state["speed"]) if state["speed"] in SPEEDS else 3
        state["speed"] = SPEEDS[min(len(SPEEDS) - 1, i + 1)]
        print(f"[teleop] speed {state['speed']:.1f} m/s", flush=True)

    next_staircase()
    kb.add_callback("R", next_staircase)
    # Omniverse reports "-" and "=" as MINUS / EQUAL; M / P are letter aliases in case those names differ.
    for key in ("MINUS", "M"):
        kb.add_callback(key, slower)
    for key in ("EQUAL", "P"):
        kb.add_callback(key, faster)

    print("\n" + "=" * 78)
    print(" W/S forward-back   A/D yaw   Q/E strafe   -/= speed   R next staircase   L stop")
    print(" Click the Isaac Sim window first; the robot follows the keys and stops when released.")
    print("=" * 78 + "\n", flush=True)

    scale = torch.tensor(POLICY_SCALING, dtype=torch.float32, device=env.device)
    robot = env.scene["robot"]
    step = 0
    while simulation_app.is_running():
        raw = kb.advance().to(env.device).clone()
        raw[0] *= state["speed"]
        raw[1] *= 0.4
        raw[2] *= args_cli.omega
        ratio = torch.clamp(raw / scale, -0.999, 0.999)
        action = torch.zeros(env.num_envs, 3, device=env.device)
        action[0] = torch.atanh(ratio)
        env.step(action)
        step += 1
        if step % 10 == 0:
            z = float(robot.data.root_pos_w[0, 2])
            v = robot.data.root_lin_vel_b[0]
            print(
                f"  cmd vx={float(raw[0]):+.2f} wz={float(raw[2]):+.2f} | z={z:.2f} "
                f"vx={float(v[0]):+.2f} | staircase {state['idx'] + 1}/{len(stairs)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
    simulation_app.close()
