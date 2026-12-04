#!/usr/bin/env python3
"""How does the Go2W low-level behave at the *end* of an episode - can it stop inside the goal circle?

The v1.6 success test is "inside 0.8 m AND body-frame speed < 0.25 m/s for 8 consecutive steps"
(`GOAL_RADIUS_M`, `GOAL_STOP_SPEED_MPS`, `GOAL_DWELL_TIME_S = 1.5`, counter reset on exit). The
v1.7 run (rl_sar low-level) stalls at 0.02 completions while the 2026-12-03 run (DreamWaQ) reached
0.21 at the same iteration, with identical falls and identical path progress. Two readings fit that
log signature and they need a rollout to separate:

  A. the robot never gets inside the circle, or
  B. it gets inside but cannot hold < 0.25 m/s long enough - either it coasts past (braking distance
     > the circle) or its speed keeps jittering above the threshold,

so this probe measures exactly the two quantities that separate them:

  * braking: from a steady speed, command 0 and record the distance travelled until the body speed
    first drops under 0.25 m/s, the longest consecutive run under 0.25 m/s, and the residual speed;
  * low-speed tracking: from rest, command 0.05 ... 0.4 m/s and record the *realised* steady-state
    speed. A deadband or a high gain here is why a policy would overshoot the stop gate.

Everything is open-loop on purpose: the constant command is the worst case the low-level can see, so
a failure here cannot be blamed on the navigation policy.

The low-pass command filter is bypassed (`alpha = 0`, the "release = stop" behaviour of
`scripts/teleop_stairs.py`). In training the filter eases the command toward 0 over ~0.5 s, which
only makes stopping slower - so this probe is the *most favourable* case for the stop gate.

Usage
    CONDA_ENV_DIR=~/miniforge3/envs/sru-pathaware ./isaaclab.sh -p \\
        scripts/probe_go2w_stop_and_lowspeed.py --low_level rlsar --headless
    ... --low_level dreamwaq --headless
"""

from __future__ import annotations

import argparse
import json
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Go2W low-level stop / low-speed probe.")
parser.add_argument("--task", type=str, default="Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0")
parser.add_argument(
    "--low_level",
    choices=("rlsar", "dreamwaq"),
    default="rlsar",
    help="rlsar = whatever the env cfg loads (Kp 20 contract); dreamwaq = the old checkpoint + Kp 50 contract.",
)
parser.add_argument("--terrain_seed", type=int, default=7)
parser.add_argument("--terrain_rows", type=int, default=2)
parser.add_argument("--terrain_cols", type=int, default=4)
parser.add_argument("--settle_steps", type=int, default=10, help="Zero-command steps before each trial.")
parser.add_argument("--spinup_steps", type=int, default=20, help="Steps at the target speed before braking.")
parser.add_argument("--brake_steps", type=int, default=25, help="Steps of zero command (5 s at 0.2 s).")
parser.add_argument("--speeds", type=float, nargs="+", default=[0.3, 0.5, 0.8, 1.0])
parser.add_argument("--low_speeds", type=float, nargs="+", default=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4])
parser.add_argument(
    "--out",
    type=str,
    default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs", "evals", "go2w_stop_and_lowspeed.json",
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

STOP_SPEED = 0.25  # GOAL_STOP_SPEED_MPS
GOAL_RADIUS = 0.8  # GOAL_RADIUS_M
DWELL_STEPS = 8  # GOAL_DWELL_TIME_S / step_dt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY_DIR = os.path.join(
    HERE, "sru-navigation-sim", "isaaclab_nav_task", "navigation", "assets", "data",
    "Policies", "locomotion", "go2w",
)


def make_env():
    spec = gym.spec(args_cli.task)
    cfg = spec.kwargs["env_cfg_entry_point"]()
    cfg.scene.num_envs = 1
    tg = cfg.scene.terrain.terrain_generator
    tg.num_rows, tg.num_cols = args_cli.terrain_rows, args_cli.terrain_cols
    tg.seed = args_cli.terrain_seed

    if args_cli.low_level == "dreamwaq":
        cfg.actions.velocity_command.low_level_policy_file = os.path.join(
            POLICY_DIR, "policy_go2w_dreamwaq_adapted.pt"
        )
        cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.40)
        cfg.scene.robot.init_state.joint_pos = {
            ".*hip_joint": 0.0,
            ".*thigh_joint": 0.67,
            ".*calf_joint": -1.3,
            ".*foot_joint": 0.0,
        }
        for name in ("legs", "legs_calf"):
            act = cfg.scene.robot.actuators.get(name)
            if act is not None:
                act.stiffness = 50.0
                act.damping = 1.0
        print("[stop-probe] DreamWaQ contract: Kp 50 / Kd 1.0, 0.67/-1.30 stance @ 0.40 m", flush=True)
    else:
        print("[stop-probe] rl_sar contract: as loaded from the env cfg (Kp 20 / Kd 0.5)", flush=True)

    # Nothing may end the episode underneath us, and the command must jump to 0 instantly.
    for name in ("time_out", "base_contact", "large_pitch_angle", "early_termination", "terrain_fall"):
        if getattr(cfg.terminations, name, None) is not None:
            setattr(cfg.terminations, name, None)
    cfg.events.randomize_low_pass_filter_alpha = None
    for term_cfg in cfg.commands.__dict__.values():
        if getattr(term_cfg, "debug_vis", False):
            term_cfg.debug_vis = False

    env = gym.make(args_cli.task, cfg=cfg).unwrapped
    env.action_manager.get_term("velocity_command")._per_env_per_dim_low_pass_alpha.zero_()
    scale = tuple(float(v) for v in env.cfg.actions.velocity_command.policy_scaling)
    print(f"[stop-probe] policy_scaling = {scale}", flush=True)
    return env, scale


def find_flat_spot(env):
    """A 4 m x 4 m all-flat patch, so braking is not contaminated by a wall or a step."""
    terrain = env.scene.terrain
    H = terrain._height_field_visual.cpu().numpy().astype(np.int32)
    tg = env.cfg.scene.terrain.terrain_generator
    h_scale = float(getattr(tg, "horizontal_scale", 0.1))
    size = np.asarray(getattr(tg, "size", (30.0, 30.0)), dtype=np.float64)
    origins = terrain.terrain_origins.cpu().numpy()
    ncols = tg.num_cols
    r = 20  # cells -> 2 m half-width

    best = None
    for tile in range(len(H)):
        flat = H[tile] < 10
        if not flat.any():
            continue
        nx, ny = flat.shape
        # Integral image: a square is all-flat iff its sum equals its area.
        ii = np.pad(flat.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        area = (2 * r + 1) ** 2
        for x in range(r, nx - r):
            for y in range(r, ny - r):
                s = ii[x + r + 1, y + r + 1] - ii[x - r, y + r + 1] - ii[x + r + 1, y - r] + ii[x - r, y - r]
                if s == area:
                    row, col = divmod(tile, ncols)
                    o = origins[row, col]
                    best = (
                        tile,
                        o[0] + x * h_scale - size[0] / 2.0,
                        o[1] + y * h_scale - size[1] / 2.0,
                        float(H[tile].max()) * float(getattr(tg, "vertical_scale", 0.005)),
                    )
                    break
            if best is not None:
                break
        if best is not None:
            break
    if best is None:
        raise SystemExit("No flat 4 m x 4 m patch found - try another --terrain_seed.")
    print(f"[stop-probe] flat spot on tile {best[0]} at ({best[1]:.1f}, {best[2]:.1f}), tile max height {best[3]:.2f} m", flush=True)
    return best[1], best[2]


def reset_robot(env, x, y, yaw=0.0, steps=10):
    q = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
    pose = torch.tensor([[x, y, 0.45, *q]], dtype=torch.float32, device=env.device)
    ids = torch.zeros(1, dtype=torch.long, device=env.device)
    robot = env.scene["robot"]
    robot.write_root_pose_to_sim(pose, ids)
    robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device), ids)
    zero = torch.zeros(env.num_envs, 3, device=env.device)
    for _ in range(steps):
        env.step(zero)


def action_for(v, scale):
    ratio = [max(-0.999, min(0.999, v[i] / scale[i])) for i in range(3)]
    return torch.tensor([math.atanh(r) for r in ratio], dtype=torch.float32)


def speed_of(env):
    return float(torch.norm(env.scene["robot"].data.root_lin_vel_b[0, :2]))


def braking_trial(env, scale, x, y, v):
    reset_robot(env, x, y, steps=args_cli.settle_steps)
    act_v = action_for((v, 0.0, 0.0), scale)
    for _ in range(args_cli.spinup_steps):
        env.step(act_v.repeat(env.num_envs, 1).to(env.device))
    v0 = speed_of(env)
    p0 = env.scene["robot"].data.root_pos_w[0, :2].clone()

    zero = torch.zeros(env.num_envs, 3, device=env.device)
    trace, disp, run, best_run = [], [], 0, 0
    first_below_step = None
    first_below_dist = None
    for i in range(args_cli.brake_steps):
        env.step(zero)
        s = speed_of(env)
        p = env.scene["robot"].data.root_pos_w[0, :2]
        trace.append(s)
        disp.append(float(torch.norm(p - p0)))
        if s < STOP_SPEED:
            run += 1
            best_run = max(best_run, run)
            if first_below_step is None:
                first_below_step, first_below_dist = i + 1, disp[-1]
        else:
            run = 0
    return {
        "commanded_speed": v,
        "speed_at_brake": round(v0, 3),
        "brake_dist_to_0p25_m": None if first_below_dist is None else round(first_below_dist, 3),
        "brake_dist_total_m": round(disp[-1], 3),
        "steps_to_first_below": first_below_step,
        "longest_run_below_0p25": best_run,
        "dwell_ok": best_run >= DWELL_STEPS,
        "final_speed": round(trace[-1], 3),
        "min_speed": round(min(trace), 3),
        "speed_trace": [round(s, 3) for s in trace],
    }


def lowspeed_trial(env, scale, x, y, v):
    reset_robot(env, x, y, steps=args_cli.settle_steps)
    act_v = action_for((v, 0.0, 0.0), scale)
    speeds = []
    for _ in range(25):
        env.step(act_v.repeat(env.num_envs, 1).to(env.device))
        speeds.append(speed_of(env))
    tail = np.array(speeds[-10:])
    return {
        "commanded_speed": v,
        "realised_mean": round(float(tail.mean()), 3),
        "realised_std": round(float(tail.std()), 3),
        "realised_max": round(float(tail.max()), 3),
        "gain": round(float(tail.mean() / max(v, 1e-6)), 2),
        "trace": [round(float(s), 3) for s in speeds],
    }


def main():
    env, scale = make_env()
    print("[stop-probe] building env ...", flush=True)
    env.reset()
    print("[stop-probe] env built", flush=True)
    x, y = find_flat_spot(env)

    result = {"low_level": args_cli.low_level, "policy_scaling": list(scale), "flat_spot": [x, y], "braking": [], "lowspeed": []}

    for v in args_cli.speeds:
        r = braking_trial(env, scale, x, y, v)
        result["braking"].append(r)
        print(
            f"[brake] cmd {v:.2f} m/s -> reach {r['speed_at_brake']:.2f} | "
            f"dist to <0.25: {r['brake_dist_to_0p25_m']} m | total roll-out {r['brake_dist_total_m']:.2f} m | "
            f"longest run <0.25: {r['longest_run_below_0p25']}/{DWELL_STEPS} steps | final {r['final_speed']:.3f}",
            flush=True,
        )

    for v in args_cli.low_speeds:
        r = lowspeed_trial(env, scale, x, y, v)
        result["lowspeed"].append(r)
        print(
            f"[low]  cmd {v:.2f} -> realised {r['realised_mean']:.3f} +- {r['realised_std']:.3f} "
            f"(max {r['realised_max']:.3f}, gain {r['gain']:.2f}x)",
            flush=True,
        )

    os.makedirs(os.path.dirname(args_cli.out), exist_ok=True)
    with open(args_cli.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[stop-probe] wrote {args_cli.out}", flush=True)
    # Isaac Sim's teardown spins for minutes headless; there is nothing left to do.
    os._exit(0)


if __name__ == "__main__":
    main()
