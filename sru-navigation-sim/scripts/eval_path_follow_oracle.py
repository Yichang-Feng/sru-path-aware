#!/usr/bin/env python3
"""Oracle path-following evaluation of the clean reference path (no navigation policy).

Question this answers: if a robot *strictly followed* the clean reference path the current reward
stack points at (the H_world local-detour route on world-path episodes, otherwise the nominal
dense path), would it collide in each terrain, and would it collect the reward terms?

No checkpoint is loaded for the navigation layer. A pure-pursuit controller computes a desired
body-frame velocity command (vx, 0, omega) from the privileged reference path and feeds it through
the normal `PerceptiveNavigationSE2Action` pipeline by inverting the action transforms
(tanh / policy_bias / policy_scaling / per-env low-pass alpha). The frozen rsl_sar locomotion
policy still walks the robot, so contact / terrain collisions are physical.

Run with the evaluation env switches (e.g. GO2W_ACTOR_LOCAL_ONLY=1 GO2W_WORLD_PATH=1
GO2W_BLOCKER_MODE=episode_prop GO2W_DETOUR_REWARD=1 GO2W_BLOCKER_PROB_START=END=1 ...); the script
fills in the defaults it needs unless the shell already sets them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import defaultdict

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Oracle path-following evaluation of the clean path.")
parser.add_argument("--task", type=str, default="Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0")
parser.add_argument("--episodes", type=int, default=200)
parser.add_argument("--num_envs", type=int, default=48)
parser.add_argument("--episode_length_s", type=float, default=90.0)
parser.add_argument("--terrain_seed", type=int, default=7)
parser.add_argument("--terrain_only", type=str, default=None)
parser.add_argument("--stair_step_min", type=float, default=None)
parser.add_argument("--stair_step_max", type=float, default=None)
parser.add_argument("--no_base_contact", action="store_true", default=False)
parser.add_argument(
    "--no_reset_joints",
    action="store_true",
    default=False,
    help=(
        "Do not reset joint positions/velocities and low-level/navigation action buffers at episode start. "
        "The Go2W task disables reset_robot_joints (stance is the spawn default only at env creation), so "
        "joints otherwise carry over from the previous episode / initial scene drop; default is a clean "
        "standing spawn (stance joints, zero velocity, zero action buffers)."
    ),
)
parser.add_argument("--max_steps", type=int, default=20000)
parser.add_argument("--seed", type=int, default=0, help="Seed for the alt-side choice RNG only.")
parser.add_argument(
    "--path_source",
    choices=("reference", "nominal"),
    default="reference",
    help="reference = world path when world_paths.active else nominal dense; nominal = always nominal.",
)
parser.add_argument("--speed", type=float, default=0.5)
parser.add_argument("--stair_speed", type=float, default=0.35)
parser.add_argument("--lookahead", type=float, default=0.6)
parser.add_argument("--turn_threshold", type=float, default=0.5)
parser.add_argument("--ang_gain", type=float, default=1.5)
parser.add_argument("--max_omega", type=float, default=0.8)
parser.add_argument("--brake_dist", type=float, default=0.8)
parser.add_argument("--stop_radius", type=float, default=0.25)
parser.add_argument("--alt_side_prob", type=float, default=0.5)
parser.add_argument("--slope_threshold", type=float, default=0.08)
parser.add_argument("--no_debug_vis", action="store_true", default=True)
parser.add_argument("--out", type=str, default=None)
parser.add_argument("--dump_json", type=str, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = False

# Defaults for the current training/eval contract; shell env vars win.
for _k, _v in {
    "GO2W_ACTOR_LOCAL_ONLY": "1",
    "GO2W_WORLD_PATH": "1",
    "GO2W_BLOCKER_MODE": "episode_prop",
    "GO2W_DETOUR_REWARD": "1",
    "GO2W_DETOUR_PROGRESS_WEIGHT": "0",
    "GO2W_BLOCKER_PROB_START": "1",
    "GO2W_BLOCKER_PROB_END": "1",
    "GO2W_BLOCKER_CURRICULUM_ITERS": "1",
    "GO2W_ASTAR_MODE": "grid_fallback",
    "GO2W_S1B_DISPLACEMENT_CAP": "0",
    "GO2W_GOAL_NOISE_RADIUS": "0",
}.items():
    os.environ.setdefault(_k, _v)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
import isaaclab_nav_task  # noqa: F401,E402

TILE_NAMES = ["maze", "non_maze", "stairs", "pits", "doors"]
MAX_POINTS = 512


def yaw_of_quat(quat_w: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_w.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def classify_tiles(env) -> list:
    """Same tile-label heuristic as eval_policy.classify_tiles."""
    terrain = env.unwrapped.scene.terrain
    heights = getattr(terrain, "_height_field_visual", None)
    if heights is None:
        return ["all"]
    platform_mask = getattr(terrain, "_height_field_platform_mask", None)
    door_points = getattr(terrain, "_height_field_door_points", None)
    labels = []
    for i, tile in enumerate(heights):
        if door_points is not None and float(door_points[i, 0, 0]) >= 0:
            labels.append("doors")
            continue
        if platform_mask is not None and float(platform_mask[i].float().mean()) >= 0.01:
            labels.append("stairs")
            continue
        h = tile.cpu().numpy()
        pit_frac = float((h < 0).mean())
        wall_frac = float((h > 10).mean())
        if pit_frac >= 0.01:
            labels.append("pits")
        elif wall_frac >= 0.12:
            labels.append("maze")
        else:
            labels.append("non_maze")
    return labels


def _no_termination(env):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


class OracleFollower:
    def __init__(self, env, args):
        self.env = env
        self.uw = env.unwrapped
        self.args = args
        self.device = self.uw.device
        self.num_envs = self.uw.num_envs
        self.cmd = self.uw.command_manager.get_term("robot_goal")
        self.robot = self.uw.scene["robot"]
        self.tm = self.uw.termination_manager
        self.rm = self.uw.reward_manager
        self.term_names = list(self.rm.active_terms)
        self.term_weights = {n: float(self.rm.get_term_cfg(n).weight) for n in self.term_names}
        self.action_term = self.uw.action_manager._terms["velocity_command"]
        self.tile_labels = classify_tiles(env)
        self.rng = np.random.RandomState(args.seed)
        self.records: list[dict] = []
        self.snapshot: dict[int, dict] = {}
        self.meta: dict[int, dict] = {}
        self.trace: dict[int, list] = {}

        # Reference route buffers (chosen reference: world route if active else nominal dense).
        self.ref_pts = torch.zeros((self.num_envs, MAX_POINTS, 3), dtype=torch.float32, device=self.device)
        self.ref_mask = torch.zeros((self.num_envs, MAX_POINTS), dtype=torch.bool, device=self.device)
        self.ref_cum = torch.zeros((self.num_envs, MAX_POINTS), dtype=torch.float32, device=self.device)
        self.ref_len = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ref_counts = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)

        # Per-episode accumulators (zeroed on reset/finalize).
        self.ep_rew_sums = torch.zeros((self.num_envs, len(self.term_names)), dtype=torch.float32, device=self.device)
        self.ep_steps = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self.ep_d_sum = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_d_max = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_min_goal = torch.full((self.num_envs,), float("inf"), dtype=torch.float32, device=self.device)
        self.ep_in_goal_steps = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_prog_steps = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_dev_steps = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_standstill_steps = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_last_d = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_last_frac = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_last_speed = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.ep_tracker_side_mismatch = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)

        self.contact_sensor = None
        try:
            self.contact_sensor = self.uw.scene.sensors["contact_forces"]
        except Exception:
            pass
        self._install_termination_hook()

        self.term_index = {n: i for i, n in enumerate(self.term_names)}
        self.prog_idx = self.term_index.get("progress_along_path")
        self.dev_idx = self.term_index.get("path_deviation_penalty")
        self.stand_idx = self.term_index.get("standstill_penalty")

    # ------------------------------------------------------------------ termination snapshot
    def _install_termination_hook(self):
        original_compute = self.tm.compute
        follower = self

        def compute_with_snapshot():
            dones = original_compute()
            try:
                follower._capture_snapshot(dones)
            except Exception as exc:
                print(f"[oracle] WARN termination snapshot failed: {exc}", flush=True)
            return dones

        self.tm.compute = compute_with_snapshot

    def _capture_snapshot(self, dones):
        ids = torch.where(dones)[0]
        if ids.numel() == 0:
            return
        env = self.uw
        robot = self.robot
        root_pos = robot.data.root_pos_w
        root_quat = robot.data.root_quat_w
        qw, qx, qy, qz = root_quat.unbind(-1)
        pitch = torch.asin(torch.clamp(2.0 * (qw * qy - qx * qz), -1.0, 1.0))
        roll = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        xy_err = torch.norm(self.cmd.goal_position_world[:, :2] - root_pos[:, :2], dim=1)
        speed = torch.norm(robot.data.root_state_w[:, 7:9], dim=1)
        lin_vel_b = robot.data.root_lin_vel_b
        ang_vel_b = robot.data.root_ang_vel_b
        nan = float("nan")
        block_dist = torch.full((env.num_envs,), nan, device=env.device)
        pm = getattr(self.cmd, "paths_manager", None)
        if pm is not None:
            try:
                block_dist = pm.get_block_distance()
            except Exception:
                pass
        body_names = []
        per_body = None
        hist = None
        if self.contact_sensor is not None:
            try:
                body_names = list(getattr(self.contact_sensor, "body_names", []) or [])
                hist = self.contact_sensor.data.net_forces_w_history
                norms = torch.norm(hist, dim=-1)
                per_body = norms.amax(dim=1)
            except Exception:
                hist = None
                per_body = None
        term_tensors = {name: self.tm.get_term(name) for name in self.tm.active_terms}
        for env_id in ids.tolist():
            terms = [name for name, tensor in term_tensors.items() if bool(tensor[env_id])]
            end_xy = root_pos[env_id, :2].detach().cpu().numpy()
            end_wall_clear = None
            end_blocker_clear = None
            try:
                pm_snap = getattr(self.cmd, "paths_manager", None)
                gp_snap = pm_snap.paths[int(env_id)] if pm_snap is not None else None
                prm_snap = getattr(gp_snap, "prm", None)
                clear_map = getattr(prm_snap, "_world_clearance_np", None)
                if clear_map is not None and clear_map.ndim == 2:
                    pt = torch.as_tensor(end_xy, dtype=torch.float32, device=self.device).unsqueeze(0)
                    pt_h = prm_snap.rescale_points_to_heightmap(
                        torch.cat([pt, torch.zeros((1, 1), device=self.device)], dim=1)
                    )[0].detach().cpu().numpy()
                    ix = int(np.clip(round(float(pt_h[0])), 0, clear_map.shape[0] - 1))
                    iy = int(np.clip(round(float(pt_h[1])), 0, clear_map.shape[1] - 1))
                    end_wall_clear = float(clear_map[ix, iy])
            except Exception:
                pass
            try:
                bsize = (
                    float(self.cmd._episode_blocker_size[env_id].item())
                    if hasattr(self.cmd, "_episode_blocker_size")
                    else 0.0
                )
                if bsize > 0.0 and pm is not None and bool(pm.blocker_valid[env_id]):
                    bx, by = pm.blocker_xy_world[env_id].detach().cpu().numpy()
                    dx = max(abs(float(end_xy[0]) - float(bx)) - 0.5 * bsize, 0.0)
                    dy = max(abs(float(end_xy[1]) - float(by)) - 0.5 * bsize, 0.0)
                    end_blocker_clear = float(math.hypot(dx, dy))
            except Exception:
                pass
            snap = {
                "terms": terms,
                "end_dist_goal_m": float(xy_err[env_id]),
                "end_speed_mps": float(speed[env_id]),
                "end_vx_body_mps": float(lin_vel_b[env_id, 0]),
                "end_wz_radps": float(ang_vel_b[env_id, 2]),
                "end_pitch_deg": float(pitch[env_id] * 180.0 / math.pi),
                "end_roll_deg": float(roll[env_id] * 180.0 / math.pi),
                "end_z_m": float(root_pos[env_id, 2]),
                "end_xy": [float(end_xy[0]), float(end_xy[1])],
                "end_wall_clearance_m": end_wall_clear,
                "end_blocker_clearance_m": end_blocker_clear,
                "end_dist_block_m": float(block_dist[env_id])
                if torch.isfinite(block_dist[env_id])
                else None,
            }
            if per_body is not None and per_body.shape[1] > 0:
                body_idx = int(per_body[env_id].argmax())
                snap["end_contact_body"] = (
                    body_names[body_idx] if body_idx < len(body_names) else str(body_idx)
                )
                snap["end_contact_force_n"] = float(per_body[env_id, body_idx])
                over = torch.where(per_body[env_id] > 1.0)[0].tolist()
                snap["end_contact_bodies_over_1n"] = [
                    (body_names[i] if i < len(body_names) else str(i)) for i in over
                ]
            self.snapshot[env_id] = snap

    # ------------------------------------------------------------------ route loading
    def _load_route(self, env_id: int, pts_np: np.ndarray, source: str, side: int):
        pts = torch.as_tensor(np.asarray(pts_np, dtype=np.float32), device=self.device)
        count = min(int(pts.shape[0]), MAX_POINTS)
        if count < 2:
            # Degenerate route; fall back to the sparse nominal path.
            pts = self.cmd.paths_manager.paths_w[env_id].to(self.device).float()
            count = min(int(pts.shape[0]), MAX_POINTS)
            source = "nominal_sparse_fallback"
        self.ref_pts[env_id].zero_()
        self.ref_mask[env_id] = False
        self.ref_cum[env_id] = 0.0
        self.ref_pts[env_id, :count] = pts[:count]
        self.ref_mask[env_id, :count] = True
        seg = torch.norm(self.ref_pts[env_id, 1:count] - self.ref_pts[env_id, : count - 1], dim=-1)
        cum = torch.zeros((count,), device=self.device)
        cum[1:] = torch.cumsum(seg, dim=0)
        self.ref_cum[env_id, :count] = cum
        if count < MAX_POINTS:
            self.ref_cum[env_id, count:] = cum[-1]
        self.ref_counts[env_id] = count
        self.ref_len[env_id] = cum[-1]
        return count, float(cum[-1].item()), source

    def clean_episode_start(self, env_ids):
        """Reset joints to the default stance and zero action buffers (clean standing spawn)."""
        if self.args.no_reset_joints or not env_ids:
            return
        ids = torch.as_tensor(list(env_ids), dtype=torch.long, device=self.device)
        default_pos = self.robot.data.default_joint_pos[ids].clone()
        zeros = torch.zeros_like(default_pos)
        self.robot.write_joint_state_to_sim(default_pos, zeros, env_ids=ids)
        self.robot.write_root_velocity_to_sim(torch.zeros((len(ids), 6), device=self.device), env_ids=ids)
        term = self.action_term
        term._prev_filtered_velocity_commands[ids] = 0.0
        term._raw_navigation_velocity_actions[ids] = 0.0
        term._processed_navigation_velocity_actions[ids] = 0.0
        term._low_level_position_actions[ids] = 0.0
        term._prev_low_level_position_actions[ids] = 0.0
        term._low_level_velocity_actions[ids] = 0.0
        term._prev_low_level_velocity_actions[ids] = 0.0

    def init_episode(self, env_id: int):
        cmd = self.cmd
        pm = cmd.paths_manager
        wpt = getattr(cmd, "world_paths", None)
        terrain = self.uw.scene.terrain
        level = int(terrain.terrain_levels[env_id].item())
        typ = int(terrain.terrain_types[env_id].item())
        num_cols = int(self.uw.cfg.scene.terrain.terrain_generator.num_cols)
        tile_id = level * num_cols + typ
        label = self.tile_labels[tile_id] if 0 <= tile_id < len(self.tile_labels) else "all"

        world_active = bool(wpt.active[env_id]) if wpt is not None else False
        blocker_size = 0.0
        if hasattr(cmd, "_episode_blocker_size"):
            blocker_size = float(cmd._episode_blocker_size[env_id].item())
        has_alt = bool(wpt.has_alt[env_id]) if (wpt is not None and world_active) else False
        if blocker_size > 0.0:
            path_kind = "blocker"
        elif world_active:
            path_kind = "case_b"
        else:
            path_kind = "nominal"

        side = 0
        if self.args.path_source == "nominal" or not world_active or wpt is None:
            pts_np = pm.paths_dense_w[env_id].detach().cpu().numpy().copy()
            if float(np.linalg.norm(pts_np[-1] - pts_np[0])) < 1e-6 and float(
                np.abs(pts_np).sum()
            ) < 1e-6:
                pts_np = pm.paths_w[env_id].detach().cpu().numpy().copy()
            source = "nominal_dense"
        else:
            if has_alt and self.rng.rand() < self.args.alt_side_prob:
                side = 1
                pts_np = wpt.alt_points_w[env_id][wpt.alt_mask[env_id]].detach().cpu().numpy()
                source = "world_alt"
            else:
                pts_np = wpt.points_w[env_id][wpt.mask[env_id]].detach().cpu().numpy()
                source = "world_main"
        count, ref_len, source = self._load_route(env_id, pts_np, source, side)

        # Nominal path length (15 smooth points) and route shape stats.
        paths_w = pm.paths_w[env_id].detach().cpu().numpy()
        nominal_len = float(np.linalg.norm(np.diff(paths_w, axis=0), axis=-1).sum())
        pts_used = self.ref_pts[env_id, :count].detach().cpu().numpy()
        dz = np.diff(pts_used[:, 2])
        seg_len = np.linalg.norm(np.diff(pts_used, axis=0), axis=-1)
        max_slope = float(np.max(np.abs(dz) / np.maximum(seg_len, 1e-6))) if len(seg_len) else 0.0
        dz_net = float(pts_used[-1, 2] - pts_used[0, 2])
        root_pos = self.robot.data.root_pos_w[env_id].detach().cpu().numpy()
        root_quat = self.robot.data.root_quat_w[env_id]
        yaw = float(yaw_of_quat(root_quat.unsqueeze(0))[0].item())
        # Heading error to the route tangent ~0.5 m ahead (or the first segment).
        look = pts_used[min(1, count - 1)]
        for _ in range(count):
            d = np.linalg.norm(pts_used - pts_used[0], axis=1)
            far = np.where(d >= 0.5)[0]
            if len(far):
                look = pts_used[far[0]]
                break
            break
        tangent = look[:2] - pts_used[0, :2]
        head_err0 = (
            float(abs((math.atan2(tangent[1], tangent[0]) - yaw + math.pi) % (2 * math.pi) - math.pi))
            if np.linalg.norm(tangent) > 1e-6
            else float("nan")
        )
        goal_xy = cmd.goal_position_world[env_id, :2].detach().cpu().numpy()
        spawn_xy = cmd.spawn_position_world[env_id, :2].detach().cpu().numpy()
        start_dist = float(np.linalg.norm(goal_xy - root_pos[:2]))

        # Path geometric clearance diagnostics (grid map, same contract as the planner).
        path_wall_clear_min = None
        path_wall_clear_p10 = None
        path_wall_clear_below_031_frac = None
        path_blocker_clear_min = None
        try:
            gp0 = pm.paths[int(env_id)]
            prm0 = getattr(gp0, "prm", None)
            clear_map = getattr(prm0, "_world_clearance_np", None)
            if clear_map is not None and clear_map.ndim == 2:
                pts_xy = torch.as_tensor(pts_used[:, :2], dtype=torch.float32, device=self.device)
                pts_h = prm0.rescale_points_to_heightmap(
                    torch.cat([pts_xy, torch.zeros((pts_xy.shape[0], 1), device=self.device)], dim=1)
                )[:, :2].detach().cpu().numpy()
                ix = np.clip(np.rint(pts_h[:, 0]).astype(int), 0, clear_map.shape[0] - 1)
                iy = np.clip(np.rint(pts_h[:, 1]).astype(int), 0, clear_map.shape[1] - 1)
                clears = clear_map[ix, iy].astype(np.float32)
                path_wall_clear_min = float(clears.min())
                path_wall_clear_p10 = float(np.percentile(clears, 10))
                path_wall_clear_below_031_frac = float((clears < 0.31 - 1e-3).mean())
        except Exception:
            pass
        try:
            if blocker_size > 0.0 and bool(pm.blocker_valid[env_id]):
                bx, by = pm.blocker_xy_world[env_id].detach().cpu().numpy()
                dx = np.maximum(np.abs(pts_used[:, 0] - bx) - 0.5 * blocker_size, 0.0)
                dy = np.maximum(np.abs(pts_used[:, 1] - by) - 0.5 * blocker_size, 0.0)
                path_blocker_clear_min = float(np.min(np.hypot(dx, dy)))
        except Exception:
            pass
        nominal_seg_invalid = None
        nominal_seg_invalid_frac = None
        a_star_failed = None
        a_star_grid_fallback = None
        case_b_teacher = None
        invalid_path_flag = None
        blocker_mask_segs = None
        push_segs = None
        path_category = None
        try:
            segp = pm.seg_passable[env_id]
            nominal_seg_invalid = int((~segp).sum().item())
            nominal_seg_invalid_frac = float((~segp).float().mean().item())
            a_star_failed = bool(pm.a_star_failed[env_id].item())
            a_star_grid_fallback = bool(pm.a_star_grid_fallback[env_id].item())
            blocker_mask_segs = int(pm.world_blocker_mask[env_id].sum().item())
            push_segs = int((pm.push_per_seg[env_id] > 0).sum().item())
            path_category = getattr(pm.paths[int(env_id)], "category", None)
            cbt = getattr(cmd, "_episode_case_b_teacher", None)
            if cbt is not None:
                case_b_teacher = bool(cbt[env_id].item())
            ihp = getattr(cmd, "_episode_has_invalid_path", None)
            if ihp is not None:
                invalid_path_flag = bool(ihp[env_id].item())
        except Exception:
            pass
        # Nominal dense-path clearance for comparison (always computed from paths_dense_w).
        nominal_wall_clear_min = None
        nominal_wall_clear_below_031_frac = None
        try:
            gp0 = pm.paths[int(env_id)]
            prm0 = getattr(gp0, "prm", None)
            clear_map = getattr(prm0, "_world_clearance_np", None)
            if clear_map is not None and clear_map.ndim == 2:
                nd = pm.paths_dense_w[env_id].detach().cpu().numpy()
                pts_xy = torch.as_tensor(nd[:, :2], dtype=torch.float32, device=self.device)
                pts_h = prm0.rescale_points_to_heightmap(
                    torch.cat([pts_xy, torch.zeros((pts_xy.shape[0], 1), device=self.device)], dim=1)
                )[:, :2].detach().cpu().numpy()
                ix = np.clip(np.rint(pts_h[:, 0]).astype(int), 0, clear_map.shape[0] - 1)
                iy = np.clip(np.rint(pts_h[:, 1]).astype(int), 0, clear_map.shape[1] - 1)
                clears = clear_map[ix, iy].astype(np.float32)
                nominal_wall_clear_min = float(clears.min())
                nominal_wall_clear_below_031_frac = float((clears < 0.31 - 1e-3).mean())
        except Exception:
            pass
        # If the nominal path has invalid segments but no world path was seeded, record why the
        # case-B local repair appears to have been rejected (None vs too many points).
        case_b_ret_len = None
        case_b_ret_over_512 = None
        diag_invalid_reasons = None
        diag_nonfree_cell_frac = None
        try:
            if (
                os.environ.get("ORACLE_DIAG_REPAIR", "0") == "1"
                and invalid_path_flag
                and not world_active
                and hasattr(cmd, "_episode_case_b_teacher")
            ):
                gp_d = pm.paths[int(env_id)]
                prm_d = getattr(gp_d, "prm", None)
                if prm_d is not None:
                    path_h_d = np.asarray(gp_d.path, dtype=np.float64)
                    ret = prm_d.local_world_reference_path(
                        path_h_d, extra_obstacle_mask=None, clearance_m=0.31, tube_radius_m=2.0
                    )
                    if ret is None:
                        case_b_ret_len = -1
                    else:
                        case_b_ret_len = int(len(ret))
                        case_b_ret_over_512 = bool(len(ret) > getattr(cmd.world_paths, "max_points", 512))
                    reasons = {"clearance": 0, "height": 0, "oob": 0, "free": 0}
                    for i in range(len(path_h_d) - 1):
                        p1, p2 = path_h_d[i], path_h_d[i + 1]
                        if not (prm_d.in_bounds(p1) and prm_d.in_bounds(p2)):
                            reasons["oob"] += 1
                            continue
                        if prm_d.world_segment_passable(p1, p2, 0.31):
                            continue
                        cc, rr = prm_d._segment_cells(p1, p2)
                        hs = prm_d._world_height_np[cc, rr]
                        if len(hs) > 1 and not np.all(np.abs(np.diff(hs)) <= prm_d.cfg.max_height_diff):
                            reasons["height"] += 1
                        elif float(prm_d._world_clearance_np[cc, rr].min()) < 0.31:
                            reasons["clearance"] += 1
                        elif not prm_d._world_free_np[cc, rr].all():
                            reasons["free"] += 1
                    diag_invalid_reasons = reasons
                    # fraction of dense path samples whose rounded cell is non-free
                    pts_d = pm.paths_dense_w[env_id, :, :2].detach().cpu().numpy()
                    ph = prm_d.rescale_points_to_heightmap(
                        torch.as_tensor(np.column_stack([pts_d, np.zeros(len(pts_d))]), dtype=torch.float32, device=self.device)
                    )[:, :2].detach().cpu().numpy()
                    ix = np.clip(np.rint(ph[:, 0]).astype(int), 0, prm_d._world_free_np.shape[0] - 1)
                    iy = np.clip(np.rint(ph[:, 1]).astype(int), 0, prm_d._world_free_np.shape[1] - 1)
                    diag_nonfree_cell_frac = float((~prm_d._world_free_np[ix, iy]).mean())
        except Exception:
            pass
        self.meta[env_id] = {
            "terrain": label,
            "path_kind": path_kind,
            "world_active": world_active,
            "has_alt": has_alt,
            "chosen_side": side,
            "source": source,
            "blocker_size": blocker_size,
            "ref_len": ref_len,
            "nominal_len": nominal_len,
            "n_points": int(count),
            "dz_net": dz_net,
            "max_slope": max_slope,
            "head_err0_deg": head_err0 * 180.0 / math.pi if math.isfinite(head_err0) else None,
            "start_dist_goal": start_dist,
            "goal_xy": [float(goal_xy[0]), float(goal_xy[1])],
            "spawn_xy": [float(spawn_xy[0]), float(spawn_xy[1])],
            "path_wall_clear_min": path_wall_clear_min,
            "path_wall_clear_p10": path_wall_clear_p10,
            "path_wall_clear_below_031_frac": path_wall_clear_below_031_frac,
            "path_blocker_clear_min": path_blocker_clear_min,
            "nominal_wall_clear_min": nominal_wall_clear_min,
            "nominal_wall_clear_below_031_frac": nominal_wall_clear_below_031_frac,
            "nominal_seg_invalid": nominal_seg_invalid,
            "nominal_seg_invalid_frac": nominal_seg_invalid_frac,
            "a_star_failed": a_star_failed,
            "a_star_grid_fallback": a_star_grid_fallback,
            "case_b_teacher": case_b_teacher,
            "invalid_path_flag": invalid_path_flag,
            "blocker_mask_segs": blocker_mask_segs,
            "push_segs": push_segs,
            "path_category": path_category,
            "case_b_ret_len": case_b_ret_len,
            "case_b_ret_over_512": case_b_ret_over_512,
            "diag_invalid_reasons": diag_invalid_reasons,
            "diag_nonfree_cell_frac": diag_nonfree_cell_frac,
            "world_blocker_mask_any": (
                bool(pm.world_blocker_mask[env_id].any().item())
                if hasattr(pm, "world_blocker_mask")
                else False
            ),
        }
        # Reset per-episode accumulators.
        self.ep_rew_sums[env_id] = 0.0
        self.ep_steps[env_id] = 0
        self.ep_d_sum[env_id] = 0.0
        self.ep_d_max[env_id] = 0.0
        self.ep_min_goal[env_id] = float("inf")
        self.ep_in_goal_steps[env_id] = 0.0
        self.ep_prog_steps[env_id] = 0.0
        self.ep_dev_steps[env_id] = 0.0
        self.ep_standstill_steps[env_id] = 0.0
        self.ep_last_d[env_id] = 0.0
        self.ep_last_frac[env_id] = 0.0
        self.ep_last_speed[env_id] = 0.0
        self.ep_tracker_side_mismatch[env_id] = 0.0
        self.trace[env_id] = []

    # ------------------------------------------------------------------ projection & control
    def _project_and_sample(self, robot_pos: torch.Tensor):
        pts = self.ref_pts[:, :, :2]
        a = pts[:, :-1]
        b = pts[:, 1:]
        seg = b - a
        lens = torch.norm(seg, dim=-1) + 1e-9
        valid = self.ref_mask[:, :-1] & self.ref_mask[:, 1:]
        robot = robot_pos[:, None, :2]
        t = (torch.sum((robot - a) * seg, dim=-1) / (lens**2)).clamp(0.0, 1.0)
        proj = a + t.unsqueeze(-1) * seg
        dist = torch.norm(robot - proj, dim=-1)
        dist = torch.where(valid, dist, torch.full_like(dist, float("inf")))
        best_d, best_i = torch.min(dist, dim=1)
        arange = torch.arange(self.num_envs, device=self.device)
        best_lens = lens[arange, best_i]
        best_t = t[arange, best_i]
        prev_cum = self.ref_cum[arange, best_i]
        s_now = prev_cum + best_t * best_lens
        z0 = self.ref_pts[arange, best_i, 2]
        z1 = self.ref_pts[arange, (best_i + 1).clamp(max=MAX_POINTS - 1), 2]
        slope = (z1 - z0).abs() / best_lens

        s_target = torch.minimum((s_now + self.args.lookahead).clamp(min=0.0), self.ref_len)
        idx = torch.searchsorted(self.ref_cum.contiguous(), s_target.unsqueeze(1), right=True)
        idx = torch.minimum(idx, (self.ref_counts - 1).unsqueeze(1)).clamp(min=1)
        i0 = idx - 1
        i1 = idx
        c0 = self.ref_cum.gather(1, i0)
        c1 = self.ref_cum.gather(1, i1)
        w = ((s_target.unsqueeze(1) - c0) / (c1 - c0 + 1e-9)).clamp(0.0, 1.0)
        p0 = self.ref_pts.gather(1, i0.unsqueeze(-1).expand(-1, -1, 3))
        p1 = self.ref_pts.gather(1, i1.unsqueeze(-1).expand(-1, -1, 3))
        look = (p0 + w.unsqueeze(-1) * (p1 - p0)).squeeze(1)
        return best_d, s_now, look, slope

    def compute_actions(self):
        robot_pos = self.robot.data.root_pos_w
        robot_quat = self.robot.data.root_quat_w
        yaw = yaw_of_quat(robot_quat)
        best_d, s_now, look, slope = self._project_and_sample(robot_pos)

        goal_xy = self.cmd.goal_position_world[:, :2]
        d_goal = torch.norm(goal_xy - robot_pos[:, :2], dim=1)
        dx = look[:, 0] - robot_pos[:, 0]
        dy = look[:, 1] - robot_pos[:, 1]
        look_dist = torch.norm(torch.stack([dx, dy], dim=1), dim=1)
        bearing = torch.where(look_dist > 1e-4, torch.atan2(dy, dx), yaw)
        heading_err = wrap_angle(bearing - yaw)

        # Tracking accumulators (state before this step's physics).
        arange = torch.arange(self.num_envs, device=self.device)
        self.ep_steps += 1
        if bool(((self.ep_steps % 5) == 0).any()):
            pos_cpu = robot_pos[:, :2].detach().cpu().tolist()
            for eid in torch.where((self.ep_steps % 5) == 0)[0].tolist():
                buf = self.trace.setdefault(eid, [])
                if len(buf) < 400:
                    buf.append([round(float(pos_cpu[eid][0]), 2), round(float(pos_cpu[eid][1]), 2)])
        self.ep_d_sum += best_d.clamp(max=10.0)
        self.ep_d_max = torch.maximum(self.ep_d_max, best_d.clamp(max=10.0))
        self.ep_min_goal = torch.minimum(self.ep_min_goal, d_goal)
        self.ep_last_d = best_d
        self.ep_last_frac = torch.where(
            self.ref_len > 1e-6, (s_now / self.ref_len.clamp(min=1e-6)).clamp(0.0, 1.5), torch.zeros_like(s_now)
        )
        speed_now = torch.norm(self.robot.data.root_state_w[:, 7:9], dim=1)
        self.ep_last_speed = speed_now
        self.ep_in_goal_steps += ((d_goal < 0.8) & (speed_now < 0.25)).float()

        # Tracker side consistency (world path episodes with alternative route).
        wpt = getattr(self.cmd, "world_paths", None)
        if wpt is not None and bool(wpt.active.any()):
            chosen = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            for active_id in range(self.num_envs):
                m = self.meta.get(active_id)
                if m is not None and m.get("chosen_side") == 1:
                    chosen[active_id] = 1
            self.ep_tracker_side_mismatch += (
                (wpt.active & (wpt.selected_side != chosen)).float()
            )

        args = self.args
        v_target = torch.where(
            slope > args.slope_threshold,
            torch.full_like(slope, args.stair_speed),
            torch.full_like(slope, args.speed),
        )
        brake = ((d_goal - args.stop_radius) / max(args.brake_dist, 1e-3)).clamp(0.0, 1.0)
        v_target = v_target * brake
        large_err = heading_err.abs() > args.turn_threshold
        omega = (args.ang_gain * heading_err).clamp(-args.max_omega, args.max_omega)
        vx = torch.where(large_err | (d_goal < args.stop_radius), torch.zeros_like(v_target), v_target * torch.cos(heading_err).clamp(0.0, 1.0))
        omega = torch.where(d_goal < args.stop_radius, torch.zeros_like(omega), omega)
        desired = torch.stack([vx, torch.zeros_like(vx), omega], dim=1)

        term = self.action_term
        if getattr(term, "_enable_low_pass_filter", False):
            alpha = term._per_env_per_dim_low_pass_alpha
            prev = term._prev_filtered_velocity_commands
            raw_cmd = (desired - alpha * prev) / (1.0 - alpha).clamp(min=0.2)
        else:
            raw_cmd = desired
        scale = term._policy_scaling
        bias = term._policy_bias
        vel_xyz = torch.norm(self.robot.data.root_lin_vel_b, dim=1, keepdim=True).clamp(max=2.0)
        z = raw_cmd / scale.clamp(min=1e-3) - vel_xyz * bias
        z = z.clamp(-0.98, 0.98)
        actions = 0.5 * torch.log((1.0 + z) / (1.0 - z))
        if os.environ.get("ORACLE_DEBUG", "0") == "1" and getattr(self, "_debug_steps", 0) < 3:
            for i in range(min(self.num_envs, 12)):
                print(f"[oracle-debug] step={getattr(self, '_debug_step_counter', 0)} env={i} "
                      f"act={[round(v,3) for v in actions[i].tolist()]} des={[round(v,3) for v in desired[i].tolist()]} "
                      f"alpha={[round(v,3) for v in alpha[i].tolist()] if getattr(term, '_enable_low_pass_filter', False) else None} "
                      f"prev={[round(v,3) for v in prev[i].tolist()] if getattr(term, '_enable_low_pass_filter', False) else None} "
                      f"scale={[round(v,3) for v in scale[i].tolist()]} "
                      f"pos={[round(v,3) for v in robot_pos[i].tolist()]} yaw={yaw[i].item():.2f} "
                      f"err={heading_err[i].item():.2f} goal={d_goal[i].item():.2f}", flush=True)
            self._debug_steps = getattr(self, "_debug_steps", 0) + 1
        self._debug_step_counter = getattr(self, "_debug_step_counter", 0) + 1
        return actions, best_d, s_now

    # ------------------------------------------------------------------ episode bookkeeping
    def accumulate_after_step(self):
        step_rew = (self.rm._step_reward * self.uw.step_dt).detach()
        self.ep_rew_sums += step_rew
        if self.prog_idx is not None:
            self.ep_prog_steps += (step_rew[:, self.prog_idx] > 1e-9).float()
        if self.dev_idx is not None:
            self.ep_dev_steps += (step_rew[:, self.dev_idx] < -1e-9).float()
        if self.stand_idx is not None:
            self.ep_standstill_steps += (step_rew[:, self.stand_idx] < -1e-9).float()
        return step_rew

    def finalize_episodes(self, done_ids):
        device = self.device
        for env_id in done_ids:
            env_id = int(env_id)
            m = self.meta.get(env_id)
            if m is None:
                continue
            snap = self.snapshot.pop(env_id, {})
            terms = snap.get("terms", [])
            if "early_termination" in terms:
                reason = "success"
                success = True
            elif "base_contact" in terms:
                reason = "base_contact"
                success = False
            elif "large_pitch_angle" in terms:
                reason = "large_pitch_angle"
                success = False
            elif "terrain_fall" in terms:
                reason = "terrain_fall"
                success = False
            elif "time_out" in terms:
                reason = "time_out"
                success = False
            else:
                reason = "unknown"
                success = False
            rew = {
                name: float(self.ep_rew_sums[env_id, i].item())
                for i, name in enumerate(self.term_names)
            }
            steps = int(self.ep_steps[env_id].item())
            d_sum = float(self.ep_d_sum[env_id].item())
            rec = {
                "env_id": env_id,
                **m,
                "success": success,
                "termination_reason": reason,
                "termination_terms": terms,
                "steps": steps,
                "n_progress_steps": int(self.ep_prog_steps[env_id].item()),
                "n_deviation_steps": int(self.ep_dev_steps[env_id].item()),
                "n_standstill_penalty_steps": int(self.ep_standstill_steps[env_id].item()),
                "mean_d_path": d_sum / max(steps, 1),
                "max_d_path": float(self.ep_d_max[env_id].item()),
                "last_d_path": float(self.ep_last_d[env_id].item()),
                "end_progress_frac": float(self.ep_last_frac[env_id].item()),
                "min_goal_dist": float(self.ep_min_goal[env_id].item()),
                "in_goal_slow_steps": int(self.ep_in_goal_steps[env_id].item()),
                "tracker_side_mismatch_steps": int(self.ep_tracker_side_mismatch[env_id].item()),
                "reward_total": float(sum(rew.values())),
                "rewards": rew,
                "trace_xy": list(self.trace.get(env_id, [])) if not success else [],
                **{k: v for k, v in snap.items() if k != "terms"},
            }
            self.records.append(rec)

    def reset_episode(self, env_id: int):
        self.init_episode(int(env_id))


def summarise(records: list[dict], term_names: list[str], progress_weight: float = 1.2) -> dict:
    def stats(rs):
        if not rs:
            return None
        n = len(rs)
        n_ok = sum(1 for r in rs if r["success"])
        reasons = defaultdict(int)
        for r in rs:
            reasons[r["termination_reason"]] += 1
        def mean(vals):
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            return float(statistics.mean(vals)) if vals else float("nan")
        def median(vals):
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            return float(statistics.median(vals)) if vals else float("nan")
        def p90(vals):
            vals = sorted(v for v in vals if v is not None and math.isfinite(v))
            if not vals:
                return float("nan")
            k = min(len(vals) - 1, int(round(0.9 * (len(vals) - 1))))
            return float(vals[k])
        rewards = {
            name: mean([r["rewards"].get(name, 0.0) for r in rs]) for name in term_names
        }
        rewards_median = {
            name: median([r["rewards"].get(name, 0.0) for r in rs]) for name in term_names
        }
        def mean_valid(vals):
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            return float(statistics.mean(vals)) if vals else float("nan")

        def median_valid(vals):
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            return float(statistics.median(vals)) if vals else float("nan")
        coll_blocker = 0
        coll_wall = 0
        for r in rs:
            if r["termination_reason"] != "base_contact":
                continue
            bc = r.get("end_blocker_clearance_m")
            wc = r.get("end_wall_clearance_m")
            if bc is not None and bc < 0.4:
                coll_blocker += 1
            elif wc is not None and wc < 0.4:
                coll_wall += 1
        return {
            "n": n,
            "success_rate": n_ok / n,
            "collision_rate": reasons["base_contact"] / n,
            "collision_blocker_rate": coll_blocker / n,
            "collision_wall_rate": coll_wall / n,
            "mean_path_wall_clear_min": mean_valid([r.get("path_wall_clear_min") for r in rs]),
            "median_path_wall_clear_min": median_valid([r.get("path_wall_clear_min") for r in rs]),
            "mean_path_wall_clear_below_031_frac": mean_valid(
                [r.get("path_wall_clear_below_031_frac") for r in rs]
            ),
            "mean_path_blocker_clear_min": mean_valid([r.get("path_blocker_clear_min") for r in rs]),
            "mean_nominal_wall_clear_min": mean_valid([r.get("nominal_wall_clear_min") for r in rs]),
            "mean_end_wall_clearance": mean_valid([r.get("end_wall_clearance_m") for r in rs]),
            "mean_end_blocker_clearance": mean_valid([r.get("end_blocker_clearance_m") for r in rs]),
            "frac_world_teacher": sum(1 for r in rs if r.get("world_active")) / n,
            "frac_case_b_teacher": sum(1 for r in rs if r.get("case_b_teacher")) / n,
            "frac_nominal_invalid": sum(1 for r in rs if (r.get("nominal_seg_invalid") or 0) > 0) / n,
            "fall_rate": reasons["terrain_fall"] / n,
            "flip_rate": reasons["large_pitch_angle"] / n,
            "timeout_rate": reasons["time_out"] / n,
            "unknown_rate": reasons["unknown"] / n,
            "reasons": dict(reasons),
            "mean_steps": mean([r["steps"] for r in rs]),
            "median_steps": median([r["steps"] for r in rs]),
            "mean_ref_len": mean([r["ref_len"] for r in rs]),
            "mean_nominal_len": mean([r["nominal_len"] for r in rs]),
            "mean_end_progress_frac": mean([r["end_progress_frac"] for r in rs]),
            "median_end_progress_frac": median([r["end_progress_frac"] for r in rs]),
            "mean_d_path": mean([r["mean_d_path"] for r in rs]),
            "median_d_path": median([r["mean_d_path"] for r in rs]),
            "p90_d_path": p90([r["mean_d_path"] for r in rs]),
            "max_d_path_p90": p90([r["max_d_path"] for r in rs]),
            "median_start_dist": median([r["start_dist_goal"] for r in rs]),
            "mean_blocker_size": mean([r["blocker_size"] for r in rs if r["blocker_size"] > 0]),
            "median_blocker_size": median([r["blocker_size"] for r in rs if r["blocker_size"] > 0]),
            "tracker_side_mismatch_frac": mean(
                [r["tracker_side_mismatch_steps"] / max(r["steps"], 1) for r in rs]
            ),
            "mean_reward_total": mean([r["reward_total"] for r in rs]),
            "rewards": rewards,
            "rewards_median": rewards_median,
            "progress_capture": mean(
                [
                    r["rewards"].get("progress_along_path", 0.0) / max(progress_weight * r["ref_len"], 1e-6)
                    for r in rs
                ]
            ),
        }

    out = {"all": stats(records)}
    for key in TILE_NAMES:
        sub = [r for r in records if r["terrain"] == key]
        if sub:
            out[key] = stats(sub)
    for kind in ("blocker", "case_b", "nominal"):
        sub = [r for r in records if r["path_kind"] == kind]
        if sub:
            out[f"kind:{kind}"] = stats(sub)
    for key in TILE_NAMES:
        for kind in ("blocker", "case_b", "nominal"):
            sub = [r for r in records if r["terrain"] == key and r["path_kind"] == kind]
            if sub:
                out[f"{key}:{kind}"] = stats(sub)
    out["weights"] = None  # filled by caller
    return out


def safe(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def main():
    spec = gym.spec(args_cli.task)
    env_cfg = spec.kwargs.get("env_cfg_entry_point")()

    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = args_cli.episode_length_s
    if env_cfg.scene.terrain.terrain_generator is not None:
        gen = env_cfg.scene.terrain.terrain_generator
        if args_cli.terrain_seed is not None:
            gen.seed = args_cli.terrain_seed
            np.random.seed(args_cli.terrain_seed)
            torch.manual_seed(args_cli.terrain_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args_cli.terrain_seed)
            print(f"[oracle] terrain seed pinned to {args_cli.terrain_seed}", flush=True)
        if args_cli.terrain_only:
            keep = args_cli.terrain_only
            if keep not in gen.sub_terrains:
                raise SystemExit(
                    f"--terrain_only={keep!r}: available sub-terrains are {sorted(gen.sub_terrains)}"
                )
            gen.sub_terrains = {keep: gen.sub_terrains[keep]}
            gen.sub_terrains[keep].proportion = 1.0
            print(f"[oracle] terrain restricted to {keep!r}", flush=True)
    if args_cli.stair_step_min is not None or args_cli.stair_step_max is not None:
        _stairs = env_cfg.scene.terrain.terrain_generator.sub_terrains.get("stairs")
        if _stairs is not None:
            if args_cli.stair_step_min is not None:
                _stairs.stair_step_height_min = args_cli.stair_step_min
            if args_cli.stair_step_max is not None:
                _stairs.stair_step_height_max = args_cli.stair_step_max
            print(
                f"[oracle] stairs step height override: [{_stairs.stair_step_height_min}, "
                f"{_stairs.stair_step_height_max}]",
                flush=True,
            )
    if args_cli.no_debug_vis:
        for term_cfg in env_cfg.commands.__dict__.values():
            if getattr(term_cfg, "debug_vis", False):
                term_cfg.debug_vis = False
    if args_cli.no_base_contact:
        _bc = getattr(env_cfg.terminations, "base_contact", None)
        if _bc is None:
            parser.error("--no_base_contact: this task has no base_contact term")
        _bc.func = _no_termination
        _bc.params = {}
        print("[oracle] base/hip/thigh contact termination disabled", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    uw = env.unwrapped
    follower = OracleFollower(env, args_cli)
    print(f"[oracle] reward terms: {follower.term_names}", flush=True)
    print(f"[oracle] weights: {follower.term_weights}", flush=True)
    print(f"[oracle] termination terms: {list(uw.termination_manager.active_terms)}", flush=True)
    if os.environ.get("ORACLE_DEBUG", "0") == "1":
        _rb = uw.scene["robot"]
        print(f"[oracle-debug-pre-reset] sim_time={getattr(uw.sim, 'current_time', None)} "
              f"env4_jpos={[round(v,3) for v in _rb.data.joint_pos[4].tolist()][:6]} "
              f"env4_jvel={[round(v,3) for v in _rb.data.joint_vel[4].tolist()][:6]} "
              f"env4_root={[round(v,3) for v in _rb.data.root_pos_w[4].tolist()]}", flush=True)
    obs, extras = env.reset()
    if os.environ.get("ORACLE_DEBUG", "0") == "1":
        _rb = uw.scene["robot"]
        print(f"[oracle-debug-post-reset] sim_time={getattr(uw.sim, 'current_time', None)} "
              f"env4_jpos={[round(v,3) for v in _rb.data.joint_pos[4].tolist()][:6]} "
              f"env4_jvel={[round(v,3) for v in _rb.data.joint_vel[4].tolist()][:6]} "
              f"env4_root={[round(v,3) for v in _rb.data.root_pos_w[4].tolist()]}", flush=True)
    # Initial episodes for every env.
    all_ids = torch.arange(uw.num_envs, device=uw.device)
    for env_id in all_ids.tolist():
        follower.init_episode(env_id)
    with torch.inference_mode():
        follower.clean_episode_start(all_ids.tolist())
    # Sanity: robot pose vs spawn after reset.
    if uw.num_envs > 0:
        rb = uw.scene["robot"].data.root_pos_w[0].detach().cpu().numpy()
        sp = follower.cmd.spawn_position_world[0].detach().cpu().numpy()
        print(f"[oracle] reset sanity env0: robot_xy={rb[:2].tolist()} spawn_xy={sp[:2].tolist()}", flush=True)
    if os.environ.get("ORACLE_DEBUG", "0") == "1":
        try:
            terrain = uw.scene.terrain
            hm = terrain._height_field_visual
            sm = getattr(terrain, "_height_field_stair_mask", None)
            om = getattr(terrain, "_height_field_obstacle_mask", None)
            for eid in range(min(uw.num_envs, 12)):
                lvl = int(terrain.terrain_levels[eid].item()); typ = int(terrain.terrain_types[eid].item())
                orig = terrain.terrain_origins[lvl, typ]
                sp = follower.cmd.spawn_position_world[eid]
                nc = int(uw.cfg.scene.terrain.terrain_generator.num_cols)
                tid = lvl * nc + typ
                h = hm[tid]
                ix = int(round((float(sp[0] - orig[0]) + 15.0) / 0.1))
                iy = int(round((float(sp[1] - orig[1]) + 15.0) / 0.1))
                if 0 <= ix < h.shape[0] and 0 <= iy < h.shape[1]:
                    patch = h[max(0, ix - 5):ix + 6, max(0, iy - 5):iy + 6]
                    patch_info = (float(patch.min()), float(patch.max()))
                else:
                    patch_info = None
                print(f"[oracle-debug-init] env={eid} tile={tid} label={follower.tile_labels[tid] if tid < len(follower.tile_labels) else '?'} "
                      f"level={lvl} type={typ} origin={[round(float(v),2) for v in orig[:3].tolist()]} "
                      f"spawn={[round(float(v),2) for v in sp.tolist()]} local_cell=({ix},{iy}) hpatch={patch_info} "
                      f"stair_any={bool(sm[tid].any().item()) if sm is not None else None} "
                      f"obs_any={bool(om[tid].any().item()) if om is not None else None}", flush=True)
                try:
                    import omni.physx
                    from carb import Float3
                    pq = omni.physx.get_physx_scene_query_interface()
                    hit = pq.raycast_closest(Float3(float(sp[0]), float(sp[1]), 5.0), Float3(0.0, 0.0, -1.0), 20.0)
                    print(f"[oracle-debug-ray] env={eid} hit={hit}", flush=True)
                except Exception as exc:
                    print(f"[oracle-debug-ray] env={eid} failed: {exc}", flush=True)
                if eid == 4:
                    if eid == 4:
                        print(f"[oracle-debug-joints] reset_robot_joints_cfg={follower.uw.cfg.events.reset_robot_joints}", flush=True)
                        print(f"[oracle-debug-joints] names={follower.robot.joint_names}", flush=True)
                        print(f"[oracle-debug-joints] default_pos={[round(v,3) for v in follower.robot.data.default_joint_pos[4].tolist()]}", flush=True)
                    jp = follower.robot.data.joint_pos[eid].tolist()
                    jv = follower.robot.data.joint_vel[eid].tolist()
                    print(f"[oracle-debug-joints] env4 joint_pos={[round(v,3) for v in jp]} joint_vel={[round(v,3) for v in jv]}", flush=True)
                    print(f"[oracle-debug-joints] env0 joint_pos={[round(v,3) for v in follower.robot.data.joint_pos[0].tolist()]} joint_vel={[round(v,3) for v in follower.robot.data.joint_vel[0].tolist()]}", flush=True)
        except Exception as exc:
            print(f"[oracle-debug-init] failed: {exc}", flush=True)


    steps = 0
    while simulation_app.is_running() and len(follower.records) < args_cli.episodes and steps < args_cli.max_steps:
        with torch.inference_mode():
            actions, best_d, s_now = follower.compute_actions()
            obs, reward, terminated, truncated, extras = env.step(actions)
        if os.environ.get("ORACLE_DEBUG", "0") == "1" and steps < 4:
            rp = uw.scene["robot"].data.root_pos_w[4].tolist() if uw.num_envs > 4 else None
            rq = uw.scene["robot"].data.root_quat_w[4].tolist() if uw.num_envs > 4 else None
            print(f"[oracle-debug-post] step={steps} env4 pos={[round(v,3) for v in rp]} quat={[round(v,3) for v in rq]} "
                  f"term={terminated[4].item() if uw.num_envs>4 else None} trunc={truncated[4].item() if uw.num_envs>4 else None}", flush=True)
        follower.accumulate_after_step()
        done = terminated | truncated
        if bool(done.any()):
            done_ids = torch.where(done)[0].tolist()
            follower.finalize_episodes(done_ids)
        # Envs that were reset during this step start a new episode now.
        reset_ids = torch.where(uw.episode_length_buf == 0)[0].tolist()
        if reset_ids:
            with torch.inference_mode():
                for env_id in reset_ids:
                    follower.reset_episode(env_id)
                follower.clean_episode_start(reset_ids)
        steps += 1
        if steps % 100 == 0:
            print(
                f"[oracle] step={steps} episodes={len(follower.records)} "
                f"active={int((uw.episode_length_buf > 0).sum().item())}",
                flush=True,
            )

    summary = summarise(
        follower.records,
        follower.term_names,
        progress_weight=abs(follower.term_weights.get("progress_along_path", 1.2)) or 1.2,
    )
    summary["weights"] = follower.term_weights
    summary["config"] = {k: getattr(args_cli, k) for k in vars(args_cli)}
    summary["env_config"] = {
        k: os.environ.get(k)
        for k in (
            "GO2W_ACTOR_LOCAL_ONLY",
            "GO2W_WORLD_PATH",
            "GO2W_BLOCKER_MODE",
            "GO2W_DETOUR_REWARD",
            "GO2W_DETOUR_PROGRESS_WEIGHT",
            "GO2W_BLOCKER_PROB_START",
            "GO2W_BLOCKER_PROB_END",
            "GO2W_BLOCKER_CURRICULUM_ITERS",
            "GO2W_ASTAR_MODE",
            "GO2W_S1B_DISPLACEMENT_CAP",
        )
    }
    print(json.dumps(summary, indent=2, default=safe))

    if args_cli.dump_json:
        with open(args_cli.dump_json, "w") as f:
            json.dump({"summary": summary, "records": follower.records}, f, indent=1, default=safe)
    if args_cli.out:
        lines = []
        lines.append("# Oracle path-following evaluation")
        lines.append("")
        lines.append(
            f"- task `{args_cli.task}`, episodes {len(follower.records)}, num_envs {args_cli.num_envs}, "
            f"terrain_seed {args_cli.terrain_seed}, terrain_only {args_cli.terrain_only}, "
            f"stair [{args_cli.stair_step_min}, {args_cli.stair_step_max}]"
        )
        lines.append(
            f"- controller: speed {args_cli.speed}, stair_speed {args_cli.stair_speed}, "
            f"lookahead {args_cli.lookahead}, ang_gain {args_cli.ang_gain}, max_omega {args_cli.max_omega}"
        )
        lines.append(f"- env_config: `{summary['env_config']}`")
        lines.append(f"- reward weights: `{follower.term_weights}`")
        lines.append("")
        lines.append(
            "| bucket | n | SR | coll(base) | fall | flip | timeout | mean steps | ref_len | "
            "end prog frac | d_path mean/p90 | mean reward | progress capture |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for key in ["all"] + [k for k in summary if k not in ("all", "weights", "config", "env_config")]:
            row = summary[key]
            if not isinstance(row, dict) or "n" not in row:
                continue
            lines.append(
                f"| {key} | {row['n']} | {row['success_rate']:.3f} | {row['collision_rate']:.3f} | "
                f"{row['fall_rate']:.3f} | {row['flip_rate']:.3f} | {row['timeout_rate']:.3f} | "
                f"{row['mean_steps']:.1f} | {row['mean_ref_len']:.1f} | {row['mean_end_progress_frac']:.3f} | "
                f"{row['mean_d_path']:.2f}/{row['p90_d_path']:.2f} | {row['mean_reward_total']:.2f} | "
                f"{row['progress_capture']:.3f} |"
            )
        lines.append("")
        lines.append("## Mean rewards per episode (all buckets)")
        lines.append("")
        lines.append("| term | weight | mean | median |")
        lines.append("|---|---:|---:|---:|")
        if summary.get("all") is not None:
            allr = summary["all"]["rewards"]
            allm = summary["all"]["rewards_median"]
            for name in follower.term_names:
                lines.append(
                    f"| {name} | {follower.term_weights[name]:g} | {allr[name]:.3f} | {allm[name]:.3f} |"
                )
        lines.append("")
        lines.append("## Mean rewards per episode by terrain")
        lines.append("")
        terrain_keys = [k for k in TILE_NAMES if k in summary]
        header = "| term | " + " | ".join(terrain_keys) + " |"
        lines.append(header)
        lines.append("|---|" + "---:|" * len(terrain_keys))
        for name in follower.term_names:
            vals = " | ".join(f"{summary[k]['rewards'][name]:.3f}" for k in terrain_keys)
            lines.append(f"| {name} | {vals} |")
        lines.append("")
        lines.append("## Mean rewards per episode by path kind")
        lines.append("")
        kind_keys = [f"kind:{k}" for k in ("blocker", "case_b", "nominal") if f"kind:{k}" in summary]
        lines.append("| term | " + " | ".join(kind_keys) + " |")
        lines.append("|---|" + "---:|" * len(kind_keys))
        for name in follower.term_names:
            vals = " | ".join(f"{summary[k]['rewards'][name]:.3f}" for k in kind_keys)
            lines.append(f"| {name} | {vals} |")
        lines.append("")
        with open(args_cli.out, "w") as f:
            f.write("\n".join(lines))
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
