#!/usr/bin/env python3
"""Evaluate a navigation checkpoint episode-by-episode and report SR / SPL by terrain type.

Stage 0.5 of `docs/archive/2026-12-07/agent_doing.md`: the acceptance baseline. The training logs report a rolling
success rate produced by a *different* termination rule (latched "ever touched the goal"), so any
comparison against the old `Metrics/robot_goal/success_rate` is meaningless after the switch to
continuous dwell. This script measures the policy under the rules the environment is configured
with now, bucketed by terrain type, so before/after comparisons are apples to apples.

Usage:
    python scripts/eval_policy.py --task Isaac-Nav-MDPO-B2W-Play-v0 \
        --checkpoint <path/to/model_6000.pt> --episodes 200 --out docs/evals/phase0_baseline_60s_dwell.md \
        [--episode_length_s 90] [--policy_idx 1]

Outputs a markdown table plus a JSON blob with the raw per-episode records.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import defaultdict, deque

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Episode-level evaluation of a navigation policy.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--episodes", type=int, default=200)
parser.add_argument("--num_envs", type=int, default=20)
parser.add_argument("--episode_length_s", type=float, default=None)
parser.add_argument("--policy_idx", type=int, default=1, choices=(1, 2))
parser.add_argument(
    "--sample_actions",
    action="store_true",
    default=False,
    help=(
        "Sample actions from the learned Gaussian action distribution instead of using the "
        "deterministic mean (act_inference). Mirrors training rollouts (with the checkpoint's "
        "log_std and the log_std clamp restored for the loaded iteration), which is what reproduces "
        "training-side time_out episodes; keep off for deterministic SR comparisons."
    ),
)
parser.add_argument(
    "--sample_seed",
    type=int,
    default=None,
    help=(
        "Optional torch CPU/CUDA seed for --sample_actions / --path_dropout_prob / "
        "--actor_dropout_train reproducibility."
    ),
)
parser.add_argument(
    "--path_dropout_prob",
    type=float,
    default=0.0,
    help=(
        "Apply the training-time path dropout (`MDPO.path_dropout_prob`, 0.2 in this run) to the "
        "policy observation: per-episode Bernoulli mask zeroes the global path and replaces the "
        "local path with fixed forward anchors, resampled when an episode ends. 0 disables it."
    ),
)
parser.add_argument(
    "--actor_dropout_train",
    action="store_true",
    default=False,
    help=(
        "Keep the actor in train() mode so the feature dropout (p=0.2) is active as it is during "
        "training rollouts, and reset its consistent dropout masks every --dropout_reset_steps "
        "steps (training calls reset_dropout_masks once per rollout iteration, 16 steps)."
    ),
)
parser.add_argument("--dropout_reset_steps", type=int, default=16)
parser.add_argument(
    "--reset_hidden_on_done",
    action="store_true",
    default=False,
    help=(
        "Reset the SRU hidden states of finishing environments as training's "
        "`actor_critic.reset(dones, use_random_init=True)` does."
    ),
)
parser.add_argument("--max_steps", type=int, default=20000, help="Safety cap on total steps.")
parser.add_argument(
    "--terrain_rows",
    type=int,
    default=None,
    help="Terrain rows. Default: whatever the task's Play config carries (4), i.e. the same grid playback shows.",
)
parser.add_argument(
    "--terrain_cols",
    type=int,
    default=None,
    help="Terrain cols. Default: whatever the task's Play config carries (12), i.e. the same grid playback shows.",
)
parser.add_argument(
    "--terrain_seed",
    type=int,
    default=None,
    help=(
        "Pin the terrain generator seed. The Play config assigns sub-terrains to tiles randomly, so two "
        "runs of this script otherwise land on different mixes of maze/stairs/doors and their headline "
        "success rates are not comparable. Pin it whenever two runs are being compared."
    ),
)
parser.add_argument(
    "--terrain_only",
    type=str,
    default=None,
    help=(
        "Keep only this sub-terrain (e.g. 'stairs') and give it proportion 1.0. A 200-episode "
        "evaluation then yields ~200 episodes of that terrain instead of the 7-25 a mixed grid "
        "produces, which is what a per-terrain verdict needs. Unknown names are rejected with the "
        "list of available keys."
    ),
)
parser.add_argument(
    "--goal_dwell_steps",
    type=int,
    default=None,
    help=(
        "Override the consecutive in-radius-and-slow steps the success termination requires (the "
        "training value is `GOAL_DWELL_TIME_S / step_dt` = 8, i.e. 1.5 s). Evaluation only - the "
        "training path is untouched. Use it to measure a curriculum checkpoint at the FINAL bar: a "
        "policy trained with a lower requirement must still be judged at 8 so the number stays "
        "comparable to every earlier run."
    ),
)
parser.add_argument(
    "--no_dwell_termination",
    action="store_true",
    default=False,
    help=(
        "Disable the success termination so `max_dwell_run` is not truncated by it. This is the only "
        "readout of the dwell headroom: with the term active an episode ends the moment the streak "
        "reaches the required count, so the reported longest run saturates at that count no matter "
        "how long the robot could actually hold the goal. Success rates are meaningless in this mode."
    ),
)
parser.add_argument(
    "--no_base_contact",
    action="store_true",
    default=False,
    help=(
        "Disable the base/hip/thigh contact termination. Use it to separate 'the policy refuses to "
        "try' from 'the first wall brush ends the episode' on stairs and in narrow passages. Falls "
        "and timeouts still end episodes, so success remains meaningful."
    ),
)
parser.add_argument("--out", type=str, default=None, help="Markdown report path.")
parser.add_argument(
    "--no_debug_vis",
    action="store_true",
    default=True,
    help="Disable command debug markers (default on: they need Nucleus assets and add nothing to an offline eval).",
)
parser.add_argument(
    "--debug_vis", dest="no_debug_vis", action="store_false", help="Keep command debug markers enabled."
)
parser.add_argument(
    "--legacy_env",
    action="store_true",
    default=False,
    help=(
        "Restore the pre-redesign environment (60-dim global path only, legacy path pipeline, "
        "[0,0,0.5,0.5] category mix) so a checkpoint trained before the redesign can be evaluated. "
        "The termination rule is NOT reverted - measuring it under the current rule is the point."
    ),
)
parser.add_argument(
    "--v15_layout",
    action="store_true",
    default=False,
    help=(
        "Restore the v1.5 path layout (15 local points / 6 m, path_length=120, single-query image "
        "attention) so a pre-v1.6 checkpoint such as model_4000 can be evaluated on the current task."
    ),
)
parser.add_argument("--dump_json", type=str, default=None, help="Per-episode records (JSON) path.")
parser.add_argument(
    "--trace_out",
    type=str,
    default=None,
    help=(
        "Optional torch.save path. When set, records a ring buffer of the last `--trace_window` "
        "steps (policy observation, per-env SRU hidden state, and the attn_image_net / memory_a / "
        "attn_path_net / linear_dropout_actor outputs) for every environment that enters a sustained "
        "freeze, and saves those buffers. This is the real-state input for offline layer attribution; "
        "the default (unset) leaves the evaluation untouched."
    ),
)
parser.add_argument("--trace_window", type=int, default=40, help="Steps kept per environment in the trace ring.")
parser.add_argument(
    "--trace_freeze_run", type=int, default=12, help="Dump a ring buffer once the frozen run reaches this many steps."
)
parser.add_argument(
    "--query_lookahead",
    type=float,
    default=None,
    help=(
        "Zero-shot query substitution: use the path point this many metres ahead as the image "
        "cross-attention query (direction + log(dist+1)) instead of the final goal. Only the query "
        "is changed; the RNN still receives the original target. Default: off."
    ),
)
parser.add_argument(
    "--query_keep_distance",
    action="store_true",
    default=False,
    help=(
        "With --query_lookahead: only replace the query direction, keep the original goal "
        "log-distance. Separates 'attend to the next point' from 'the goal is close', which is the "
        "same distance feature the policy uses to brake near the goal."
    ),
)
parser.add_argument(
    "--ablate_depth",
    choices=("none", "shuffle", "zero"),
    default="none",
    help=(
        "Depth-channel ablation. 'shuffle' permutes the encoded depth features across environments "
        "(same marginal distribution, correlation with the scene destroyed); 'zero' blanks them. "
        "Both answer one question: does the policy's behaviour depend on the depth channel at all, "
        "or has it learned to read a blockage off the path's shape instead? The training distribution "
        "only ever blocks the route by pushing a waypoint into a wall, which is visible in the path "
        "observation, so a policy that ignores depth can still look competent there."
    ),
)
parser.add_argument(
    "--ablate_attn",
    choices=("none", "near_goal", "near_zero", "far_zero", "far_local", "no_far", "no_near"),
    default="none",
    help=(
        "v1.6 cross-attention query ablation. 'near_goal': every near token gets the goal query "
        "(near specialisation removed); 'near_zero'/'far_zero': zero those query inputs; "
        "'far_local': the far (goal) query is replaced by the nearest local path point; "
        "'no_far'/'no_near': zero that branch's output. Changes only the image-fusion module; the "
        "rest of the actor sees the same observation."
    ),
)
parser.add_argument(
    "--stair_step_min",
    type=float,
    default=None,
    help="Override the stairs sub-terrain step height range (m) before the terrain is generated.",
)
parser.add_argument("--stair_step_max", type=float, default=None)
parser.add_argument("--stair_num_steps", type=int, default=None)
parser.add_argument("--stair_cell_pixels", type=int, default=None)
parser.add_argument("--stair_side_walls", action="store_true", default=False)
parser.add_argument("--stair_width_m", type=float, default=None)
parser.add_argument(
    "--low_level",
    choices=("env", "go2w_dreamwaq", "go2w_rlsar"),
    default="env",
    help=(
        "Which Go2W locomotion controller to evaluate on. 'env' keeps whatever the task config loads "
        "(rl_sar since v1.7). 'go2w_dreamwaq' restores the pre-v1.7 contract - the DreamWaQ "
        "checkpoint at Kp 50 / Kd 1.0, 0.67/-1.30 stance, 0.40 m base - so a checkpoint can be "
        "re-measured with the low-level it was trained with. 'go2w_rlsar' forces the rl_sar "
        "checkpoint and its Kp 20 contract."
    ),
)
parser.add_argument(
    "--policy_scale_vx",
    type=float,
    default=None,
    help=(
        "Override the vx entry of `velocity_command.policy_scaling` (the action-to-command scale). Use "
        "it to keep a checkpoint's original action scale when swapping the low-level, so that only "
        "the low-level differs."
    ),
)
parser.add_argument(
    "--ablate_path",
    choices=("none", "zero"),
    default="none",
    help=(
        "Remove the path from the actor's observation the same way training-time path dropout does: "
        "global path zeroed, the local points replaced by the fixed forward anchors. Use it to ask "
        "how much the policy relies on the path (e.g. whether it drives into an obstacle because "
        "the planned path crosses it)."
    ),
)
parser.add_argument(
    "--blocker_depth_blind",
    action="store_true",
    default=False,
    help=(
        "Keep the legacy RayCasterCamera (only /World/ground) for episode_prop blockers instead of "
        "BlockerAwareRayCasterCameraCfg, i.e. make the blocker invisible to the actor depth. Use it "
        "to evaluate checkpoints trained before the blocker-depth-visibility fix (2026-12-15) under "
        "the same observation distribution they were trained with."
    ),
)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
import isaaclab_nav_task  # noqa: F401,E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

TILE_NAMES = ["maze", "non_maze", "stairs", "pits", "doors"]


def yaw_of_quat(quat_w: torch.Tensor) -> torch.Tensor:
    """Yaw (rad) from a (w, x, y, z) quaternion batch."""
    import math  # noqa: PLC0415

    w, x, y, z = quat_w.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    import math  # noqa: PLC0415

    return (a + math.pi) % (2.0 * math.pi) - math.pi


def load_checkpoint(runner: OnPolicyRunner, checkpoint_path: str):
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if runner.is_mdpo:
        runner.alg.actor_critic_1.load_state_dict(loaded["model_state_dict"], strict=True)
        runner.alg.actor_critic_2.load_state_dict(loaded["model_state_dict"], strict=True)
    else:
        runner.alg.actor_critic.load_state_dict(loaded["model_state_dict"], strict=True)
    runner.current_learning_iteration = loaded["iter"]


def classify_tiles(env) -> list:
    """Approximate sub-terrain label per tile, read off its height field.

    Isaac Lab assigns sub-terrains *randomly* per tile when `curriculum=False` and does not record
    which one a tile got, so `terrain_types` (the column index) says nothing about the terrain.
    Two labels are exact because the generator records them: the door tile stores its centreline
    nodes in `_height_field_door_points` (-1 when the tile has no door), and every stair structure
    marks its platform in `_height_field_platform_mask`. The v1.6 long stairs rise 1.5-2.5 m, so
    the old "1.0 m plateau" height test no longer identifies them (their wall tops overlap the
    heights of ordinary 1.5 m maze walls). Only tiles without either record fall back to the
    height-field heuristic: pits below ground, then 'maze'/'non_maze' by wall density.
    """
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


class EpisodeTracker:
    """Records one record per finished episode, without touching the environment's own bookkeeping."""

    def __init__(self, env):
        self.env = env
        self.unwrapped = env.unwrapped
        cmd = self.unwrapped.command_manager.get_term("robot_goal")
        self.cmd = cmd
        self.tile_labels = classify_tiles(env)
        n = self.unwrapped.num_envs
        self.records = []
        self._prev_len = torch.zeros(n, dtype=torch.long, device=self.unwrapped.device)
        self._min_dist = torch.full((n,), float("inf"), device=self.unwrapped.device)
        self._d_path_samples = [[] for _ in range(n)]
        self._path_len = torch.zeros(n, device=self.unwrapped.device)
        self._start_dist = torch.zeros(n, device=self.unwrapped.device)
        self._tile = ["all"] * n
        self._prev_steps_at_goal = torch.zeros(n, device=self.unwrapped.device)
        # The dwell these diagnostics count must be the dwell the environment actually enforces,
        # otherwise "in-goal steps" and the success rule disagree. Read it off the termination.
        dwell_params = self.unwrapped.cfg.terminations.early_termination.params
        self.dwell_radius = float(dwell_params.get("distance_threshold", 0.5))
        self.dwell_speed = float(dwell_params.get("speed_threshold", 0.0) or 0.0)
        # In-goal behaviour diagnostics (Q1 of the 2026-11-26 analysis): does the policy *leave* the
        # radius because it cannot brake (high speed, short runs) or because staying near the goal
        # pays better than completing (low speed, streaks that stop just short of the dwell)?
        self._in_goal_speeds = [[] for _ in range(n)]
        self._in_goal_steps = torch.zeros(n, device=self.unwrapped.device)
        self._run = torch.zeros(n, device=self.unwrapped.device)
        self._run_max = torch.zeros(n, device=self.unwrapped.device)
        # P0 diagnostics (D4-D8): heading offset at spawn, freeze / reverse time, path snapshot at
        # spawn (for invalid-segment bucketing and stair dz), paid metres, pitch on stairs.
        self._freeze_steps = torch.zeros(n, device=self.unwrapped.device)
        self._reverse_steps = torch.zeros(n, device=self.unwrapped.device)
        self._freeze_run = torch.zeros(n, device=self.unwrapped.device)
        self._d_path_at_freeze = torch.zeros(n, device=self.unwrapped.device)
        self._paid_m = torch.zeros(n, device=self.unwrapped.device)
        self._paid_m_valid = torch.zeros(n, device=self.unwrapped.device)
        self._paid_m_invalid = torch.zeros(n, device=self.unwrapped.device)
        self._blocked_steps = torch.zeros(n, device=self.unwrapped.device)
        self._invalid_nearest_steps = torch.zeros(n, device=self.unwrapped.device)
        self._valid_nearest_steps = torch.zeros(n, device=self.unwrapped.device)
        self._blocked_standstill_steps = torch.zeros(n, device=self.unwrapped.device)
        self._detour_distance = torch.zeros(n, device=self.unwrapped.device)
        self._dist_block_min = torch.full((n,), float("inf"), device=self.unwrapped.device)
        self._blocked_seen = torch.zeros(n, dtype=torch.bool, device=self.unwrapped.device)
        self._rejoined = torch.zeros(n, device=self.unwrapped.device)
        self._jump_steps = torch.zeros(n, device=self.unwrapped.device)
        self._jump_paid_m = torch.zeros(n, device=self.unwrapped.device)
        self._unpaid_disp_m = torch.zeros(n, device=self.unwrapped.device)
        self._pitch = [[] for _ in range(n)]
        self._head_err0 = torch.full((n,), float("nan"), device=self.unwrapped.device)
        self._path_pts = None
        self._seg_pass = None
        self._pinch = None
        self._push = None
        self._seg_gate = None
        # Detailed failure-cause diagnostics: snapshot the terminating step's state from inside
        # `termination_manager.compute()` (before `env.step` resets sensors/robot). See
        # `_capture_end_snapshot`.
        self._end_snapshot = {}
        self._term_names = list(self.unwrapped.termination_manager.active_terms)
        self._contact_sensor = None
        try:
            self._contact_sensor = self.unwrapped.scene.sensors["contact_forces"]
        except Exception:
            pass
        self._install_termination_hook()

    def _install_termination_hook(self):
        tm = self.unwrapped.termination_manager
        original_compute = tm.compute
        tracker = self

        def compute_with_snapshot():
            dones = original_compute()
            try:
                tracker._capture_end_snapshot(dones)
            except Exception as exc:  # diagnostics must never break the evaluation
                print(f"[eval] WARN termination snapshot failed: {exc}", flush=True)
            return dones

        tm.compute = compute_with_snapshot

    def _capture_end_snapshot(self, dones):
        """Snapshot per-env state on the step each env terminates, before reset zeroes sensors.

        This runs inside `env.step` right after terminations are computed and before `_reset_idx`,
        so robot pose, contact forces (`net_forces_w_history`), goal distance and blocker distance
        are still the terminating state. The resulting dict is attached to the episode record.
        """
        ids = torch.where(dones)[0]
        if ids.numel() == 0:
            return
        env = self.unwrapped
        robot = env.scene["robot"]
        cmd = self.cmd
        root_pos = robot.data.root_pos_w
        root_quat = robot.data.root_quat_w
        qw, qx, qy, qz = root_quat.unbind(-1)
        pitch = torch.asin(torch.clamp(2.0 * (qw * qy - qx * qz), -1.0, 1.0))
        roll = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        xy_err = torch.norm(cmd.goal_position_world[:, :2] - root_pos[:, :2], dim=1)
        speed = torch.norm(robot.data.root_state_w[:, 7:9], dim=1)
        lin_vel_b = robot.data.root_lin_vel_b
        ang_vel_b = robot.data.root_ang_vel_b
        nan = torch.full((env.num_envs,), float("nan"), device=env.device)
        dist_to_path = nan
        try:
            dist_to_path, _ = cmd.get_path_metrics()
        except Exception:
            pass
        pm = getattr(cmd, "paths_manager", None)
        block_dist = nan
        relax_now = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        blocker_xy = None
        blocker_valid = None
        if pm is not None:
            try:
                block_dist = pm.get_block_distance()
            except Exception:
                pass
            try:
                relax_now = pm.get_relax_at_nearest()
            except Exception:
                pass
            blocker_xy = getattr(pm, "blocker_xy_world", None)
            blocker_valid = getattr(pm, "blocker_valid", None)
        z_rel_origin = nan
        try:
            terrain = env.scene.terrain
            origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
            if isinstance(origins, torch.Tensor):
                z_rel_origin = root_pos[:, 2] - origins[:, 2]
            else:
                z_rel_origin = root_pos[:, 2] - torch.as_tensor(origins[:, 2], dtype=root_pos.dtype, device=root_pos.device)
        except Exception:
            pass
        body_names = []
        per_body = None
        hist = None
        if self._contact_sensor is not None:
            try:
                body_names = list(getattr(self._contact_sensor, "body_names", []) or [])
                hist = self._contact_sensor.data.net_forces_w_history
                norms = torch.norm(hist, dim=-1)  # [N, H, B]
                per_body = norms.amax(dim=1)  # [N, B]
            except Exception:
                hist = None
                per_body = None
        term_tensors = {name: env.termination_manager.get_term(name) for name in self._term_names}
        for env_id in ids.tolist():
            terms = [name for name, tensor in term_tensors.items() if bool(tensor[env_id])]
            snap = {
                "terms": terms,
                "end_dist_goal_m": float(xy_err[env_id]),
                "end_speed_mps": float(speed[env_id]),
                "end_vx_body_mps": float(lin_vel_b[env_id, 0]),
                "end_wz_radps": float(ang_vel_b[env_id, 2]),
                "end_pitch_deg": float(pitch[env_id] * 180.0 / math.pi),
                "end_roll_deg": float(roll[env_id] * 180.0 / math.pi),
                "end_z_m": float(root_pos[env_id, 2]),
                "end_z_rel_origin_m": (
                    float(z_rel_origin[env_id]) if torch.isfinite(z_rel_origin[env_id]) else None
                ),
                "end_dist_path_m": (
                    float(dist_to_path[env_id]) if torch.isfinite(dist_to_path[env_id]) else None
                ),
                "end_relax_at_nearest": bool(relax_now[env_id]),
                "end_dist_block_m": (
                    float(block_dist[env_id]) if torch.isfinite(block_dist[env_id]) else None
                ),
                "end_blocker_rel_xy_m": None,
            }
            if blocker_valid is not None and blocker_xy is not None and bool(blocker_valid[env_id]):
                bx, by = blocker_xy[env_id].tolist()
                snap["end_blocker_rel_xy_m"] = [
                    float(root_pos[env_id, 0] - bx),
                    float(root_pos[env_id, 1] - by),
                ]
            if per_body is not None and per_body.shape[1] > 0:
                body_idx = int(per_body[env_id].argmax())
                snap["end_contact_body"] = (
                    body_names[body_idx] if body_idx < len(body_names) else str(body_idx)
                )
                snap["end_contact_force_n"] = float(per_body[env_id, body_idx])
                if hist is not None:
                    arg_h = torch.norm(hist[env_id, :, body_idx], dim=-1).argmax()
                    vec = hist[env_id, arg_h, body_idx]
                    snap["end_contact_vec_world"] = [float(v) for v in vec.tolist()]
                over = torch.where(per_body[env_id] > 1.0)[0].tolist()
                snap["end_contact_bodies_over_1n"] = [
                    (body_names[i] if i < len(body_names) else str(i)) for i in over
                ]
            self._end_snapshot[env_id] = snap

    @property
    def done(self):
        return len(self.records) >= args_cli.episodes

    def observe(self):
        cmd = self.cmd
        device = self.unwrapped.device
        xy_err = torch.norm(cmd.goal_position_world[:, :2] - self.unwrapped.scene["robot"].data.root_pos_w[:, :2], dim=1)
        self._min_dist = torch.minimum(self._min_dist, xy_err)

        dist_to_path, path_progress = cmd.get_path_metrics()
        for i in range(self.unwrapped.num_envs):
            if len(self._d_path_samples[i]) < 4000:
                self._d_path_samples[i].append(float(dist_to_path[i]))

        robot = self.unwrapped.scene["robot"]
        # P0 D5/D6/D7/D8 accumulators (reset-steps excluded, see below).
        speed_w = torch.norm(robot.data.root_state_w[:, 7:9], dim=1)
        vx_b = robot.data.root_lin_vel_b[:, 0]
        wz = torch.abs(robot.data.root_ang_vel_b[:, 2])
        qw, qx, qy, qz = robot.data.root_quat_w.unbind(-1)
        pitch = torch.asin(torch.clamp(2.0 * (qw * qy - qx * qz), -1.0, 1.0))

        # In-goal speed / dwell-streak accumulation. Envs that just reset are excluded: for them the
        # state read here is already the new episode's spawn.
        fresh = self.unwrapped.episode_length_buf <= 1
        inside = (xy_err < self.dwell_radius) & ~fresh
        if self.dwell_speed > 0.0:
            # v1.4: a dwell step also requires the robot to be stopped, mirroring
            # `terminations.at_goal_navigation(speed_threshold=...)`.
            inside = inside & (speed_w < self.dwell_speed)
        speed_2d = speed_w
        self._in_goal_steps += inside.float()
        self._run = torch.where(inside, self._run + 1.0, torch.zeros_like(self._run))
        self._run_max = torch.maximum(self._run_max, self._run)
        for i in torch.where(inside)[0].tolist():
            self._in_goal_speeds[i].append(float(speed_2d[i]))

        live = ~fresh
        frozen = (speed_w < 0.1) & (wz < 0.15) & live
        self._freeze_steps += frozen.float()
        self._reverse_steps += ((vx_b < -0.1) & live).float()
        self._freeze_run = torch.where(frozen, self._freeze_run + 1.0, torch.zeros_like(self._freeze_run))
        # d_path at the onset of the first sustained freeze (D6): was the payment gate already shut?
        onset = (self._freeze_run == 3.0) & (self._d_path_at_freeze == 0.0)
        self._d_path_at_freeze = torch.where(onset, dist_to_path, self._d_path_at_freeze)
        self._paid_m += torch.where(live, path_progress.clamp(min=0.0), torch.zeros_like(path_progress))
        pm = cmd.paths_manager
        paid_valid, paid_invalid = pm.get_last_paid_breakdown()
        jump_over_invalid, jump_paid, unpaid_disp = pm.get_last_settlement_diagnostics()
        self._jump_steps += (jump_over_invalid & live).float()
        self._jump_paid_m += torch.where(live, torch.clamp(jump_paid, min=0.0), torch.zeros_like(jump_paid))
        self._unpaid_disp_m = torch.maximum(
            self._unpaid_disp_m, torch.where(live, unpaid_disp, torch.zeros_like(unpaid_disp))
        )
        nearest_passable = pm.get_nearest_passable()
        blocked_now = pm.get_relax_at_nearest() & live
        self._paid_m_valid += torch.where(
            live, torch.clamp(paid_valid, min=0.0), torch.zeros_like(paid_valid)
        )
        self._paid_m_invalid += torch.where(
            live, torch.clamp(paid_invalid, min=0.0), torch.zeros_like(paid_invalid)
        )
        self._blocked_steps += blocked_now.float()
        self._invalid_nearest_steps += ((~nearest_passable) & live).float()
        self._valid_nearest_steps += (nearest_passable & live).float()
        self._blocked_standstill_steps += (blocked_now & cmd.standstill_active.gt(0.0)).float()
        self._detour_distance = torch.maximum(
            self._detour_distance,
            torch.where(blocked_now, dist_to_path, torch.zeros_like(dist_to_path)),
        )
        self._dist_block_min = torch.minimum(self._dist_block_min, pm.get_block_distance())
        self._rejoined = torch.maximum(
            self._rejoined,
            (self._blocked_seen & live & ~blocked_now).float(),
        )
        self._blocked_seen = blocked_now.clone()
        for i in torch.where(live & (torch.abs(pitch) > 0.0))[0].tolist():
            if len(self._pitch[i]) < 4000:
                self._pitch[i].append(float(pitch[i]))

        types = self.unwrapped.scene.terrain.terrain_types
        levels = self.unwrapped.scene.terrain.terrain_levels
        num_cols = self.unwrapped.cfg.scene.terrain.terrain_generator.num_cols
        tile_ids = (levels * num_cols + types).tolist()
        new_episode = self.unwrapped.episode_length_buf < self._prev_len
        if new_episode.any():
            # Records use the state captured *before* this step's reset, which `observe` sees because
            # it is called at the end of every step (see the call site).
            for env_id in torch.where(new_episode)[0].tolist():
                self._record(env_id, device)
                self._reset_env_state(env_id, device)

        # refresh per-episode baselines for envs starting a new episode
        started = self.unwrapped.episode_length_buf <= 1
        if started.any():
            ids = torch.where(started)[0]
            self._min_dist[ids] = xy_err[ids]
            self._start_dist[ids] = torch.norm(
                cmd.goal_position_world[ids, :2] - self.unwrapped.scene["robot"].data.root_pos_w[ids, :2], dim=1
            )
            # Planned path length (sum of the resampled waypoint segments). Reported next to the
            # straight-line distance to show how much the planned route detours; the SPL denominator
            # is the distance actually travelled (see `_prev_traveled`).
            paths_w = cmd.paths_manager.paths_w
            self._path_len[ids] = torch.norm(paths_w[ids, 1:] - paths_w[ids, :-1], dim=-1).sum(dim=1)
            # P0 snapshots: the planned path + its segment masks (offline D3 bucketing / D3b stair
            # dz), and the heading offset between the robot and the path's first tangent (D4).
            n_pts = paths_w.shape[1]
            if self._path_pts is None or self._path_pts.shape[1] != n_pts:
                nx = self.unwrapped.num_envs
                self._path_pts = torch.zeros(nx, n_pts, 3, device=device)
                self._seg_pass = torch.zeros(nx, n_pts - 1, dtype=torch.bool, device=device)
                self._pinch = torch.zeros(nx, n_pts - 1, dtype=torch.bool, device=device)
                self._push = torch.zeros(nx, n_pts - 1, dtype=torch.bool, device=device)
                self._seg_gate = torch.zeros(nx, n_pts - 1, device=device)
            pm = cmd.paths_manager
            self._path_pts[ids] = paths_w[ids]
            self._seg_pass[ids] = pm.seg_passable[ids]
            self._pinch[ids] = pm.pinch_mask[ids]
            self._push[ids] = pm.world_blocker_mask[ids]
            self._seg_gate[ids] = pm.seg_gate[ids]
            tangent = paths_w[ids, 1, :2] - paths_w[ids, 0, :2]
            self._head_err0[ids] = wrap_angle(
                torch.atan2(tangent[:, 1], tangent[:, 0]) - yaw_of_quat(robot.data.root_quat_w[ids])
            ).abs()
            for env_id in ids.tolist():
                tile = tile_ids[env_id]
                self._tile[env_id] = self.tile_labels[tile] if 0 <= tile < len(self.tile_labels) else "all"
            self._prev_steps_at_goal[ids] = 0.0

        self._prev_steps_at_goal = cmd.steps_at_goal.clone()
        # Distance actually driven during the episode - the SPL denominator. Captured here (and not
        # read at record time) because the command resets it inside the same `env.step` that ends the
        # episode.
        self._prev_traveled = cmd.total_distance_traveled.clone()
        self._prev_len = self.unwrapped.episode_length_buf.clone()

    def _record(self, env_id: int, device):
        samples = self._d_path_samples[env_id]
        steps = int(self._prev_len[env_id])
        # `_prev_len` holds the last value of `episode_length_buf` before the reset, i.e. the last step
        # index: a full-horizon episode records `max_episode_length - 1`, not `max_episode_length`.
        # Comparing against the maximum therefore marks *every* timeout as "ended early", which silently
        # turned this metric into the legacy latched rule (verified: sr == sr_old_rule on model_3999).
        full_horizon = int(self.unwrapped.max_episode_length) - 1
        ended_early = steps < full_horizon
        # Completion is only observable indirectly: the step that trips `at_goal_navigation` resets the
        # env inside the same `env.step`, so `steps_at_goal`/`goal_dwell_completed` are already zeroed
        # here, and the in-goal accumulation below skips it. An episode that ends early after
        # `required - 1` consecutive in-goal steps therefore did complete the dwell (the missing step is
        # the completing one).
        required = int(self.cmd.required_steps_at_goal)
        completed_dwell = ended_early and int(self._run_max[env_id]) >= required - 1
        success = completed_dwell
        blocked_steps = int(self._blocked_steps[env_id])
        total_paid = float(self._paid_m_valid[env_id] + self._paid_m_invalid[env_id])
        snap = self._end_snapshot.pop(env_id, {})
        terms = snap.get("terms", [])
        drop_mask = getattr(self, "path_drop_mask", None)
        path_dropped = bool(drop_mask[env_id]) if drop_mask is not None else False
        if success:
            termination_reason = "success"
        elif not ended_early:
            termination_reason = "time_out"
        elif "base_contact" in terms:
            termination_reason = "base_contact"
        elif "large_pitch_angle" in terms:
            termination_reason = "large_pitch_angle"
        elif "terrain_fall" in terms:
            termination_reason = "terrain_fall"
        elif "early_termination" in terms:
            termination_reason = "early_termination"
        else:
            termination_reason = "unknown"
        self.records.append(
            {
                "success": bool(success),
                "completed_dwell": bool(completed_dwell),
                "ended_early": bool(ended_early),
                "tile": self._tile[env_id],
                "start_dist": float(self._start_dist[env_id]),
                "path_len": float(self._path_len[env_id]),
                "traveled": float(self._prev_traveled[env_id]),
                "min_dist": float(self._min_dist[env_id]),
                # The radius/speed pair the dwell actually enforces in this run. Recorded so the
                # summary can bucket "reached the goal" with the same rule the success flag uses -
                # with the v1.4 0.8 m dwell and a hard-coded 0.5 m "reached", the conversion column
                # exceeds 1 and reads as nonsense.
                "dwell_radius": float(self.dwell_radius),
                "dwell_speed": float(self.dwell_speed),
                "d_path_median": float(np.median(samples)) if samples else float("nan"),
                "d_path_p90": float(np.percentile(samples, 90)) if samples else float("nan"),
                "steps": steps,
                "in_goal_steps": int(self._in_goal_steps[env_id]),
                "in_goal_speed_p50": float(np.median(self._in_goal_speeds[env_id]))
                if self._in_goal_speeds[env_id]
                else float("nan"),
                "max_dwell_run": int(self._run_max[env_id]),
                "freeze_frac": float(self._freeze_steps[env_id]) / max(steps, 1),
                "reverse_frac": float(self._reverse_steps[env_id]) / max(steps, 1),
                "d_path_at_freeze": float(self._d_path_at_freeze[env_id]) if self._d_path_at_freeze[env_id] > 0 else None,
                "paid_m": float(self._paid_m[env_id]),
                "paid_m_valid": float(self._paid_m_valid[env_id]),
                "paid_m_invalid": float(self._paid_m_invalid[env_id]),
                "invalid_nearest_steps": int(self._invalid_nearest_steps[env_id]),
                "valid_nearest_steps": int(self._valid_nearest_steps[env_id]),
                "paid_m_invalid_per_step": (
                    float(self._paid_m_invalid[env_id]) / max(int(self._invalid_nearest_steps[env_id]), 1)
                ),
                "paid_m_valid_per_step": (
                    float(self._paid_m_valid[env_id]) / max(int(self._valid_nearest_steps[env_id]), 1)
                ),
                "invalid_payment_share": (
                    float(self._paid_m_invalid[env_id]) / total_paid if total_paid > 0.0 else 0.0
                ),
                "blocked_steps": blocked_steps,
                "blocked_step_frac": float(self._blocked_steps[env_id]) / max(steps, 1),
                "blocked_standstill_frac": (
                    float(self._blocked_standstill_steps[env_id]) / blocked_steps
                    if blocked_steps > 0
                    else 0.0
                ),
                "detour_distance": float(self._detour_distance[env_id]),
                "dist_block_min": (
                    float(self._dist_block_min[env_id])
                    if torch.isfinite(self._dist_block_min[env_id])
                    else None
                ),
                "rejoined": bool(self._rejoined[env_id] > 0.0),
                "jump_steps": int(self._jump_steps[env_id]),
                "jump_over_invalid_frac": float(self._jump_steps[env_id]) / max(steps, 1),
                "jump_paid_m": float(self._jump_paid_m[env_id]),
                "unpaid_disp_m": float(self._unpaid_disp_m[env_id]),
                "pitch_p95_deg": float(np.percentile(self._pitch[env_id], 95) * 180.0 / np.pi)
                if self._pitch[env_id]
                else float("nan"),
                "head_err0_deg": float(self._head_err0[env_id]) * 180.0 / 3.141592653589793
                if self._head_err0[env_id] == self._head_err0[env_id]
                else float("nan"),
                **self._path_diagnostics(env_id),
                "termination_terms": terms,
                "termination_reason": termination_reason,
                "path_dropped": path_dropped,
                "end_dist_goal_m": snap.get("end_dist_goal_m"),
                "end_speed_mps": snap.get("end_speed_mps"),
                "end_vx_body_mps": snap.get("end_vx_body_mps"),
                "end_wz_radps": snap.get("end_wz_radps"),
                "end_pitch_deg": snap.get("end_pitch_deg"),
                "end_roll_deg": snap.get("end_roll_deg"),
                "end_z_m": snap.get("end_z_m"),
                "end_z_rel_origin_m": snap.get("end_z_rel_origin_m"),
                "end_dist_path_m": snap.get("end_dist_path_m"),
                "end_relax_at_nearest": snap.get("end_relax_at_nearest"),
                "end_dist_block_m": snap.get("end_dist_block_m"),
                "end_blocker_rel_xy_m": snap.get("end_blocker_rel_xy_m"),
                "end_contact_body": snap.get("end_contact_body"),
                "end_contact_force_n": snap.get("end_contact_force_n"),
                "end_contact_vec_world": snap.get("end_contact_vec_world"),
                "end_contact_bodies_over_1n": snap.get("end_contact_bodies_over_1n", []),
            }
        )
        self._d_path_samples[env_id] = []
        self._in_goal_speeds[env_id] = []
        self._in_goal_steps[env_id] = 0.0
        self._run[env_id] = 0.0
        self._run_max[env_id] = 0.0

    def _path_diagnostics(self, env_id: int) -> dict:
        """Per-episode path-quality stats from the spawn-time snapshot (P0 D3 / D3b).

        `n_invalid_corner` counts invalid segments that touch a vertex turning more than 45 degrees,
        `n_invalid_straight` the rest. `dir_z_max` / `dz_max_m` describe the steepest segment, which
        is what a staircase looks like in the path - if it approaches 1.0 the path really does point
        up like a wall there.
        """
        if self._path_pts is None:
            return {}
        pts = self._path_pts[env_id].cpu().numpy()
        ok = self._seg_pass[env_id].cpu().numpy()
        pinch = self._pinch[env_id].cpu().numpy()
        push = self._push[env_id].cpu().numpy()
        gate = self._seg_gate[env_id].cpu().numpy()
        seg = pts[1:] - pts[:-1]
        seg_len = np.linalg.norm(seg, axis=1)
        dz = np.abs(seg[:, 2])
        # Vertex i (1..n-2) turns: angle between segment i-1 and segment i.
        corner = np.zeros(len(seg), dtype=bool)
        for i in range(1, len(seg)):
            a = seg[i - 1, :2] / max(seg_len[i - 1], 1e-6)
            b = seg[i, :2] / max(seg_len[i], 1e-6)
            if np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)) > np.pi / 4:
                corner[i - 1] = True
                corner[i] = True
        invalid = ~ok
        steep = int(np.argmax(dz))
        # How far below the threshold the invalid segments really are: re-ask `segment_passable`
        # with progressively smaller body radii. An invalid segment that passes at 0.25 m is a
        # discretisation-level false alarm; one that fails even at 0.0 is blocked or leaves the map.
        n_height = 0
        clearance_min = float("nan")
        try:
            gp = self.cmd.paths_manager.paths[env_id]
            prm = gp.prm
            tile_pts = np.array(gp.path, dtype=np.float64)
            clears = []
            for i in np.where(invalid)[0]:
                best = None
                for thr in (0.31, 0.28, 0.25, 0.20, 0.15, 0.10, 0.05, 0.0):
                    if prm.segment_passable(tile_pts[i], tile_pts[i + 1], thr):
                        best = thr
                        break
                if best is None:
                    n_height += 1
                else:
                    clears.append(best)
            clearance_min = float(min(clears)) if clears else float("nan")
        except Exception:  # diagnostics must never break the evaluation
            pass
        return {
            "invalid_frac": float(invalid.mean()),
            "pinch_frac": float(pinch.mean()),
            "path_through_blocker_frac": float(push.mean()),
            "n_invalid": int(invalid.sum()),
            "n_invalid_corner": int((invalid & corner).sum()),
            "n_invalid_straight": int((invalid & ~corner).sum()),
            "n_invalid_height": n_height,
            "invalid_clearance_min": clearance_min,
            "gate_mean_m": float(gate.mean()),
            "dz_max_m": float(dz[steep]),
            "dz_net_m": float(pts[-1, 2] - pts[0, 2]),
            "dir_z_max": float(dz[steep] / max(seg_len[steep], 1e-6)),
        }

    def _reset_env_state(self, env_id: int, device):
        self._min_dist[env_id] = float("inf")
        self._start_dist[env_id] = 0.0
        self._path_len[env_id] = 0.0
        self._freeze_steps[env_id] = 0.0
        self._reverse_steps[env_id] = 0.0
        self._freeze_run[env_id] = 0.0
        self._d_path_at_freeze[env_id] = 0.0
        self._paid_m[env_id] = 0.0
        self._paid_m_valid[env_id] = 0.0
        self._paid_m_invalid[env_id] = 0.0
        self._blocked_steps[env_id] = 0.0
        self._invalid_nearest_steps[env_id] = 0.0
        self._valid_nearest_steps[env_id] = 0.0
        self._blocked_standstill_steps[env_id] = 0.0
        self._detour_distance[env_id] = 0.0
        self._dist_block_min[env_id] = float("inf")
        self._blocked_seen[env_id] = False
        self._rejoined[env_id] = 0.0
        self._jump_steps[env_id] = 0.0
        self._jump_paid_m[env_id] = 0.0
        self._unpaid_disp_m[env_id] = 0.0
        self._pitch[env_id] = []
        self._head_err0[env_id] = float("nan")


def summarise(records):
    by_tile = defaultdict(list)
    for r in records:
        by_tile[r["tile"]].append(r)

    def agg(rows):
        n = len(rows)
        if n == 0:
            return None
        sr = sum(r["success"] for r in rows) / n
        # Legacy ("latched") success: ever came within 0.5 m during the episode, regardless of whether
        # it stopped or whether the episode ended there. Reported so the old logs' numbers stay
        # interpretable next to the new rule - never use it as the acceptance metric.
        sr_old = sum(1 for r in rows if r["min_dist"] < 0.5) / n
        # SPL, standard definition: success * (shortest-path length / distance actually travelled),
        # clamped at 1. The straight-line spawn-goal distance is used as the shortest path.
        spl_num = sum(
            r["success"] * min(r["start_dist"] / max(r["traveled"], 1e-6), 1.0) for r in rows
        )
        speeds = [r["in_goal_speed_p50"] for r in rows if r["in_goal_speed_p50"] == r["in_goal_speed_p50"]]
        blocked_rows = [r for r in rows if r["blocked_steps"] > 0]
        blocker_rows = [r for r in rows if r["path_through_blocker_frac"] > 0.0]
        near_blocker_rows = [
            r
            for r in blocker_rows
            if r["dist_block_min"] is not None and r["dist_block_min"] < 2.0
        ]
        total_paid_valid = sum(r["paid_m_valid"] for r in near_blocker_rows)
        total_paid_invalid = sum(r["paid_m_invalid"] for r in near_blocker_rows)
        total_paid = total_paid_valid + total_paid_invalid
        return {
            "n": n,
            "sr": sr,
            "sr_old_rule": sr_old,
            "frac_timeout": sum(1 for r in rows if not r["ended_early"]) / n,
            "spl": spl_num / n,
            "d_path_median": statistics.median(r["d_path_median"] for r in rows),
            "d_path_p90": statistics.median(r["d_path_p90"] for r in rows),
            "start_dist": statistics.median(r["start_dist"] for r in rows),
            "path_len": statistics.median(r["path_len"] for r in rows),
            "traveled": statistics.median(r["traveled"] for r in rows),
            "in_goal_steps": statistics.median(r["in_goal_steps"] for r in rows),
            "in_goal_speed_p50": statistics.median(speeds) if speeds else float("nan"),
            "max_dwell_run_p50": statistics.median(r["max_dwell_run"] for r in rows),
            "max_dwell_run_p90": float(np.percentile([r["max_dwell_run"] for r in rows], 90)),
            "blocked_frac": len(blocked_rows) / n,
            "blocker_episode_frac": len(blocker_rows) / n,
            "near_blocker_episode_frac": len(near_blocker_rows) / n,
            "near_blocker_n": len(near_blocker_rows),
            "paid_m_valid": statistics.median(r["paid_m_valid"] for r in near_blocker_rows)
            if near_blocker_rows
            else float("nan"),
            "paid_m_invalid": statistics.median(r["paid_m_invalid"] for r in near_blocker_rows)
            if near_blocker_rows
            else float("nan"),
            "paid_m_invalid_per_step": (
                sum(r["paid_m_invalid"] for r in near_blocker_rows)
                / max(sum(r["invalid_nearest_steps"] for r in near_blocker_rows), 1)
                if near_blocker_rows
                else float("nan")
            ),
            "paid_m_valid_per_step": (
                sum(r["paid_m_valid"] for r in near_blocker_rows)
                / max(sum(r["valid_nearest_steps"] for r in near_blocker_rows), 1)
                if near_blocker_rows
                else float("nan")
            ),
            "invalid_payment_share": total_paid_invalid / total_paid if total_paid > 0.0 else float("nan"),
            "blocked_step_frac": statistics.median(r["blocked_step_frac"] for r in near_blocker_rows)
            if near_blocker_rows
            else float("nan"),
            "path_through_blocker_frac": statistics.median(
                r["path_through_blocker_frac"] for r in blocker_rows
            )
            if blocker_rows
            else float("nan"),
            "blocked_standstill_frac": statistics.median(
                r["blocked_standstill_frac"] for r in near_blocker_rows
            )
            if near_blocker_rows
            else float("nan"),
            "detour_distance_p50": statistics.median(r["detour_distance"] for r in near_blocker_rows)
            if near_blocker_rows
            else float("nan"),
            "detour_distance_p90": float(np.percentile([r["detour_distance"] for r in near_blocker_rows], 90))
            if near_blocker_rows
            else float("nan"),
            "rejoin_frac": sum(1 for r in near_blocker_rows if r["rejoined"]) / len(near_blocker_rows)
            if near_blocker_rows
            else float("nan"),
            "jump_paid_m": sum(r["jump_paid_m"] for r in near_blocker_rows)
            if near_blocker_rows
            else float("nan"),
            "jump_episode_frac": (
                sum(1 for r in near_blocker_rows if r["jump_steps"] > 0) / len(near_blocker_rows)
                if near_blocker_rows
                else float("nan")
            ),
            "jump_paid_m_per_episode": (
                sum(r["jump_paid_m"] for r in near_blocker_rows) / len(near_blocker_rows)
                if near_blocker_rows
                else float("nan")
            ),
            "jump_over_invalid_frac": statistics.median(
                r["jump_over_invalid_frac"] for r in near_blocker_rows
            )
            if near_blocker_rows
            else float("nan"),
            "unpaid_disp_m": statistics.median(r["unpaid_disp_m"] for r in near_blocker_rows)
            if near_blocker_rows
            else float("nan"),
        }

    return {"all": agg(records), **{tile: agg(rows) for tile, rows in by_tile.items()}}


def depth_span(env) -> tuple[int, int]:
    """`(start, stop)` of the encoded depth term inside the flattened policy observation."""
    mgr = env.unwrapped.observation_manager
    offset = 0
    for name, shape in zip(mgr.active_terms["policy"], mgr.group_obs_term_dim["policy"]):
        n = int(np.prod(shape))
        if "depth" in name or "image" in name:
            return offset, offset + n
        offset += n
    raise RuntimeError(f"no depth term among {mgr.active_terms['policy']}")


def ablate_depth(obs, span: tuple[int, int], mode: str):
    """Overwrite the depth slice of `obs` in place (see `--ablate_depth`)."""
    if mode == "none":
        return obs
    lo, hi = span
    if mode == "zero":
        obs[:, lo:hi] = 0.0
    else:
        perm = torch.randperm(obs.shape[0], device=obs.device)
        obs[:, lo:hi] = obs[perm, lo:hi].clone()
    return obs


class ActivationTracer:
    """Records the actor's per-step observation + stage activations around a sustained freeze.

    Only the stages that exist in `ActorCriticSRU` are captured; the concat feature is rebuilt
    offline as `cat(rnn_out, path_embed)`. The ring keeps the steps *before* the freeze, so the
    offline analysis sees both the moving approach and the decision that stopped it.
    """

    KEYS = ("obs", "act", "img_feat", "rnn_out", "path_embed", "head", "h", "c", "speed", "wz", "d_path", "frozen")

    def __init__(self, actor_critic, num_envs: int, window: int, freeze_run: int, tile_labels, tracker):
        self.ac = actor_critic
        self.n = num_envs
        self.window = max(4, int(window))
        self.freeze_threshold = int(freeze_run)
        self.tile_labels = tile_labels
        self.tracker = tracker
        self.captured: dict[str, torch.Tensor] = {}
        self.handles = [
            actor_critic.attn_image_net.register_forward_hook(self._hook("img_feat")),
            actor_critic.memory_a.register_forward_hook(self._hook("rnn_out")),
            actor_critic.attn_path_net.register_forward_hook(self._hook("path_embed")),
            actor_critic.linear_dropout_actor.register_forward_hook(self._hook("head")),
        ]
        self.rings = [deque(maxlen=self.window) for _ in range(num_envs)]
        self.freeze_run = torch.zeros(num_envs)
        self.dumped = [False] * num_envs
        self.samples: list[dict] = []
        # Normal-driving states, used as donors by the offline attribution: most stair freezes start
        # before the robot has moved at all, so the episode itself has no moving state to patch from.
        self.driving: list[dict] = []
        self._step_count = 0

    def _hook(self, name):
        def fn(module, inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            self.captured[name] = output.detach()
        return fn

    def capture(self, obs: torch.Tensor, actions: torch.Tensor) -> dict:
        h, c = self.ac.memory_a.hidden_states
        return {
            "obs": obs.detach().clone(),
            "act": actions.detach().clone(),
            "img_feat": self.captured["img_feat"].detach().clone(),
            "rnn_out": self.captured["rnn_out"].squeeze(0).detach().clone(),
            "path_embed": self.captured["path_embed"].detach().clone(),
            "head": self.captured["head"].detach().clone(),
            "h": h.detach().clone(),
            "c": c.detach().clone(),
        }

    def after_step(self, entry: dict, env) -> None:
        unwrapped = env.unwrapped
        robot = unwrapped.scene["robot"]
        speed = torch.norm(robot.data.root_state_w[:, 7:9], dim=1)
        wz = torch.abs(robot.data.root_ang_vel_b[:, 2])
        live = unwrapped.episode_length_buf > 1
        frozen = (speed < 0.1) & (wz < 0.15) & live
        if self.freeze_run.device != frozen.device:
            self.freeze_run = self.freeze_run.to(frozen.device)
        self.freeze_run = torch.where(frozen, self.freeze_run + 1.0, torch.zeros_like(self.freeze_run))
        dist_to_path, _ = unwrapped.command_manager.get_term("robot_goal").get_path_metrics()
        for i in range(self.n):
            self.rings[i].append(
                {
                    "obs": entry["obs"][i].clone(),
                    "act": entry["act"][i].clone(),
                    "img_feat": entry["img_feat"][i].clone(),
                    "rnn_out": entry["rnn_out"][i].clone(),
                    "path_embed": entry["path_embed"][i].clone(),
                    "head": entry["head"][i].clone(),
                    "h": entry["h"][0, i].clone(),
                    "c": entry["c"][0, i].clone(),
                    "speed": float(speed[i]),
                    "wz": float(wz[i]),
                    "d_path": float(dist_to_path[i]),
                    "frozen": bool(frozen[i]),
                    "step": int(unwrapped.episode_length_buf[i]),
                }
            )
            if not live[i]:
                self.dumped[i] = False
            elif self.freeze_run[i] >= self.freeze_threshold and not self.dumped[i]:
                self.samples.append(self._sample(i))
                self.dumped[i] = True
        self._step_count += 1
        if self._step_count % 25 == 0 and len(self.driving) < 400:
            for i in range(self.n):
                if live[i] and not frozen[i] and float(speed[i]) > 0.5:
                    self.driving.append(
                        {
                            "obs": entry["obs"][i].clone(), "img_feat": entry["img_feat"][i].clone(),
                            "rnn_out": entry["rnn_out"][i].clone(), "path_embed": entry["path_embed"][i].clone(),
                            "head": entry["head"][i].clone(), "h": entry["h"][0, i].clone(),
                            "c": entry["c"][0, i].clone(), "speed": float(speed[i]),
                            "tile": self.tracker._tile[i],
                        }
                    )

    def _sample(self, env_id: int) -> dict:
        entries = list(self.rings[env_id])
        out = {}
        for k in self.KEYS:
            vals = [e[k] for e in entries]
            out[k] = torch.stack(vals) if isinstance(vals[0], torch.Tensor) else torch.tensor(vals)
        out["step"] = torch.tensor([e["step"] for e in entries])
        out["env_id"] = env_id
        out["tile"] = self.tracker._tile[env_id]
        return out

    def save(self, path: str) -> None:
        for handle in self.handles:
            handle.remove()
        torch.save({"freeze": self.samples, "driving": self.driving}, path)


GO2W_POLICY_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "isaaclab_nav_task", "navigation", "assets", "data", "Policies", "locomotion", "go2w",
)


def _apply_low_level_contract(env_cfg, which: str) -> None:
    """Swap the Go2W low-level controller *including its actuator contract*.

    The four items move together - checkpoint, leg stiffness, nominal stance and base height - because
    a policy only works on the contract it was trained under (measured: rl_sar's weights at Kp 50
    climb 0.128 m against 0.234 m at their own Kp 20).
    """
    assert which in ("go2w_dreamwaq", "go2w_rlsar")
    vc = env_cfg.actions.velocity_command
    if which == "go2w_dreamwaq":
        vc.low_level_policy_file = os.path.join(GO2W_POLICY_DIR, "policy_go2w_dreamwaq_adapted.pt")
        vc.policy_scaling = [1.5, 1.0, 1.0]
        base_z, stance, kp, kd = 0.40, ("thigh_0.67", -1.30), 50.0, 1.0
    else:
        vc.low_level_policy_file = os.path.join(GO2W_POLICY_DIR, "policy_go2w_rlsar.pt")
        vc.policy_scaling = [1.0, 1.0, 1.0]
        base_z, stance, kp, kd = 0.38, ("thigh_0.5/0.8", -1.5), 20.0, 0.5
    env_cfg.scene.robot.init_state.pos = (0.0, 0.0, base_z)
    th = stance[0].split("_")[1]
    front, rear = (0.67, 0.67) if "/" not in th else tuple(float(v) for v in th.split("/"))
    env_cfg.scene.robot.init_state.joint_pos = {
        ".*hip_joint": 0.0,
        "F.*thigh_joint": front,
        "R.*thigh_joint": rear,
        ".*calf_joint": stance[1],
        ".*foot_joint": 0.0,
    }
    for name in ("legs", "legs_calf", "wheels"):
        act = env_cfg.scene.robot.actuators.get(name)
        if act is not None:
            act.stiffness = 0.0 if name == "wheels" else kp
            act.damping = kd


def _no_termination(env):
    """A termination term that never fires - used only by `--no_dwell_termination`.

    Takes `env` and nothing else: `TerminationManager` introspects the signature and rejects a term
    whose parameters do not match its cfg (`**kwargs` in the signature is read as a mandatory
    `kwargs` argument, which is why this one has no catch-all).
    """
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def main():
    if args_cli.blocker_depth_blind:
        import importlib  # noqa: PLC0415

        _nav = importlib.import_module("isaaclab_nav_task.navigation.navigation_env_cfg")
        _b2w = importlib.import_module("isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg")
        _noop = lambda cfg: None  # noqa: E731
        if hasattr(_nav, "apply_multimesh_blocker_depth_camera"):
            _nav.apply_multimesh_blocker_depth_camera = _noop
        if hasattr(_b2w, "apply_multimesh_blocker_depth_camera"):
            _b2w.apply_multimesh_blocker_depth_camera = _noop
        print(
            "[eval] blocker depth visibility disabled (legacy RayCasterCamera; "
            "matches pre-2026-12-15 checkpoints)",
            flush=True,
        )
    spec = gym.spec(args_cli.task)
    env_cfg = spec.kwargs.get("env_cfg_entry_point")()
    agent_cfg = spec.kwargs.get("rsl_rl_cfg_entry_point")()

    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    # Playback and evaluation run the *same* terrain grid (`EVAL_TERRAIN_ROWS/COLS` in
    # `config/path_aware.py`, carried by the Play config), so by default there is nothing to
    # override here. The flags stay for experiments on a different grid.
    if env_cfg.scene.terrain.terrain_generator is not None:
        if args_cli.terrain_rows is not None:
            env_cfg.scene.terrain.terrain_generator.num_rows = args_cli.terrain_rows
        if args_cli.terrain_cols is not None:
            env_cfg.scene.terrain.terrain_generator.num_cols = args_cli.terrain_cols
        if args_cli.terrain_seed is not None:
            env_cfg.scene.terrain.terrain_generator.seed = args_cli.terrain_seed
            # `TerrainGeneratorCfg.seed` only seeds the per-sub-terrain noise; which sub-terrain lands
            # on which tile is drawn from the global RNGs during `terrain_generator`, so a fixed cfg
            # seed alone still produced a different maze/stairs/doors mix on every run (measured: four
            # seed-7 runs, five different tile counts). Seed the global generators too.
            np.random.seed(args_cli.terrain_seed)
            torch.manual_seed(args_cli.terrain_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args_cli.terrain_seed)
            print(f"[eval] terrain seed pinned to {args_cli.terrain_seed}", flush=True)
        if args_cli.terrain_only:
            gen = env_cfg.scene.terrain.terrain_generator
            keep = args_cli.terrain_only
            if keep not in gen.sub_terrains:
                raise SystemExit(
                    f"--terrain_only={keep!r}: available sub-terrains are {sorted(gen.sub_terrains)}"
                )
            gen.sub_terrains = {keep: gen.sub_terrains[keep]}
            gen.sub_terrains[keep].proportion = 1.0
            print(f"[eval] terrain restricted to {keep!r} (every tile)", flush=True)
    if args_cli.no_debug_vis:
        for term_cfg in env_cfg.commands.__dict__.values():
            if getattr(term_cfg, "debug_vis", False):
                term_cfg.debug_vis = False

    if args_cli.low_level != "env":
        # Same env, different locomotion contract: this is the single-variable test of what the
        # v1.7 low-level swap did to a policy trained on the other one.
        _apply_low_level_contract(env_cfg, args_cli.low_level)
    if args_cli.policy_scale_vx is not None:
        env_cfg.actions.velocity_command.policy_scaling[0] = float(args_cli.policy_scale_vx)
    if args_cli.low_level != "env" or args_cli.policy_scale_vx is not None:
        print(
            f"[eval] low-level={args_cli.low_level} "
            f"policy_scaling={list(env_cfg.actions.velocity_command.policy_scaling)} "
            f"file={os.path.basename(env_cfg.actions.velocity_command.low_level_policy_file)}",
            flush=True,
        )

    if args_cli.no_dwell_termination:
        # Only the success term is switched off: falls and timeouts keep ending episodes, so the
        # dwell streak can keep growing past the bar and `max_dwell_run` shows the real headroom.
        _et = getattr(env_cfg.terminations, "early_termination", None)
        if _et is None:
            parser.error("--no_dwell_termination: this task has no early_termination term")
        _et.func = _no_termination
        _et.params = {}
        print("[eval] success termination disabled: max_dwell_run uncapped, SR meaningless", flush=True)

    if args_cli.no_base_contact:
        # A leg brushing a side wall is not a fall, but with this term active the first 1 N contact
        # on base/hip/thigh ends the episode - including in Play. Turning it off is the direct test
        # of whether the stair failures are "refuses to try" or "terminated at the first brush".
        _bc = getattr(env_cfg.terminations, "base_contact", None)
        if _bc is None:
            parser.error("--no_base_contact: this task has no base_contact term")
        _bc.func = _no_termination
        _bc.params = {}
        print("[eval] base/hip/thigh contact termination disabled (falls and timeouts still end episodes)", flush=True)

    if args_cli.legacy_env and args_cli.v15_layout:
        parser.error("--legacy_env and --v15_layout are mutually exclusive")

    if args_cli.legacy_env:
        # A checkpoint trained before the redesign expects 60 path floats and the old category mix;
        # feeding it the current path layout would simply fail to load. Everything except the
        # termination rule is rolled back, because the *rule* is what the baseline is re-measured for.
        for group in (env_cfg.observations.policy, env_cfg.observations.critic):
            group.__dict__.pop("distance_to_path", None)
            group.__dict__.pop("target_path_local", None)
        env_cfg.commands.robot_goal.path_cfg.path_pipeline = "legacy"
        env_cfg.commands.robot_goal.path_cfg.category_weights = [0.0, 0.0, 0.5, 0.5]
        agent_cfg.policy.path_length = 60
        # The v1.6 near/far attention expects the 80-float path block; an old checkpoint has 60.
        agent_cfg.policy.near_far_attention = False
        agent_cfg.policy.local_path_points = 0
        agent_cfg.algorithm.path_dropout_prob = 0.0
        print("[eval] legacy env: 60-dim path obs, legacy pipeline, [0,0,0.5,0.5] categories", flush=True)

    if args_cli.v15_layout:
        # A pre-v1.6 checkpoint (model_4000 etc.) expects 15 local points / 6 m and 120 path floats;
        # the network is the single-query attention. Only the layout is rolled back, so the baseline
        # can be re-measured on the current task/termination rule.
        for group in (env_cfg.observations.policy, env_cfg.observations.critic):
            term = group.__dict__.get("target_path_local")
            if term is not None:
                term.params.update(
                    {
                        "horizon_m": 6.0,
                        "num_points": 15,
                        "include_start": True,
                        "raw_log_distance": False,
                    }
                )
                term.noise.rotation = 0.1
                term.noise.translation = 0.5
        agent_cfg.policy.path_length = 120
        agent_cfg.policy.near_far_attention = False
        agent_cfg.policy.local_path_points = 0
        agent_cfg.algorithm.path_dropout_prob = 0.0
        print("[eval] v1.5 layout: 15 local points / 6 m, path_length=120, single-query attention", flush=True)

    if (
        args_cli.stair_step_min is not None
        or args_cli.stair_step_max is not None
        or args_cli.stair_num_steps is not None
        or args_cli.stair_cell_pixels is not None
        or args_cli.stair_side_walls
        or args_cli.stair_width_m is not None
    ):
        _stairs = env_cfg.scene.terrain.terrain_generator.sub_terrains.get("stairs")
        if _stairs is not None:
            if args_cli.stair_step_min is not None:
                _stairs.stair_step_height_min = args_cli.stair_step_min
            if args_cli.stair_step_max is not None:
                _stairs.stair_step_height_max = args_cli.stair_step_max
            if args_cli.stair_num_steps is not None:
                _stairs.stair_num_steps = args_cli.stair_num_steps
            if args_cli.stair_cell_pixels is not None:
                _stairs.stair_cell_pixels = args_cli.stair_cell_pixels
            if args_cli.stair_side_walls:
                _stairs.stair_side_walls = True
            if args_cli.stair_width_m is not None:
                _stairs.stair_width_m = args_cli.stair_width_m
            print(
                f"[eval] stairs step height override: [{_stairs.stair_step_height_min}, "
                f"{_stairs.stair_step_height_max}]",
                flush=True,
            )
    env = gym.make(args_cli.task, cfg=env_cfg)
    if args_cli.goal_dwell_steps is not None:
        _goal = env.unwrapped.command_manager.get_term("robot_goal")
        _goal.required_steps_at_goal = int(args_cli.goal_dwell_steps)
        print(f"[eval] goal dwell bar -> {_goal.required_steps_at_goal} steps", flush=True)
    env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    load_checkpoint(runner, args_cli.checkpoint)

    if args_cli.ablate_attn != "none":
        import types

        def _make_ablated_forward(mode):
            def forward(self, img, info, near_info, far_info=None):
                x, key_mask = self._encode_tokens(img)
                B = x.shape[0]
                if mode == "far_local":
                    info = near_info[:, 0, :]
                elif mode == "far_zero":
                    info = torch.zeros_like(info)
                if mode == "near_goal":
                    near_info = info.unsqueeze(1).expand(-1, near_info.shape[1], -1)
                elif mode == "near_zero":
                    near_info = torch.zeros_like(near_info)
                q_far = self.info_proj(info).unsqueeze(1)
                far_heads, _ = self.far_attn.attend(q_far, x, key_mask)
                far_out = self.far_attn.out_proj(far_heads).squeeze(1)
                K = near_info.shape[1]
                q_near = self.info_proj(near_info.reshape(B * K, -1)).view(B, K, -1)
                near_heads, _ = self.near_attn.attend(q_near, x, key_mask)
                pooled = self.near_pool(near_heads.reshape(B, -1))
                near_out = self.near_attn.out_proj(pooled)
                far_path_out = torch.zeros_like(far_out)
                if far_info is not None and getattr(self, "far_path_attn", None) is not None:
                    if mode == "near_goal":
                        far_info = info.unsqueeze(1).expand(-1, far_info.shape[1], -1)
                    elif mode == "near_zero":
                        far_info = torch.zeros_like(far_info)
                    Kf = far_info.shape[1]
                    q_fp = self.info_proj(far_info.reshape(B * Kf, -1)).view(B, Kf, -1)
                    fp_heads, _ = self.far_path_attn.attend(q_fp, x, key_mask)
                    fp_pooled = self.far_path_pool(fp_heads.reshape(B, -1))
                    far_path_out = self.far_path_attn.out_proj(fp_pooled)
                if mode == "no_far":
                    far_out = torch.zeros_like(far_out)
                if mode == "no_near":
                    near_out = torch.zeros_like(near_out)
                    far_path_out = torch.zeros_like(far_path_out)
                return far_out + near_out + far_path_out

            return forward

        for _name in ("actor_critic_1", "actor_critic_2", "actor_critic"):
            _ac = getattr(runner.alg, _name, None)
            if _ac is not None and getattr(_ac, "near_far_attention", False):
                _ac.attn_image_net.forward = types.MethodType(
                    _make_ablated_forward(args_cli.ablate_attn), _ac.attn_image_net
                )
        print(f"[eval] attention query ablation: {args_cli.ablate_attn}", flush=True)

    policy = runner.get_inference_policy(device=env.unwrapped.device, policy_index=args_cli.policy_idx)
    _ac = (
        (runner.alg.actor_critic_2 if args_cli.policy_idx == 2 else runner.alg.actor_critic_1)
        if runner.is_mdpo
        else runner.alg.actor_critic
    )
    if args_cli.sample_seed is not None:
        torch.manual_seed(int(args_cli.sample_seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args_cli.sample_seed))

    if args_cli.sample_actions:
        # Restore the schedule ceiling that was active when the checkpoint was saved. Without this
        # the freshly built runner still carries the initial `log_std_max` (-0.4, std 0.67) instead
        # of the tail floor reached during training (e.g. ln(0.25)), so sampled actions would be
        # much noisier than the policy the checkpoint was actually run with.
        if hasattr(runner.alg, "_update_log_std_bounds"):
            runner.alg._update_log_std_bounds(int(runner.current_learning_iteration))
            print(
                f"[eval] sample_actions: log_std_max restored at iter {runner.current_learning_iteration} "
                f"-> {getattr(runner.alg, 'current_log_std_max', None)}",
                flush=True,
            )
        with torch.no_grad():
            _std = torch.clamp(
                _ac.log_std,
                min=float(getattr(_ac, "log_std_min", -20.0)),
                max=float(getattr(_ac, "log_std_max", 20.0)),
            ).exp()
        print(f"[eval] sample_actions: learned action std = {_std.float().cpu().tolist()}", flush=True)
        if runner.empirical_normalization:
            policy = lambda x, _ac=_ac: _ac.act(runner.obs_normalizer(x))  # noqa: E731
        else:
            policy = _ac.act
        print(f"[eval] sampling actions from policy distribution (seed={args_cli.sample_seed})", flush=True)

    if args_cli.actor_dropout_train:
        _ac.train()
        print(
            f"[eval] actor dropout active (train mode, masks reset every {args_cli.dropout_reset_steps} steps)",
            flush=True,
        )
    path_drop_mask = None
    if args_cli.path_dropout_prob > 0.0:
        path_drop_mask = (
            torch.rand(env.unwrapped.num_envs, 1, device=env.unwrapped.device)
            < float(args_cli.path_dropout_prob)
        ).float()
        print(
            f"[eval] path dropout p={args_cli.path_dropout_prob} active "
            f"(initial dropped={int(path_drop_mask.sum())}/{env.unwrapped.num_envs})",
            flush=True,
        )

    if args_cli.ablate_path == "zero":
        _orig_policy = policy
        _ac = (
            (runner.alg.actor_critic_2 if args_cli.policy_idx == 2 else runner.alg.actor_critic_1)
            if runner.is_mdpo
            else runner.alg.actor_critic
        )
        # Derive the slices from the model instead of hardcoding them: the path block sits directly
        # before the depth features, and its last `local_path_length` floats are the local window.
        # (The old hardcoded 12/17:97 assumed a 17-slot proprio block and went stale when
        # `distance_to_path` was removed on 2026-12-07.)
        _path_end = _ac.num_actor_obs - _ac.num_image_features * _ac.num_cameras
        _path_start = _path_end - _ac.path_length
        _local_start = _path_end - _ac.local_path_length
        _n_local = _ac.local_path_points
        _anchors = torch.log1p(
            torch.arange(1, _n_local + 1, dtype=torch.float32) * _ac.local_path_horizon_m / max(_n_local, 1)
        )

        def policy(obs_tensor, _orig=_orig_policy):
            """Training-dropout-equivalent path removal: global path zeroed, local = forward anchors."""
            out = obs_tensor.clone()
            out[:, _path_start:_local_start] = 0.0
            if _n_local > 0:
                local = out[:, _local_start:_path_end].view(-1, _n_local, 4)
                local.zero_()
                local[:, :, 0] = 1.0
                local[:, :, 3] = _anchors.to(out.device)
            return _orig(out)

        print("[eval] path ablation: zero (dropout-equivalent, local = forward anchors)", flush=True)

    obs = env.get_observations()
    if isinstance(obs, tuple):
        obs = obs[0]
    if hasattr(obs, "keys"):
        obs = obs["policy"]

    span = depth_span(env) if args_cli.ablate_depth != "none" else (0, 0)
    if args_cli.ablate_depth != "none":
        print(
            f"[eval] depth ablation '{args_cli.ablate_depth}' on obs slice [{span[0]}:{span[1]}]",
            flush=True,
        )
    ablate_depth(obs, span, args_cli.ablate_depth)

    tracker = EpisodeTracker(env)
    query_dir = {"v": None}
    if args_cli.query_lookahead is not None:
        if runner.is_mdpo:
            ac = runner.alg.actor_critic_2 if args_cli.policy_idx == 2 else runner.alg.actor_critic_1
        else:
            ac = runner.alg.actor_critic
        orig_forward = ac.attn_image_net.forward
        lookahead = float(args_cli.query_lookahead)

        def patched_image_forward(img, info, near_info=None):
            info = info.clone()
            if query_dir["v"] is not None:
                # The goal block is the last four proprioceptive slots: direction xyz then
                # log(1 + distance). Indexing from the end keeps this correct across layouts
                # (`distance_to_path` was removed from the observation on 2026-12-07).
                info[:, -4:-1] = query_dir["v"]
                if not args_cli.query_keep_distance:
                    info[:, -1] = math.log(lookahead + 1.0)
            if near_info is None:
                return orig_forward(img, info)
            return orig_forward(img, info, near_info)

        ac.attn_image_net.forward = patched_image_forward
        print(f"[eval] image cross-attention query = path point {lookahead:.2f} m ahead", flush=True)
    tracer = None
    if args_cli.trace_out:
        if runner.is_mdpo:
            ac = runner.alg.actor_critic_2 if args_cli.policy_idx == 2 else runner.alg.actor_critic_1
        else:
            ac = runner.alg.actor_critic
        tracer = ActivationTracer(
            ac, env.unwrapped.num_envs, args_cli.trace_window, args_cli.trace_freeze_run,
            tracker.tile_labels, tracker,
        )
        print(f"[eval] tracing stage activations to {args_cli.trace_out}", flush=True)
    steps = 0
    while simulation_app.is_running() and not tracker.done and steps < args_cli.max_steps:
        if args_cli.query_lookahead is not None:
            local = env.unwrapped.command_manager.get_term("robot_goal").get_path_local(
                float(args_cli.query_lookahead)
            )
            query_dir["v"] = local[:, -1, :3].clone() if float(local.abs().sum()) > 0 else None
        with torch.inference_mode():
            policy_obs = obs
            if path_drop_mask is not None:
                policy_obs = _ac.apply_path_dropout(obs, path_drop_mask)
            actions = policy(policy_obs)
            entry = tracer.capture(obs, actions) if tracer is not None else None
        obs, _, dones, _ = env.step(actions)
        if isinstance(obs, tuple):
            obs = obs[0]
        if hasattr(obs, "keys"):
            obs = obs["policy"]
        ablate_depth(obs, span, args_cli.ablate_depth)
        tracker.path_drop_mask = path_drop_mask
        tracker.observe()
        if tracer is not None:
            tracer.after_step(entry, env)
        if path_drop_mask is not None and dones is not None:
            done_mask = dones.to(env.unwrapped.device).reshape(-1, 1) > 0
            fresh = (torch.rand_like(path_drop_mask) < float(args_cli.path_dropout_prob)).float()
            path_drop_mask = torch.where(done_mask, fresh, path_drop_mask)
        if args_cli.actor_dropout_train:
            if args_cli.dropout_reset_steps > 0 and (steps + 1) % args_cli.dropout_reset_steps == 0:
                _ac.reset_dropout_masks()
        if args_cli.reset_hidden_on_done and dones is not None:
            # The hidden states were produced inside torch.inference_mode(), so the in-place
            # reset must also run inside inference_mode.
            with torch.inference_mode():
                _ac.reset(dones.to(env.unwrapped.device))
        steps += 1

    summary = summarise(tracker.records)
    print(json.dumps(summary, indent=2))

    if args_cli.dump_json:
        with open(args_cli.dump_json, "w") as f:
            json.dump(tracker.records, f, indent=1)

    if args_cli.out:
        lines = [
            "# Phase 0 基线重评",
            "",
            f"- checkpoint: `{os.path.basename(args_cli.checkpoint)}`",
            f"- horizon: {env_cfg.episode_length_s:.0f} s,  episodes: {len(tracker.records)},  actor: {args_cli.policy_idx}",
            "",
            "| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for key in ["all"] + [t for t in TILE_NAMES if t in summary]:
            row = summary[key]
            if row is None:
                continue
            lines.append(
                f"| {key} | {row['n']} | {row['sr']:.3f} | {row['sr_old_rule']:.3f} | {row['frac_timeout']:.3f} | {row['spl']:.3f} | "
                f"{row['d_path_median']:.2f} | {row['d_path_p90']:.2f} | {row['start_dist']:.1f} | "
                f"{row['path_len']:.1f} | {row['traveled']:.1f} | {row['in_goal_steps']:.0f} | "
                f"{row['in_goal_speed_p50']:.2f} | {row['max_dwell_run_p50']:.0f} / {row['max_dwell_run_p90']:.0f} |"
            )
        lines.extend(
            [
                "",
                "## Blocked / payment diagnostics",
                "",
                "| bucket | relax-blocked episode frac | path-blocker episode frac | path-blocker-near episode frac | path-blocker-near n | path-through-blocker seg frac p50 | invalid payment share | paid valid m/step | paid invalid m/step | blocked step frac | blocked standstill frac | detour distance p50 / p90 | rejoin frac | settlement episode frac | settlement paid m/episode | unpaid displacement p50 |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for key in ["all"] + [t for t in TILE_NAMES if t in summary]:
            row = summary[key]
            if row is None:
                continue
            standstill = (
                "nan"
                if math.isnan(row["blocked_standstill_frac"])
                else f"{row['blocked_standstill_frac']:.3f}"
            )
            detour_p50 = (
                "nan"
                if math.isnan(row["detour_distance_p50"])
                else f"{row['detour_distance_p50']:.2f}"
            )
            detour_p90 = (
                "nan"
                if math.isnan(row["detour_distance_p90"])
                else f"{row['detour_distance_p90']:.2f}"
            )
            rejoin = "nan" if math.isnan(row["rejoin_frac"]) else f"{row['rejoin_frac']:.3f}"
            path_blocker = (
                "nan"
                if math.isnan(row["path_through_blocker_frac"])
                else f"{row['path_through_blocker_frac']:.3f}"
            )
            invalid_share = (
                "nan"
                if math.isnan(row["invalid_payment_share"])
                else f"{row['invalid_payment_share']:.3f}"
            )
            paid_valid = (
                "nan"
                if math.isnan(row["paid_m_valid_per_step"])
                else f"{row['paid_m_valid_per_step']:.3f}"
            )
            paid_invalid = (
                "nan"
                if math.isnan(row["paid_m_invalid_per_step"])
                else f"{row['paid_m_invalid_per_step']:.3f}"
            )
            blocked_step = (
                "nan"
                if math.isnan(row["blocked_step_frac"])
                else f"{row['blocked_step_frac']:.3f}"
            )
            settlement_episode = (
                "nan"
                if math.isnan(row["jump_episode_frac"])
                else f"{row['jump_episode_frac']:.3f}"
            )
            settlement_paid = (
                "nan"
                if math.isnan(row["jump_paid_m_per_episode"])
                else f"{row['jump_paid_m_per_episode']:.3f}"
            )
            unpaid_disp = (
                "nan" if math.isnan(row["unpaid_disp_m"]) else f"{row['unpaid_disp_m']:.2f}"
            )
            lines.append(
                f"| {key} | {row['blocked_frac']:.3f} | {row['blocker_episode_frac']:.3f} | "
                f"{row['near_blocker_episode_frac']:.3f} | {row['near_blocker_n']} | "
                f"{path_blocker} | {invalid_share} | "
                f"{paid_valid} | {paid_invalid} | {blocked_step} | {standstill} | "
                f"{detour_p50} / {detour_p90} | {rejoin} | {settlement_episode} | "
                f"{settlement_paid} | {unpaid_disp} |"
            )
        os.makedirs(os.path.dirname(args_cli.out) or ".", exist_ok=True)
        with open(args_cli.out, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"[eval] report written to {args_cli.out}")

    if args_cli.trace_out and tracer is not None:
        tracer.save(args_cli.trace_out)
        print(f"[eval] saved {len(tracer.samples)} freeze traces to {args_cli.trace_out}", flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
