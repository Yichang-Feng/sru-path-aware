# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""The path-aware v2 environment layer, shared by the B2W and Go2W navigation tasks.

Why this module exists
----------------------
The redesign in `docs/archive/2026-12-07/agent_doing.md` changes six things at once (path pipeline, progress
accounting, reward balance, goal dwell, horizon, observations). Applying them by hand to each
task is exactly how the two robots drifted apart before: the R2B2W/Go2W configs are separate
files, and a change made in one silently missing from the other is invisible until a run is
finished.

`apply_path_aware_v2()` therefore holds the whole layer, and both tasks call it. Anything that is
genuinely robot-specific (rewards that name a sensor, terrain, action scaling, camera) stays in
each task's own config and is applied *after* this call.

What it does
------------
* path pipeline -> "v2": clearance-adaptive noise on sparse waypoints (endpoints locked), corner
  repair, structured blocking events, and per-segment feasibility/pinch masks
* path categories -> `[0.60, 0.25, 0.05, 0.10]` (optimal paths are the majority)
* `seg_passable` padding -> 0.31 m (measured body half-width + 0.05, not the PRM's 0.4 m)
* termination -> 1.5 s consecutive goal dwell (counter reset on exit), where a step only counts if
  the robot is also slower than 0.25 m/s inside an 0.8 m radius; timeout success judged on the
  timeout step itself
* horizon -> 90 s (the reward-log normaliser changes with it: `Episode_Reward/* x 90`)
* observations -> a 2 m local path (5 points, 20 dims) joins the global path (60), for both the
  policy and the critic group; the local points are also the image cross-attention's near query
  (v1.6). `distance_to_path` was an observation until v1.8 rev 9; it is reward/gating state only now.
"""

from __future__ import annotations

import copy
import os

import isaaclab_nav_task.navigation.mdp as mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm

from isaaclab_nav_task.navigation.mdp.custom_noise import DeltaTransformPathNoiseCfg
from isaaclab_nav_task.navigation.mdp.navigation.detour_reward import (
    detour_reward_enabled,
    world_path_enabled,
)

# `optimal / mildly_non_optimal / highly_non_optimal / infeasible`.
# v1.5-F (2026-11-30): `[0.45, 0.25, 0.20, 0.10]` -> `[0.60, 0.25, 0.05, 0.10]`.
# 2026-12-18 (v1.8-rev22): `[0.60, 0.25, 0.05, 0.10]` -> `[0.70, 0.30, 0.00, 0.00]`. The unseen-blocker
# curriculum now comes from the physical `episode_prop` blocker (case A + world-path teacher), and the
# old `infeasible`/`highly_non_optimal` categories were not the only source of invalid paths: an oracle
# audit measured `world_segment_passable` failures in ALL categories (optimal 46%, mildly 49%, highly
# 47%, infeasible 45%) because PRM edges did not enforce the 0.31 m clearance checked later. Training
# now samples only optimal (0.70) and mildly non-optimal (0.30) paths, and PRM sampling/edges enforce
# `seg_padding_m` clearance so a nominal path is `world_segment_passable` end to end.
DEFAULT_PATH_CATEGORY_WEIGHTS = [0.70, 0.30, 0.00, 0.00]
DEFAULT_SEG_PADDING_M = 0.31
DEFAULT_EPISODE_LENGTH_S = 90.0
# v1.6: the local path is the *near-field* observation and the source of the image cross-attention
# near query. 2 m / 5 points samples 0.4, 0.8, 1.2, 1.6, 2.0 m - the first two cover the 0.3-0.8 m
# band the zero-shot probe found useful, and excluding the point on the robot avoids its degenerate
# direction. The default horizon of `get_path_local` is left at 6 m so the reward and the eval probe
# keep their old sampling; this term passes the new values explicitly.
LOCAL_PATH_HORIZON_M = 2.0
LOCAL_PATH_NUM_POINTS = 5
# Actor-local-only layout (2026-12-14, opt-in `GO2W_ACTOR_LOCAL_ONLY=1`): the actor sees only the
# next few metres of the planned route, sampled non-uniformly so the near field keeps its 0.4 m
# resolution while the mid field reaches 4.5 m. The global path stays in the critic group (and in
# the reward/planner); the probe on model_5999/4999/3998 found the actor used it at 0.5-31 % with no
# behavioural benefit, while the 2 m local block dominated the action.
ACTOR_LOCAL_DISTANCES_M = (0.4, 0.8, 1.2, 2.0, 3.0, 4.5)
# Optional near/far path-query split (`GO2W_NEAR_QUERY_POINTS=4`): the first four points
# (0.4-2.0 m) form the near query group and the two far points (3.0/4.5 m) get their own
# attention/pool so ambiguous far-field depth does not dilute the near geometry.
ACTOR_NEAR_QUERY_POINTS_DEFAULT = 4


def actor_local_only_enabled() -> bool:
    """Whether the actor-local-only observation layout is requested (`GO2W_ACTOR_LOCAL_ONLY=1`)."""
    return os.environ.get("GO2W_ACTOR_LOCAL_ONLY", "0").strip().lower() in {"1", "true", "yes", "on"}
# Lookahead used by `heading_progress_to_path` (the reward only - there is deliberately no
# `[cos, sin]` observation term): ~1.8 s of travel at 0.8 m/s, so the heading term leads the corner
# instead of chasing it. The policy already sees the path points in body frame and can infer the
# bearing from them; a separate explicit bearing angle is neither more accurate at deployment nor
# more informative.
HEADING_LOOKAHEAD_M = 1.5
# v1.4 terminal. The dwell used to be "8 consecutive steps within 0.5 m, moving or not", and v1p3
# satisfied it by swinging through the goal at 1.2-1.7 m/s: a step spent inside was worth the same
# whether the robot stood there or passed through, so nothing paid for stopping. The radius grows to
# 0.8 m to leave braking room, and a step only counts below 0.25 m/s, so "stop" is what the dwell
# pays for. Diagnosis: docs/reports/v1p3_final_diagnosis_2026-11-28.md.
GOAL_RADIUS_M: float = 0.8
GOAL_STOP_SPEED_MPS: float = 0.25

# v1.5-F: share of episodes whose goal is drawn from the terrain's *focus* region - today the
# stair platform - with the spawn drawn from outside it, so the planned path has to climb a
# staircase. Without this the axis simply does not exist in the training distribution: v1p4's eval
# had 190/200 flat paths, and every episode whose path climbed failed
# (docs/reports/v1p4_freeze_diagnosis_2026-11-30.md). The narrow-door half of F is blocked on the
# planner - see docs/archive/2026-12-07/v1p5_obstacle_plan.md section 0.5.
FOCUS_GOAL_PROB: float = 0.2

# v1.6-D: share of narrow-door episodes forced through the opening. The door tile's wall spans the
# whole tile with one 1.1 m opening; random sampling put the endpoints on opposite sides only 17/30
# times (measured on the View task), so in the rest the episode was a straight line past a wall with
# a hole in it. At 1.0 every door-tile episode crosses, in one of four layouts drawn uniformly -
# straight, 90-degree turn before the opening, 90-degree turn after it, or both - with the turn side
# and crossing direction randomised (mdp/navigation/goal_commands.py: `sample_door_crossing`).
DOOR_CROSS_PROB: float = 1.0

# v1.5-F3c: what a *standstill* is, for both the reward and the `Metrics/` diagnostics.
# The v1.5-F3 version measured the instantaneous base velocity and required 5 consecutive decision
# steps below 0.1 m/s. That gate is unreachable in a rollout: actions are velocity commands scaled
# by 1.5 m/s, so at the warm start's exploration noise (std ~0.9) the sampled command dithers by
# ~0.5 m/s and the robot is never still - measured as exactly 0.0000 for 1.4M env-steps across two
# runs. Net motion over a 2 s window is the deployment quantity the evaluation calls a freeze
# (`freeze_frac`), integrated so the zero-mean dither cancels: 0.25 m over 2 s = 0.125 m/s, 0.3 rad
# over 2 s = 0.15 rad/s, both the thresholds of the instantaneous definition.
STANDSTILL_WINDOW_S: float = 2.0
STANDSTILL_DISPLACEMENT_M: float = 0.25
STANDSTILL_YAW_RAD: float = 0.3

# Playback and the clean evaluation share one terrain grid, and both use this one. The Play config
# used to shrink the grid to 2x2 = 4 tiles while the eval used 4x12; 4 tiles is fewer than the number
# of sub-terrains (maze 0.3 / non_maze 0.2 / stairs 0.3 / pits 0.2), so a playback session regularly
# contained no stairs tile at all - the worst terrain in the v1p4 eval (SR 0.333 against 0.88
# elsewhere, 11/15 ending in a crash) was invisible exactly where it was being inspected by hand.
# 4x12 = 48 tiles gives every sub-terrain at least 9 tiles by proportion, and makes `play.py` show
# the same map family the eval numbers are computed on. Tile *content* is still drawn per run
# (`TerrainGeneratorCfg.seed is None`, `use_cache=False`), so "same map" means the same generator and
# grid, not the same bricks.
EVAL_TERRAIN_ROWS: int = 4
EVAL_TERRAIN_COLS: int = 12


def blocker_mode() -> str:
    """Return the configured unseen-blocker mode (`off` by default)."""
    mode = os.environ.get("GO2W_BLOCKER_MODE", "off").strip().lower()
    if mode not in {"off", "static_terrain", "episode_prop"}:
        raise ValueError(
            f"GO2W_BLOCKER_MODE={mode!r}; expected 'off', 'static_terrain' or 'episode_prop'."
        )
    if mode != "off" and not detour_reward_enabled():
        raise ValueError(
            f"GO2W_BLOCKER_MODE={mode!r} requires GO2W_DETOUR_REWARD=1; otherwise invalid "
            "segments still receive legacy real-time payment."
        )
    return mode


def apply_blocker_probability_env(path_cfg) -> None:
    """Optionally override the v2 blocking-event curriculum from the environment.

    Defaults stay exactly as constructed. These knobs exist so a blocked-diagnostic evaluation can
    force every plannable path through `inject_blocking_event` without changing the training recipe.
    """
    overrides = {
        "GO2W_BLOCKER_PROB_START": "block_prob_start",
        "GO2W_BLOCKER_PROB_END": "block_prob_end",
        "GO2W_BLOCKER_CURRICULUM_ITERS": "block_prob_ramp_iters",
    }
    for env_name, attr in overrides.items():
        raw = os.environ.get(env_name, "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"{env_name} must be numeric, got {raw!r}.") from exc
        if attr == "block_prob_ramp_iters":
            if value < 1.0:
                raise ValueError(f"{env_name} must be at least 1, got {value}.")
        else:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{env_name} must be in [0, 1], got {value}.")
        setattr(path_cfg, attr, int(value) if attr == "block_prob_ramp_iters" else value)

    inject = os.environ.get("GO2W_INJECT_BLOCKING_EVENT", "1").strip() != "0"
    path_cfg.inject_blocking_event = inject and blocker_mode() == "off"


def apply_static_blocker_terrain_env(terrain_generator_cfg) -> None:
    """Enable H_plan/H_world blockers on flat maze terrains from environment variables."""
    if blocker_mode() != "static_terrain":
        return
    probability = float(os.environ.get("GO2W_STATIC_BLOCKER_PROB", "0.5"))
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"GO2W_STATIC_BLOCKER_PROB must be in [0, 1], got {probability}.")
    count_min = int(os.environ.get("GO2W_STATIC_BLOCKER_COUNT_MIN", "1"))
    count_max = int(os.environ.get("GO2W_STATIC_BLOCKER_COUNT_MAX", "3"))
    if count_min < 1 or count_max < count_min:
        raise ValueError("GO2W_STATIC_BLOCKER_COUNT_MIN/MAX must satisfy 1 <= min <= max.")
    for name, sub_cfg in terrain_generator_cfg.sub_terrains.items():
        if name not in {"maze", "non_maze"}:
            continue
        sub_cfg.unmapped_blocker_probability = probability
        sub_cfg.unmapped_blocker_count_min = count_min
        sub_cfg.unmapped_blocker_count_max = count_max


def insert_obs_terms(group, before: dict | None = None, after: dict | None = None) -> None:
    """Insert observation terms into an `ObsGroup` config, keeping `target_path` as the anchor.

    `ObservationManager` enumerates the group with `cfg.__dict__.items()`, so insertion order *is*
    concatenation order - and `ActorCriticSRU` slices the observation positionally as
    `[proprio, path, image]`. A term appended the normal way would land after `depth_image` and
    silently corrupt that split (and the critic's `[proprio, path, time, height, image]` layout).

    Terms in `before` go immediately before `target_path` (they belong to the proprioceptive block),
    terms in `after` immediately after it (they extend the path block). Idempotent.
    """
    before = before or {}
    after = after or {}
    existing = set(group.__dict__)
    before = {k: v for k, v in before.items() if k not in existing}
    after = {k: v for k, v in after.items() if k not in existing}
    rebuilt = []
    for name, value in list(group.__dict__.items()):
        if name == "target_path":
            rebuilt.extend(before.items())
        rebuilt.append((name, value))
        if name == "target_path":
            rebuilt.extend(after.items())
    group.__dict__.clear()
    group.__dict__.update(rebuilt)


def apply_path_aware_v2(
    env_cfg,
    episode_length_s: float = DEFAULT_EPISODE_LENGTH_S,
    category_weights: list | None = None,
    seg_padding_m: float = DEFAULT_SEG_PADDING_M,
) -> None:
    """Apply the path-aware v2 layer to a navigation environment config, in place."""
    # --- path pipeline ---------------------------------------------------------------
    # `deepcopy`: `GlobalPathConfig` is a plain class, so the configclass machinery keeps the *same
    # instance* as the class default. Mutating it in place would leak v2 into any other task config
    # built later in the same process.
    path_cfg = copy.deepcopy(env_cfg.commands.robot_goal.path_cfg)
    env_cfg.commands.robot_goal.path_cfg = path_cfg
    path_cfg.path_pipeline = "v2"
    path_cfg.category_weights = list(category_weights or DEFAULT_PATH_CATEGORY_WEIGHTS)
    path_cfg.seg_padding_m = float(seg_padding_m)
    # Keep the PRM's node/edge clearance contract in sync with the path-validity check.
    env_cfg.commands.robot_goal.prm_cfg = copy.deepcopy(env_cfg.commands.robot_goal.prm_cfg)
    env_cfg.commands.robot_goal.prm_cfg.seg_padding_m = float(seg_padding_m)
    apply_blocker_probability_env(path_cfg)

    # --- goal placement (v1.5-F) ------------------------------------------------------
    # A share of episodes is routed to a focus region (stair platform) so that climbing is an
    # ordinary part of the distribution instead of a rarity.
    env_cfg.commands.robot_goal.focus_goal_prob = float(FOCUS_GOAL_PROB)
    env_cfg.commands.robot_goal.door_cross_prob = float(DOOR_CROSS_PROB)

    # --- standstill detection (v1.5-F3c) -----------------------------------------------
    # The reward term only reads `standstill_active`; the window and its thresholds live on the
    # command term, which is where the per-step position history is kept.
    env_cfg.commands.robot_goal.standstill_window_s = float(STANDSTILL_WINDOW_S)
    env_cfg.commands.robot_goal.standstill_displacement_m = float(STANDSTILL_DISPLACEMENT_M)
    env_cfg.commands.robot_goal.standstill_yaw_rad = float(STANDSTILL_YAW_RAD)
    env_cfg.commands.robot_goal.standstill_goal_radius_m = float(GOAL_RADIUS_M)

    # --- termination ----------------------------------------------------------------
    # Success requires holding the goal radius for 1.5 s (8 steps) with the counter reset on exit,
    # and a timeout only counts as success if the robot is inside the radius on that step.
    if getattr(env_cfg.terminations, "time_out", None) is not None:
        env_cfg.terminations.time_out.params = {"distance_threshold": 0.5, "strict_success": True}
    if getattr(env_cfg.terminations, "early_termination", None) is not None:
        env_cfg.terminations.early_termination.params = {
            "distance_threshold": GOAL_RADIUS_M,
            "reset_on_exit": True,
            "speed_threshold": GOAL_STOP_SPEED_MPS,
        }

    # --- horizon --------------------------------------------------------------------
    # 60 s at ~0.6 m/s covers ~35 m, i.e. barely more than the longest planned paths: every
    # legitimate detour was a race against the clock.
    # NOTE: `Episode_Reward/*` is divided by `max_episode_length_s`, so per-episode reward
    # decompositions must now be multiplied by 90, not 60.
    env_cfg.episode_length_s = float(episode_length_s)

    # --- observations ---------------------------------------------------------------
    def local_path_term():
        return make_local_path_term()

    # v1.8 rev 9 (2026-12-07): `distance_to_path` is **not** an observation any more. It is the 3D
    # offset of the base from the planned polyline, and on the robot that number is only as good as
    # the map<->odom alignment (a frame offset showed up as a ~3 m "off path" verdict right after
    # latching a path). Everything the policy needs about the route is in the path points, which
    # are already expressed in the body frame. The reward and the path gating still compute the
    # distance internally (`Metrics/robot_goal/distance_to_path` is still logged) - only its 1-dim
    # observation slot is gone.
    # 2026-12-18: the actor's `target_position` term is removed from the policy group (the critic
    # keeps it). Actor proprioceptive block is now 3+3+3+3 = 12; the path tokens become the only
    # cross-attention queries (prefix = full 12-dim proprio, token = prefix + local point 4).
    for group in (env_cfg.observations.policy, env_cfg.observations.critic):
        insert_obs_terms(group, after={"target_path_local": local_path_term()})


def make_local_path_term(*, with_noise: bool = True, distances_m=None) -> ObsTerm:
    """The local-path observation term, uniformly sampled or at explicit arc-length offsets."""
    params = {
        "command_name": "robot_goal",
        "flatten": True,
        "include_start": False,
        "raw_log_distance": True,
    }
    if distances_m is None:
        params["horizon_m"] = LOCAL_PATH_HORIZON_M
        params["num_points"] = LOCAL_PATH_NUM_POINTS
    else:
        params["distances_m"] = list(distances_m)
    # 0.5 m of translation noise on a 0.4 m anchor is a 125 % perturbation; the near query would
    # jitter to the point of being useless. The global path keeps its 0.5 m / 0.1 rad.
    noise = (
        DeltaTransformPathNoiseCfg(rotation=0.05, translation=0.15, noise_prob=0.1, remove_dist=False)
        if with_noise
        else None
    )
    return ObsTerm(func=mdp.generated_path_local_reshaped, params=params, noise=noise)


def _set_term(group, name: str, term, after: str) -> None:
    """Replace/insert an observation term at a fixed position in a group's concatenation order."""
    items = [(k, v) for k, v in group.__dict__.items() if k != name]
    rebuilt, placed = [], False
    for key, value in items:
        rebuilt.append((key, value))
        if key == after:
            rebuilt.append((name, term))
            placed = True
    if not placed:
        rebuilt.append((name, term))
    group.__dict__.clear()
    group.__dict__.update(rebuilt)


def apply_actor_local_only(env_cfg) -> None:
    """Switch a path-aware env config to the actor-local-only observation layout.

    Actor: the 15 global points are removed and replaced by six non-uniform local points
    (`ACTOR_LOCAL_DISTANCES_M`, noisy - `0.4-4.5 m`). Critic: keeps its global path and gets a
    **noise-free** local term (the 2 m / 5 point layout it already had, minus the observation noise
    that `apply_path_aware_v2` currently gives both groups). Deployment only exports the actor, so
    the critic-side path stays a training-time utility.

    Called by `Go2WNavigationEnvCfg_PathAwareV1p6` after `apply_path_aware_v2`, gated by
    `GO2W_ACTOR_LOCAL_ONLY=1`; the runner config applies the matching `path_length` / near-query
    dimensions in `Go2WNavMDPORunnerPathAwareV1p6Cfg`.
    """
    policy = copy.deepcopy(env_cfg.observations.policy)
    critic = copy.deepcopy(env_cfg.observations.critic)
    env_cfg.observations.policy = policy
    env_cfg.observations.critic = critic
    # Keep the dataclass field but disable it: `dataclasses.asdict` (wandb config logging) reads
    # every declared field via `getattr`, so deleting the attribute crashes it. The
    # ObservationManager skips `None` entries, which is exactly the "term removed" semantics.
    policy.__dict__["target_path"] = None
    _set_term(
        policy,
        "target_path_local",
        make_local_path_term(with_noise=True, distances_m=ACTOR_LOCAL_DISTANCES_M),
        after="last_action",
    )
    _set_term(
        critic,
        "target_path_local",
        make_local_path_term(with_noise=False),
        after="target_path",
    )


def apply_world_path_observations(env_cfg) -> None:
    """Point the critic's path terms at the privileged world-valid route (2026-12-14, change 2).

    Actor untouched: it keeps the stale, noisy local path (deployment sees the old map). The
    critic's global and local path observations read `RobotNavigationGoalCommand.get_reward_path_*`,
    which fall back to the nominal path on episodes without a placed prop, so the shapes and the
    non-prop distribution are unchanged. The reward side is switched separately: the reward terms
    already call the `get_reward_path_*` accessors, which are nominal when `GO2W_WORLD_PATH` is off.
    """
    critic = copy.deepcopy(env_cfg.observations.critic)
    env_cfg.observations.critic = critic
    global_term = critic.__dict__.get("target_path")
    if global_term is not None:
        global_term.func = mdp.generated_path_world_reshaped
        global_term.params = {"command_name": "robot_goal", "flatten": True}
        global_term.noise = None
    local_term = critic.__dict__.get("target_path_local")
    if local_term is not None:
        local_term.func = mdp.generated_path_local_world_reshaped
        local_term.noise = None
