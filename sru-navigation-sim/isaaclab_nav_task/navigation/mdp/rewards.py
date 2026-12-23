# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Reward functions for navigation tasks.

These functions can be passed to :class:`isaaclab.managers.RewardTermCfg`
to specify the reward function and its parameters.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import math

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand
from isaaclab_nav_task.navigation.mdp.navigation.detour_reward import detour_reward_enabled

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def action_rate_l1(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Penalize the rate of change of the actions using L1 kernel."""
    return torch.sum(torch.abs(env.action_manager.action - env.action_manager.prev_action), dim=1)


def lateral_movement(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "robot_goal",
    ignore_when_relaxed: bool = False,
) -> torch.Tensor:
    """Reward the agent for moving laterally using L1-Kernel.

    Args:
        env: The learning environment.
        asset_cfg: The name of the robot asset.

    Returns:
        Dense reward [0, +1] based on the lateral velocity.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # compute the reward
    lateral_velocity = asset.data.root_lin_vel_b[:, 1]
    reward = torch.abs(lateral_velocity)
    if ignore_when_relaxed and detour_reward_enabled():
        goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
        reward = reward * (1.0 - goal_cmd.get_relax_at_nearest().float())
    return reward


def rot_movement(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward the agent for rotating around the z-axis using an L2-Kernel.

    Args:
        env: The learning environment.
        asset_cfg: The name of the robot asset.

    Returns:
        Dense reward [0, +1] based on the rotational velocity.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    rot_vel_norm = torch.norm(asset.data.root_ang_vel_b, dim=1)
    return rot_vel_norm


def reach_goal_xyz(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigmoid: float,
    T_r: float,
    probability: float,
    flat: bool,
    ratio: bool,
    instant_arrive: bool = False,
    arrive_threshold: float = 0.5,
) -> torch.Tensor:
    """Reward goal reaching with configurable sigmoid shaping.

    Args:
        env: The learning environment.
        command_name: Name of the goal command.
        sigmoid: Sigmoid parameter for shaping.
        T_r: Time reward scaling factor.
        probability: Probability of random sampling.
        flat: Whether to only consider xy error (ignore z).
        ratio: Whether to scale by travel distance ratio.
        instant_arrive: Gate the term on the *current* distance instead of the legacy
            "ever entered the radius" latch (`time_at_goal > 0`). The latch keeps paying this term
            after the robot has left the goal, which turns it into free reward for wandering nearby.
        arrive_threshold: Radius (m) used by `instant_arrive`.

    Returns:
        Dense reward based on distance to goal.
    """
    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[command_name]

    t = env.episode_length_buf
    T = env.max_episode_length

    if flat:
        xyz_error = torch.norm(goal_cmd_generator._get_unscaled_command()[:, :2], dim=1)
    else:
        xyz_error = torch.norm(goal_cmd_generator._get_unscaled_command(), dim=1)

    reward = 1 / (1 + torch.square(xyz_error / sigmoid)) / T_r

    timeup_mask = t > (T - goal_cmd_generator.required_time_at_goal_in_steps)
    random_mask = torch.rand_like(t.float()) < probability
    timeup_mask = torch.logical_or(timeup_mask, random_mask)

    if instant_arrive:
        xy_error_2d = torch.norm(goal_cmd_generator._get_unscaled_command()[:, :2], dim=1)
        arrive_mask = xy_error_2d < arrive_threshold
    else:
        arrive_mask = goal_cmd_generator.time_at_goal > 0.0
    reward_mask = torch.logical_or(timeup_mask, arrive_mask)

    if ratio:
        # Calculate the travel distance ratio relative to the initial goal distance
        travel_distance = torch.max(
            goal_cmd_generator.distance_traveled, goal_cmd_generator.initial_distance_to_goal
        )
        travel_distance_ratio = goal_cmd_generator.initial_distance_to_goal / (travel_distance + 1e-6)
    else:
        travel_distance_ratio = torch.ones_like(reward)

    reward = reward * reward_mask.float() * travel_distance_ratio

    return reward


def goal_dwell_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    bonus: float = 25.0,
) -> torch.Tensor:
    """Partial credit for the goal dwell, paid as a potential instead of an all-or-nothing pulse.

    The v1.1/v1.2 table paid the whole +25 on the single step the 8-step dwell completed and nothing
    otherwise, so "try to finish" was a *bet*. With a timeout at -50 and a crash at -10, any success
    probability below `p* = (C_crash - C_to) / (B - C_to) = 0.53` makes giving up the better move, and
    v1p2 sat at `p ~ 0.26` once the critic could see the -50. The measured in-goal speed (1.26 m/s
    p50) says the policy never learned to brake at all - widening the dwell tolerance would only
    move `p` a little, not turn a bet into a climb.

    This term pays `bonus / required_steps` for every *new* dwell step, tracked with a per-episode
    high-water mark, which gives it three properties the pulse does not have:

    * the episode total is bounded by `bonus` however long the robot mills around;
    * leaving the radius resets `steps_at_goal` but not the high-water mark, so re-entering cannot
      pay twice - it is a potential, not an occupancy reward;
    * every step of braking toward the dwell is worth the same slice of `bonus`, which is the dense
      terminal gradient the pulse never gave.

    Because it is a potential (`F(s) = k * highwater(s)`) it reshapes without changing the optimal
    policy. The reward manager multiplies every term by `dt`; the divide below cancels that so the
    configured `bonus` is the actual episode total.

    The per-step price therefore follows the bar: 8.33 at a 3-step bar, 5.0 at 5, 3.125 at 8. That
    is deliberate - it is why the dwell bar is raised by hand (`GO2W_DWELL_STEPS`) and judged at each
    stage instead of being promoted automatically: v1.8 measured that an automatic 3 -> 5 promotion
    cuts the credit the policy already earns by 40 % and collapses the run within ~25 iterations.
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    steps = goal_cmd.steps_at_goal
    highwater = getattr(env, "_goal_dwell_highwater", None)
    if highwater is None or highwater.shape != steps.shape:
        highwater = torch.zeros_like(steps)
    # A new episode starts the mark from zero: the carried-over value belongs to the previous
    # episode's goal, and `steps_at_goal` was reset along with the episode.
    highwater = torch.where(env.episode_length_buf <= 1, torch.zeros_like(steps), highwater)
    new_highwater = torch.maximum(highwater, steps)
    delta = new_highwater - highwater
    env._goal_dwell_highwater = new_highwater
    per_step = bonus / max(int(goal_cmd.required_steps_at_goal), 1)
    return delta * per_step / env.step_dt


def path_deviation_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    corridor_radius: float = 0.5,
    cap: float = 1.5,
) -> torch.Tensor:
    """Penalty for straying outside a corridor around the planned path.

    Zero inside `corridor_radius` (the path may well hug a wall - that is expected and allowed), and
    clamped at `cap` metres of excess, so a large shortcut is not punished without bound. Segments
    whose neighbourhood is relaxed (`MultiPath.relax_mask`) are exempt: there the path itself is
    blocked or passes a new obstacle, so leaving it is the *correct* behaviour.

    The corridor (0.5 m in the path-aware tasks; temporarily 1.5 m in v1.2 to leave room for a
    detour) is a "do not wander / do not hold a permanent off-path lane" guard, not the mechanism
    that keeps the robot on the line: staying near the path is what earns money via
    `progress_along_path`'s payment gate. Detours around a blocked segment are exempt through
    `relax` (and paid separately by the detour reward), so the dead band no longer needs to be
    wide. A *positive* "closeness to the path" reward is deliberately absent: it would be a
    state-occupancy term (paying for standing still on the path), the shape of the goal hotel this
    task removed. `distance` is horizontal (body-frame xy) so the path-z offset on stairs does not
    count as deviation.
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    distance, _ = goal_cmd.get_reward_path_metrics()
    relax = goal_cmd.get_reward_relax_at_nearest().float()
    excess = torch.clamp(distance - corridor_radius, min=0.0, max=cap)
    return excess * (1.0 - relax)


def progress_along_path(env: ManagerBasedRLEnv, command_name: str, probability: float, per_metre: bool = False) -> torch.Tensor:
    """Reward progress made along the global path (PRM + A*, spawn to goal) since the last check.

    Args:
        env: The learning environment.
        command_name: Name of the goal command.
        probability: Probability of applying the reward this step (same random-masking pattern as
            the other goal rewards, so it isn't applied identically on every single step).
        per_metre: Divide by `step_dt` so the configured weight means "reward per metre" instead of
            "reward per metre per step". The reward manager multiplies every term by `dt`, so without
            this a weight of 1.2 pays 1.2 * 0.2 = 0.24 per metre. The v2 path metrics are in metres,
            so the B2W task enables this; the legacy percent-of-path metric leaves it off.

    Returns:
        Dense reward proportional to newly-made progress along the path (0 if no progress, or on a
        regression back towards the start - see `MultiPath.get_all_path_metrics`).
    """
    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
    _, progress = goal_cmd_generator.get_reward_path_metrics()
    if per_metre:
        progress = progress / env.step_dt
    random_mask = (torch.rand(env.num_envs, device=env.device) < probability).float()
    return progress * random_mask


def detour_path_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    per_metre: bool = True,
) -> torch.Tensor:
    """Extra progress reward along the privileged detour route on active world-path episodes.

    The reward reference already switches to the world detour path on world-path active episodes
    for `progress_along_path`; this term pays the same gated metres again so the experiment can
    amplify following the detour route (case A prop route and case B clean route) without changing
    the nominal path-following weight. Inactive or non-active episodes return zero.
    """
    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    active = goal_cmd_generator.world_path_active()
    if not bool(active.any()):
        return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    _, progress = goal_cmd_generator.get_reward_path_metrics()
    progress = torch.where(active, progress, torch.zeros_like(progress))
    if per_metre:
        progress = progress / env.step_dt
    return progress


def backward_movement_penalty(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Small penalty for backward movement as a regularization term.

    Args:
        env: The learning environment.
        asset_cfg: The name of the robot asset.

    Returns:
        Penalty [0, +1] based on backward velocity (to be used with negative weight).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # compute the penalty
    forward_velocity = asset.data.root_lin_vel_b[:, 0]
    # Only penalize negative forward velocity (backward movement)
    backward_velocity = torch.clamp(-forward_velocity, min=0.0, max=1.0)
    return backward_velocity


def episode_time_out(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Return one for environments whose episode horizon ends on this step.

    This is intentionally distinct from the generic ``termination_manager.time_outs``
    signal: successful early termination and terrain fall are also marked as time-outs
    in the task config, but they must not receive this additional penalty.
    """
    return (env.episode_length_buf >= env.max_episode_length).float()


# --- Go2W helpers ported from sru-learning (additive; path-aware code preserved) ---

def progress_to_goal(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    ignore_when_relaxed: bool = False,
) -> torch.Tensor:
    """Potential-based dense reward for progress toward the goal.

    Returns positive reward proportional to distance reduction per unit time.
    Handles episode resets by zeroing progress for newly-reset environments.
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    current_dist = torch.norm(goal_cmd._get_unscaled_command()[:, :2], dim=1)

    # Lazy-initialize state tensor on the env (persists across steps within an episode)
    if not hasattr(env, "_progress_prev_dist"):
        env._progress_prev_dist = current_dist.clone()
        return torch.zeros_like(current_dist)

    progress = env._progress_prev_dist - current_dist
    env._progress_prev_dist = current_dist.clone()

    # Zero out progress for environments that just reset (avoids spurious reward from stale state)
    just_reset = env.episode_length_buf <= 1
    if just_reset.any():
        progress[just_reset] = 0.0

    # Clamp progress to avoid numerical spikes
    progress = torch.clamp(progress, min=-1.0, max=1.0)
    if ignore_when_relaxed and detour_reward_enabled():
        progress = progress * (1.0 - goal_cmd.get_relax_at_nearest().float())
    return progress / env.step_dt

def heading_alignment(
    env: ManagerBasedRLEnv, command_name: str = "robot_goal", distance_threshold: float = 0.5
) -> torch.Tensor:
    """Reward for facing toward the goal in robot body frame.

    Returns cos(angle between robot forward axis and direction to goal).
    Range: [-1, 1]. Positive when facing goal, negative when facing away.
    Fades to 0 inside goal radius to prevent spinning singularity.
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    # goal_command_body[:, 0] is the X component of the unit direction vector in body frame
    cos_heading = goal_cmd.goal_command_body[:, 0]
    cos_heading = torch.clamp(cos_heading, min=-1.0, max=1.0)

    # Fade out heading alignment inside goal zone to prevent singularity spinning
    dist = torch.norm(goal_cmd._get_unscaled_command()[:, :2], dim=1)
    fade = torch.clamp((dist - 0.2) / max(distance_threshold - 0.2, 1e-4), min=0.0, max=1.0)
    return fade * cos_heading

def heading_progress_to_path(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    lookahead_m: float = 1.5,
    fade_distance_m: float = 1.0,
    max_step_rad: float = 0.2,
) -> torch.Tensor:
    """R2 dispatch: legacy by default, blocked-relax freezing when explicitly enabled."""
    if not detour_reward_enabled():
        return _heading_progress_to_path_legacy(
            env, command_name, lookahead_m, fade_distance_m, max_step_rad
        )
    return _heading_progress_to_path_detour(
        env, command_name, lookahead_m, fade_distance_m, max_step_rad
    )


def _heading_progress_to_path_legacy(
    env: ManagerBasedRLEnv,
    command_name: str,
    lookahead_m: float,
    fade_distance_m: float,
    max_step_rad: float,
) -> torch.Tensor:
    """Potential-shaped reward for turning the body towards the *path tangent*.

    Why a potential: the path-progress terms are pure position signals - turning in place moves the
    robot nowhere, so they give the heading exactly zero gradient. With no term paying for alignment,
    the only heading optimum left in the reward table is `progress` (facing the goal), which is why
    the policy froze or reversed instead of turning when the path started behind it (P0 diagnosis
    D4/D5). A *state-occupancy* fix (pay while facing the path) would just be another farmable term,
    so this pays the **decrease** in heading error instead.

    The error is measured to the point `lookahead_m` ahead on the path (the last of
    `get_path_local`'s samples, whose default sampling includes the degenerate point on the robot).

    **The paid quantity is a bounded integrator, not `prev - err` clamped.** The first version paid
    `clamp(prev - err, +-max_step_rad)` and reset `prev := err` every step. That is *not* a potential:
    a large *rise* in the error costs at most one clamped step, while the recovery that follows is
    paid in full, so a policy that makes the error jump (easy at corners, and around the goal where
    the carrot sits at the path end) earns net positive - the v1.1 run collected **15.4 per episode**
    against a theoretical bound of pi, and the extra income made orbiting the goal more profitable
    than finishing (success rate 0.62 -> 0.10).

    Keeping a reference that only moves by the amount actually paid makes the episode total exactly
    `ref_0 - ref_T`, and clamping that reference to `[0, pi]` bounds it to `[-pi, pi]` while every
    single step still pays at most `max_step_rad`.

    **The fade multiplies the state, never the payment.** v1.2 paid `fade * delta` while integrating
    the unfaded error, so the total was `sum(fade_t * delta_t) != ref_0 - ref_T`: an error grown
    inside the fade radius is charged at a discount and repaired outside it at full price, and the
    total then drifts with the time spent near the goal (same start and end state, 121 / 181 / 301
    steps: 1.29 / 1.41 / 1.67 paid against 1.20 of true change; closing ten laps around the goal with
    zero true change paid -1.39 instead of 0). Folding it into the integrated state restores the
    telescoping at any length and gives the approach shaping inside the radius for free.
    """
    import math  # noqa: PLC0415

    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    local = goal_cmd.get_reward_path_local(lookahead_m, None, True, False)
    direction = local[:, -1, :2]
    err = torch.atan2(direction[:, 1], direction[:, 0]).abs()  # [0, pi]

    # Heading matters less the closer the goal is: the fade keeps the term from fighting the goal
    # attraction in the terminal region. It belongs on the *state* (see the docstring).
    dist_goal = torch.norm(goal_cmd._get_unscaled_command()[:, :2], dim=1)
    fade = torch.clamp(dist_goal / max(fade_distance_m, 1e-6), 0.0, 1.0)
    q = fade * err  # in [0, pi]: err is, and fade <= 1

    ref = getattr(env, "_prev_path_heading_err", None)
    if ref is None or ref.shape != err.shape:
        # First call (or a different env batch): nothing has been paid yet, so anchor the reference.
        env._prev_path_heading_err = q.clone()
        return torch.zeros_like(err)

    delta = torch.clamp(ref - q, -max_step_rad, max_step_rad)
    ref = torch.clamp(ref - delta, 0.0, math.pi)
    # A new episode re-anchors the reference to the live state: the carried-over value belongs to the
    # previous episode's path and would otherwise pay (or charge) a spurious jump.
    fresh = env.episode_length_buf <= 1
    ref = torch.where(fresh, q, ref)
    delta = torch.where(fresh, torch.zeros_like(delta), delta)
    env._prev_path_heading_err = ref

    # Divided by dt so the configured weight is "reward per radian turned" - the reward manager
    # multiplies every term by dt again.
    return delta / env.step_dt


def _heading_progress_to_path_detour(
    env: ManagerBasedRLEnv,
    command_name: str,
    lookahead_m: float,
    fade_distance_m: float,
    max_step_rad: float,
) -> torch.Tensor:
    """R2 heading potential with its reference frozen in the relaxed blocked neighbourhood."""
    import math  # noqa: PLC0415

    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    local = goal_cmd.get_reward_path_local(lookahead_m, None, True, False)
    direction = local[:, -1, :2]
    err = torch.atan2(direction[:, 1], direction[:, 0]).abs()
    relax = goal_cmd.get_reward_relax_at_nearest().bool()

    dist_goal = torch.norm(goal_cmd._get_unscaled_command()[:, :2], dim=1)
    fade = torch.clamp(dist_goal / max(fade_distance_m, 1e-6), 0.0, 1.0)
    q = fade * err

    ref = getattr(env, "_prev_path_heading_err", None)
    if ref is None or ref.shape != err.shape:
        env._prev_path_heading_err = q.clone()
        env._prev_path_relax = relax.clone()
        return torch.zeros_like(err)

    prev_relax = getattr(env, "_prev_path_relax", relax)
    delta = torch.clamp(ref - q, -max_step_rad, max_step_rad)
    ref = torch.clamp(ref - delta, 0.0, math.pi)
    hold = relax | (prev_relax & ~relax)
    ref = torch.where(hold, q, ref)
    delta = torch.where(hold, torch.zeros_like(delta), delta)
    fresh = env.episode_length_buf <= 1
    ref = torch.where(fresh, q, ref)
    delta = torch.where(fresh, torch.zeros_like(delta), delta)
    env._prev_path_heading_err = ref
    env._prev_path_relax = relax.clone()
    return delta / env.step_dt


def velocity_at_goal_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "robot_goal",
    distance_threshold: float = 0.5,
) -> torch.Tensor:
    """Penalize base linear and angular velocity when inside the goal radius.

    Encourages the robot to decelerate and come to a complete, stable stop at the goal.
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    dist = torch.norm(goal_cmd._get_unscaled_command()[:, :2], dim=1)
    at_goal = (dist < distance_threshold).float()

    asset: Articulation = env.scene[asset_cfg.name]
    lin_vel_2d = torch.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    ang_vel_z = torch.abs(asset.data.root_ang_vel_b[:, 2])

    return at_goal * (lin_vel_2d + 0.5 * ang_vel_z)

def standstill_penalty(env: ManagerBasedRLEnv, command_name: str = "robot_goal") -> torch.Tensor:
    """Return 1.0 per step while the episode's last motion window went nowhere (v1.5-F3c).

    Freezing is a stable attractor, not an accident: a crash costs -50 *now*, while a timeout costs
    -50 after 450 steps - worth about -32 today at gamma = 0.999. So whenever the policy expects to
    crash on what it sees (a stair riser, a door jamb), waiting out the horizon beats trying.
    Measured on v1p4: every timeout is a frozen episode, half of the stairs episodes never move, and
    shuffling the depth image removes all of them
    (`docs/reports/v1p4_freeze_diagnosis_2026-11-30.md`).

    F3 measured the instantaneous base velocity (5 consecutive steps under 0.1 m/s and 0.15 rad/s)
    and fired exactly zero times in 1.4M env-steps across two runs. The reason is structural: the
    actions are velocity commands scaled by 1.5 m/s, so at the warm start's exploration noise (std
    ~0.9, and 0.37 even at the end of v1p4) the sampled command dithers far above 0.1 m/s and the
    robot is never *momentarily* still. A freeze lives in the mean policy, which a sampled rollout
    cannot show. F3b therefore integrates: the command term closes a
    `standstill_window_s` window every few steps, and flags the ones whose net displacement and net
    yaw change stayed below the same thresholds scaled by time. The goal radius stays exempt, so the
    v1.4 "stop and hold" terminal is untouched.

    Args:
        env: The learning environment.
        command_name: Name of the goal command, which owns the window state.

    Returns:
        1.0 for each environment currently penalised, 0.0 otherwise (multiply by a negative weight).
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    return goal_cmd.standstill_active


def blocked_standstill_penalty(
    env: ManagerBasedRLEnv, command_name: str = "robot_goal"
) -> torch.Tensor:
    """R3 extra standstill cost inside the relaxed blocked neighbourhood."""
    objective = torch.zeros(env.num_envs, device=env.device)
    if not detour_reward_enabled():
        return objective
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    return goal_cmd.standstill_active * goal_cmd.get_relax_at_nearest().float()


def rejoin_bonus(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    bonus: float = 0.5,
    min_block_steps: int = 2,
    min_advance_m: float = 0.1,
) -> torch.Tensor:
    """R4: small, once-per-episode bonus after actually advancing past a blocked segment.

    The event is `nearest_passable` invalid -> valid with `s_track` advanced beyond the entry
    arc length. Requiring both conditions avoids paying for merely stepping into the relaxed
    neighbourhood, and the per-episode cap (`bonus`) prevents oscillating across the block from
    farming it. The function returns `bonus / dt` on the event; the reward manager's `dt`
    multiplication makes the configured `bonus` the actual episode total.
    """
    objective = torch.zeros(env.num_envs, device=env.device)
    if not detour_reward_enabled() or bonus <= 0.0:
        return objective
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    pm = getattr(goal_cmd, "paths_manager", None)
    if pm is None:
        return objective

    blocked = ~pm.get_nearest_passable()
    s_track = pm.s_track
    fresh = env.episode_length_buf <= 1

    state = getattr(env, "_rejoin_state", None)
    if state is None or state["was_blocked"].shape != blocked.shape:
        state = {
            "was_blocked": torch.zeros_like(blocked),
            "entry_s": s_track.clone(),
            "block_steps": torch.zeros_like(s_track),
            "paid": torch.zeros_like(s_track),
        }
        env._rejoin_state = state

    was = torch.where(fresh, torch.zeros_like(state["was_blocked"]), state["was_blocked"])
    entry_s = torch.where(fresh, s_track, state["entry_s"])
    block_steps = torch.where(fresh, torch.zeros_like(state["block_steps"]), state["block_steps"])
    paid = torch.where(fresh, torch.zeros_like(state["paid"]), state["paid"])

    start = blocked & ~was
    entry_s = torch.where(start, s_track, entry_s)
    block_steps = torch.where(
        start, torch.ones_like(block_steps), torch.where(blocked, block_steps + 1.0, block_steps)
    )
    rejoin = (
        was
        & ~blocked
        & (block_steps >= float(min_block_steps))
        & (s_track > entry_s + float(min_advance_m))
        & (paid < float(bonus))
    )
    event = rejoin.float()
    state["was_blocked"] = blocked.clone()
    state["entry_s"] = entry_s
    state["block_steps"] = block_steps
    state["paid"] = paid + event * float(bonus)
    # The world-path active episodes use WorldPathTracker's continuous progress along the
    # privileged detour route; the nominal-path tracker is diagnostic there and its R1
    # settlement is NOT paid as reward. Keep R4 on those episodes as a one-per-episode completion
    # signal (the detector still reads the nominal invalid->valid transition). Only suppress R4
    # on non-world-path episodes when the same rejoin event was already paid by R1 settlement.
    active_fn = getattr(goal_cmd, "world_path_active", None)
    world_active = (
        active_fn().to(device=env.device, dtype=torch.bool)
        if active_fn is not None
        else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    )
    settlement_paid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    settlement_fn = getattr(pm, "get_last_settlement_diagnostics", None)
    if settlement_fn is not None:
        _, jump_paid, _ = settlement_fn()
        if torch.is_tensor(jump_paid):
            settlement_paid = (jump_paid.to(device=env.device) > 0.0) & ~world_active
    return event * float(bonus) / env.step_dt * (~settlement_paid).float()


def reach_goal_direct(
    env: ManagerBasedRLEnv, command_name: str = "robot_goal", distance_threshold: float = 0.5
) -> torch.Tensor:
    """Definite sparse bonus awarded when the robot enters the goal radius."""
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    dist = torch.norm(goal_cmd._get_unscaled_command()[:, :2], dim=1)
    return (dist < distance_threshold).float()

def time_step_cost(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Constant per-step time cost to encourage efficient travel."""
    return torch.ones(env.num_envs, device=env.device)

def gated_progress_to_goal(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    power: float = 2.0,
    distance_threshold: float = 0.5,
) -> torch.Tensor:
    """Potential-based dense reward for progress toward the goal with cosine heading gating.

    Only awards positive progress when the robot's heading aligns with the goal direction.
    Penalizes moving away from the goal unconditionally (asymmetry protection).
    Fades out gating inside distance_threshold to prevent near-goal singularity jitter.
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    goal_in_body = goal_cmd._get_unscaled_command()
    current_dist = torch.norm(goal_in_body[:, :2], dim=1)

    if not hasattr(env, "_progress_prev_dist"):
        env._progress_prev_dist = current_dist.clone()
        return torch.zeros_like(current_dist)

    progress = env._progress_prev_dist - current_dist
    env._progress_prev_dist = current_dist.clone()

    just_reset = env.episode_length_buf <= 1
    if just_reset.any():
        progress[just_reset] = 0.0

    progress = torch.clamp(progress, min=-1.0, max=1.0) / env.step_dt

    # 2D heading cosine in robot body horizontal plane
    cos_heading = goal_in_body[:, 0] / torch.clamp(current_dist, min=1e-6)
    cos_heading = torch.clamp(cos_heading, min=-1.0, max=1.0)
    gating = torch.clamp(cos_heading, min=0.0) ** power

    # Fade out gating restriction near goal (dist < distance_threshold) to prevent singularity
    fade = torch.clamp((current_dist - 0.2) / max(distance_threshold - 0.2, 1e-4), min=0.0, max=1.0)
    effective_gating = fade * gating + (1.0 - fade) * 1.0

    # Decouple positive progress (gated) from negative progress (unconditionally penalized)
    pos_reward = torch.clamp(progress, min=0.0) * effective_gating
    neg_penalty = torch.clamp(progress, max=0.0)

    return pos_reward + neg_penalty

def heading_progress_to_goal(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    distance_threshold: float = 0.5,
) -> torch.Tensor:
    """Potential-based reward for reducing absolute heading error toward the goal.

    Awards positive reward for rotating toward the goal and penalizes turning away.
    Mathematically immune to infinite spinning exploits (PBRS conservative property).
    Fades out near goal to avoid singularity spinning.
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    goal_in_body = goal_cmd._get_unscaled_command()
    current_dist = torch.norm(goal_in_body[:, :2], dim=1)

    # Compute angle error in [-pi, pi]
    heading_error = torch.atan2(goal_in_body[:, 1], goal_in_body[:, 0])
    abs_heading_err = torch.abs(heading_error)

    if not hasattr(env, "_prev_abs_heading_err"):
        env._prev_abs_heading_err = abs_heading_err.clone()
        return torch.zeros_like(abs_heading_err)

    # Reduction in heading error (positive when turning toward goal)
    heading_progress = env._prev_abs_heading_err - abs_heading_err
    env._prev_abs_heading_err = abs_heading_err.clone()

    just_reset = env.episode_length_buf <= 1
    if just_reset.any():
        heading_progress[just_reset] = 0.0

    heading_progress = torch.clamp(heading_progress, min=-1.0, max=1.0) / env.step_dt

    # Fade out inside goal radius to prevent singularity jitter
    fade = torch.clamp((current_dist - 0.2) / max(distance_threshold - 0.2, 1e-4), min=0.0, max=1.0)

    # Only activate when there is a meaningful angle error (> 0.2 rad ~ 11.5 deg)
    active_mask = (abs_heading_err > 0.2).float()

    return fade * active_mask * heading_progress

def lateral_movement_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    deadzone: float = 0.05,
) -> torch.Tensor:
    """Penalize lateral velocity using an L2 quadratic kernel with a small deadzone.

    Allows tiny natural lateral jitter/stepping (<= deadzone) without penalty,
    but imposes quadratic punishment on deliberate crab-walking / lateral drift.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    lateral_velocity = torch.abs(asset.data.root_lin_vel_b[:, 1])
    excess_lat_vel = torch.clamp(lateral_velocity - deadzone, min=0.0)
    return torch.square(excess_lat_vel)

def _compute_realtime_yaw_error(
    env: ManagerBasedRLEnv, goal_cmd: RobotNavigationGoalCommand
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute real-time yaw error and cosine directly from robot quaternion without command lag."""
    if hasattr(goal_cmd, "goal_heading_world"):
        q = env.scene["robot"].data.root_quat_w
        robot_yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        yaw_err = (goal_cmd.goal_heading_world - robot_yaw + math.pi) % (2.0 * math.pi) - math.pi
        return yaw_err, torch.cos(yaw_err)
    yaw_err = getattr(goal_cmd, "target_yaw_error", torch.zeros(env.num_envs, device=env.device))
    return yaw_err, getattr(goal_cmd, "target_yaw_cos", torch.ones_like(yaw_err))

def target_heading_alignment(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    distance_threshold: float = 1.0,
) -> torch.Tensor:
    """Reward for aligning with the final target heading when approaching the goal or in adjustment phase.

    Uses smooth distance gating: 0 when dist > distance_threshold, increasing to 1.0 as dist -> 0.
    Once the robot enters the goal circle and starts adjusting orientation, gate is locked at 1.0.
    Uses non-negative half-wave cosine mapping [0, 1]:
    - Exactly aligned (0 deg): 1.0
    - Perpendicular (90 deg): 0.5
    - Opposite (180 deg): 0.0
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    dist = torch.norm(goal_cmd._get_unscaled_command()[:, :2], dim=1)
    gate = torch.clamp(1.0 - dist / distance_threshold, min=0.0, max=1.0)
    is_adjusting = getattr(goal_cmd, "is_adjusting_heading", None)
    if is_adjusting is not None:
        gate = torch.where(is_adjusting, torch.ones_like(gate), gate)

    _, cos_yaw = _compute_realtime_yaw_error(env, goal_cmd)
    heading_reward = 0.5 * (1.0 + cos_yaw)
    return gate * heading_reward

def target_heading_terminal_outcome(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    success_bonus: float = 30.0,
    fail_penalty: float = 15.0,
) -> torch.Tensor:
    """Award terminal bonus for successful heading alignment and penalty for dwell timeout.

    Note: IsaacLab's RewardManager implicitly scales all term returns by env.step_dt (0.1s).
    To ensure that the agent receives genuine net return of +success_bonus and -fail_penalty,
    we divide by env.step_dt so that value = (bonus / dt) * dt = bonus.
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    outcome = getattr(goal_cmd, "heading_terminal_outcome", None)
    if outcome is None:
        return torch.zeros(env.num_envs, device=env.device)
    reward = torch.zeros_like(outcome)
    dt = getattr(env, "step_dt", 0.1)
    eff_success = success_bonus / max(1e-4, dt)
    eff_fail = fail_penalty / max(1e-4, dt)
    reward[outcome > 0.5] = eff_success
    reward[outcome < -0.5] = -eff_fail
    return reward

def target_yaw_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "robot_goal",
    distance_threshold: float = 1.0,
) -> torch.Tensor:
    """Potential-based reward for reducing absolute target yaw error when approaching the goal.

    Awards positive reward when rotating toward the target heading and penalizes turning away.
    Smoothly gates in as dist < distance_threshold.
    Mathematically conservative (telescoping sum), immune to spinning exploits.
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    dist = torch.norm(goal_cmd._get_unscaled_command()[:, :2], dim=1)
    gate = torch.clamp(1.0 - dist / distance_threshold, min=0.0, max=1.0)

    yaw_err, _ = _compute_realtime_yaw_error(env, goal_cmd)
    abs_yaw_err = torch.abs(yaw_err)

    if not hasattr(env, "_prev_target_yaw_err"):
        env._prev_target_yaw_err = abs_yaw_err.clone()
        return torch.zeros_like(abs_yaw_err)

    progress = env._prev_target_yaw_err - abs_yaw_err
    env._prev_target_yaw_err = abs_yaw_err.clone()

    just_reset = env.episode_length_buf <= 1
    if just_reset.any():
        progress[just_reset] = 0.0

    progress = torch.clamp(progress, min=-1.0, max=1.0) / env.step_dt

    return gate * progress

def velocity_at_goal_heading_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "robot_goal",
    distance_threshold: float = 0.5,
    heading_tolerance: float = 0.1745,
) -> torch.Tensor:
    """Penalize base velocity in goal circle, decoupling linear vs angular velocity.

    Always penalizes linear velocity inside distance_threshold to encourage stopping.
    Penalizes angular velocity ONLY when heading is already aligned within heading_tolerance,
    allowing the robot to freely rotate in place to align with the target heading.
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    dist = torch.norm(goal_cmd._get_unscaled_command()[:, :2], dim=1)
    at_goal = (dist < distance_threshold).float()

    asset: Articulation = env.scene[asset_cfg.name]
    lin_vel_2d = torch.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    ang_vel_z = torch.abs(asset.data.root_ang_vel_b[:, 2])

    yaw_err, _ = _compute_realtime_yaw_error(env, goal_cmd)
    heading_aligned = (torch.abs(yaw_err) < heading_tolerance).float()

    return at_goal * (lin_vel_2d + 0.5 * heading_aligned * ang_vel_z)

def velocity_at_goal_linear_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "robot_goal",
    distance_threshold: float = 0.5,
    speed_deadzone: float = 0.2,
) -> torch.Tensor:
    """Penalize excessive linear velocity inside goal radius to promote stable braking.

    Leaves angular velocity completely unpenalized so the robot is free to rotate in place.
    """
    goal_cmd: RobotNavigationGoalCommand = env.command_manager.get_term(command_name)
    dist = torch.norm(goal_cmd._get_unscaled_command()[:, :2], dim=1)
    at_goal = (dist < distance_threshold).float()

    asset: Articulation = env.scene[asset_cfg.name]
    lin_vel_2d = torch.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    excess_lin_vel = torch.clamp(lin_vel_2d - speed_deadzone, min=0.0)

    return at_goal * excess_lin_vel
