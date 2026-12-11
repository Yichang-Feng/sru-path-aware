# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Common functions that can be used to activate certain terminations.

The functions can be passed to the :class:`isaaclab.managers.TerminationTermCfg` object to enable
the termination introduced by the function.
"""

from __future__ import annotations

import os

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_inv, yaw_quat, quat_mul, euler_xyz_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand


def euler_xyz_from_quat_wrapped(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert quaternion to Euler angles (XYZ convention) with wrapping to [-pi, pi].

    Args:
        quat: Quaternion tensor of shape (..., 4) in (w, x, y, z) format.

    Returns:
        Tuple of (roll, pitch, yaw) tensors.
    """
    roll, pitch, yaw = euler_xyz_from_quat(quat)
    # Wrap to [-pi, pi]
    roll = torch.remainder(roll + torch.pi, 2 * torch.pi) - torch.pi
    pitch = torch.remainder(pitch + torch.pi, 2 * torch.pi) - torch.pi
    yaw = torch.remainder(yaw + torch.pi, 2 * torch.pi) - torch.pi
    return roll, pitch, yaw


def time_out_navigation(
    env: "ManagerBasedRLEnv",
    goal_cmd_name: str = "robot_goal",
    distance_threshold: float = 0.5,
    strict_success: bool = False,
) -> torch.Tensor:
    """Terminate the episode when the episode length exceeds the maximum episode length.

    This also tracks success metrics by checking if the robot reached the goal before timeout.

    Args:
        strict_success: when True, a timeout only counts as success if the robot is **inside the goal
            radius on the timeout step**. The default (False) keeps the legacy rule - "entered the
            radius at any point during the episode" - which credits a robot that ran through the goal
            and kept going.
    """
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[goal_cmd_name]

    termination = env.episode_length_buf >= env.max_episode_length

    env_ids = torch.where(termination)[0]

    distance_goal = torch.norm(goal_cmd_generator._get_unscaled_command()[:, :2], dim=1)

    # update time at goal
    goal_cmd_generator.time_at_goal[distance_goal < distance_threshold] += 1 * env.step_dt

    if env_ids.numel() > 0:  # Check if env_ids is not empty
        if strict_success:
            # Under the v1.1 dwell rule a completion always ends the episode first, so **any**
            # timeout is a failure by definition. Crediting "inside the radius on the timeout step"
            # still paid for the goal-hotel behaviour: the robot orbits the goal, and ~1/3 of the
            # time it happens to be inside when the clock runs out (measured gap between the
            # success tracker and the completion bonus: 0.29 vs 0.21 in the v1 run).
            success_masks = torch.zeros_like(distance_goal, dtype=torch.bool)
            goal_cmd_generator.was_in_goal_at_timeout[distance_goal < distance_threshold] += 1.0
        else:
            success_masks = goal_cmd_generator.time_at_goal > 0.0
        value_buffer = torch.zeros_like(distance_goal)  # init with 0: Fail
        value_buffer[success_masks] = 1.0  # Success
        goal_cmd_generator.goal_reached_buffer.add(value_buffer, env_ids)

    return termination


def _stair_tread_state(env: "ManagerBasedRLEnv", robot: Articulation) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-env: is the robot base over a walkable stair tread, and how high is it above it.

    Reads the generator's `height_field_stair_mask` (treads only, walls excluded) and
    `height_field_visual` (ground height), both populated by `terrains/patches.py`. The tile
    indexing matches `goal_commands._get_terrain_indices`. Returns all-False / zero clearance when
    the terrain has no stair mask (non-maze terrains, legacy tasks).
    """
    terrain = env.scene.terrain
    mask = getattr(terrain, "_height_field_stair_mask", None)
    height = getattr(terrain, "_height_field_visual", None)
    device = robot.device
    if mask is None or height is None:
        return torch.zeros(robot.num_instances, dtype=torch.bool, device=device), torch.zeros(
            robot.num_instances, device=device
        )
    cache = getattr(terrain, "_stair_mask_cache", None)
    if cache is None or cache[0] != device:
        cache = (device, mask.to(device).bool(), height.to(device).float())
        terrain._stair_mask_cache = cache
    _, mask_d, height_d = cache

    gen = terrain.cfg.terrain_generator
    levels = terrain.terrain_levels
    types = terrain.terrain_types
    if gen.curriculum:
        tile = levels + types * gen.num_rows
    else:
        tile = levels * gen.num_cols + types
    origin = terrain.terrain_origins[levels, types]
    pos = robot.data.root_pos_w
    cell_x = ((pos[:, 0] - origin[:, 0] + gen.size[0] / 2) / gen.horizontal_scale).long()
    cell_y = ((pos[:, 1] - origin[:, 1] + gen.size[1] / 2) / gen.horizontal_scale).long()
    cell_x = cell_x.clamp_(0, mask_d.shape[1] - 1)
    cell_y = cell_y.clamp_(0, mask_d.shape[2] - 1)
    on_tread = mask_d[tile, cell_x, cell_y]
    ground_z = origin[:, 2] + height_d[tile, cell_x, cell_y] * gen.vertical_scale
    return on_tread, pos[:, 2] - ground_z


def illegal_contact_navigation(
    env: "ManagerBasedRLEnv",
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    goal_cmd_name: str = "robot_goal",
    stair_exempt_bodies: tuple[str, ...] = ("base",),
    stair_vertical_bodies: tuple[str, ...] = ("hip", "thigh"),
    stair_clearance_m: float = 0.25,
    stair_vertical_clearance_m: float = 0.18,
    stair_vertical_exempt: bool | None = None,
) -> torch.Tensor:
    """Terminate when the contact force on the sensor exceeds the force threshold.

    Stair-tread exemption: contact with the stair **surface** is not a navigation failure. The
    locomotion unavoidably brushes the step edges with the belly while climbing, and terminating
    there teaches the policy to stay off stairs. On a walkable stair tread a body from
    `stair_exempt_bodies` (the chassis) is exempt above `stair_clearance_m`.

    The v1.8-rev11 **vertical** extension - hips/thighs, or the chassis, exempt above
    `stair_vertical_clearance_m` when their contact force is vertically dominant (`|fz| > |fh|`) -
    is **opt-in** since v1.8-rev20: pass `stair_vertical_exempt=True` or set
    `GO2W_STAIR_VERTICAL_EXEMPT=1`. The default is the r3 training rule (base only), because r3
    learned its stair gait with that rule; training from scratch with the extension relaxed the
    gait (more early terminations / falls on stairs in the 2026-12-11 evals). Terrain without a
    stair mask behaves exactly as before.
    """
    if stair_vertical_exempt is None:
        stair_vertical_exempt = os.environ.get("GO2W_STAIR_VERTICAL_EXEMPT", "0") == "1"
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[goal_cmd_name]

    body_ids = sensor_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids = list(range(len(contact_sensor.body_names)))[body_ids]
    else:
        body_ids = list(body_ids)
    forces = net_contact_forces[:, :, body_ids]  # (N, H, B, 3)
    norms = torch.norm(forces, dim=-1)
    per_body = norms.amax(dim=1)  # (N, B)
    over = per_body > threshold

    body_names = getattr(contact_sensor, "body_names", None) or []
    names = [body_names[i] for i in body_ids] if body_names else []
    is_base = torch.tensor([n in stair_exempt_bodies for n in names], dtype=torch.bool, device=over.device)
    is_vertical = torch.tensor(
        [any(s in n for s in stair_vertical_bodies) for n in names], dtype=torch.bool, device=over.device
    )
    if bool((is_base | is_vertical).any()):
        on_tread, clearance = _stair_tread_state(env, env.scene["robot"])
        clear = clearance[:, None]
        exempt = on_tread[:, None] & is_base[None, :] & (clear > stair_clearance_m)
        if stair_vertical_exempt:
            # Force vector at each body's max-norm frame: direction separates a step-surface brush
            # (vertical) from a wall/riser hit (horizontal).
            arg = norms.argmax(dim=1)  # (N, B) index into the history
            n_env, n_body = arg.shape
            vec_at = forces[torch.arange(n_env, device=over.device)[:, None], arg,
                            torch.arange(n_body, device=over.device)[None, :]]
            f_h = torch.norm(vec_at[..., :2], dim=-1)
            f_z = vec_at[..., 2].abs()
            vertical = f_z > f_h
            exempt = exempt | (
                on_tread[:, None]
                & (is_base | is_vertical)[None, :]
                & vertical
                & (clear > stair_vertical_clearance_m)
            )
        termination = (over & ~exempt).any(dim=1)
    else:
        termination = over.any(dim=1)

    env_ids = torch.where(termination)[0]

    if env_ids.numel() > 0:  # Check if env_ids is not empty
        goal_cmd_generator.goal_reached_buffer.add(torch.zeros_like(termination, dtype=torch.float), env_ids)

    return termination


def large_angle_termination_navigation(
    env: "ManagerBasedRLEnv",
    threshold: float,
    goal_cmd_name: str = "robot_goal",
) -> torch.Tensor:
    """Terminate when the robot exceeds a pitch or roll angle threshold."""
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[goal_cmd_name]

    # degree to rad
    threshold_rad = threshold * torch.pi / 180.0

    robot = env.scene["robot"]
    yaw_q = yaw_quat(robot.data.root_quat_w)
    base_quat_b = quat_mul(quat_inv(yaw_q), robot.data.root_quat_w)
    robot_roll, robot_pitch, _ = euler_xyz_from_quat_wrapped(base_quat_b)

    termination = torch.logical_or(torch.abs(robot_pitch) > threshold_rad, torch.abs(robot_roll) > threshold_rad)

    env_ids = torch.where(termination)[0]

    if env_ids.numel() > 0:  # Check if env_ids is not empty
        goal_cmd_generator.goal_reached_buffer.add(torch.zeros_like(termination, dtype=torch.float), env_ids)

    return termination


def at_goal_navigation(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    distance_threshold: float = 0.5,
    goal_cmd_name: str = "robot_goal",
    reset_on_exit: bool = False,
    speed_threshold: float = 0.0,
) -> torch.Tensor:
    """Terminate the episode when the goal has been reached and held.

    With `reset_on_exit=True` the dwell counter is **consecutive**: it resets to zero the moment the
    robot leaves the radius, and the episode only ends after `required_steps_at_goal` straight steps
    inside it (1.5 s). That is the definition of "arrived" this project wants - the legacy latch
    (`time_at_goal > 0`, never reset) made brushing past the goal at full speed a success 4 s later,
    which is exactly the behaviour the policy learned to exploit.

    **`speed_threshold > 0` additionally requires the robot to be stopped** for a step to count.
    Without it "inside" alone was the whole condition, so a step spent crossing the radius at 1.6 m/s
    was worth exactly as much as a step spent standing still. v1p3 exploited precisely that: it
    entered at 1.2-1.7 m/s, braked by commanding reverse, was carried out the far side, and repeated
    - a +-0.6 m pendulum through the goal whose streak capped at 5-7 of the 8 required steps (see
    `docs/reports/v1p3_final_diagnosis_2026-11-28.md`). Gating on speed makes "stop" the thing that
    pays, which is also what the deployment wants from an inspection waypoint.

    Args:
        env: The learning environment.
        asset_cfg: The name of the robot asset.
        distance_threshold: The distance threshold to the goal.
        goal_cmd_name: The name of the goal command term.
        reset_on_exit: Use consecutive-dwell semantics (see above) instead of the legacy latch.
        speed_threshold: Body-frame linear speed below which a step counts as "stopped", in m/s.
            0.0 (the default) disables the gate, which keeps the Go2W legacy behaviour untouched.

    Returns:
        Boolean tensor indicating whether the goal is reached.
    """
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    # Extract the used quantities
    asset: Articulation = env.scene[asset_cfg.name]
    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms.get(goal_cmd_name)

    # Calculate distance to goal
    xy_error = torch.norm(goal_cmd_generator._get_unscaled_command()[:, :2], dim=1)

    # Check conditions for termination
    in_radius = xy_error < distance_threshold
    if speed_threshold > 0.0:
        speed_2d = torch.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
        in_radius = in_radius & (speed_2d < speed_threshold)

    if reset_on_exit:
        # ManagerBasedRLEnv.step() computes terminations *before* rewards, so the counter (read by
        # `goal_dwell_progress`) and the one-step pulse (read by nothing but the failure statistics)
        # are what the reward manager sees on this very step.
        steps = torch.where(
            in_radius, goal_cmd_generator.steps_at_goal + 1.0, torch.zeros_like(goal_cmd_generator.steps_at_goal)
        )
        goal_cmd_generator.steps_at_goal = steps
        goal_cmd_generator.goal_dwell_completed = steps == float(goal_cmd_generator.required_steps_at_goal)
        termination = steps >= float(goal_cmd_generator.required_steps_at_goal)
    else:
        # Legacy latched behaviour (kept for the Go2W task).
        already_at_goal = goal_cmd_generator.time_at_goal > 0.0
        at_goal = torch.logical_or(in_radius, already_at_goal)
        goal_cmd_generator.time_at_goal_in_steps[at_goal] += 1  # Increment if at goal
        termination = goal_cmd_generator.time_at_goal_in_steps > goal_cmd_generator.required_time_at_goal_in_steps

    # Update goal reached buffer if termination condition is met
    env_ids = torch.where(termination)[0]
    if env_ids.numel() > 0:  # Check if any environments have met the termination condition
        goal_cmd_generator.goal_reached_buffer.add(torch.ones_like(termination, dtype=torch.float), env_ids)

    return termination


def terrain_fall(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    fall_height_threshold: float = -1.0,
    goal_cmd_name: str = "robot_goal",
) -> torch.Tensor:
    """Terminate when the robot falls below a certain height threshold.

    This termination is triggered when the robot's z-position falls below a
    specified threshold, indicating that the robot has fallen off the terrain
    or into a deep pit.

    Args:
        env: The learning environment.
        asset_cfg: The configuration for the robot asset.
        fall_height_threshold: The z-height below which the robot is considered fallen (in meters).
            Default is -1.0m to account for pits which can be ~1.5m deep.
        goal_cmd_name: The name of the goal command term.

    Returns:
        Boolean tensor indicating whether the robot has fallen.
    """
    # Direct tensor access for z-coordinate (avoids intermediate variable allocation)
    termination = env.scene[asset_cfg.name].data.root_pos_w[:, 2] < fall_height_threshold

    # Early exit if no terminations (common case - avoids torch.where overhead)
    if not termination.any():
        return termination

    # Update goal reached buffer with failure
    goal_cmd = env.command_manager._terms.get(goal_cmd_name)
    if goal_cmd is not None:
        env_ids = termination.nonzero(as_tuple=False).squeeze(-1)
        goal_cmd.goal_reached_buffer.add(torch.zeros(env.num_envs, dtype=torch.float, device=env.device), env_ids)

    return termination

# --- Go2W helpers ported from sru-learning (additive; path-aware code preserved) ---

def time_out_with_heading_navigation(
    env: "ManagerBasedRLEnv",
    goal_cmd_name: str = "robot_goal",
    distance_threshold: float = 0.4,
    heading_threshold: float = 0.1745,  # ~10 deg
) -> torch.Tensor:
    """Terminate the episode when timeout occurs, recording success only if BOTH distance and heading match."""
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[goal_cmd_name]

    termination = env.episode_length_buf >= env.max_episode_length

    env_ids = torch.where(termination)[0]

    distance_goal = torch.norm(goal_cmd_generator._get_unscaled_command()[:, :2], dim=1)
    yaw_err = getattr(goal_cmd_generator, "target_yaw_error", torch.zeros_like(distance_goal))

    # Keep track of time spent at goal with correct heading
    at_goal_with_heading = (distance_goal < distance_threshold) & (torch.abs(yaw_err) < heading_threshold)
    if not hasattr(goal_cmd_generator, "heading_time_at_goal"):
        goal_cmd_generator.heading_time_at_goal = torch.zeros(env.num_envs, device=env.device)

    goal_cmd_generator.heading_time_at_goal[at_goal_with_heading] += 1 * env.step_dt

    # Also update legacy time_at_goal for distance-based rewards if needed
    goal_cmd_generator.time_at_goal[distance_goal < distance_threshold] += 1 * env.step_dt

    if env_ids.numel() > 0:
        # Success is strictly awarded ONLY if heading was also satisfied at the goal!
        success_masks = goal_cmd_generator.heading_time_at_goal > 0.0
        value_buffer = torch.zeros_like(distance_goal)
        value_buffer[success_masks] = 1.0
        goal_cmd_generator.goal_reached_buffer.add(value_buffer, env_ids)
        goal_cmd_generator.heading_time_at_goal[env_ids] = 0.0

    return termination

def at_goal_with_heading_navigation(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    distance_threshold: float = 0.4,
    heading_threshold: float = 0.35,  # ~20 degrees
    goal_cmd_name: str = "robot_goal",
    velocity_threshold: float = 0.45,  # Relaxed linear velocity threshold for arrival
    dwell_time_range: tuple[float, float] = (5.0, 2.0),  # Curriculum: 5.0s -> 2.0s
    curriculum_success_range: tuple[float, float] = (0.2, 0.7),  # Dynamic interpolation based on success rate
    required_align_steps: int = 3,  # Consecutive steps required to confirm alignment (0.3s)
    fixed_dwell_time: float | None = 5.0,  # Fixed generous adjustment window (e.g. 5.0s = 50 steps), overrides dynamic shrinking
) -> torch.Tensor:
    """Terminate the episode when both distance and heading criteria are met at the goal (success),
    or when the arrival adjustment window expires without aligning heading (dwell failure).

    Curriculum: When fixed_dwell_time is None, the allowed adjustment window starts at dwell_time_range[0] (5.0s)
    and automatically scales down to dwell_time_range[1] (2.0s) as success rate rises.
    When fixed_dwell_time is provided (e.g. 5.0s), it provides a constant generous window for in-place braking & alignment.
    """
    from isaaclab_nav_task.navigation.mdp.navigation.goal_commands import RobotNavigationGoalCommand
    import math

    asset: Articulation = env.scene[asset_cfg.name]
    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms.get(goal_cmd_name)

    # 1. Compute distance and real-time yaw error directly from quaternion
    xy_error = torch.norm(goal_cmd_generator._get_unscaled_command()[:, :2], dim=1)
    if hasattr(goal_cmd_generator, "goal_heading_world"):
        q = asset.data.root_quat_w
        robot_yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        yaw_err = (goal_cmd_generator.goal_heading_world - robot_yaw + math.pi) % (2.0 * math.pi) - math.pi
    else:
        yaw_err = getattr(goal_cmd_generator, "target_yaw_error", torch.zeros_like(xy_error))
    lin_vel_2d = torch.norm(asset.data.root_lin_vel_b[:, :2], dim=1)

    # 2. Check circle entry and lock one-way adjustment state (cannot be reset by boundary jitter)
    in_circle = xy_error < distance_threshold
    if hasattr(goal_cmd_generator, "is_adjusting_heading"):
        goal_cmd_generator.is_adjusting_heading |= in_circle
        is_adjusting = goal_cmd_generator.is_adjusting_heading
    else:
        is_adjusting = in_circle

    # 3. Dynamic adjustment window duration or fixed generous window
    if fixed_dwell_time is not None and fixed_dwell_time > 0:
        allowed_time_s = fixed_dwell_time
    else:
        sr = torch.mean(goal_cmd_generator.success_tracker.get_success_rate()).item()
        sr_min, sr_max = curriculum_success_range
        progress = max(0.0, min(1.0, (sr - sr_min) / max(1e-4, sr_max - sr_min)))
        allowed_time_s = dwell_time_range[0] - progress * (dwell_time_range[0] - dwell_time_range[1])
    max_dwell_steps = max(10, int(allowed_time_s / env.step_dt))

    # 4. Advance dwell counter for environments currently adjusting
    if hasattr(goal_cmd_generator, "adjust_dwell_steps"):
        goal_cmd_generator.adjust_dwell_steps[is_adjusting] += 1
        curr_dwell = goal_cmd_generator.adjust_dwell_steps
    else:
        curr_dwell = torch.zeros(env.num_envs, device=env.device)

    # 5. Check heading alignment condition
    aligned = is_adjusting & (torch.abs(yaw_err) < heading_threshold) & (lin_vel_2d < velocity_threshold)
    if hasattr(goal_cmd_generator, "align_consecutive_steps"):
        goal_cmd_generator.align_consecutive_steps[aligned] += 1
        goal_cmd_generator.align_consecutive_steps[~aligned] = 0
        consecutive_aligned = goal_cmd_generator.align_consecutive_steps
    else:
        consecutive_aligned = torch.zeros(env.num_envs, device=env.device)

    # 6. Branch A: Success Termination
    success_termination = consecutive_aligned >= required_align_steps

    # 7. Branch B: Dwell Timeout Failure Termination
    dwell_termination = is_adjusting & (curr_dwell >= max_dwell_steps) & (~success_termination)

    # Handle outcomes (recorded in buffers for metrics and reward terms)
    success_ids = torch.where(success_termination)[0]
    if success_ids.numel() > 0:
        goal_cmd_generator.goal_reached_buffer.add(torch.ones_like(success_termination, dtype=torch.float), success_ids)
        if hasattr(goal_cmd_generator, "heading_terminal_outcome"):
            goal_cmd_generator.heading_terminal_outcome[success_ids] = 1.0

    dwell_fail_ids = torch.where(dwell_termination)[0]
    if dwell_fail_ids.numel() > 0:
        goal_cmd_generator.goal_reached_buffer.add(torch.zeros_like(dwell_termination, dtype=torch.float), dwell_fail_ids)
        if hasattr(goal_cmd_generator, "heading_terminal_outcome"):
            goal_cmd_generator.heading_terminal_outcome[dwell_fail_ids] = -1.0

    return success_termination | dwell_termination
