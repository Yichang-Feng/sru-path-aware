# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT


from __future__ import annotations

import math
from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

from isaaclab.managers import CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg
from .goal_commands import RobotNavigationGoalCommand
from .path_generator import GlobalPathConfig
from .prm import PrmConfig


"""
Base command generator.
"""

@configclass
class RobotNavigationGoalCommandCfg(CommandTermCfg):
    """Configuration for the robot goal command generator."""

    class_type: type = RobotNavigationGoalCommand

    asset_name: str = MISSING
    """Name of the asset in the environment for which the commands are generated."""

    robot_to_goal_line_vis: bool = True
    """If true, visualize the line from the robot to the goal."""

    path_cfg: GlobalPathConfig = GlobalPathConfig()
    """Configuration for the global path (PRM + A*) generated from spawn to goal."""

    prm_cfg: PrmConfig = PrmConfig()
    """Configuration for the per-terrain-tile probabilistic roadmap the path is planned over."""

    focus_goal_prob: float = 0.0
    """Share of episodes whose goal is drawn from the terrain's focus region (v1.5-F).

    Focus cells are the stair platforms. On those episodes the spawn is drawn from outside the
    region, so the planned path has to climb a staircase. 0.0 keeps the legacy distribution.
    """

    descent_goal_prob: float = 0.0
    """Share of episodes that run *down* the staircase (viewing/diagnostics only, default off).

    The mirror image of ``focus_goal_prob``: the spawn is drawn on the focus region (the stair
    platform) and the goal outside it, so the only way to the goal is down the stairs. Training
    leaves this at 0.0 - the learning distribution is ascent-only - but a Play/View task can set it
    to inspect descending behaviour on the same staircase geometry.
    """

    door_cross_prob: float = 0.0
    """Share of narrow-door episodes forced to cross the wall through the opening (v1.6-D).

    The door tile is one full-width wall with a single 1.1 m opening at its centre. Random goal and
    spawn sampling put the two endpoints on opposite sides only about half the time (measured 17/30),
    so in the rest the door is scenery and the episode is a straight line. Where this share applies,
    the two endpoints are placed analytically on opposite sides instead, in one of four scenarios
    drawn uniformly: straight through, 90-degree turn *before* the opening, 90-degree turn *after*
    it, or both (a Z). Left and right are randomised, and so is the crossing direction, so the robot
    sees the opening from either side. 0.0 keeps the legacy distribution; tiles without a door are
    unaffected either way.
    """

    door_cross_axial_m: tuple[float, float] = (3.0, 6.0)
    """Distance from the door plane to each endpoint along the crossing axis (metres)."""

    door_cross_lateral_m: tuple[float, float] = (3.0, 6.0)
    """Distance off the door axis for the turn scenarios' offset endpoint (metres)."""

    required_steps_at_goal: int | None = None
    """Manual dwell bar override, in consecutive stopped steps (v1.8 rev 4).

    ``None`` derives the bar from the spec (``GOAL_DWELL_TIME_S / step_dt`` = 8 steps = 1.5 s), which
    is what every Play/evaluation task and B2W use. The Go2W v1.8 training task reads
    ``GO2W_DWELL_STEPS`` and assigns it here, so the bar is raised by hand between runs instead of
    being promoted automatically: an automatic promotion cuts `goal_dwell_progress`'s per-step price
    by `1 - old/new` (40 % for 3 -> 5, 62.5 % for 3 -> 8) and was measured to collapse training
    within ~25 iterations. Advancing by hand means each stage can be judged by a deterministic
    evaluation before the price drops again.
    """

    standstill_window_s: float = 2.0
    """Window over which net motion is measured for the standstill state (v1.5-F3c).
    A freeze is a property of the *mean* policy, not of a single sampled step: at the exploration
    noise the warm start runs with, the robot never holds still for a decision step. Net displacement
    over a window is the same quantity the evaluation measures (`freeze_frac`), integrated so that
    the zero-mean dither of the sampled actions cancels.
    """

    standstill_displacement_m: float = 0.25
    """Net displacement below which a window counts as "did not move" (0.125 m/s over 2 s)."""

    standstill_yaw_rad: float = 0.3
    """Net yaw change below which a window counts as "did not turn" (0.15 rad/s over 2 s)."""

    standstill_goal_radius_m: float = 0.8
    """Inside this distance from the goal, not moving is the terminal, not a freeze - exempt."""

