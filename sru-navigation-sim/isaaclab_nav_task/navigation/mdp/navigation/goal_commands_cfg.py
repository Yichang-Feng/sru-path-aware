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

