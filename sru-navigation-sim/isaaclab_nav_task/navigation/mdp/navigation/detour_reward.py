"""Feature switch for the autonomous-detour reward semantics."""

from __future__ import annotations

import os


TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def detour_reward_enabled() -> bool:
    """Return whether R1-R3 semantics are enabled.

    Default is off. The switch is intentionally read from the environment by both the path manager
    and reward functions so a process that does not opt in follows the legacy code paths.
    """
    return os.environ.get("GO2W_DETOUR_REWARD", "0").strip().lower() in TRUE_VALUES


def episode_blocker_prop_enabled() -> bool:
    """Whether a per-episode physical blocker should be placed after path generation."""
    return os.environ.get("GO2W_BLOCKER_MODE", "off").strip().lower() == "episode_prop"
