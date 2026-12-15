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


def world_path_enabled() -> bool:
    """Whether the privileged world-valid reference path is enabled (2026-12-14 changes 2/3).

    When on: the full spawn->goal H_world route computed at prop placement is used by the critic's
    path observation and by the progress/deviation/heading reward reference. The actor keeps the
    stale, noisy local path (deployment sees the old map). Default off keeps every existing layout
    bit-for-bit.
    """
    return os.environ.get("GO2W_WORLD_PATH", "0").strip().lower() in TRUE_VALUES


def detour_progress_weight() -> float:
    """Extra reward weight (per metre) for progress along the privileged detour route.

    `GO2W_DETOUR_PROGRESS_WEIGHT` (default unset/0 = disabled). On world-path active episodes
    (`GO2W_WORLD_PATH=1`), `progress_along_path` already pays 1.2/m along the detour route; this
    term adds a configurable second payment on the same gated progress so detour-following can be
    amplified without changing the nominal path-following weight.
    """
    raw = os.environ.get("GO2W_DETOUR_PROGRESS_WEIGHT", "").strip()
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"GO2W_DETOUR_PROGRESS_WEIGHT must be numeric, got {raw!r}.") from exc
