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


DEFAULT_BLOCKER_SIZES_M = (0.2, 0.35, 0.5, 0.6, 0.8, 1.2, 1.6, 2.0)
"""Footprint-side size classes (m) of the per-episode kinematic blocker.

The old fixed blocker was 0.6 x 0.6 x 0.8 m. One pre-spawned kinematic cuboid per class is kept
per environment (raycast meshes and PhysX colliders cannot be rescaled safely mid-simulation), and
each episode picks a class uniformly at reset; the height keeps the original 0.6:0.8 aspect
(height = side * 4/3). Override with ``GO2W_BLOCKER_SIZES="0.3,0.6,1.0,1.5,2.0"``.
"""


def blocker_placement_attempts() -> int:
    """How many size classes one episode-prop placement attempt may try (default 1).

    The first drawn class is unchanged; if its footprint/side-clearance/local-detour gate rejects
    every vertex, the remaining draws try further classes before giving up. This raises the
    realized blocker-episode fraction without changing the underlying path gate.
    """
    raw = os.environ.get("GO2W_BLOCKER_PLACEMENT_ATTEMPTS", "").strip()
    if not raw:
        return 1
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"GO2W_BLOCKER_PLACEMENT_ATTEMPTS must be an integer, got {raw!r}.") from exc
    if value < 1:
        raise ValueError(f"GO2W_BLOCKER_PLACEMENT_ATTEMPTS must be >= 1, got {value}.")
    return value


def blocker_size_classes() -> tuple[float, ...]:
    """Return the sorted blocker footprint side classes in metres."""
    raw = os.environ.get("GO2W_BLOCKER_SIZES", "").strip()
    if not raw:
        return DEFAULT_BLOCKER_SIZES_M
    try:
        values = tuple(sorted({float(part) for part in raw.replace(";", ",").split(",") if part.strip()}))
    except ValueError as exc:
        raise ValueError(f"GO2W_BLOCKER_SIZES must be comma-separated metres, got {raw!r}.") from exc
    if not values or any(v <= 0.0 for v in values):
        raise ValueError(f"GO2W_BLOCKER_SIZES must contain positive values, got {raw!r}.")
    return values


def blocker_height_m(side_m: float) -> float:
    """Blocker height for a footprint side, preserving the original 0.6:0.6:0.8 aspect."""
    return float(side_m) * (0.8 / 0.6)


def blocker_asset_name(class_index: int) -> str:
    """Scene key / prim-name suffix of the pre-spawned blocker class."""
    return f"episode_blocker_s{class_index}"
