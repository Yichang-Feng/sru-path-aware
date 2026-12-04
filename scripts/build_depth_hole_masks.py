#!/usr/bin/env python3
"""Build the real depth-hole mask library used by the training-time hole augmentation.

Sources
-------
- The current deployment's RealSense session (2026-12-03 stairs_down), whose 64x40 depth
  frames were already extracted by the stairs analysis into `depth64.npz`. These masks were
  recorded with the same camera pose/intrinsics the v1.6 Go2W env now uses, so they are the
  primary source.
- The older door-diagnostics RealSense sessions (2026-11-10/18/19). They used an earlier mount
  (base_link -> camera_link at (0.34, 0, 0.25), no pitch), so their hole locations do not line up
  with the current view. v1.7 re-projects their rows by world elevation into the training mount
  (see `row_remap` below); without that the long-corridor void lands on the 1-10 m floor instead of
  on the far field, i.e. on top of low obstacles 2-5 m ahead.

Output
------
`sru-navigation-sim/isaaclab_nav_task/navigation/assets/data/depth_masks/hole_masks_64x40.npz`
with:
  masks      bool [N, 40, 64]   True = invalid (depth <= 0)
  zero_frac  float32 [N]
  group      int8 [N]           0 = stairs (current mount), 1 = door (older mount, remapped)
  session    int16 [N]          index into the session list for that group
  frame      int32 [N]          frame index inside the session
  group_names object [2]        ["stairs", "door"]
  recorded_pitch_deg float32 [N]  camera pitch of the recording (0 door, 16 stairs), for a future
                                  per-episode re-projection under camera-pose randomisation

Run:
  ~/miniforge3/envs/sru-pathaware/bin/python scripts/build_depth_hole_masks.py
"""

from __future__ import annotations

import glob
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(
    ROOT, "sru-navigation-sim", "isaaclab_nav_task", "navigation", "assets", "data",
    "depth_masks", "hole_masks_64x40.npz",
)
DOOR_ROOT = os.path.expanduser("~/sru-navigation-learning/door_diagnostics")
STAIRS_NPZ = os.path.join(
    ROOT, "sru-pathaware-deploy", "analysis", "stairs_20261203_run2", "depth64.npz"
)

# 64x40 intrinsics after the deployment's 848x480 -> 64x40 resize. Both the stairs and the door
# sessions used the same RealSense and the same resize, so only the *mount* differs.
CAM_FY_64x40 = 35.61358133951823
CAM_CY_64x40 = 20.370235443115234

# v1.7: the mask rows only mean something relative to a camera pitch, and the two sources were
# recorded at different mounts.
#   stairs (2026-12-03) - current deployment mount, 0.498 m, 16 deg down + 3.5 deg roll.
#   door   (2026-11-xx) - older mount, base_link + (0.34, 0, 0.25), no pitch.
# Replaying a door mask as-is under the 16 deg-down training camera moves the corridor void from
# the far field (rows 0-12, where it belongs) onto the 1-10 m floor (rows 10-31), i.e. exactly onto
# the band where a low obstacle 2-5 m ahead appears. The remap below re-projects each door mask by
# world elevation so its holes land where the same scene would appear in the training camera.
CURRENT_MOUNT_PITCH_DEG = 16.0
DOOR_MOUNT_PITCH_DEG = 0.0


def row_remap(src_pitch_deg: float, dst_pitch_deg: float) -> list[int]:
    """Source row -> destination row for the same world elevation, both cameras at 64x40."""
    src = math.radians(src_pitch_deg)
    dst = math.radians(dst_pitch_deg)
    out = []
    for r in range(40):
        elevation = math.atan((CAM_CY_64x40 - r) / CAM_FY_64x40) - src
        r_dst = CAM_CY_64x40 - CAM_FY_64x40 * math.tan(elevation + dst)
        out.append(int(round(min(39.0, max(0.0, r_dst)))))
    return out


def remap_mask_rows(mask: np.ndarray, mapping: list[int]) -> np.ndarray:
    """Scatter `mask` rows through `mapping` (many-to-one: a hole can land on the same row twice)."""
    out = np.zeros_like(mask)
    for r_src, r_dst in enumerate(mapping):
        out[r_dst] |= mask[r_src]
    return out


def main() -> None:
    masks: list[np.ndarray] = []
    fracs: list[float] = []
    groups: list[int] = []
    sessions: list[int] = []
    frames: list[int] = []
    pitches: list[float] = []

    # Current-mount stairs session: one 64x40 depth per recorded frame.
    if os.path.isfile(STAIRS_NPZ):
        z = np.load(STAIRS_NPZ)
        for k in z.files:
            d = np.asarray(z[k], dtype=np.float32)
            m = d <= 0.0
            if m.any():
                masks.append(m)
                fracs.append(float(m.mean()))
                groups.append(0)
                sessions.append(0)
                frames.append(int(k))
                pitches.append(CURRENT_MOUNT_PITCH_DEG)
        print(f"stairs: {sum(1 for g in groups if g == 0)} frames from {STAIRS_NPZ}")
    else:
        print(f"[warn] missing stairs npz: {STAIRS_NPZ}")

    # Older door sessions: re-projected into the current mount (shape diversity at the right rows).
    door_map = row_remap(DOOR_MOUNT_PITCH_DEG, CURRENT_MOUNT_PITCH_DEG)
    door_sessions = sorted(glob.glob(os.path.join(DOOR_ROOT, "session_*_realsense")))
    before: list[float] = []
    for si, session in enumerate(door_sessions):
        files = sorted(glob.glob(os.path.join(session, "depth", "frame_*_depth_40x64.npy")))
        kept = 0
        for p in files:
            d = np.load(p).astype(np.float32)
            m = d <= 0.0
            if not m.any():
                continue
            before.append(float(m.mean()))
            m = remap_mask_rows(m, door_map)
            masks.append(m)
            fracs.append(float(m.mean()))
            groups.append(1)
            sessions.append(si)
            frames.append(int(os.path.basename(p).split("_")[1]))
            pitches.append(DOOR_MOUNT_PITCH_DEG)
            kept += 1
        print(f"door {os.path.basename(session)}: {kept}/{len(files)} frames with holes")

    if not masks:
        raise SystemExit("no masks collected")

    if before:
        print(
            f"door remap {DOOR_MOUNT_PITCH_DEG:.0f} deg -> {CURRENT_MOUNT_PITCH_DEG:.0f} deg: "
            f"mean zero_frac {np.mean(before):.3f} -> {np.mean(fracs[len(fracs) - len(before):]):.3f}"
        )

    arr = np.stack(masks).astype(bool)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(
        OUT,
        masks=arr,
        zero_frac=np.asarray(fracs, dtype=np.float32),
        group=np.asarray(groups, dtype=np.int8),
        session=np.asarray(sessions, dtype=np.int16),
        frame=np.asarray(frames, dtype=np.int32),
        group_names=np.asarray(["stairs", "door"], dtype=object),
        recorded_pitch_deg=np.asarray(pitches, dtype=np.float32),
    )
    print(f"wrote {OUT}")
    print(f"  masks {arr.shape}, size {os.path.getsize(OUT)/1e6:.2f} MB")
    for g, name in ((0, "stairs"), (1, "door")):
        idx = np.where(np.asarray(groups) == g)[0]
        if idx.size:
            f = np.asarray(fracs)[idx]
            print(
                f"  {name}: n={idx.size} zero_frac mean={f.mean():.3f} "
                f"p90={np.percentile(f, 90):.3f} p99={np.percentile(f, 99):.3f} max={f.max():.3f} "
                f"severe(>0.3)={(f > 0.3).sum()}"
            )


if __name__ == "__main__":
    main()
