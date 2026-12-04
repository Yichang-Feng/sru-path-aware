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
  with the current view; they are used as extra *shape* diversity (upper-half blocks, patchy
  losses), not as an exact spatial prior.

Output
------
`sru-navigation-sim/isaaclab_nav_task/navigation/assets/data/depth_masks/hole_masks_64x40.npz`
with:
  masks      bool [N, 40, 64]   True = invalid (depth <= 0)
  zero_frac  float32 [N]
  group      int8 [N]           0 = stairs (current mount), 1 = door (older mount)
  session    int16 [N]          index into the session list for that group
  frame      int32 [N]          frame index inside the session
  group_names object [2]        ["stairs", "door"]

Run:
  ~/miniforge3/envs/sru-pathaware/bin/python scripts/build_depth_hole_masks.py
"""

from __future__ import annotations

import glob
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


def main() -> None:
    masks: list[np.ndarray] = []
    fracs: list[float] = []
    groups: list[int] = []
    sessions: list[int] = []
    frames: list[int] = []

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
        print(f"stairs: {sum(1 for g in groups if g == 0)} frames from {STAIRS_NPZ}")
    else:
        print(f"[warn] missing stairs npz: {STAIRS_NPZ}")

    # Older door sessions: shape diversity only.
    door_sessions = sorted(glob.glob(os.path.join(DOOR_ROOT, "session_*_realsense")))
    for si, session in enumerate(door_sessions):
        files = sorted(glob.glob(os.path.join(session, "depth", "frame_*_depth_40x64.npy")))
        kept = 0
        for p in files:
            d = np.load(p).astype(np.float32)
            m = d <= 0.0
            if not m.any():
                continue
            masks.append(m)
            fracs.append(float(m.mean()))
            groups.append(1)
            sessions.append(si)
            frames.append(int(os.path.basename(p).split("_")[1]))
            kept += 1
        print(f"door {os.path.basename(session)}: {kept}/{len(files)} frames with holes")

    if not masks:
        raise SystemExit("no masks collected")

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
