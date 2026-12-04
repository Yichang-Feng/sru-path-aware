"""Real depth-hole replay for the policy depth observation.

Why
---
The Isaac ray-cast camera returns a dense depth image and `DepthNoise` only adds per-pixel
stereo noise followed by a 3x3 fill. Real RealSense frames on stairs are different: 60-75% of the
64x40 image can be invalid (`depth == 0`) in large *contiguous* regions (see
`docs/reports/depth_hole_examples_2026-12-03.png`). The policy never sees that input in
simulation, so at deployment it treats the visible 0.9 m stair nosing as a wall and backs off.

This module replays recorded real masks (``hole_masks_64x40.npz``, built by
``scripts/build_depth_hole_masks.py``) on top of the simulated depth, *after* the stereo noise and
*before* the VAE encoder. The invalid pixels therefore reach the encoder exactly as they do on the
robot. It is actor-only: the critic keeps its clean depth (`depth_image_prefect`).

The masks are replayed as short sequences: a mask is picked at episode reset, then advanced 1-3
frames inside the same recorded session **once per second of sim time** (`advance_every_steps`,
because the recordings are 1 Hz while the policy runs at 5 Hz), matching the temporal correlation
of real holes. Each episode also gets a random horizontal flip and a small random translation, and
only a fraction of episodes are masked at all so the policy keeps clean-depth competence.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np
import torch


@dataclass
class DepthHoleAugmentCfg:
    """Configuration for the real-mask hole replay."""

    library_path: str
    p_active: float = 0.7
    """Fraction of episodes that receive a real hole mask at all."""

    p_stairs: float = 0.6
    """Source-group probability for the current-mount stairs masks."""

    p_severe: float = 0.0
    """Within a group, probability of drawing from `zero_frac >= severe_threshold`.

    v1.7 default 0.0: the measured distributions are already what the recording shows (147-frame
    stairs session: median 14.8 %, 2.7 % of frames >= 30 %). The old 0.5 drew half of every
    stairs-masked episode from the four stair-edge frames, which raised the hole rate over the
    1-5 m obstacle band from 21 % to 44 %."""

    severe_threshold: float = 0.3
    """A mask is 'severe' if its zero fraction is at least this value."""

    max_advance: int = 3
    """Frame advance inside the recorded session (1..max_advance) when an advance step happens."""

    advance_every_steps: int = 5
    """Policy steps per recorded frame.

    The recordings are 1 Hz (the deploy recorder samples depth at 1 fps) while the policy runs at
    5 Hz. Advancing on every step played the sequence 5-15x faster than reality and destroyed the
    temporal correlation the replay exists to reproduce; 5 keeps one recorded frame per second of
    sim time."""

    flip_prob: float = 0.5
    """Horizontal flip probability per episode."""

    shift_px: int = 2
    """Uniform translation range, in 64x40 pixels, sampled per episode."""


class DepthHoleAugment:
    """Replays recorded real invalid-depth masks on the policy depth tensor."""

    def __init__(self, cfg: DepthHoleAugmentCfg | dict, device: torch.device):
        if isinstance(cfg, dict):
            cfg = DepthHoleAugmentCfg(**cfg)
        self.cfg = cfg
        if not os.path.isfile(cfg.library_path):
            raise FileNotFoundError(f"depth hole mask library not found: {cfg.library_path}")

        data = np.load(cfg.library_path, allow_pickle=True)
        masks = np.asarray(data["masks"], dtype=bool)
        zero_frac = np.asarray(data["zero_frac"], dtype=np.float32)
        group = np.asarray(data["group"], dtype=np.int64)
        session = np.asarray(data["session"], dtype=np.int64)
        frame = np.asarray(data["frame"], dtype=np.int64)
        if masks.ndim != 3 or masks.shape[1:] != (40, 64):
            raise ValueError(f"expected masks [N,40,64], got {masks.shape}")

        self.device = device
        self.masks = torch.from_numpy(masks).to(device)  # bool [N,40,64]
        self.zero_frac = zero_frac
        self.group = group

        # Session boundaries for temporal replay. The builder appends masks grouped by
        # (group, session) and ascending frame, so equal (group, session) pairs are contiguous.
        sess_start = np.zeros(len(masks), dtype=np.int64)
        sess_end = np.zeros(len(masks), dtype=np.int64)
        i = 0
        while i < len(masks):
            j = i + 1
            while j < len(masks) and group[j] == group[i] and session[j] == session[i]:
                j += 1
            sess_start[i:j] = i
            sess_end[i:j] = j
            i = j
        self.sess_start = torch.from_numpy(sess_start).to(device)
        self.sess_end = torch.from_numpy(sess_end).to(device)

        self.group_pools: dict[int, torch.Tensor] = {}
        self.severe_pools: dict[int, torch.Tensor] = {}
        for g in np.unique(group):
            idx = np.where(group == g)[0]
            self.group_pools[int(g)] = torch.from_numpy(idx).to(device)
            sev = idx[zero_frac[idx] >= cfg.severe_threshold]
            self.severe_pools[int(g)] = torch.from_numpy(sev).to(device)

        self._n_envs = 0
        self._alloc(0)

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------
    def _alloc(self, n: int) -> None:
        self._n_envs = n
        self.active = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.cursor = torch.zeros(n, dtype=torch.long, device=self.device)
        # Per-index session tables (`self.sess_start` / `self.sess_end`) stay as built in
        # `__init__`; these are the per-environment copies of the current episode's bounds.
        self.env_sess_start = torch.zeros(n, dtype=torch.long, device=self.device)
        self.env_sess_end = torch.zeros(n, dtype=torch.long, device=self.device)
        self.flip = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.dx = torch.zeros(n, dtype=torch.long, device=self.device)
        self.dy = torch.zeros(n, dtype=torch.long, device=self.device)
        self.tick = torch.zeros(n, dtype=torch.long, device=self.device)

    def _sample(self, ids: torch.Tensor) -> None:
        n = ids.numel()
        cfg = self.cfg
        active = torch.rand(n, device=self.device) < cfg.p_active
        group = torch.where(
            torch.rand(n, device=self.device) < cfg.p_stairs,
            torch.zeros(n, dtype=torch.long, device=self.device),
            torch.ones(n, dtype=torch.long, device=self.device),
        )
        pool_idx = torch.zeros(n, dtype=torch.long, device=self.device)
        for g in (0, 1):
            sel = group == g
            m = int(sel.sum())
            if m == 0:
                continue
            pool = self.group_pools.get(g)
            if pool is None or pool.numel() == 0:
                continue
            severe = self.severe_pools.get(g)
            if severe is not None and severe.numel() > 0:
                use_sev = torch.rand(m, device=self.device) < cfg.p_severe
                u = torch.rand(m, device=self.device)
                counts = torch.where(
                    use_sev,
                    torch.full_like(u, float(severe.numel())),
                    torch.full_like(u, float(pool.numel())),
                )
                u = (u * counts).long().clamp(min=0)
                pick_sev = severe[u.clamp(max=severe.numel() - 1)]
                pick_all = pool[u.clamp(max=pool.numel() - 1)]
                pick = torch.where(use_sev, pick_sev, pick_all)
            else:
                u = (torch.rand(m, device=self.device) * pool.numel()).long().clamp(max=pool.numel() - 1)
                pick = pool[u]
            pool_idx[sel] = pick

        self.active[ids] = active
        self.cursor[ids] = pool_idx
        self.env_sess_start[ids] = self.sess_start[pool_idx]
        self.env_sess_end[ids] = self.sess_end[pool_idx]
        self.flip[ids] = torch.rand(n, device=self.device) < cfg.flip_prob
        s = max(0, int(cfg.shift_px))
        self.dx[ids] = torch.randint(-s, s + 1, (n,), device=self.device) if s else 0
        self.dy[ids] = torch.randint(-s, s + 1, (n,), device=self.device) if s else 0
        self.tick[ids] = 0

    # ------------------------------------------------------------------
    # per-step mask
    # ------------------------------------------------------------------
    def mask_for(self, depth: torch.Tensor, env) -> torch.Tensor | None:
        """Return a bool mask [B,1,H,W], or None if no env is active.

        `depth` is the pre-encoder depth tensor [B,1,40,64]; `env.episode_length_buf` is used to
        detect episode resets.
        """
        if depth.shape[1] != 1:
            return None
        b, _, h, w = depth.shape
        if self._n_envs != b:
            self._alloc(b)
            reset = torch.ones(b, dtype=torch.bool, device=self.device)
        else:
            lengths = getattr(env, "episode_length_buf", None)
            reset = (lengths <= 1) if lengths is not None else torch.zeros(b, dtype=torch.bool, device=self.device)

        if reset.any():
            self._sample(torch.where(reset)[0])
        if not self.active.any():
            return None

        # Advance the recorded frame inside the episode's session (wrap at the end). The recording
        # is 1 Hz while the policy steps at 5 Hz, so one frame lasts `advance_every_steps` steps;
        # advancing on every step played the sequence 5-15x faster than reality.
        every = max(1, int(self.cfg.advance_every_steps))
        self.tick += 1
        advance = (self.tick % every) == 0
        adv = torch.randint(1, self.cfg.max_advance + 1, (b,), device=self.device)
        adv = torch.where(advance, adv, torch.zeros_like(adv))
        cursor = self.cursor + adv
        cursor = torch.where(cursor >= self.env_sess_end, self.env_sess_start, cursor)
        self.cursor = cursor

        masks = self.masks[cursor].clone()  # [B,H,W]
        masks &= self.active[:, None, None]

        flip = self.flip
        if flip.any():
            masks[flip] = masks[flip].flip(-1)

        dx, dy = self.dx, self.dy
        if dx.any() or dy.any():
            ar = torch.arange(b, device=self.device)[:, None, None]
            ys = torch.clamp(torch.arange(h, device=self.device)[None, :] + dy[:, None], 0, h - 1)
            xs = torch.clamp(torch.arange(w, device=self.device)[None, :] + dx[:, None], 0, w - 1)
            masks = masks[ar, ys[:, :, None], xs[:, None, :]]

        return masks.unsqueeze(1)
