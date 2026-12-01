#!/usr/bin/env python3
"""Offline layer attribution on REAL freeze traces recorded by `eval_policy.py --trace_out`.

Each trace is a window of the last N steps before a sustained freeze: the policy observation (2697),
the per-env SRU hidden state, and the outputs of `attn_image_net`, `memory_a`, `attn_path_net`,
`linear_dropout_actor`. For every trace this script

  1. finds the first frozen step (the decision that stopped the robot),
  2. replays the actor from the stored stages (sanity: reproduces the recorded action),
  3. patches one stage at a time with the value from `onset - k` (the still-moving approach state)
     and reports the change in the commanded forward speed,
  4. for `img_feat` it re-runs the SRU cell with the previous hidden state, so the patch goes
     through the temporal path instead of being an out-of-context injection.

Usage:
    ~/miniforge3/envs/sru-pathaware/bin/python \
        sru-navigation-sim/scripts/analyze_freeze_trace.py \
        --trace logs/v1p5d_model4000_trace.pt \
        --checkpoint IsaacLab/logs/rsl_rl/b2w_navigation_mdpo/2026-12-01_09-06-58_b2w_pathfix_v1p5d/model_4000.pt
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "..", "sru-navigation-learning"))

from rsl_rl.modules import ActorCriticSRU  # noqa: E402

N_PROPRIO, N_PATH, N_DEPTH = 17, 120, 2560
N_ACTOR_OBS = N_PROPRIO + N_PATH + N_DEPTH
N_CRITIC_OBS = N_PROPRIO + N_PATH + 1 + 64 * 7 * 7 + N_DEPTH


def load_model(path: str) -> ActorCriticSRU:
    model = ActorCriticSRU(
        N_ACTOR_OBS, N_CRITIC_OBS, 3,
        actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128],
        activation="elu", init_noise_std=1.0,
        image_input_dims=(64, 5, 8), height_input_dims=(64, 7, 7),
        rnn_type="lstm_sru", dropout=0.2, rnn_hidden_size=512, rnn_num_layers=1,
        num_cameras=1, path_length=N_PATH, log_std_min=-2.5, log_std_max=0.1,
    )
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def vx(act: torch.Tensor) -> float:
    a = act[0, 0] if act.dim() == 2 else act[0]
    return float(1.5 * torch.tanh(a))


@torch.no_grad()
def forward_from_stages(model, rnn_out, path_embed) -> torch.Tensor:
    feat = torch.cat([rnn_out, path_embed], dim=-1).unsqueeze(0)
    head = model.linear_dropout_actor(feat, None)
    return model.actor(head)[0]


@torch.no_grad()
def rerun_sru(model, img_feat, proprio, path_embed, h_prev, c_prev) -> torch.Tensor:
    comb = torch.cat([img_feat, proprio], dim=-1).view(1, 1, -1)
    out, _ = model.memory_a.rnn(comb, (h_prev.view(1, 1, -1), c_prev.view(1, 1, -1)))
    return forward_from_stages(model, out[0, 0], path_embed)


def cosine(a, b) -> float:
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--onset_offset", type=int, default=2, help="Analyse the frozen step at onset+N.")
    ap.add_argument("--donor_back", type=int, default=12, help="Donor step is onset-N (still moving).")
    args = ap.parse_args()

    model = load_model(args.checkpoint)
    data = torch.load(args.trace, map_location="cpu", weights_only=False)
    if isinstance(data, dict):
        freeze_samples = data.get("freeze", [])
        driving = data.get("driving", [])
    else:
        freeze_samples, driving = data, []
    print(f"loaded {len(freeze_samples)} freeze traces, {len(driving)} driving donors")
    # Prefer a normal-driving donor from an open/maze tile: those are the states where the policy
    # actually moves, and their stage activations are the "go" counterfactual.
    preferred = [d for d in driving if d.get("tile") in ("maze", "non_maze")]
    pool = preferred or driving
    donor_drive = max(pool, key=lambda d: d.get("speed", 0.0)) if pool else None

    rows = []
    for si, s in enumerate(freeze_samples):
        frozen = np.asarray([bool(x) for x in s["frozen"]])
        if not frozen.any():
            continue
        onset = int(np.argmax(frozen))
        t = onset
        pre = [i for i in range(onset) if not frozen[i]]
        donor_own = max(pre, key=lambda i: float(s["speed"][i])) if pre else None
        if donor_own is not None and float(s["speed"][donor_own]) < 0.3:
            donor_own = None
        if donor_drive is None and donor_own is None:
            continue
        obs_t = s["obs"][t]
        img_t, rnn_t, path_t, head_t = s["img_feat"][t], s["rnn_out"][t], s["path_embed"][t], s["head"][t]
        h_prev, c_prev = s["h"][t - 1], s["c"][t - 1]
        proprio_t = obs_t[:N_PROPRIO]
        base = forward_from_stages(model, rnn_t, path_t)
        recorded = s["act"][t]

        def patches_with(donor):
            return {
                "img_feat": rerun_sru(model, donor["img_feat"], proprio_t, path_t, h_prev, c_prev),
                "rnn_out": forward_from_stages(model, donor["rnn_out"], path_t),
                "path_embed": forward_from_stages(model, rnn_t, donor["path_embed"]),
                "head": model.actor(donor["head"].unsqueeze(0))[0],
            }

        patched_drive = patches_with(donor_drive) if donor_drive is not None else {}
        patched_own = patches_with(
            {
                "img_feat": s["img_feat"][donor_own], "rnn_out": s["rnn_out"][donor_own],
                "path_embed": s["path_embed"][donor_own], "head": s["head"][donor_own],
            }
        ) if donor_own is not None else {}
        row = dict(
            sample=si, tile=s.get("tile", "?"), onset=onset, t=t,
            speed_frozen=float(s["speed"][t]),
            speed_own=float(s["speed"][donor_own]) if donor_own is not None else float("nan"),
            donor_tile=donor_drive.get("tile", "?") if donor_drive is not None else "-",
            donor_speed=float(donor_drive.get("speed", float("nan"))) if donor_drive is not None else float("nan"),
            d_path=float(s["d_path"][t]),
            vx_recorded=vx(recorded), vx_replay=vx(base),
            **{f"drive_{k}": vx(v) for k, v in patched_drive.items()},
            **{f"own_{k}": vx(v) for k, v in patched_own.items()},
        )
        rows.append(row)
        drive_str = " ".join(f"{k}->{v:+.2f}" for k, v in row.items() if k.startswith("drive_"))
        own_str = " ".join(f"{k[4:]}->{v:+.2f}" for k, v in row.items() if k.startswith("own_"))
        print(
            f"[{si:02d}] {row['tile']:7s} t={t:2d} speed={row['speed_frozen']:.2f} d_path={row['d_path']:.2f} "
            f"replay={row['vx_replay']:+.2f} (rec {row['vx_recorded']:+.2f}) | drive "
            f"({row['donor_tile']},{row['donor_speed']:.2f}): {drive_str} | own({row['speed_own']:.2f}): {own_str}"
        )

    if not rows:
        print("no usable traces")
        return
    print(f"\n== mean over {len(rows)} traces (vx m/s) ==")
    for k in ["vx_replay", "vx_recorded"]:
        vals = np.array([r[k] for r in rows], dtype=float)
        print(f"  {k:16s} mean {vals.mean():+.3f}  median {np.median(vals):+.3f}")
    for prefix in ("drive_", "own_"):
        keys = [k for k in rows[0] if k.startswith(prefix) and k in rows[0]]
        if not keys:
            continue
        print(f"  -- {prefix[:-1]} donor --")
        for k in keys:
            vals = np.array([r.get(k, float("nan")) for r in rows], dtype=float)
            vals = vals[~np.isnan(vals)]
            if len(vals):
                print(f"  {k:20s} mean {vals.mean():+.3f}  median {np.median(vals):+.3f}  n={len(vals)}")
    print("\ndeltas vs replay (positive = patch restores forward motion):")
    for prefix in ("drive_", "own_"):
        for k in ["img_feat", "rnn_out", "path_embed", "head"]:
            key = prefix + k
            if key not in rows[0]:
                continue
            d = np.array([r[key] - r["vx_replay"] for r in rows if key in r], dtype=float)
            print(f"  {key:16s} mean {d.mean():+.3f}  median {np.median(d):+.3f}  max {d.max():+.3f}  n={len(d)}")


if __name__ == "__main__":
    main()
