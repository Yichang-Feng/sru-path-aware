#!/usr/bin/env python3
"""Split an actor-local-only v1.6 checkpoint's path query tokens into near/far groups.

Old layout (`near_far_attention=True`, `near_query_points=0`): all local-path waypoints are one
`near` query group with a single `near_pool`. New layout (`GO2W_NEAR_QUERY_POINTS=n`): the first
`n` local points feed `near_attn`/`near_pool` and the remaining points feed a separate
`far_path_attn`/`far_path_pool` group.

At initialisation the converted network reproduces the old network's forward exactly:
  * `far_path_attn` starts as a copy of the old `near_attn`;
  * the old `near_pool.weight` columns are partitioned into the near (first n tokens) and far
    (remaining tokens) pools; the old bias stays on the near pool and the far pool bias is zero;
  * `far_attn` (goal query) and all other weights are copied unchanged.

The optimizer state is dropped because parameter shapes/names changed.

Usage:
    python scripts/surgery_path_query_split.py \
        --input <run>/model_4000.pt --output <run>/model_4000_split4.pt --near_tokens 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def convert_state(old: dict[str, torch.Tensor], near_tokens: int) -> dict[str, torch.Tensor]:
    prefix = "attn_image_net."
    if f"{prefix}far_path_attn.q_proj.weight" in old:
        raise ValueError("checkpoint already has far_path_attn; nothing to convert")
    pool_w = old[f"{prefix}near_pool.weight"]
    pool_b = old[f"{prefix}near_pool.bias"]
    inner = int(pool_w.shape[0])
    total_tokens = int(pool_w.shape[1]) // inner
    if pool_w.shape[1] % inner != 0:
        raise ValueError(f"near_pool.weight shape {tuple(pool_w.shape)} is not a token block matrix")
    if not 0 < near_tokens < total_tokens:
        raise ValueError(f"near_tokens must be in (0, {total_tokens}), got {near_tokens}")

    new: dict[str, torch.Tensor] = {}
    split_col = near_tokens * inner
    for key, value in old.items():
        if key == f"{prefix}near_pool.weight":
            new[f"{prefix}near_pool.weight"] = value[:, :split_col].clone()
            new[f"{prefix}far_path_pool.weight"] = value[:, split_col:].clone()
        elif key == f"{prefix}near_pool.bias":
            new[f"{prefix}near_pool.bias"] = value.clone()
            new[f"{prefix}far_path_pool.bias"] = torch.zeros_like(value)
        else:
            new[key] = value.clone()
        if key.startswith(f"{prefix}near_attn."):
            new[key.replace(f"{prefix}near_attn.", f"{prefix}far_path_attn.")] = value.clone()
    # The two group outputs are summed; keep the old out_proj bias only on the near group so the
    # converted network starts bit-identical to the old single-group module.
    new[f"{prefix}far_path_attn.out_proj.bias"] = torch.zeros_like(
        new[f"{prefix}far_path_attn.out_proj.bias"]
    )
    return new


def validate(state: dict[str, torch.Tensor], near_tokens: int, total_tokens: int = 6) -> None:
    from rsl_rl.modules.actor_critic_sru import ActorCriticSRU

    model = ActorCriticSRU(
        num_actor_obs=2600,
        num_critic_obs=5793,
        num_actions=3,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
        rnn_type="lstm_sru",
        dropout=0.2,
        rnn_hidden_size=512,
        rnn_num_layers=1,
        num_cameras=1,
        path_length=24,
        near_far_attention=True,
        local_path_points=total_tokens,
        near_query_points=near_tokens,
        local_path_horizon_m=4.5,
        local_path_distances_m=[0.4, 0.8, 1.2, 2.0, 3.0, 4.5],
        critic_path_length=80,
        log_std_min=-2.5,
        log_std_max=-0.4,
    )
    model.load_state_dict(state, strict=True)
    print(
        f"[surgery] strict load OK: near_query_points={model.near_query_points}, "
        f"far_query_points={model.far_query_points}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--near_tokens", type=int, default=4)
    parser.add_argument("--no_validate", action="store_true")
    args = parser.parse_args()

    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
    old = checkpoint["model_state_dict"]
    pool_w = old["attn_image_net.near_pool.weight"]
    inner = int(pool_w.shape[0])
    total_tokens = int(pool_w.shape[1]) // inner
    if total_tokens != 6:
        raise SystemExit(f"expected actor-local-only 6-point checkpoint, got {total_tokens}")
    state = convert_state(old, args.near_tokens)
    output = args.output or args.input.with_name(args.input.stem + f"_split{args.near_tokens}.pt")
    out_ckpt = {
        "model_state_dict": state,
        "optimizer_state_dict": None,
        "iter": checkpoint.get("iter", 0),
        "infos": checkpoint.get("infos", {}),
    }
    torch.save(out_ckpt, output)
    print(f"[surgery] wrote {output} ({len(state)} tensors)")
    if not args.no_validate:
        validate(state, args.near_tokens, total_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
