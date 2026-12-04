#!/usr/bin/env python3
"""Transplant a v1.5 SRU checkpoint into the v1.6 near/far image attention.

The v1.6 actor splits the 4-head image cross-attention into two 2-head groups (heads 0-1 keep the
goal query, heads 2-3 take the local-path near queries) and shortens the local path observation
from 15 points to 5. Everything else - SRU, actor/critic heads, path encoders apart from their
positional-encoding length - is shape-compatible, so the surgery is a rename/slice, not a retrain.

Mapping:
    cross_attn.in_proj_{weight,bias}   q/k/v chunks; rows 0:32 -> far, rows 32:64 -> near
    cross_attn.out_proj.weight         columns 0:32 -> far, columns 32:64 -> near
    cross_attn.out_proj.bias           far (near starts at 0, so the sum keeps the old bias)
    near_pool                          mean-pool initialisation
    *_path_net.pos_encoding.pe         old pe[:20]  (sinusoidal prefixes are identical)
    optimizer state                    dropped: parameter names/order changed, Adam state is not
                                       transplantable and the runner starts a fresh optimizer

Usage:
    python scripts/surgery_v1p6.py --input <model_4000.pt> --output <model_4000_v1p6.pt>

The script validates the result with a strict `load_state_dict` into an `ActorCriticSRU` built with
the B2W v1.6 dimensions (override them if the checkpoint came from a different run).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


HEAD_DIM = 16
NUM_HEADS = 4


def _split_cross_attention(state: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    """Map one old 4-head `nn.MultiheadAttention` into two 2-head `HeadGroupCrossAttention`s."""
    in_weight = state[f"{prefix}.in_proj_weight"]
    in_bias = state[f"{prefix}.in_proj_bias"]
    out_weight = state[f"{prefix}.out_proj.weight"]
    out_bias = state[f"{prefix}.out_proj.bias"]

    wq, wk, wv = in_weight.chunk(3)
    bq, bk, bv = in_bias.chunk(3)
    group = NUM_HEADS // 2 * HEAD_DIM  # 32

    def group_state(offset: int, layer: str) -> dict[str, torch.Tensor]:
        sliced = slice(offset, offset + group)
        return {
            f"{layer}.q_proj.weight": wq[sliced].clone(),
            f"{layer}.q_proj.bias": bq[sliced].clone(),
            f"{layer}.k_proj.weight": wk[sliced].clone(),
            f"{layer}.k_proj.bias": bk[sliced].clone(),
            f"{layer}.v_proj.weight": wv[sliced].clone(),
            f"{layer}.v_proj.bias": bv[sliced].clone(),
        }

    converted = group_state(0, "far_attn")
    converted.update(group_state(group, "near_attn"))
    converted["far_attn.out_proj.weight"] = out_weight[:, :group].clone()
    converted["far_attn.out_proj.bias"] = out_bias.clone()
    converted["near_attn.out_proj.weight"] = out_weight[:, group:].clone()
    # The two partial outputs are summed; the near group contributes no bias so the sum keeps
    # exactly the old `+ b_out`.
    converted["near_attn.out_proj.bias"] = torch.zeros_like(out_bias)
    return converted


def _mean_pool(num_tokens: int = 5, inner: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    weight = torch.zeros(inner, num_tokens * inner)
    eye = torch.eye(inner)
    for token in range(num_tokens):
        weight[:, token * inner : (token + 1) * inner] = eye / num_tokens
    return weight, torch.zeros(inner)


def convert(input_path: Path, output_path: Path, num_near_tokens: int = 5) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(input_path, map_location="cpu", weights_only=True)
    old = checkpoint["model_state_dict"]
    new: dict[str, torch.Tensor] = {}

    image_prefix = "attn_image_net"
    cross_prefix = f"{image_prefix}.cross_attn"
    cross_keys = {key for key in old if key.startswith(cross_prefix + ".")}
    if not cross_keys:
        raise SystemExit(f"{input_path} has no {cross_prefix}.* keys - was it already converted?")

    # Everything except the actor image cross-attention copies over under the same name.
    for key, value in old.items():
        if key.startswith(cross_prefix + "."):
            continue
        if key.endswith("pos_encoding.pe"):
            # 30 -> 20 waypoints; the sinusoidal prefix is identical.
            if value.shape[0] < 20:
                raise SystemExit(f"{key} has {value.shape[0]} positions, expected at least 20")
            new[key] = value[:20].clone()
        else:
            new[key] = value.clone()

    new.update({f"{image_prefix}.{key}": value for key, value in _split_cross_attention(old, cross_prefix).items()})
    pool_weight, pool_bias = _mean_pool(num_near_tokens)
    new[f"{image_prefix}.near_pool.weight"] = pool_weight
    new[f"{image_prefix}.near_pool.bias"] = pool_bias

    converted_checkpoint = {
        "model_state_dict": new,
        # Dropped on purpose: the split/renamed attention parameters have no matching Adam state.
        "optimizer_state_dict": None,
        "iter": checkpoint.get("iter", 0),
        "infos": checkpoint.get("infos", {}),
    }
    torch.save(converted_checkpoint, output_path)
    return new


def validate(state: dict[str, torch.Tensor], num_near_tokens: int = 5) -> None:
    """Strict-load the converted state into the v1.6 network built with the B2W dimensions."""
    from rsl_rl.modules.actor_critic_sru import ActorCriticSRU

    model = ActorCriticSRU(
        num_actor_obs=2657,
        num_critic_obs=5794,
        num_actions=3,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        dropout=0.2,
        rnn_hidden_size=512,
        rnn_num_layers=1,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
        path_length=80,
        path_input_dim=4,
        near_far_attention=True,
        local_path_points=num_near_tokens,
        log_std_min=-2.5,
        log_std_max=0.1,
    )
    model.load_state_dict(state, strict=True)
    print("[surgery] strict load into ActorCriticSRU(v1.6) succeeded")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--near_tokens", type=int, default=5)
    parser.add_argument("--no_validate", action="store_true")
    args = parser.parse_args()

    output = args.output or args.input.with_name(args.input.stem + "_v1p6.pt")
    state = convert(args.input, output, args.near_tokens)
    print(f"[surgery] wrote {output} ({len(state)} tensors)")
    if not args.no_validate:
        validate(state, args.near_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
