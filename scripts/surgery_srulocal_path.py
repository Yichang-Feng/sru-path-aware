#!/usr/bin/env python3
"""Convert the deployed sru-local ONNX actor into the current path-aware ActorCriticSRU.

The sru-local deployment policy consumes `proprio(16) + depth(2560)` and has a single
4-head `CrossAttentionFuseModule` (goal query = `info_proj(proprio16)`), an LSTM-SRU(512)
with input `[img_feat(64) | proprio(16)]`, and an MLP `512 -> 512 -> 256 -> 128 -> 3`.

The current path-aware actor observation layout (`GO2W_ACTOR_LOCAL_ONLY=1`, 2026-12-18)
has `proprio(12) + local path(24) + depth(2560)` (no `target_position`) and a PathEncoder
(6 local points -> 32 dims) bypassing the RNN into the actor MLP.

This surgery initialises such an actor while preserving sru-local's behaviour exactly for
a fixed pseudo target (default: straight ahead, 25 m):

  * the shared attention token encoder + 4-head `cross_attn` are copied unchanged into
    `attn_image_net` (single-query layout, `near_far_attention=False`);
  * the 4 `target_position` slots removed from the actor observation are folded into a
    constant pseudo-target vector `t = [dir_xyz, log(1 + distance)]`:
      - `info_proj.0.bias += W_info[:, 12:16] @ t` so the query produced from
        `[proprio12 | 0x4]` equals the old query from `[proprio12 | t]`;
      - the last 4 input columns of the SRU `linear_all` / `transform_gate` weights are
        dropped, and their contribution `W[:, 76:80] @ t` is folded into the biases;
  * the actor MLP first layer is widened from 512 to 544 inputs: the 512 sru-local columns
    are copied and the 32 new `path_embed` columns are zero-initialised (path is invisible
    at step 0 and must be learned by RL);
  * the PathEncoder is copied from an r3 (model_3998) checkpoint with its positional
    encoding sliced to the 6 local path tokens (optional, `--path_from`);
  * the critic (memory_c, critic image/height/path attention, value head, time layer) is
    copied from the same r3 checkpoint (optional, `--critic_from`); r3's critic layout is
    identical (critic_obs 5793) and it keeps `target_position`.

With `attn_image_net`, `memory_a` frozen (`GO2W_FREEZE_ACTOR_MODULES=attn_image_net,memory_a`)
and a low-LR schedule (`GO2W_SRULOCAL_FINETUNE=1`), the visual avoidance representation is
preserved while the path encoder + actor MLP learn doors/stairs/detour.

Usage:
    python scripts/surgery_srulocal_path.py \
        --output IsaacLab/logs/rsl_rl/go2w_navigation_mdpo_pathaware_v1p6/srulocal_path_init/model_0.pt
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "sru-navigation-learning", ROOT / "sru-navigation-sim"):
    sys.path.insert(0, str(p))

DEFAULT_ONNX = os.path.expanduser(
    "~/sru-local/go2w_nav_ros2_ws/src/rl_nav_controller/deployment_policies/nav_policy.onnx"
)
DEFAULT_R3 = os.path.join(
    ROOT,
    "IsaacLab/logs/rsl_rl/go2w_navigation_mdpo_pathaware_v1p6/"
    "2026-12-07_19-20-07_go2w_v1p8_stairh010_bar3_obs16_r3/model_3998.pt",
)
DEFAULT_DISTANCES = [0.4, 0.8, 1.2, 2.0, 3.0, 4.5]
CRITIC_PREFIXES = (
    "memory_c.",
    "attn_critic_image_net.",
    "attn_height_net.",
    "attn_critic_path_net.",
    "linear_dropout_critic.",
    "critic.",
    "time_layer.",
)


def load_srulocal_onnx(onnx_path: str):
    """Return `(attention_state_dict, all_initializers)` for the sru-local actor.

    Mirrors `docs/reports/build_srulocal_policy.py::load_onnx_torch` without depending on
    the local probe scripts. `attention_state_dict` has the bare keys of
    `CrossAttentionFuseModule` (`info_proj.*`, `self_attn.*`, `cross_attn.*`, ...).
    """
    import onnx
    import onnx.numpy_helper as nh
    from rsl_rl.networks.sru_memory.attention import CrossAttentionFuseModule

    model = onnx.load(onnx_path)
    init = {i.name: nh.to_array(i) for i in model.graph.initializer}
    const = {}
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    const[node.output[0]] = nh.to_array(attr.t)

    net = CrossAttentionFuseModule(image_dim=64, info_dim=16, num_heads=4, spatial_dims=(1, 5, 8)).eval()
    mapping = {
        "info_proj.0.weight": "attn_image_net.info_proj.0.weight",
        "info_proj.0.bias": "attn_image_net.info_proj.0.bias",
        "info_proj.2.weight": "attn_image_net.info_proj.2.weight",
        "info_proj.2.bias": "attn_image_net.info_proj.2.bias",
        "norm1.weight": "attn_image_net.norm1.weight",
        "norm1.bias": "attn_image_net.norm1.bias",
        "self_attn.in_proj_weight": "onnx::MatMul_558",
        "self_attn.in_proj_bias": "attn_image_net.self_attn.in_proj_bias",
        "self_attn.out_proj.weight": "attn_image_net.self_attn.out_proj.weight",
        "self_attn.out_proj.bias": "attn_image_net.self_attn.out_proj.bias",
        "norm2.weight": "attn_image_net.norm2.weight",
        "norm2.bias": "attn_image_net.norm2.bias",
        "ffn.0.weight": "onnx::MatMul_566",
        "ffn.0.bias": "attn_image_net.ffn.0.bias",
        "ffn.2.weight": "onnx::MatMul_567",
        "ffn.2.bias": "attn_image_net.ffn.2.bias",
        "cross_attn.in_proj_weight": "attn_image_net.cross_attn.in_proj_weight",
        "cross_attn.in_proj_bias": "attn_image_net.cross_attn.in_proj_bias",
        "cross_attn.out_proj.weight": "attn_image_net.cross_attn.out_proj.weight",
        "cross_attn.out_proj.bias": "attn_image_net.cross_attn.out_proj.bias",
    }
    new_sd = {}
    for key, value in net.state_dict().items():
        if key == "pos_encoding":
            new_sd[key] = value
            continue
        arr = init.get(mapping[key], const.get(mapping[key]))
        if arr is None:
            raise KeyError(f"ONNX initializer for {key} ({mapping[key]}) not found")
        arr = arr.astype(np.float32)
        if key in ("self_attn.in_proj_weight", "ffn.0.weight", "ffn.2.weight"):
            arr = arr.T.copy()
        new_sd[key] = torch.from_numpy(arr)
    net.load_state_dict(new_sd, strict=True)
    W = {k: torch.from_numpy(arr.astype(np.float32)) for k, arr in init.items()}
    return net.state_dict(), W


def build_template(num_local: int, distances: list[float]):
    from rsl_rl.modules import ActorCriticSRU

    path_length = 4 * num_local
    return ActorCriticSRU(
        num_actor_obs=12 + path_length + 2560,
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
        path_length=path_length,
        path_embed_dim=32,
        path_input_dim=4,
        near_far_attention=False,
        local_path_points=num_local,
        near_query_points=0,
        local_path_horizon_m=float(max(distances)),
        local_path_distances_m=list(distances),
        critic_path_length=80,
        log_std_min=-2.5,
        log_std_max=-0.4,
    )


def convert_state(
    attn_sd: dict[str, torch.Tensor],
    W: dict[str, torch.Tensor],
    *,
    template_sd: dict[str, torch.Tensor],
    path_state: dict[str, torch.Tensor] | None,
    critic_state: dict[str, torch.Tensor] | None,
    pseudo_target: torch.Tensor,
    num_local: int,
) -> dict[str, torch.Tensor]:
    state = {k: v.clone() for k, v in template_sd.items()}
    pre = "attn_image_net."

    # 1) image attention: copy the whole single-query CrossAttentionFuseModule.
    for key, value in attn_sd.items():
        state[pre + key] = value.clone()
    # fold the removed target_position slots into info_proj.0 bias
    info_w = attn_sd["info_proj.0.weight"]
    info_b = attn_sd["info_proj.0.bias"]
    state[pre + "info_proj.0.bias"] = (info_b + info_w[:, 12:] @ pseudo_target).clone()

    # 2) SRU: drop the last 4 proprio input columns, fold their linear contribution in bias.
    w_lin = W["rnn.cells.0.linear_all.weight"]  # (2048, 80 + 512)
    b_lin = W["rnn.cells.0.linear_all.bias"]
    state["memory_a.rnn.cells.0.linear_all.weight"] = torch.cat(
        [w_lin[:, :76], w_lin[:, 80:]], dim=1
    ).clone()
    state["memory_a.rnn.cells.0.linear_all.bias"] = (b_lin + w_lin[:, 76:80] @ pseudo_target).clone()
    w_tg = W["rnn.cells.0.transform_gate.weight"]  # (512, 80)
    b_tg = W["rnn.cells.0.transform_gate.bias"]
    state["memory_a.rnn.cells.0.transform_gate.weight"] = w_tg[:, :76].clone()
    state["memory_a.rnn.cells.0.transform_gate.bias"] = (b_tg + w_tg[:, 76:80] @ pseudo_target).clone()

    # 3) actor MLP: widen the first layer 512 -> 544, zero-init the path_embed columns.
    first_w = state["linear_dropout_actor.linear.weight"]  # (512, 544)
    first_w.zero_()
    first_w[:, :512] = W["linear.weight"]
    state["linear_dropout_actor.linear.bias"] = W["linear.bias"].clone()
    for name in (
        "actor.0.weight", "actor.0.bias",
        "actor.2.weight", "actor.2.bias",
        "actor.4.weight", "actor.4.bias",
    ):
        state[name] = W[name].clone()

    # 4) path encoder from r3, positional encoding sliced to the actor-local waypoint count.
    if path_state is not None:
        for key, value in path_state.items():
            if not key.startswith("attn_path_net."):
                continue
            if key.endswith("pos_encoding.pe"):
                rows = num_local
                if value.shape[0] < rows:
                    raise ValueError(f"{key} has {value.shape[0]} rows, need {rows}")
                value = value[:rows].clone()
            state[key] = value.clone()

    # 5) critic from r3 (layout unchanged: critic_obs 5793, 20-token path).
    if critic_state is not None:
        for key, value in critic_state.items():
            if key.startswith(CRITIC_PREFIXES) and key in state:
                if tuple(state[key].shape) != tuple(value.shape):
                    raise ValueError(f"critic key {key} shape mismatch: {state[key].shape} vs {value.shape}")
                state[key] = value.clone()
        if "log_std" in critic_state:
            state["log_std"] = critic_state["log_std"].clone()

    return state


def verify_against_srulocal(
    model,
    attn_sd: dict[str, torch.Tensor],
    W: dict[str, torch.Tensor],
    pseudo_target: torch.Tensor,
    distances: list[float],
    num_local: int,
    atol: float = 1e-4,
) -> float:
    """Check that the converted actor reproduces sru-local under `target_position = pseudo_target`."""
    import torch.nn.functional as F

    model.eval()
    torch.manual_seed(0)
    B = 4
    prop12 = torch.randn(B, 12) * 0.3
    depth = torch.randn(B, 2560) * 0.1
    path_obs = torch.randn(B, 4 * num_local) * 0.1
    prop16 = torch.cat([prop12, pseudo_target.unsqueeze(0).expand(B, -1)], dim=-1)

    # reference: sru-local forward (single 4-head attention, SRU cell, MLP)
    x = depth.reshape(-1, 64, 5, 8)
    # run the same module ops through a freshly built module using the copied state
    from rsl_rl.networks.sru_memory.attention import CrossAttentionFuseModule

    attn = CrossAttentionFuseModule(image_dim=64, info_dim=16, num_heads=4, spatial_dims=(1, 5, 8)).eval()
    attn.load_state_dict(attn_sd, strict=True)
    img_feat = attn(x, prop16)
    rnn_in = torch.cat([img_feat, prop16], dim=1)
    h0 = torch.zeros(B, 512)
    c0 = torch.zeros(B, 512)
    gates = F.linear(
        torch.cat([rnn_in, h0], dim=1),
        W["rnn.cells.0.linear_all.weight"],
        W["rnn.cells.0.linear_all.bias"],
    )
    tx = F.linear(
        rnn_in,
        W["rnn.cells.0.transform_gate.weight"],
        W["rnn.cells.0.transform_gate.bias"],
    )
    i, f, o, g = torch.split(gates, 512, dim=1)
    i = torch.sigmoid(i)
    f = torch.sigmoid(f)
    o = torch.sigmoid(o)
    g_t = torch.tanh(tx * g)
    f = i * (1.0 - (1.0 - f) ** 2) + (1.0 - i) * f ** 2
    c_next = f * c0 + (1.0 - f) * g_t
    sru_h = o * torch.tanh(c_next)
    head_pre = F.linear(sru_h, W["linear.weight"], W["linear.bias"])
    head_post = F.elu(head_pre)
    m1 = F.elu(F.linear(head_post, W["actor.0.weight"], W["actor.0.bias"]))
    m2 = F.elu(F.linear(m1, W["actor.2.weight"], W["actor.2.bias"]))
    ref_logits = F.linear(m2, W["actor.4.weight"], W["actor.4.bias"])

    obs = torch.cat([prop12, path_obs, depth], dim=1)
    model.memory_a.hidden_states = None
    with torch.no_grad():
        logits = model.act_inference(obs)
    diff = float((logits - ref_logits).abs().max())
    if diff > atol:
        raise AssertionError(f"converted model differs from sru-local: max |Δlogits| = {diff:.3e}")
    return diff


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", default=DEFAULT_ONNX)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--path_from", default=DEFAULT_R3)
    parser.add_argument("--critic_from", default=None,
                        help="checkpoint for critic weights (default: same as --path_from; 'none' to skip)")
    parser.add_argument("--distances", default=",".join(str(x) for x in DEFAULT_DISTANCES))
    parser.add_argument("--pseudo_goal_dir", default="1,0,0")
    parser.add_argument("--pseudo_goal_distance", type=float, default=25.0)
    parser.add_argument("--no_validate", action="store_true")
    args = parser.parse_args()

    distances = [float(x) for x in args.distances.split(",") if x.strip()]
    num_local = len(distances)
    direction = [float(x) for x in args.pseudo_goal_dir.split(",")]
    if len(direction) != 3:
        raise SystemExit("--pseudo_goal_dir must be three comma-separated floats")
    pseudo_target = torch.tensor(direction + [math.log1p(args.pseudo_goal_distance)], dtype=torch.float32)

    attn_sd, W = load_srulocal_onnx(args.onnx)
    path_state = None
    if args.path_from and str(args.path_from).lower() != "none":
        path_state = torch.load(args.path_from, map_location="cpu", weights_only=False)["model_state_dict"]
    critic_src = args.critic_from if args.critic_from is not None else args.path_from
    critic_state = None
    if critic_src and str(critic_src).lower() != "none":
        if args.critic_from is None and args.path_from and str(args.path_from).lower() != "none":
            critic_state = path_state
        else:
            critic_state = torch.load(critic_src, map_location="cpu", weights_only=False)["model_state_dict"]

    template = build_template(num_local, distances)
    state = convert_state(
        attn_sd,
        W,
        template_sd=template.state_dict(),
        path_state=path_state,
        critic_state=critic_state,
        pseudo_target=pseudo_target,
        num_local=num_local,
    )
    template.load_state_dict(state, strict=True)
    template.eval()

    diff = None
    if not args.no_validate:
        diff = verify_against_srulocal(template, attn_sd, W, pseudo_target, distances, num_local)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": state,
            "optimizer_state_dict": None,
            "iter": 0,
            "infos": {
                "surgery": "srulocal_path",
                "pseudo_goal_dir": direction,
                "pseudo_goal_distance": args.pseudo_goal_distance,
                "distances": distances,
                "sru_local_logits_max_diff": diff,
            },
        },
        args.output,
    )
    print(
        f"[surgery] wrote {args.output} "
        f"(actor_obs={12 + 4 * num_local + 2560}, near_far_attention=False, "
        f"pseudo_target={pseudo_target.tolist()}, max_logits_diff={diff})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
