#!/usr/bin/env python3
"""Export the B2W path-aware tracking policy from a training checkpoint to ONNX.

Builds `ActorCriticSRU` directly from the b2w runner constants (no Isaac Sim, no env) and loads
the checkpoint's `model_state_dict` strictly, so a dimension mismatch fails loudly here instead of
silently mis-slicing the observation on the robot.

The exported interface (see `ActorCriticSRU.export_onnx`):

    inputs : obs (1, 2656), h_in (1, 1, 512), c_in (1, 1, 512)
    outputs: actions (1, 3), h_out (1, 1, 512), c_out (1, 1, 512)

`actions` are the raw pre-tanh policy outputs: the node applies ``tanh(a) * [1.5, 1.0, 1.0]``.

Usage (defaults are the v1.6 sigfix checkpoint this deployment targets):

    python export/export_policy.py
    python export/export_policy.py --checkpoint /path/to/model_3999.pt --output-dir models
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LEARNING_DIR = REPO_ROOT / "sru-navigation-learning"
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "IsaacLab/logs/rsl_rl/b2w_navigation_mdpo/2026-12-02_14-24-10_b2w_pathfix_v1p6_sigfix/model_5999.pt"
)

# Must match `B2WNavMDPORunnerCfg.policy` in
# sru-navigation-sim/isaaclab_nav_task/navigation/config/b2w/agents/rsl_rl_cfg.py (v1.6 layout),
# cross-checked against the checkpoint: `attn_path_net.pos_encoding.pe (20, 32)` fixes
# path_length = 20 * 4 = 80, and `attn_image_net.info_proj.0.weight (128, 16)` fixes the near
# query at 12 proprio + 4 local = 16, i.e. 5 local points and no `distance_to_path` slot
# (removed from the observation on 2026-12-07).
NUM_ACTOR_OBS = 2656  # 16 proprio + 80 path + 2560 depth
NUM_CRITIC_OBS = 5793  # 16 + 80 + 1 time + 3136 height + 2560 depth
NUM_ACTIONS = 3
ACTOR_HIDDEN_DIMS = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
IMAGE_INPUT_DIMS = (64, 5, 8)
HEIGHT_INPUT_DIMS = (64, 7, 7)
PATH_LENGTH = 80  # 15 global + 5 local (2 m) waypoints x 4
PATH_INPUT_DIM = 4
PATH_EMBED_DIM = 32
RNN_HIDDEN_SIZE = 512
RNN_NUM_LAYERS = 1
DROPOUT = 0.2
NEAR_FAR_ATTENTION = True
LOCAL_PATH_POINTS = 5
LOCAL_PATH_HORIZON_M = 2.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="training checkpoint (.pt)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models",
        help="directory for policy.onnx + policy_meta.json",
    )
    parser.add_argument("--filename", default="policy.onnx")
    return parser.parse_args()


def strip_state_dict_prefix(state_dict: dict) -> dict:
    """Drop a leading ``actor_critic_1.`` / ``actor_critic.`` if the checkpoint was wrapped."""
    for prefix in ("actor_critic_1.", "actor_critic."):
        if all(key.startswith(prefix) for key in state_dict):
            return {key[len(prefix) :]: value for key, value in state_dict.items()}
    return state_dict


def main() -> None:
    args = parse_args()
    if not LEARNING_DIR.is_dir():
        raise SystemExit(f"rsl_rl checkout not found at {LEARNING_DIR}")
    # The workspace copy of rsl_rl must win over any editable install (see CLAUDE.md / §12-8).
    sys.path.insert(0, str(LEARNING_DIR))

    import torch
    from rsl_rl.modules.actor_critic_sru import ActorCriticSRU

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = strip_state_dict_prefix(payload.get("model_state_dict", payload))

    module = ActorCriticSRU(
        num_actor_obs=NUM_ACTOR_OBS,
        num_critic_obs=NUM_CRITIC_OBS,
        num_actions=NUM_ACTIONS,
        actor_hidden_dims=ACTOR_HIDDEN_DIMS,
        critic_hidden_dims=CRITIC_HIDDEN_DIMS,
        activation="elu",
        init_noise_std=1.0,
        image_input_dims=IMAGE_INPUT_DIMS,
        height_input_dims=HEIGHT_INPUT_DIMS,
        rnn_type="lstm_sru",
        dropout=DROPOUT,
        rnn_hidden_size=RNN_HIDDEN_SIZE,
        rnn_num_layers=RNN_NUM_LAYERS,
        num_cameras=1,
        path_length=PATH_LENGTH,
        path_embed_dim=PATH_EMBED_DIM,
        path_input_dim=PATH_INPUT_DIM,
        near_far_attention=NEAR_FAR_ATTENTION,
        local_path_points=LOCAL_PATH_POINTS,
        local_path_horizon_m=LOCAL_PATH_HORIZON_M,
    )
    missing, unexpected = module.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: missing={missing} unexpected={unexpected}")
    module.eval()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    module.export_onnx(path=str(out_dir), filename=args.filename, normalizer=None)

    onnx_path = out_dir / args.filename
    meta = {
        "source_checkpoint": str(checkpoint),
        "iteration": int(payload.get("iter", -1)),
        "num_actor_obs": NUM_ACTOR_OBS,
        "num_critic_obs": NUM_CRITIC_OBS,
        "num_actions": NUM_ACTIONS,
        "path_length": PATH_LENGTH,
        "num_waypoints": PATH_LENGTH // PATH_INPUT_DIM,
        "near_far_attention": NEAR_FAR_ATTENTION,
        "local_path_points": LOCAL_PATH_POINTS,
        "local_path_horizon_m": LOCAL_PATH_HORIZON_M,
        "image_input_dims": list(IMAGE_INPUT_DIMS),
        "rnn_hidden_size": RNN_HIDDEN_SIZE,
        "rnn_num_layers": RNN_NUM_LAYERS,
        "action_scale": [1.5, 1.0, 1.0],
        "obs_layout": [
            "base_lin_vel:3",
            "base_ang_vel:3",
            "projected_gravity:3",
            "last_action:3",
            "target_position:4",
            "target_path:60",
            "target_path_local:20",
            "depth_image:2560",
        ],
    }
    (out_dir / "policy_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Smoke-test the exported graph the same way the node will call it.
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], dtype=np.float32) for i in session.get_inputs()}
    outputs = session.run(None, inputs)
    for spec, value in zip(session.get_outputs(), outputs):
        print(f"[export] {spec.name}: {tuple(value.shape)}")
    print(f"[export] policy -> {onnx_path}")
    print(f"[export] meta   -> {out_dir / 'policy_meta.json'}")


if __name__ == "__main__":
    main()
