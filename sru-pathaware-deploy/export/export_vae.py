#!/usr/bin/env python3
"""Export the depth VAE encoder (``vae_pretrain_new.pth``) to ONNX for the deployment node.

The policy consumes the *encoded* depth, not the raw image: the encoder turns a ``1x1x40x64``
metre-depth map into ``1x64x5x8`` features, flattened to 2560. The node therefore runs two ONNX
sessions: this encoder, then the policy.

The weights and the class come straight from the simulation checkout (loaded by file path with
tiny stubs, so no Isaac Sim / Kit is started):

    sru-navigation-sim/isaaclab_nav_task/navigation/mdp/depth_utils/depth_noise_encoder.py::VAENet
    sru-navigation-sim/isaaclab_nav_task/navigation/assets/data/Policies/depth_encoder/vae_pretrain_new.pth

Usage:

    python export/export_vae.py
    python export/export_vae.py --weights /path/to/vae_pretrain_new.pth --output-dir models
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DIR = REPO_ROOT / "sru-navigation-sim"
DEPTH_UTILS_DIR = SIM_DIR / "isaaclab_nav_task/navigation/mdp/depth_utils"
DEFAULT_WEIGHTS = (
    SIM_DIR / "isaaclab_nav_task/navigation/assets/data/Policies/depth_encoder/vae_pretrain_new.pth"
)

FEATURE_DIM = 64
INPUT_SHAPE = (1, 1, 40, 64)  # (B, C, H, W), metres -- 64x40 camera image
OUTPUT_SHAPE = (1, 64, 5, 8)  # H//8, W//8 with feature_dim=64


def _stub_module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = []  # allow relative imports through a synthetic package
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def load_depth_module():
    """Load ``depth_noise_encoder.py`` without Isaac Sim."""
    # `camera_config.py` imports `configclass` from IsaacLab. IsaacLab's decorator is a dataclass
    # with validation; `dataclasses.dataclass` is enough for the module-level presets it builds.
    import dataclasses

    _stub_module("isaaclab")
    _stub_module("isaaclab.utils", configclass=dataclasses.dataclass)
    # `depth_noise_encoder.py` only uses this for a default path it does not need here.
    _stub_module("isaaclab_assets", ISAACLAB_ASSETS_DATA_DIR=str(SIM_DIR / "isaaclab_nav_task/assets"))

    _stub_module("nav_depth_utils")
    sys.modules["nav_depth_utils"].__path__ = [str(DEPTH_UTILS_DIR)]

    path = DEPTH_UTILS_DIR / "depth_noise_encoder.py"
    spec = importlib.util.spec_from_file_location("nav_depth_utils.depth_noise_encoder", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models",
        help="directory for vae_encoder.onnx",
    )
    parser.add_argument("--filename", default="vae_encoder.onnx")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.weights).is_file():
        raise SystemExit(f"VAE weights not found: {args.weights}")

    import numpy as np
    import onnxruntime as ort
    import torch

    module = load_depth_module()
    vae = module.VAENet(FEATURE_DIM)
    vae.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
    vae.eval()

    with torch.no_grad():
        reference = vae(torch.zeros(*INPUT_SHAPE))
    if tuple(reference.shape) != OUTPUT_SHAPE:
        raise SystemExit(f"unexpected encoder output shape {tuple(reference.shape)}, expected {OUTPUT_SHAPE}")
    print(f"[export] encoder output: {tuple(reference.shape)}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / args.filename

    dummy = torch.zeros(*INPUT_SHAPE)
    torch.onnx.export(
        vae,
        dummy,
        str(onnx_path),
        input_names=["depth"],
        output_names=["features"],
        dynamic_axes={"depth": {0: "batch"}, "features": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )

    # Parity check: the node will feed the same kind of array.
    rng = np.random.default_rng(0)
    sample = rng.uniform(0.0, 5.0, size=INPUT_SHAPE).astype(np.float32)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = session.run(None, {session.get_inputs()[0].name: sample})[0]
    with torch.no_grad():
        expected = vae(torch.from_numpy(sample)).numpy()
    max_err = float(np.abs(got - expected).max())
    if max_err > 1e-4:
        raise SystemExit(f"ONNX parity failed: max abs error {max_err:.2e}")
    print(f"[export] ONNX parity OK (max abs error {max_err:.2e})")
    print(f"[export] encoder -> {onnx_path}")


if __name__ == "__main__":
    main()
