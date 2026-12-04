#!/usr/bin/env python3
"""Offline end-to-end check of the deployment artifacts (no ROS, no Isaac Sim).

Loads the two exported ONNX models and drives them exactly the way the ROS node does:

    synthetic route -> PathObsBuilder -> obs(2657) -> policy.onnx -> tanh * [1.5, 1.0, 1.0]

Also sanity-checks the depth encoder (raw 40x64 metres -> 2560 features) and that the action is
finite and inside the tanh envelope. Use this to validate a freshly exported model on a laptop
before copying anything to the robot.

    python tools/selfcheck_models.py --models models
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

DEPLOY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY_DIR))

from path_obs import (  # noqa: E402
    OBS_DIM,
    PathObsBuilder,
    assemble_policy_obs,
    goal_vector,
)

ACTION_SCALE = np.array([1.5, 1.0, 1.0], dtype=np.float64)


def synthetic_route() -> np.ndarray:
    """An L-shaped route that climbs a 0.2 m step, in world metres (terrain-surface z)."""
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 5.0, 0.0],
            [4.0, 5.0, 0.2],
            [8.0, 5.0, 0.2],
        ],
        dtype=np.float64,
    )


def synthetic_depth() -> np.ndarray:
    """1x1x40x64 metres: a floor plane at 3 m with a 1 m obstacle strip on the left."""
    depth = np.full((1, 1, 40, 64), 3.0, dtype=np.float32)
    depth[:, :, 20:, :24] = 1.0
    return depth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, default=DEPLOY_DIR / "models")
    args = parser.parse_args()

    import onnxruntime as ort

    policy = ort.InferenceSession(str(args.models / "policy.onnx"), providers=["CPUExecutionProvider"])
    encoder = ort.InferenceSession(str(args.models / "vae_encoder.onnx"), providers=["CPUExecutionProvider"])
    print(f"[selfcheck] policy inputs : {[i.name + str(tuple(i.shape)) for i in policy.get_inputs()]}")
    print(f"[selfcheck] encoder inputs: {[i.name + str(tuple(i.shape)) for i in encoder.get_inputs()]}")

    depth = synthetic_depth()
    encoder_input = encoder.get_inputs()[0].name
    features = encoder.run(None, {encoder_input: depth})[0]
    if features.size != 2560:
        raise SystemExit(f"encoder produced {features.size} features, expected 2560")
    print(f"[selfcheck] depth features: {tuple(features.shape)} -> {features.size}")

    route = synthetic_route()
    builder = PathObsBuilder()
    pose = (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    builder.set_path(route, pose=pose)

    h = np.zeros((1, 1, 512), dtype=np.float32)
    c = np.zeros((1, 1, 512), dtype=np.float32)
    goal = route[-1] + np.array([0.0, 0.0, 0.5])

    actions = None
    for step in range(12):
        # Walk 0.4 m per tick along the route, with a small lateral error.
        position = np.array([0.4 * (step + 1), 0.05 * np.sin(step), 0.0])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        path_step = builder.step(position, quat)

        proprio12 = np.zeros(12)
        obs = assemble_policy_obs(
            proprio12,
            goal_vector(goal, position, quat),
            path_step.distance_to_path,
            path_step.target_path,
            path_step.target_path_local,
            features.reshape(-1),
        )
        if obs.size != OBS_DIM:
            raise SystemExit(f"obs has {obs.size} values, expected {OBS_DIM}")

        outputs = policy.run(
            None,
            {"obs": obs[np.newaxis], "h_in": h, "c_in": c},
        )
        actions = np.asarray(outputs[0], dtype=np.float64).reshape(3)
        h, c = outputs[1], outputs[2]
        if not np.isfinite(actions).all():
            raise SystemExit(f"non-finite action at step {step}: {actions}")
        cmd = np.tanh(actions) * ACTION_SCALE
        if np.any(np.abs(cmd) > ACTION_SCALE):
            raise SystemExit(f"command outside the tanh envelope at step {step}: {cmd}")
        print(
            f"[selfcheck] step {step:2d}  s_track={path_step.s_track:5.2f}  "
            f"d_path={path_step.distance_to_path:4.2f}  raw={actions.round(3)}  cmd={cmd.round(3)}"
        )

    print("[selfcheck] OK: encoder, observation assembly and policy all run together.")


if __name__ == "__main__":
    main()
