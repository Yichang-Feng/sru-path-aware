#!/usr/bin/env python3
"""Dump the *effective* B2W navigation config, for checking docs/specs/architecture.md.

Isaac Kit redirects Python's stdout into its own log, so anything printed here disappears. The
dump therefore goes to a file (`--out`, default `/tmp/b2w_env_cfg.md`) and you read it back:

    PYTHONPATH="$PWD/sru-navigation-learning:$PWD/sru-navigation-sim" \
      ~/miniforge3/envs/sru-pathaware/bin/python scripts/dump_env_cfg.py
    cat /tmp/b2w_env_cfg.md

What it prints is what the environment really uses - after `__post_init__` of the B2W config, after
`apply_path_aware_v2`, with the base `RewardsCfg` merged in - which is the thing the doc claims to
describe. Compare the reward table with architecture.md §9.1, the termination flags with §10.1, and
the observation order with §5.

Usage:
    python scripts/dump_env_cfg.py [--out PATH] [--play]
"""
from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--out", default="/tmp/b2w_env_cfg.md")
parser.add_argument("--play", action="store_true", help="dump the PLAY config instead of the training one")
_args, _unknown = parser.parse_known_args()

# Boot Isaac Sim first: `isaaclab_nav_task` imports `pxr` at module level.
from isaaclab.app import AppLauncher  # noqa: E402

_app_parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(_app_parser)
_app_args, _ = _app_parser.parse_known_args([])
_app_args.headless = True
_app_args.enable_cameras = False
_app = AppLauncher(_app_args).app

from isaaclab_nav_task.navigation.config.b2w.navigation_env_cfg import (  # noqa: E402
    B2WNavigationEnvCfg,
    B2WNavigationEnvCfg_PLAY,
)

cfg = B2WNavigationEnvCfg_PLAY() if _args.play else B2WNavigationEnvCfg()
lines: list[str] = []


def w(text: str = "") -> None:
    lines.append(text)


w(f"# {'PLAY' if _args.play else 'TRAIN'} config")
w(
    f"decimation={cfg.decimation} sim.dt={cfg.sim.dt} step_dt={cfg.decimation * cfg.sim.dt} "
    f"episode_length_s={cfg.episode_length_s} low_level_decimation={cfg.low_level_decimation} "
    f"num_envs={cfg.scene.num_envs}"
)
w("")
w("## rewards  (weight; the manager multiplies by step_dt, Episode_Reward/* is divided by episode_length_s)")
for name, term in cfg.rewards.__dict__.items():
    if hasattr(term, "weight"):
        fn = getattr(term.func, "__name__", str(term.func))
        w(f"  {name:26s} {term.weight:>10}  {fn}  {getattr(term, 'params', {})}")
w("")
w("## terminations")
for name, term in cfg.terminations.__dict__.items():
    if hasattr(term, "func"):
        w(f"  {name:22s} time_out={getattr(term, 'time_out', None)!s:5s} {getattr(term.func, '__name__', '')}")
w("")
w("## observations  (order is the concatenation order - the network slices positionally)")
for group_name in ("policy", "critic"):
    group = getattr(cfg.observations, group_name)
    w(f"  {group_name}: {[k for k, v in group.__dict__.items() if hasattr(v, 'func')]}")
w("")
action = cfg.actions.velocity_command
w(
    f"## actions: scaling={action.policy_scaling} use_raw_actions={action.use_raw_actions} "
    f"distr={action.policy_distr_type} low_level_decimation={action.low_level_decimation} "
    f"low_level_policy={action.low_level_policy_file.split('/')[-1]}"
)
path_cfg = cfg.commands.robot_goal.path_cfg
w(
    f"## path: pipeline={path_cfg.path_pipeline} categories={path_cfg.category_weights} "
    f"seg_padding_m={path_cfg.seg_padding_m}"
)

with open(_args.out, "w", encoding="utf-8") as handle:
    handle.write("\n".join(lines) + "\n")
print(f"[dump_env_cfg] wrote {_args.out}", file=sys.__stderr__)
_app.close()
