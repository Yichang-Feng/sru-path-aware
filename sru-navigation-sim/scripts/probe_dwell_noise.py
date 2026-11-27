#!/usr/bin/env python3
"""Point-mass toy model of the terminal dwell, used to check the noise claim in the v1p2 analysis.

`docs/reports/v1p2_early_analysis_2026-11-27.md` originally argued that the 1.5 s dwell (8 steps
inside 0.5 m) is a precision manoeuvre that policy noise (sigma ~ 1.0) makes unlikely. That claim
is checkable offline: the action pipeline is a tanh squash, a fixed scale and a first-order
low-pass filter, all of which are cheap to simulate.

Pipeline as it exists in `navigation_se2_actions.py`:

    cmd = tanh(a) * policy_scaling            a ~ N(mu, sigma), policy_scaling[vx] = 1.5
    v   <- alpha * v + (1 - alpha) * cmd      alpha ~ U(0.1, 0.6), per env, per dimension
    p   += v * dt                             dt = 0.2 s, perfect velocity tracking

Dwell: 8 consecutive steps with |p| <= 0.5 m. Start 0.4 m short of the goal, closing at 0.8 m/s.

Reading the table:

* sigma is NOT the binding variable. At the braking command (mu = 0) the dwell succeeds 76% of the
  time at sigma = 1.0 - the filtered noise averages out over the 1.6 s window.
* the mean forward command is: mu = 0 -> 0.76, mu = 0.4 -> 0.65, mu = 0.8 (cruise, ~1 m/s) -> 0.26,
  mu = 1.2 -> 0.05.
* lowering sigma on a policy that has not learned to brake makes it *worse*, not better: at
  mu = 0.8 the success goes 0.26 -> 0.003 as sigma falls from 1.0 to 0.37, because the noise was
  what occasionally stopped the robot inside the radius.

So the missing thing is the *braking* gradient, not noise tolerance. Run with no arguments.

Usage:
    python scripts/probe_dwell_noise.py [--trials 20000] [--seed 0]
"""
from __future__ import annotations

import argparse

import numpy as np

DT = 0.2
RADIUS = 0.5
DWELL_STEPS = 8
SCALE_VX = 1.5
HORIZON_S = 12.0


def episode(rng: np.random.Generator, mu: float, sigma: float) -> bool:
    alpha = rng.uniform(0.1, 0.6)
    position = -0.4  # already inside the radius, closing on the goal
    velocity = 0.8
    streak = 0
    for _ in range(int(HORIZON_S / DT)):
        command = np.tanh(rng.normal(mu, sigma)) * SCALE_VX
        velocity = alpha * velocity + (1.0 - alpha) * command
        position += velocity * DT
        if abs(position) <= RADIUS:
            streak += 1
            if streak >= DWELL_STEPS:
                return True
        else:
            streak = 0
    return False


def success_rate(mu: float, sigma: float, trials: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    return sum(episode(rng, mu, sigma) for _ in range(trials)) / trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sigmas = (0.0, 1.105, 1.0, 0.55, 0.37)
    print(f"{'mu (pre-tanh)':>14} " + " ".join(f"sigma={s:5.3f}" for s in sigmas))
    for mu in (0.0, 0.4, 0.8, 1.2):
        row = " ".join(
            f"{success_rate(mu, sigma, args.trials, args.seed):11.3f}" for sigma in sigmas
        )
        print(f"{mu:14.1f} {row}")
    print()
    print("sigma = 1.105 is the v1p2 log_std wall; 0.55 / 0.37 are the 2200 / 3600 iteration targets.")


if __name__ == "__main__":
    main()
