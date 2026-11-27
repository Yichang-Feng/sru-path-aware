"""Replicate `heading_progress_to_path` (v1.2) and a fixed version, without Isaac.

The question: is the paid total really `ref_0 - ref_T` (a potential), or does putting `fade` on the
payment side break that? Both versions are transcribed from
`sru-navigation-sim/isaaclab_nav_task/navigation/mdp/rewards.py`; `max_step_rad = 0.2`.
"""
import math

MAX_STEP = 0.2
FADE_DIST = 1.0


def fade_of(dist_goal):
    return min(max(dist_goal / FADE_DIST, 0.0), 1.0)


def step_current(ref, err, dist_goal):
    """v1.2 as shipped: the reference integrates *err*, the payment is fade * delta."""
    delta = max(-MAX_STEP, min(MAX_STEP, ref - err))
    ref = min(max(ref - delta, 0.0), math.pi)
    return ref, fade_of(dist_goal) * delta


def step_fixed(ref, err, dist_goal):
    """Proposal: fade multiplies the integrated state, so every paid delta is the potential's delta."""
    q = fade_of(dist_goal) * err
    delta = max(-MAX_STEP, min(MAX_STEP, ref - q))
    ref = min(max(ref - delta, 0.0), math.pi)
    return ref, delta


def run(traj, kind):
    step = step_current if kind == "current" else step_fixed
    ref = traj[0][0] if kind == "current" else fade_of(traj[0][1]) * traj[0][0]
    paid = 0.0
    for err, dist in traj[1:]:
        ref, p = step(ref, err, dist)
        paid += p
    return paid, ref


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def orbit(speed_rad_per_step, steps, radius=0.45, offset=0.35):
    """The robot circles a point 0.35 m from the goal at 0.45 m radius: the bearing to the carrot
    sweeps the full 2*pi per lap, so err = |bearing| runs 0 -> pi -> 0 twice, and dist_goal
    oscillates between 0.10 and 0.80 (fade between 0.10 and 0.80)."""
    traj = []
    for t in range(steps + 1):
        bearing = speed_rad_per_step * t
        err = abs(wrap_pi(bearing))
        dist = math.sqrt(radius**2 + offset**2 - 2.0 * radius * offset * math.cos(bearing))
        traj.append((err, dist))
    return traj


def approach_then_wiggle(wiggle_steps, wiggle_cycles):
    """Normal approach (err 1.5 -> 0.30, dist 4.0 -> 0.55), then `wiggle_steps` of
    err/dist oscillation *in antiphase*, starting and ending at the same state."""
    traj = [(1.5 - 1.2 * (t / 60.0), 4.0 - 3.45 * (t / 60.0)) for t in range(61)]
    base_e, base_d = traj[-1]
    for t in range(1, wiggle_steps + 1):
        s = math.sin(2.0 * math.pi * wiggle_cycles * t / wiggle_steps)
        traj.append((max(base_e + 0.60 * s, 0.0), max(base_d - 0.40 * s, 0.01)))
    return traj


if __name__ == "__main__":
    print("--- A. in-place 180 deg turn, away from the goal (fade = 1 throughout) ---")
    traj = [(3.14159, 5.0)] + [(max(3.14159 - 0.2 * i, 0.0), 5.0) for i in range(1, 17)]
    for kind in ("current", "fixed"):
        paid, _ = run(traj, kind)
        print(f"  {kind:8s} paid {paid:+.4f}   (expected pi = {math.pi:.4f})")

    print("\n--- B. full laps around the goal: closed loop, true heading change = 0 ---")
    for speed, steps in ((0.20, 32), (0.20, 94), (0.20, 314)):
        traj = orbit(speed, steps)
        cur, _ = run(traj, "current")
        fix, _ = run(traj, "fixed")
        print(f"  {steps:4d} steps ({steps * speed / (2 * math.pi):.1f} laps): current pays {cur:+.3f} | fixed pays {fix:+.3f}")

    print("\n--- C. length independence: same start, same end state, 121 / 181 / 301 steps ---")
    for steps, cycles in ((60, 2), (120, 4), (240, 8)):
        traj = approach_then_wiggle(steps, cycles)
        cur, _ = run(traj, "current")
        fix, _ = run(traj, "fixed")
        print(f"  {len(traj) - 1:4d} steps: true change {traj[0][0] - traj[-1][0]:+.3f} | current pays {cur:+.3f} | fixed pays {fix:+.3f}")

    print("\n--- D. ordinary approach + a short wiggle: fade on vs fade pinned to 1 ---")
    traj = approach_then_wiggle(60, 2)
    paid_fade, _ = run(traj, "current")
    ref = traj[0][0]
    paid_flat = 0.0
    for err, dist in traj[1:]:
        old = ref
        ref, _ = step_current(ref, err, dist)
        paid_flat += old - ref
    print(f"  fade applied {paid_fade:+.3f} | fade pinned to 1 {paid_flat:+.3f} | leak {paid_fade - paid_flat:+.3f}")
