#!/usr/bin/env python3
"""Per-terrain and stair-steepness breakdown of an `eval_policy.py` JSON dump.

`eval_policy.py` already writes a markdown table in which episodes are bucketed by the tile label
it reads off the height field (maze / non_maze / stairs / pits). This script re-derives the same
buckets from the raw per-episode JSON and adds the one split the markdown does not have: the
steepest planned segment (`dir_z_max`), which is the direct measure of "the path points up like a
staircase". The v1.5d freeze report used `dir_z_max >= 0.35` as the stairs criterion, so the same
threshold is kept here to make the numbers comparable.

Usage:
    python scripts/analyze_eval_buckets.py docs/evals/<run>_final_90s.json \
        [--out docs/reports/<run>_per_terrain.md]

Every statistic is computed from the episode records; no simulation is involved.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics


def _finite(values):
    return [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    speeds = _finite([r.get("in_goal_speed_p50") for r in rows])
    return {
        "n": n,
        "sr": sum(bool(r.get("success")) for r in rows) / n,
        "timeout": sum(not bool(r.get("ended_early", True)) for r in rows) / n,
        "freeze": statistics.median(r.get("freeze_frac", 0.0) for r in rows),
        "d_path": statistics.median(r.get("d_path_median", float("nan")) for r in rows),
        "d_path_p90": statistics.median(r.get("d_path_p90", float("nan")) for r in rows),
        "min_dist": statistics.median(r.get("min_dist", float("nan")) for r in rows),
        "dwell_run": statistics.median(r.get("max_dwell_run", 0) for r in rows),
        "goal_speed": statistics.median(speeds) if speeds else float("nan"),
        "reverse": statistics.median(r.get("reverse_frac", 0.0) for r in rows),
        "dir_z": statistics.median(r.get("dir_z_max", 0.0) for r in rows),
    }


def fmt(row: dict) -> str:
    if row["n"] == 0:
        return "| 0 | - | - | - | - | - | - |"
    return (
        f"| {row['n']} | {row['sr']:.3f} | {row['timeout']:.3f} | {row['freeze']:.3f} | "
        f"{row['d_path']:.2f} | {row['dwell_run']:.0f} | {row['goal_speed']:.2f} | {row['dir_z']:.2f} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", help="JSON dump written by eval_policy.py --dump_json")
    parser.add_argument("--label", default="", help="Label prepended to the report headings")
    parser.add_argument("--out", default=None, help="Markdown output path")
    args = parser.parse_args()

    rows = json.load(open(args.records))
    by_tile: dict[str, list] = {}
    for r in rows:
        by_tile.setdefault(r.get("tile", "all"), []).append(r)

    steep = [r for r in rows if r.get("dir_z_max", 0.0) >= 0.35]
    moderate = [r for r in rows if 0.2 <= r.get("dir_z_max", 0.0) < 0.35]
    flat = [r for r in rows if r.get("dir_z_max", 0.0) < 0.2]

    lines = [
        f"# 分地形 / 坡度分档评测{f'（{args.label}）' if args.label else ''}",
        "",
        f"- episodes: {len(rows)}",
        f"- records: `{args.records}`",
        "",
        "## 按 tile 分类",
        "",
        "| bucket | n | SR | timeout share | freeze_frac(median) | d_path(median, m) | max dwell run(median) | in-goal speed p50 | dir_z_max(median) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key in ["all"] + sorted(k for k in by_tile if k != "all"):
        lines.append(f"| {key} " + fmt(aggregate(rows if key == "all" else by_tile.get(key, []))))

    lines += [
        "",
        "## 按计划路径最陡段 dir_z_max 分档",
        "",
        "| bucket | n | SR | timeout share | freeze_frac(median) | d_path(median, m) | max dwell run(median) | in-goal speed p50 | dir_z_max(median) |",
        "|---|---|---|---|---|---|---|---|---|",
        "| dir_z < 0.2 " + fmt(aggregate(flat)),
        "| 0.2 <= dir_z < 0.35 " + fmt(aggregate(moderate)),
        "| dir_z >= 0.35 " + fmt(aggregate(steep)),
    ]

    ascent = [r for r in rows if r.get("dz_net_m", 0.0) >= 0.2]
    flat_net = [r for r in rows if -0.2 < r.get("dz_net_m", 0.0) < 0.2]
    descent = [r for r in rows if r.get("dz_net_m", 0.0) <= -0.2]
    lines += [
        "",
        "## 按计划路径净爬升 dz_net 分档",
        "",
        "| bucket | n | SR | timeout share | freeze_frac(median) | d_path(median, m) | max dwell run(median) | in-goal speed p50 | dir_z_max(median) |",
        "|---|---|---|---|---|---|---|---|---|",
        "| dz_net >= 0.2（上坡） " + fmt(aggregate(ascent)),
        "| -0.2 < dz_net < 0.2（平） " + fmt(aggregate(flat_net)),
        "| dz_net <= -0.2（下坡） " + fmt(aggregate(descent)),
    ]

    # The acceptance criterion in the v1.6 plan (G3) is on stair-like episodes, which the tile label
    # alone can miss: a stairs tile whose planned path stays on the landing has dir_z ~ 0.
    stairs = by_tile.get("stairs", [])
    stairs_steep = [r for r in stairs if r.get("dir_z_max", 0.0) >= 0.35]
    stairs_descent = [r for r in stairs if r.get("dz_net_m", 0.0) <= -0.2]
    lines += [
        "",
        "## 楼梯专项",
        "",
        f"- stairs tile: n={len(stairs)}, SR={aggregate(stairs).get('sr', float('nan')):.3f}",
        f"- dir_z >= 0.35（全部地形）: n={len(steep)}, SR={aggregate(steep).get('sr', float('nan')):.3f}",
        f"- stairs tile 且 dir_z >= 0.35: n={len(stairs_steep)}, SR={aggregate(stairs_steep).get('sr', float('nan')):.3f}",
        f"- stairs tile 且 dz_net <= -0.2（下楼梯）: n={len(stairs_descent)}, SR={aggregate(stairs_descent).get('sr', float('nan')):.3f}",
        "",
    ]

    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
