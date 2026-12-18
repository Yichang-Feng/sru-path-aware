#!/usr/bin/env python3
"""Probe why case-B local repair (`Prm.local_world_reference_path`) fails on invalid nominal paths.

Creates the Go2W Play env with `episode_prop` blockers disabled (prob=0) so only case-B seeds run,
resets episodes without stepping physics, and for every invalid nominal episode that still has
`world_paths.active == False` records the failure stage: local path none / too many points /
dense anchor failure / tube A* failure, plus path/slope/terrain metadata.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Nav-MDPO-Go2W-PathAware-V1p6-Play-v0")
parser.add_argument("--num_envs", type=int, default=24)
parser.add_argument("--rounds", type=int, default=30)
parser.add_argument("--terrain_seed", type=int, default=7)
parser.add_argument("--terrain_only", type=str, default=None)
parser.add_argument("--out", type=str, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
# This probe never needs a window: always run headless (Isaac Sim's GUI cannot render on this box).
args_cli.headless = True
args_cli.enable_cameras = False

for _k, _v in {
    "GO2W_ACTOR_LOCAL_ONLY": "1",
    "GO2W_WORLD_PATH": "1",
    "GO2W_BLOCKER_MODE": "episode_prop",
    "GO2W_BLOCKER_PROB_START": "0",
    "GO2W_BLOCKER_PROB_END": "0",
    "GO2W_BLOCKER_CURRICULUM_ITERS": "1",
    "GO2W_DETOUR_REWARD": "1",
    "GO2W_DETOUR_PROGRESS_WEIGHT": "0",
    "GO2W_ASTAR_MODE": "grid_fallback",
    "GO2W_S1B_DISPLACEMENT_CAP": "0",
}.items():
    os.environ.setdefault(_k, _v)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
import isaaclab_nav_task  # noqa: F401,E402
from isaaclab_nav_task.navigation.mdp.navigation.prm import line  # noqa: E402  (skimage line)


def classify_tiles(env):
    terrain = env.unwrapped.scene.terrain
    heights = getattr(terrain, "_height_field_visual", None)
    if heights is None:
        return ["all"]
    platform_mask = getattr(terrain, "_height_field_platform_mask", None)
    door_points = getattr(terrain, "_height_field_door_points", None)
    labels = []
    for i, tile in enumerate(heights):
        if door_points is not None and float(door_points[i, 0, 0]) >= 0:
            labels.append("doors")
            continue
        if platform_mask is not None and float(platform_mask[i].float().mean()) >= 0.01:
            labels.append("stairs")
            continue
        h = tile.cpu().numpy()
        pit_frac = float((h < 0).mean())
        wall_frac = float((h > 10).mean())
        if pit_frac >= 0.01:
            labels.append("pits")
        elif wall_frac >= 0.12:
            labels.append("maze")
        else:
            labels.append("non_maze")
    return labels


def dense_repair_stage(prm, path_h):
    """Replicate the pre-A* stages of `local_world_reference_paths` (single-sided)."""
    pts = np.asarray(path_h, dtype=np.float64)
    xy = pts[:, :2]
    rows, cols = prm._world_height_np.shape
    free_base = prm._world_free_np
    base_clear = getattr(prm, "_world_clearance_np", None)
    if base_clear is None or base_clear.shape != free_base.shape:
        from scipy.ndimage import distance_transform_edt

        base_clear = (distance_transform_edt(free_base) * prm.h_scale).astype(np.float32)
        prm._world_clearance_np = base_clear
    clearance_m = 0.31
    allowed = free_base & (np.asarray(base_clear, dtype=np.float32) >= clearance_m)
    has_z = pts.shape[1] >= 3
    zs = pts[:, 2].astype(np.float64) if has_z else prm._world_height_np[
        np.clip(np.rint(xy[:, 0]).astype(np.int64), 0, rows - 1),
        np.clip(np.rint(xy[:, 1]).astype(np.int64), 0, cols - 1),
    ].astype(np.float64)
    ix0 = np.clip(np.rint(xy[:, 0]).astype(np.int64), 0, rows - 1)
    iy0 = np.clip(np.rint(xy[:, 1]).astype(np.int64), 0, cols - 1)
    z_offset_units = float(np.median(zs - prm._world_height_np[ix0, iy0].astype(np.float64)))
    step_cells = 1.0
    n_pts = len(xy)
    seg_vec = xy[1:] - xy[:-1]
    seg_len = np.linalg.norm(seg_vec, axis=1)
    cum_orig = np.concatenate([[0.0], np.cumsum(seg_len)])
    dense_xy_l, dense_z_l, dense_arc_l, dense_src_seg = [], [], [], []
    for i in range(n_pts - 1):
        p0, p1 = xy[i], xy[i + 1]
        length = float(seg_len[i])
        if length < 1e-12:
            continue
        n_steps = max(1, int(math.ceil(length / step_cells)))
        for k in range(n_steps):
            t = k / float(n_steps)
            dense_xy_l.append(p0 + t * (p1 - p0))
            dense_z_l.append(float(zs[i] + t * (zs[i + 1] - zs[i])))
            dense_arc_l.append(float(cum_orig[i] + t * length))
            dense_src_seg.append(i)
    dense_xy_l.append(xy[-1].copy())
    dense_z_l.append(float(zs[-1]))
    dense_arc_l.append(float(cum_orig[-1]))
    dense_src_seg.append(n_pts - 2)
    dense_xy = np.asarray(dense_xy_l, dtype=np.float64)
    dense_z = np.asarray(dense_z_l, dtype=np.float64)
    dense_arc = np.asarray(dense_arc_l, dtype=np.float64)
    dense_src_seg = np.asarray(dense_src_seg)
    n_dense = len(dense_xy)
    if n_dense < 2:
        return {"stage": "dense<2", "n_dense": n_dense}
    max_dh = float(prm.cfg.max_height_diff)
    dense_blocked = np.zeros(n_dense - 1, dtype=bool)
    for k in range(n_dense - 1):
        p1, p2 = dense_xy[k], dense_xy[k + 1]
        if not (prm.in_bounds(p1) and prm.in_bounds(p2)):
            dense_blocked[k] = True
            continue
        cc, rr = prm._segment_cells(p1, p2)
        heights = prm._world_height_np[cc, rr]
        if not np.all(np.abs(np.diff(heights)) <= max_dh) or not allowed[cc, rr].all():
            dense_blocked[k] = True
    steps_by_seg = {}
    for k in range(n_dense - 1):
        steps_by_seg.setdefault(int(dense_src_seg[k]), []).append(k)
    for i in range(n_pts - 1):
        ks = steps_by_seg.get(i)
        if not ks:
            continue
        p1, p2 = xy[i], xy[i + 1]
        if not (prm.in_bounds(p1) and prm.in_bounds(p2)):
            continue
        cc, rr = prm._segment_cells(p1, p2)
        heights = prm._world_height_np[cc, rr]
        bad_cells = ~allowed[cc, rr]
        if len(heights) > 1:
            dh_bad = np.abs(np.diff(heights)) > max_dh
            if dh_bad.any():
                affected = np.zeros(len(heights), dtype=bool)
                affected[:-1] |= dh_bad
                affected[1:] |= dh_bad
                bad_cells = bad_cells | affected
        if not bad_cells.any():
            continue
        cand_idx = list(ks) + [ks[-1] + 1]
        cand_xy = dense_xy[cand_idx, :2]
        bad_xy = np.column_stack([cc[bad_cells], rr[bad_cells]]).astype(np.float64)
        seg_steps = set(steps_by_seg[i])
        for cell_xy in bad_xy:
            j = int(np.argmin(np.linalg.norm(cand_xy - cell_xy[None, :], axis=1)))
            point_idx = cand_idx[j]
            for dense_step in (point_idx - 1, point_idx):
                if dense_step in seg_steps:
                    dense_blocked[dense_step] = True

    def dense_point_ok(k):
        px = float(dense_xy[k, 0])
        py = float(dense_xy[k, 1])
        for x, y in ((int(round(px)), int(round(py))), (int(px), int(py))):
            if not (0 <= x < rows and 0 <= y < cols) or not free_base[x, y]:
                return False
            if not bool(allowed[x, y]) and k != 0 and k != n_dense - 1:
                return False
        return True

    runs = []
    i = 0
    anchor_fail = False
    while i < n_dense - 1:
        if not dense_blocked[i]:
            i += 1
            continue
        j = i
        while j + 1 < n_dense - 1 and dense_blocked[j + 1]:
            j += 1
        a, b = i, j + 1
        while a > 0 and not dense_point_ok(a):
            a -= 1
        while b < n_dense - 1 and not dense_point_ok(b):
            b += 1
        if not dense_point_ok(a) or not dense_point_ok(b):
            anchor_fail = True
            run_status = "anchor_fail"
        else:
            run_status = "anchor_ok"
        if runs and a <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], b)
            runs[-1][2].append(run_status)
        else:
            runs.append([a, b, [run_status]])
        i = j + 1

    from scipy.ndimage import label as cc_label

    conn8 = np.ones((3, 3), dtype=bool)
    cells_fail = 0
    cells_checked = 0
    fail_diags = []
    for a, b, stats in runs:
        if "anchor_fail" in stats:
            continue
        cells_checked += 1
        start = (int(round(float(dense_xy[a, 0]))), int(round(float(dense_xy[a, 1]))))
        goal = (int(round(float(dense_xy[b, 0]))), int(round(float(dense_xy[b, 1]))))
        cells = prm._local_detour_cells(
            dense_xy[a : b + 1], start, goal, free_base, allowed, clearance_m, 2.0, side_preference=0
        )
        if cells is None:
            cells_fail += 1
            # Global connectivity on the allowed (free + clearance>=0.31) map.
            g_labels, _ = cc_label(allowed, structure=conn8)
            glob_same = (
                0 <= start[0] < rows and 0 <= start[1] < cols
                and 0 <= goal[0] < rows and 0 <= goal[1] < cols
                and g_labels[start] != 0 and g_labels[start] == g_labels[goal]
            )
            # Tube-restricted connectivity (radius 20 cells = 2 m).
            radius_cells = 20.0
            pad = int(np.ceil(radius_cells)) + 1
            poly = dense_xy[a : b + 1]
            x0 = max(0, int(np.floor(poly[:, 0].min())) - pad)
            x1 = min(rows - 1, int(np.ceil(poly[:, 0].max())) + pad)
            y0 = max(0, int(np.floor(poly[:, 1].min())) - pad)
            y1 = min(cols - 1, int(np.ceil(poly[:, 1].max())) + pad)
            gx, gy = np.meshgrid(
                np.arange(x0, x1 + 1, dtype=np.float64),
                np.arange(y0, y1 + 1, dtype=np.float64),
                indexing="ij",
            )
            d2 = np.full(gx.shape, np.inf, dtype=np.float64)
            for k in range(len(poly) - 1):
                ax, ay = float(poly[k, 0]), float(poly[k, 1])
                bx, by = float(poly[k + 1, 0]), float(poly[k + 1, 1])
                vx, vy = bx - ax, by - ay
                l2 = vx * vx + vy * vy
                if l2 < 1e-12:
                    t = np.zeros_like(gx)
                else:
                    t = np.clip(((gx - ax) * vx + (gy - ay) * vy) / l2, 0.0, 1.0)
                d2 = np.minimum(d2, (gx - (ax + t * vx)) ** 2 + (gy - (ay + t * vy)) ** 2)
            tube = d2 <= radius_cells * radius_cells + 1e-9
            sub_allowed = allowed[x0 : x1 + 1, y0 : y1 + 1] & tube
            sub_free = free_base[x0 : x1 + 1, y0 : y1 + 1]
            # `ok` in _local_detour_cells also accepts start/goal cells even if not allowed,
            # as long as they are free (and inside bbox).
            ok_map = sub_allowed.copy()
            s_local = (start[0] - x0, start[1] - y0)
            g_local = (goal[0] - x0, goal[1] - y0)
            s_in = 0 <= s_local[0] < ok_map.shape[0] and 0 <= s_local[1] < ok_map.shape[1]
            g_in = 0 <= g_local[0] < ok_map.shape[0] and 0 <= g_local[1] < ok_map.shape[1]
            if s_in:
                ok_map[s_local] |= bool(sub_free[s_local])
            if g_in:
                ok_map[g_local] |= bool(sub_free[g_local])
            t_labels, _ = cc_label(ok_map, structure=conn8)
            s_ok = bool(s_in and sub_free[s_local])
            g_ok = bool(g_in and sub_free[g_local])
            tube_same = bool(s_ok and g_ok and t_labels[s_local] != 0 and t_labels[s_local] == t_labels[g_local])
            fail_diags.append(
                {
                    "run_len": int(b - a),
                    "s_ok": s_ok,
                    "g_ok": g_ok,
                    "global_same_component": bool(glob_same),
                    "tube_same_component": tube_same,
                    "start_allowed": bool(allowed[start]) if 0 <= start[0] < rows and 0 <= start[1] < cols else None,
                    "goal_allowed": bool(allowed[goal]) if 0 <= goal[0] < rows and 0 <= goal[1] < cols else None,
                    "mean_clear_start_goal": float(
                        (base_clear[start] + base_clear[goal]) / 2.0
                    )
                    if 0 <= start[0] < rows and 0 <= start[1] < cols and 0 <= goal[0] < rows and 0 <= goal[1] < cols
                    else None,
                }
            )
    return {
        "n_dense": n_dense,
        "dense_blocked_frac": float(dense_blocked.mean()),
        "n_runs": len(runs),
        "anchor_fail": anchor_fail,
        "cells_checked": cells_checked,
        "cells_fail": cells_fail,
        "run_lengths": [int(b - a) for a, b, _ in runs],
        "fail_diags": fail_diags,
    }


def main():
    spec = gym.spec(args_cli.task)
    env_cfg = spec.kwargs.get("env_cfg_entry_point")()
    env_cfg.scene.num_envs = args_cli.num_envs
    if env_cfg.scene.terrain.terrain_generator is not None:
        gen = env_cfg.scene.terrain.terrain_generator
        gen.seed = args_cli.terrain_seed
        np.random.seed(args_cli.terrain_seed)
        torch.manual_seed(args_cli.terrain_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args_cli.terrain_seed)
        if args_cli.terrain_only:
            gen.sub_terrains = {args_cli.terrain_only: gen.sub_terrains[args_cli.terrain_only]}
            gen.sub_terrains[args_cli.terrain_only].proportion = 1.0
    for term_cfg in env_cfg.commands.__dict__.values():
        if getattr(term_cfg, "debug_vis", False):
            term_cfg.debug_vis = False
    env = gym.make(args_cli.task, cfg=env_cfg)
    uw = env.unwrapped
    cmd = uw.command_manager.get_term("robot_goal")
    labels = classify_tiles(env)
    terrain = uw.scene.terrain
    num_cols = int(uw.cfg.scene.terrain.terrain_generator.num_cols)

    failures = []
    n_invalid = 0
    n_repaired = 0
    invalid_reasons_all = Counter()
    invalid_category_all = Counter()
    invalid_grid_fallback_all = 0
    invalid_a_star_failed_all = 0
    all_a_star_failed = 0
    all_grid_fallback = 0
    invalid_examples = []
    for rnd in range(args_cli.rounds):
        env.reset()
        pm = cmd.paths_manager
        wpt = cmd.world_paths
        for eid in range(uw.num_envs):
            blocker_size = float(cmd._episode_blocker_size[eid].item()) if hasattr(cmd, "_episode_blocker_size") else 0.0
            if blocker_size > 0.0:
                continue
            if bool(pm.a_star_failed[eid].item()):
                all_a_star_failed += 1
            if bool(pm.a_star_grid_fallback[eid].item()):
                all_grid_fallback += 1
            invalid = bool(cmd._episode_has_invalid_path[eid].item())
            if not invalid:
                continue
            n_invalid += 1
            lvl = int(terrain.terrain_levels[eid].item())
            typ = int(terrain.terrain_types[eid].item())
            tid = lvl * num_cols + typ
            label = labels[tid] if 0 <= tid < len(labels) else "all"
            gp = pm.paths[eid]
            prm = getattr(gp, "prm", None)
            path_h = np.asarray(gp.path, dtype=np.float64)
            _reasons_all = {"clearance": 0, "height": 0, "oob": 0, "free": 0}
            for i in range(len(path_h) - 1):
                p1, p2 = path_h[i], path_h[i + 1]
                if not (prm.in_bounds(p1) and prm.in_bounds(p2)):
                    _reasons_all["oob"] += 1
                    continue
                if prm.world_segment_passable(p1, p2, 0.31):
                    continue
                cc, rr = prm._segment_cells(p1, p2)
                hs = prm._world_height_np[cc, rr]
                if len(hs) > 1 and not np.all(np.abs(np.diff(hs)) <= prm.cfg.max_height_diff):
                    _reasons_all["height"] += 1
                elif float(prm._world_clearance_np[cc, rr].min()) < 0.31:
                    _reasons_all["clearance"] += 1
                elif not prm._world_free_np[cc, rr].all():
                    _reasons_all["free"] += 1
            for k, v in _reasons_all.items():
                invalid_reasons_all[k] += v
            if len(invalid_examples) < 12:
                for i in range(len(path_h) - 1):
                    p1, p2 = path_h[i], path_h[i + 1]
                    if prm.world_segment_passable(p1, p2, 0.31):
                        continue
                    cc, rr = prm._segment_cells(p1, p2)
                    hs = prm._world_height_np[cc, rr]
                    invalid_examples.append(
                        {
                            "terrain": label,
                            "category": getattr(gp, "category", None),
                            "seg_i": i,
                            "p1": [float(p1[0]), float(p1[1])],
                            "p2": [float(p2[0]), float(p2[1])],
                            "n_cells": int(len(cc)),
                            "min_clear": float(prm._world_clearance_np[cc, rr].min()),
                            "max_dh": float(np.abs(np.diff(hs)).max()) if len(hs) > 1 else 0.0,
                            "not_free": int((~prm._world_free_np[cc, rr]).sum()),
                            "cells": [[int(x), int(y)] for x, y in zip(cc.tolist(), rr.tolist())][:12],
                        }
                    )
                    break
            invalid_category_all[f"{getattr(gp, 'category', None)}|{label}"] += 1
            if bool(pm.a_star_grid_fallback[eid].item()):
                invalid_grid_fallback_all += 1
            if bool(pm.a_star_failed[eid].item()):
                invalid_a_star_failed_all += 1
            if bool(wpt.active[eid]):
                n_repaired += 1
                continue
            rec = {
                "round": rnd,
                "env_id": eid,
                "terrain": label,
                "tile_id": tid,
                "category": getattr(gp, "category", None),
                "a_star_failed": bool(pm.a_star_failed[eid].item()),
                "a_star_grid_fallback": bool(pm.a_star_grid_fallback[eid].item()),
                "n_seg_invalid": int((~pm.seg_passable[eid]).sum().item()),
                "path_category": getattr(gp, "category", None),
            }
            reasons = {"clearance": 0, "height": 0, "oob": 0, "free": 0}
            try:
                for i in range(len(path_h) - 1):
                    p1, p2 = path_h[i], path_h[i + 1]
                    if not (prm.in_bounds(p1) and prm.in_bounds(p2)):
                        reasons["oob"] += 1
                        continue
                    if prm.world_segment_passable(p1, p2, 0.31):
                        continue
                    cc, rr = prm._segment_cells(p1, p2)
                    hs = prm._world_height_np[cc, rr]
                    if len(hs) > 1 and not np.all(np.abs(np.diff(hs)) <= prm.cfg.max_height_diff):
                        reasons["height"] += 1
                    elif float(prm._world_clearance_np[cc, rr].min()) < 0.31:
                        reasons["clearance"] += 1
                    elif not prm._world_free_np[cc, rr].all():
                        reasons["free"] += 1
                rec["invalid_reasons"] = reasons
            except Exception as exc:
                rec["invalid_reasons_error"] = repr(exc)
            try:
                ret = prm.local_world_reference_path(
                    path_h, extra_obstacle_mask=None, clearance_m=0.31, tube_radius_m=2.0
                )
            except Exception as exc:
                ret = None
                rec["exception"] = repr(exc)
            if ret is None:
                rec["ret_len"] = None
                rec["stage"] = "ret_none"
            else:
                rec["ret_len"] = int(len(ret))
                if len(ret) > 512:
                    rec["stage"] = "ret_over_512"
                else:
                    rec["stage"] = "ret_ok_but_not_set"  # should not happen
            if rec["stage"] != "ret_ok_but_not_set":
                try:
                    rec["detail"] = dense_repair_stage(prm, path_h)
                    if rec["detail"].get("anchor_fail"):
                        rec["stage"] = "anchor_fail"
                    elif rec["detail"].get("cells_fail", 0) > 0:
                        rec["stage"] = "tube_astar_fail"
                    elif rec["detail"].get("n_runs", 0) == 0:
                        rec["stage"] = "no_blocked_runs"
                    else:
                        rec["stage"] = "stage_other"
                except Exception as exc:
                    rec["detail_error"] = repr(exc)
            failures.append(rec)

    all_fail_diags = []
    for r in failures:
        all_fail_diags.extend(r.get("detail", {}).get("fail_diags", []))
    reason_totals = Counter()
    for r in failures:
        for k, v in (r.get("invalid_reasons") or {}).items():
            reason_totals[k] += v
    summary = {
        "invalid_examples": invalid_examples,
        "invalid_reasons_all": {str(k): v for k, v in invalid_reasons_all.items()},
        "invalid_category_all": {str(k): v for k, v in invalid_category_all.items()},
        "invalid_grid_fallback_episodes": invalid_grid_fallback_all,
        "invalid_a_star_failed_episodes": invalid_a_star_failed_all,
        "all_a_star_failed_episodes": all_a_star_failed,
        "all_grid_fallback_episodes": all_grid_fallback,
        "fail_invalid_reason_totals": {str(k): v for k, v in reason_totals.items()},
        "fail_tube4_ok": sum(1 for r in failures if r.get("ret_tube4_ok")),
        "fail_tube8_ok": sum(1 for r in failures if r.get("ret_tube8_ok")),
        "fail_tube_tested": sum(1 for r in failures if "ret_tube4_ok" in r),
        "fail_run_diags_n": len(all_fail_diags),
        "fail_run_global_connected": sum(1 for d in all_fail_diags if d["global_same_component"]),
        "fail_run_tube_connected": sum(1 for d in all_fail_diags if d["tube_same_component"]),
        "fail_run_s_ok": sum(1 for d in all_fail_diags if d["s_ok"]),
        "fail_run_g_ok": sum(1 for d in all_fail_diags if d["g_ok"]),
        "fail_run_start_allowed": sum(1 for d in all_fail_diags if d["start_allowed"]),
        "fail_run_goal_allowed": sum(1 for d in all_fail_diags if d["goal_allowed"]),
        "invalid_nominal_total": n_invalid,
        "case_b_repaired": n_repaired,
        "case_b_failed": len(failures),
        "failed_by_terrain": {str(k): v for k, v in Counter(r["terrain"] for r in failures).items()},
        "failed_by_stage": {str(k): v for k, v in Counter(r["stage"] for r in failures).items()},
        "failed_by_terrain_stage": {
            f"{k[0]}|{k[1]}": v for k, v in Counter((r["terrain"], r["stage"]) for r in failures).items()
        },
        "failed_by_category": {str(k): v for k, v in Counter(r["category"] for r in failures).items()},
        "ret_none": sum(1 for r in failures if r.get("ret_len") is None),
        "ret_over_512": sum(1 for r in failures if (r.get("ret_len") or 0) > 512),
    }
    print(json.dumps(summary, indent=2, default=str))
    for r in failures[:15]:
        print(json.dumps(r, default=str))
    if args_cli.out:
        with open(args_cli.out, "w") as f:
            json.dump({"summary": summary, "failures": failures}, f, indent=1, default=str)
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
