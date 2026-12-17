#!/usr/bin/env python3
"""Scoreboard for a standardized eval battery (see docs/ops/eval_protocol.md).

Reads the per-episode JSONs written by `scripts/eval_battery.sh` and produces
`docs/evals/<tag>_scoreboard.md`: one table for all five tests, per-bucket breakdowns
(mixed tiles, stair up/down, near-blocked/unblocked), Wilson 95% intervals, the protocol's
PASS/FAIL/INFO verdicts, explicitly-listed MISSING tests, and optional deltas against a
reference tag run with the same battery.

Usage:
    python scripts/summarize_eval_battery.py --tag probcur6000_iter5999 [--ref ref_tag]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STEPS_HORIZON = 450          # 90 s / 0.2 s
NEAR_DIST_M = 2.0            # near-blocked subset, same rule as the eval markdown
UP_DZ = 0.3                  # |dz_net| below this is not a net stair climb
B1_HISTORICAL_LINE = 0.225   # pre-fix stairs SR; B1 must be significantly above it
REGRESSION_PP = 0.05         # A1/A2 may not drop more than 5 pp vs the reference tag
TIMEOUT_WARN = 0.25          # higher timeout share = freeze signature
C1_MIN_NEAR = 150
C1_TARGET_NEAR = 0.50

TESTS = [
    ("A1", "mixed_deploy200", "全地形，台阶 0.15–0.18（部署档）"),
    ("A2", "mixed_h010_200", "全地形，台阶 0.10–0.12"),
    ("B1", "stairs_h010_200", "纯楼梯，0.10–0.12"),
    ("B2", "stairs_deploy200", "纯楼梯，0.15–0.18（部署档）"),
    ("C1", "prop_maze400", "强制物理障碍 maze，400 局"),
]


def wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    z = 1.96
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def _med(xs):
    xs = sorted(x for x in xs if x is not None and x == x)
    if not xs:
        return float("nan")
    return xs[len(xs) // 2]


def _p90(xs):
    xs = sorted(x for x in xs if x is not None and x == x)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * 0.9
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _is_timeout(e):
    # A full-horizon episode records `steps == max_episode_length - 1` (449 for the 90 s / 0.2 s
    # horizon), because the counter is sampled after env.step resets the episode. `ended_early`
    # is computed in eval_policy.py against that same off-by-one maximum, so prefer it and only
    # fall back to the step threshold when older records lack the field.
    if "ended_early" in e:
        return not e["ended_early"]
    return e.get("steps", 0) >= STEPS_HORIZON - 1


def stats(eps):
    n = len(eps)
    if n == 0:
        return {"n": 0}
    k = sum(1 for e in eps if e.get("success"))
    sr, lo, hi = wilson(k, n)
    return {
        "n": n,
        "k": k,
        "sr": sr,
        "lo": lo,
        "hi": hi,
        "timeout": sum(1 for e in eps if _is_timeout(e)) / n,
        "ended_early": sum(1 for e in eps if e.get("ended_early")) / n,
        "traveled": _med([e.get("traveled", 0.0) for e in eps]),
        "steps": _med([e.get("steps", 0) for e in eps]),
    }


def buckets_for(tid: str, eps):
    out = {}
    if tid in ("A1", "A2"):
        for tile in ("maze", "non_maze", "stairs", "pits", "doors"):
            sub = [e for e in eps if e.get("tile") == tile]
            if sub:
                out[tile] = stats(sub)
    elif tid in ("B1", "B2"):
        up = [e for e in eps if e.get("dz_net_m", 0.0) > UP_DZ]
        dn = [e for e in eps if e.get("dz_net_m", 0.0) < -UP_DZ]
        fl = [e for e in eps if abs(e.get("dz_net_m", 0.0)) <= UP_DZ]
        for name, sub in (("up", up), ("down", dn), ("flat", fl)):
            if sub:
                out[name] = stats(sub)
    elif tid == "C1":
        near, free, other = [], [], []
        for e in eps:
            d = e.get("dist_block_min")
            if e.get("blocked_steps", 0) > 0 and d is not None and 0 <= d < NEAR_DIST_M:
                near.append(e)
            elif e.get("blocked_steps", 0) == 0:
                free.append(e)
            else:
                other.append(e)
        if near:
            s = stats(near)
            s["rejoin"] = sum(1 for e in near if e.get("rejoined")) / len(near)
            s["detour50"] = _med([e.get("detour_distance", 0.0) for e in near])
            s["detour90"] = _p90([e.get("detour_distance", 0.0) for e in near])
            s["freeze"] = _med([e.get("freeze_frac", 0.0) for e in near])
            s["standstill"] = _med([e.get("blocked_standstill_frac", 0.0) for e in near])
            out["near"] = s
        if free:
            out["unblocked"] = stats(free)
        if other:
            out["other"] = stats(other)
    return out


def fmt_sr(s):
    return f"{s['sr']:.3f} [{s['lo']:.2f}, {s['hi']:.2f}]"


def verdict(tid, st, near, ref_st):
    if st["n"] == 0:
        return "MISSING"
    tag = "PASS"
    if tid in ("A1", "A2"):
        if ref_st and ref_st["n"] > 0:
            delta = st["sr"] - ref_st["sr"]
            tag = "PASS" if delta >= -REGRESSION_PP else "REGRESS"
        else:
            tag = "INFO"
    elif tid == "B1":
        tag = "PASS" if st["lo"] > B1_HISTORICAL_LINE else "FAIL"
    elif tid == "B2":
        tag = "INFO"
    elif tid == "C1":
        ok = near is not None and near["n"] >= C1_MIN_NEAR and near["sr"] >= C1_TARGET_NEAR
        tag = "PASS" if ok else "FAIL"
    if st["timeout"] > TIMEOUT_WARN:
        tag += "/TIMEOUT-WARN"
    return tag


def load_eps(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ref", default=None, help="reference tag run with the same battery")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--evals-dir", type=Path, default=REPO / "docs" / "evals")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    tag, ref = args.tag, args.ref
    out_path = args.out or (args.evals_dir / f"{tag}_scoreboard.md")

    manifest = {}
    mpath = args.evals_dir / f"{tag}_manifest.json"
    if mpath.exists():
        with open(mpath) as f:
            manifest = json.load(f)

    rows, details, missing = [], [], []
    this_by_tid, ref_by_tid = {}, {}
    for tid, name, desc in TESTS:
        fpath = args.evals_dir / f"{tag}_{name}_seed{args.seed}.json"
        eps = load_eps(fpath)
        if eps is None:
            missing.append(f"{tid} `{name}`（{desc}）")
            rows.append(f"| {tid} | `{name}` | - | - | - | **MISSING** | {desc} |")
            this_by_tid[tid] = None
            continue
        st = stats(eps)
        bk = buckets_for(tid, eps)
        this_by_tid[tid] = (st, bk)

        ref_st = ref_bk = None
        if ref:
            reps = load_eps(args.evals_dir / f"{ref}_{name}_seed{args.seed}.json")
            if reps is not None:
                ref_st = stats(reps)
                ref_bk = buckets_for(tid, reps)
                ref_by_tid[tid] = (ref_st, ref_bk)

        vt = verdict(tid, st, bk.get("near"), ref_st)
        hint = ""
        if tid in ("B1", "B2") and "up" in bk:
            hint = f"上楼 SR {bk['up']['sr']:.3f} (n={bk['up']['n']})"
        elif tid == "C1" and "near" in bk:
            n = bk["near"]
            hint = (f"near SR {n['sr']:.3f} (n={n['n']}) rejoin {n['rejoin']:.2f} "
                    f"detour_p50 {n['detour50']:.2f} m")
        elif tid in ("A1", "A2") and "pits" in bk:
            hint = f"maze {bk['maze']['sr']:.3f} / pits {bk['pits']['sr']:.3f}" if "maze" in bk else ""
        rows.append(
            f"| {tid} | `{name}` | {st['n']} | {fmt_sr(st)} | {st['timeout']:.2f} | {vt} | {hint or desc} |"
        )
        details.append((tid, name, desc, st, bk, ref_st, ref_bk))

    lines = []
    lines.append(f"# {tag} 评测记分板")
    lines.append("")
    lines.append(f"- 生成时间：{time.strftime('%F %T')}；seed {args.seed}；"
                 "口径：dwell 3 步 / grid_fallback / detour=1 / 48 envs / 90 s")
    if manifest:
        lines.append(f"- checkpoint：`{manifest.get('checkpoint')}`（md5 `{manifest.get('checkpoint_md5')}`）")
        lines.append(f"- 请求的测试：{manifest.get('requested_tests')}；并发 {manifest.get('parallel')}")
    lines.append("- 规范：[docs/ops/eval_protocol.md](../../docs/ops/eval_protocol.md)")
    lines.append("")
    lines.append("## 总表")
    lines.append("")
    lines.append("| ID | 测试 | n | SR [95% Wilson] | timeout | 判定 | 备注 |")
    lines.append("|---|---|---:|---|---:|---|---|")
    lines.extend(rows)
    lines.append("")
    if ref:
        lines.append(f"## 与参考 `{ref}` 对比")
        lines.append("")
        lines.append("| ID | 测试 | ref SR | this SR | Δ (pp) |")
        lines.append("|---|---|---:|---:|---:|")
        for tid, name, _desc in TESTS:
            if this_by_tid.get(tid) is None or ref_by_tid.get(tid) is None:
                continue
            a = this_by_tid[tid][0]["sr"]
            b = ref_by_tid[tid][0]["sr"]
            lines.append(f"| {tid} | `{name}` | {b:.3f} | {a:.3f} | {100 * (a - b):+.1f} |")
        lines.append("")

    lines.append("## 分档明细")
    for tid, name, desc, st, bk, ref_st, ref_bk in details:
        lines.append("")
        lines.append(f"### {tid} `{name}` — {desc}")
        lines.append("")
        lines.append("| 分档 | n | SR [95% Wilson] | timeout | 备注 |")
        lines.append("|---|---:|---|---:|---|")
        for key, sub in bk.items():
            extra = ""
            if key == "near":
                extra = (f"rejoin {sub['rejoin']:.2f}；detour p50/p90 "
                         f"{sub['detour50']:.2f}/{sub['detour90']:.2f} m；"
                         f"freeze {sub['freeze']:.2f}；standstill {sub['standstill']:.2f}")
            elif key in ("up", "down"):
                extra = f"traveled p50 {sub['traveled']:.1f} m"
            lines.append(f"| {key} | {sub['n']} | {fmt_sr(sub)} | {sub['timeout']:.2f} | {extra} |")

    lines.append("")
    lines.append("## 缺测")
    lines.append("")
    if missing:
        for m in missing:
            lines.append(f"- {m}")
    else:
        lines.append("- 无（套餐 5 项齐全）")
    lines.append("")
    lines.append("## 判定说明")
    lines.append("")
    lines.append(f"- A1/A2：与参考 tag 同测试比较，SR 下降 ≤ {REGRESSION_PP*100:.0f} pp 为 PASS，否则 REGRESS；"
                 "无参考时为 INFO。")
    lines.append(f"- B1：Wilson 下限 > {B1_HISTORICAL_LINE} 为 PASS（训练高度爬楼能力）。")
    lines.append(f"- B2：跟踪指标（部署目标 ≥0.50），只报 INFO。")
    lines.append(f"- C1：near n ≥ {C1_MIN_NEAR} 且 near SR ≥ {C1_TARGET_NEAR} 为 PASS（物理绕障可用）。")
    lines.append(f"- 任何测试 timeout > {TIMEOUT_WARN} 追加 TIMEOUT-WARN（冻结签名）。")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"[scoreboard] wrote {out_path}")
    parts = []
    for tid, entry in this_by_tid.items():
        if entry is None:
            continue
        st, bk = entry
        ref_st = (ref_by_tid.get(tid) or (None, None))[0]
        parts.append(f"{tid}:{verdict(tid, st, bk.get('near'), ref_st)}")
    verdicts = " ".join(parts)
    if verdicts:
        print(f"[scoreboard] verdicts {verdicts}")
    if missing:
        print(f"[scoreboard] MISSING: {'; '.join(m.split('（')[0] for m in missing)}")


if __name__ == "__main__":
    main()
