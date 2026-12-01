#!/usr/bin/env python3
"""Fail a commit that changes the navigation stack without touching the architecture doc.

`docs/specs/architecture.md` is the single description of what the system *is now*; the reward
weights, observation layout, network and timing it lists are only useful if they match the code.
This script is the enforcement: it maps the staged files to the sections that describe them and
refuses the commit when the doc is not staged alongside.

Usage:
    python3 scripts/check_arch_sync.py            # staged changes (what a commit would include)
    python3 scripts/check_arch_sync.py --staged   # same, explicit
    python3 scripts/check_arch_sync.py --all      # every file changed since HEAD (working tree too)

Escape hatch: `ARCH_SKIP=1 git commit ...` for a change that genuinely cannot affect the doc
(a comment, a docstring, a rename inside a function). Prefer updating the doc.

Exit codes: 0 = in sync (or nothing watched changed), 1 = doc missing, 2 = bad invocation.
"""
from __future__ import annotations

import os
import subprocess
import sys

DOC = "docs/specs/architecture.md"

# Directories whose contents the architecture doc describes. Tests and helper scripts under them
# are deliberately excluded - a new test does not change the system.
WATCHED = (
    "sru-navigation-sim/isaaclab_nav_task/",
    "sru-navigation-learning/rsl_rl/",
)
IGNORED_PARTS = ("/tests/", "/scripts/", "/__pycache__/")

# (substring of the path, sections of the doc that describe it). First match wins, so put the
# specific files before the generic directories.
RULES: tuple[tuple[str, str], ...] = (
    ("navigation/mdp/navigation/prm.py", "§4 路径管线（free mask / PRM / 可通行判定）"),
    ("navigation/mdp/navigation/path_generator.py", "§4 路径管线（支付门 / 弧长记账 / 平滑）"),
    ("navigation/config/path_aware.py", "§4 路径管线、§5 观测布局"),
    ("navigation/mdp/rewards.py", "§9 奖励设计"),
    ("navigation/mdp/terminations.py", "§10 终止与度量"),
    ("navigation/mdp/observations.py", "§5 观测"),
    ("navigation/mdp/events.py", "§3 场景与随机化"),
    ("navigation/config/b2w/navigation_env_cfg.py", "§3 场景、§9 奖励、§10 终止"),
    ("navigation/navigation_env_cfg.py", "§2 时序、§3 场景、§9 奖励、§10 终止"),
    ("navigation/mdp/navigation/actions", "§6 动作"),
    ("navigation/config/b2w/agents/rsl_rl_cfg.py", "§8 算法、§11 参数速查"),
    ("navigation/config/rl_cfg.py", "§8 算法"),
    ("rsl_rl/modules/actor_critic_sru.py", "§7 网络"),
    ("rsl_rl/algorithms/mdpo.py", "§8 算法"),
    ("rsl_rl/algorithms/ppo.py", "§8 算法"),
    ("rsl_rl/runners/", "§8 算法、§9.4 奖励平移"),
    ("terrains/", "§3 地形"),
)
FALLBACK = "§11 参数速查（并确认 §14 变更记录）"


def staged_or_changed(all_changes: bool) -> list[str]:
    args = ["git", "diff", "--name-only"]
    args.append("HEAD" if all_changes else "--cached")
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def watched(path: str) -> bool:
    if not any(path.startswith(prefix) for prefix in WATCHED):
        return False
    return not any(part in path for part in IGNORED_PARTS)


def sections_for(path: str) -> str:
    for needle, sections in RULES:
        if needle in path:
            return sections
    return FALLBACK


def main(argv: list[str]) -> int:
    all_changes = "--all" in argv
    unknown = [a for a in argv if a not in ("--all", "--staged")]
    if unknown:
        print(f"check_arch_sync: unknown argument(s) {unknown}", file=sys.stderr)
        return 2

    if os.environ.get("ARCH_SKIP") == "1":
        print("[arch-sync] ARCH_SKIP=1 - skipping the architecture-doc check.", file=sys.stderr)
        return 0

    try:
        changed = staged_or_changed(all_changes)
    except subprocess.CalledProcessError as exc:
        print(f"check_arch_sync: git failed: {exc}", file=sys.stderr)
        return 2

    hits = [p for p in changed if watched(p)]
    if not hits:
        return 0
    if DOC in changed:
        return 0

    width = max(len(p) for p in hits)
    print("", file=sys.stderr)
    print("[arch-sync] 这些改动没有同步 docs/specs/architecture.md：", file=sys.stderr)
    for path in hits:
        print(f"  {path:<{width}}  →  {sections_for(path)}", file=sys.stderr)
    print("", file=sys.stderr)
    print(f"  {DOC} 必须和代码在同一个 commit 里：更新上面这些小节，", file=sys.stderr)
    print("  并在 §14 变更记录追加一行（版本 / commit / 内容）。", file=sys.stderr)
    print("", file=sys.stderr)
    print("  确实与文档无关（纯注释、格式化、函数内改名）时：", file=sys.stderr)
    print("      ARCH_SKIP=1 git commit ...", file=sys.stderr)
    print("", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
