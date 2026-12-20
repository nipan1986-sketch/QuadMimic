"""Matched parent, contact reflex only, and stair PPO; point feet only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .leaderboard import ARMS, score, trial, write
from .m6 import BRANCHES
from .m6_eval import load_actor
from .terrain import TEST
from .world import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--first", type=int, default=970001)
    p.add_argument("--count", type=int, default=12)
    args = p.parse_args()
    parent = load_actor(args.base)
    child = load_actor(args.candidate)
    config = json.loads((args.candidate.parent / "config.json").read_text())
    if (
        config["init_sha256"] != digest(args.base)
        or not config["stair_course"]
        or child.branch != "point"
        or child.run
        or not child.reflex
        or parent.run
        or parent.reflex
        or args.count < 1
        or args.first < 900000
    ):
        p.error("Expected plain M3 parent, matching reflex PPO and held-out seeds")
    out = args.candidate.parent / f"stair_{args.candidate.stem}_{args.first}_{args.count}"
    out.mkdir(exist_ok=False)
    tasks = [
        (robot, kind, size, i, args.base, args.candidate, arm)
        for robot in BRANCHES["point"]
        for kind, size in TEST
        for i in range(args.first, args.first + args.count)
        for arm in ARMS
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(trial, tasks))
    write(out / "trials.csv", rows)
    table = score(rows)
    write(out / "summary.csv", table)
    for row in table:
        print(*row.values())


if __name__ == "__main__":
    main()
