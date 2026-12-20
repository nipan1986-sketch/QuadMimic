"""Matched M9 compute, quality and robustness tables. No global cross-task score."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .m6 import DIR, PROFILES
from .m6_eval import evaluate, load_actor
from .terrain import TEST
from .world import WORLD, digest

ARMS = ("parent", "controller", "ppo")
PROBE = (("stairs", 0.015), ("stairs", 0.03), ("slope", 10), ("slope", 12))


def trial(task):
    robot, kind, size, seed, base, candidate, arm = task
    policy = candidate if arm == "ppo" else base
    return {
        "arm": arm,
        **evaluate(
            (robot, kind, size, seed, policy),
            controller=None if arm in ("parent", "pitch") else candidate,
            pitch_park=arm == "pitch",
        ),
    }


def budget(path, parent):
    cfg = json.loads((path.parent / "config.json").read_text())
    info = json.loads((path.parent / "budget.json").read_text())
    actor = load_actor(path)
    if (
        cfg["branch"] != actor.branch
        or cfg["tracker_hashes"] != actor.hashes
        or cfg["tracker_run"] != actor.run
        or cfg["park_kp"] != actor.park_kp
        or not info["seconds"] > 0
        or cfg["init_sha256"] != digest(parent)
        or path.stem != f"actor_{info['updates']}"
        or info["steps"] != cfg["envs"] * cfg["horizon"] * info["updates"]
    ):
        raise ValueError("Unmatched parent or training budget")
    return {**info, "sha256": digest(path), "seed": cfg["seed"]}


def score(rows, arms=ARMS):
    ordered = []
    for robot in PROFILES:
        for group, grid in [("terrain", TEST), ("wheel_probe", PROBE)]:
            counts = []
            expected = None
            for arm in arms:
                subset = [
                    r
                    for r in rows
                    if r["robot"] == robot and r["arm"] == arm and (r["terrain"], r["size"]) in grid
                ]
                conditions = {
                    (
                        r["terrain"],
                        r["size"],
                        r["seed"],
                        r["friction"],
                        r["delay_ms"],
                        r["push_n"],
                        r["onset"],
                    )
                    for r in subset
                }
                if expected is None:
                    expected = conditions
                if expected != conditions or len(conditions) != len(subset):
                    raise ValueError("Unmatched or duplicated trials")
                if not subset:
                    continue
                counts.append(
                    dict(
                        robot=robot,
                        group=group,
                        arm=arm,
                        cases=len(subset),
                        passed=sum(r["passed"] for r in subset),
                        **{
                            f"{k}_{v}": sum(
                                r["passed"] for r in subset if (r["terrain"], r["size"]) == (k, v)
                            )
                            for k, v in grid
                        },
                    )
                )
            for stat in counts:
                stat["rank"] = 1 + sum(other["passed"] > stat["passed"] for other in counts)
                ordered.append(stat)
    return ordered


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def skill_scores(runs):
    quality = []
    for r in PROFILES[:-1]:
        baseline = None
        for run in runs:
            if not run.isidentifier():
                raise ValueError("Invalid run")
            root = WORLD / r / "runs" / run
            if not (root / "paired.json").exists():
                continue
            metrics = json.loads((root / "paired.json").read_text())
            audit = json.loads((root / "audit.json").read_text())
            if (
                digest(root / "actor.onnx") != audit["actor_sha256"]
                or audit["robot"] != r
                or audit["manifest"] != digest(WORLD / r / "manifest.json")
            ):
                raise ValueError("Tracker changed")
            if baseline is None:
                baseline = metrics["baseline"]
                quality.append(dict(robot=r, run="M3", updates="", seconds="", **baseline))
            if baseline != metrics["baseline"] or metrics["world"]["cases"] != baseline["cases"]:
                raise ValueError("Unmatched skill benchmark")
            quality.append(
                {
                    "robot": r,
                    "run": run,
                    "updates": audit["updates"],
                    "seconds": audit.get("train_seconds", ""),
                    **metrics["world"],
                }
            )

    def key(row):
        return (-row["passed"], row["median_xy_rmse_m"], row["median_foot_rmse_m"])

    for row in quality:
        row["rank"] = 1 + sum(
            key(item) < key(row) for item in quality if item["robot"] == row["robot"]
        )
    return quality


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=DIR / "extended/actor_120.npz")
    p.add_argument("--point", type=Path, default=DIR / "m9_point/actor_40.npz")
    p.add_argument("--wheel", type=Path, default=DIR / "m9_wheel/actor_60.npz")
    p.add_argument("--out", type=Path, default=DIR.parent / "board")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--first", type=int, default=950001)
    p.add_argument("--quality", nargs="+", default=["wm03", "wm09"])
    p.add_argument(
        "--parking-only",
        action="store_true",
        help="Hold M6 PPO fixed; compare two fixed gains and a pitch latch",
    )
    args = p.parse_args()
    if args.first < 900000 or args.count < 1:
        p.error("Specify held-out seeds")
    branches = ("wheel",) if args.parking_only else ("point", "wheel")
    budgets = {k: budget(getattr(args, k), args.base) for k in branches}
    for key in () if args.parking_only else ("device", "steps", "seed"):
        if budgets["point"][key] != budgets["wheel"][key]:
            p.error(f"Unmatched {key}")
    arms = ("parent", "controller", "pitch") if args.parking_only else ARMS
    tasks = []
    for r in PROFILES:
        if args.parking_only and r != "l2_ultra":
            continue
        candidate = args.wheel if r == "l2_ultra" else args.point
        load_actor(candidate).settings(r)
        for kind, size in TEST + (PROBE if r == "l2_ultra" else ()):
            for i in range(args.first, args.first + args.count):
                tasks.extend((r, kind, size, i, args.base, candidate, a) for a in arms)
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(trial, tasks))
    write(args.out / "trials.csv", rows)
    table = score(rows, arms)
    write(args.out / "terrain.csv", table)
    quality = [] if args.parking_only else skill_scores(args.quality)
    if quality:
        write(args.out / "skills.csv", quality)
    (args.out / "compute.json").write_text(json.dumps(budgets, indent=2))
    for row in table:
        print(*row.values())


if __name__ == "__main__":
    main()
