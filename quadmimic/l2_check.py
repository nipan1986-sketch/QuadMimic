"""Run a separate paired disturbance grid for the official L2 controllers."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

from . import terrain, wheel
from .gait import OUT


def run(pool):
    directory = OUT.with_name("genisom")
    directory.mkdir(exist_ok=True)
    p = json.loads((terrain.DIR / "per_robot/l2f/policy.json").read_text())
    point = terrain.weights_for(p, "l2f")
    rolling = wheel.load_weights(wheel.chassis(terrain.Terrain("flat", 0)))
    results = []
    for profile, weights in (("l2f", point), ("l2_ultra", rolling)):
        tasks = []
        for k, size in terrain.TEST:
            for i in range(903001, 903013):
                for w in (None, weights):
                    case = (
                        ("l2f", k, size, i, w)
                        if profile == "l2f"
                        else ("fast", terrain.Terrain(k, size), i, w)
                    )
                    tasks.append(case)
        rows = list(pool.map(terrain.episode if profile == "l2f" else wheel.trial, tasks))
        for i, row in enumerate(rows):
            results.append({"robot": profile, "policy": "selected" if i % 2 else "baseline", **row})
        for k, size in terrain.TEST:
            group = [r for r in rows if (r["terrain"], r["size"]) == (k, size)]
            print(
                profile,
                k,
                size,
                [sum(r["passed"] for r in group[j::2]) for j in range(2)],
                flush=True,
            )
    fields = list(dict.fromkeys(k for row in results for k in row))
    with (directory / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        run(pool)
