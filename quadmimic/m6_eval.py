"""Compare a frozen M6 checkpoint to unchanged controllers on matched disturbances."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .m6 import ACT, BRANCHES, OBS, PROFILES, Episode
from .terrain import TEST


class Actor:
    """NumPy inference with PyTorch parity samples saved by the trainer."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if tuple(data["robots"]) != PROFILES:
                raise ValueError("Unexpected embedding order")
            self.branch = str(data["branch"]) if "branch" in data else "shared"
            if self.branch not in BRANCHES:
                raise ValueError("Unknown controller branch")
            self.profiles = BRANCHES[self.branch]
            self.params = [data[f"p{i}"] for i in range(6)]
            shapes = [(128, OBS), (128,), (64, 128), (64,), (ACT, 64), (ACT,)]
            if [p.shape for p in self.params] != shapes:
                raise ValueError("Unexpected M6 network dimensions")
            x, y = data["inputs"], data["outputs"]
            if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != OBS or y.shape != (len(x), ACT):
                raise ValueError("Invalid parity sample dimensions")
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Non-finite parity samples")
            if not all(np.isfinite(v).all() for v in self.params):
                raise ValueError("Non-finite parameters")
            np.testing.assert_allclose(self(x), y, atol=3e-6, rtol=1e-5)

    def __call__(self, obs):
        x = obs
        for i in (0, 2, 4):
            x = x @ self.params[i].T + self.params[i + 1]
            if i < 4:
                x = np.tanh(x)
        return x


load_actor = lru_cache(maxsize=16)(Actor)


def evaluate(task):
    robot, kind, size, seed, checkpoint = task
    policy = load_actor(checkpoint) if checkpoint else None
    if policy and robot not in policy.profiles:
        raise ValueError(f"Checkpoint does not support {robot}")
    sim = Episode(robot, kind, size, seed)
    total = 0.0
    while True:
        act = policy(sim.obs()) if policy else np.zeros(ACT)
        r, done = sim.step(act)
        total += r
        if done:
            break
    return {
        "robot": robot,
        "terrain": kind,
        "size": size,
        "seed": seed,
        "actor": checkpoint.stem if checkpoint else "baseline",
        "passed": sim.passed,
        "reason": sim.reason,
        "peak_tilt": sim.peak,
        "last_foot_x": sim.foot_min,
        "ticks": sim.tick,
        "return": total,
        "friction": sim.friction,
        "delay_ms": sim.delay,
        "push_n": sim.push,
        "onset": sim.onset,
    }


def compare(pool, checkpoint, seeds, out, *, wheel_probe=False, reference=None):
    profiles = load_actor(checkpoint).profiles
    if wheel_probe:
        if "l2_ultra" not in profiles:
            raise ValueError("Wheel probe needs a wheel-capable checkpoint")
        profiles = ("l2_ultra",)
    if reference and not set(profiles).issubset(load_actor(reference).profiles):
        raise ValueError("Reference does not support this branch")
    grid = (
        (("stairs", 0.015), ("stairs", 0.03), ("slope", 10), ("slope", 12)) if wheel_probe else TEST
    )
    tasks = [
        (r, k, z, i, p)
        for r in profiles
        for k, z in grid
        for i in seeds
        for p in (reference, checkpoint)
    ]
    results = list(pool.map(evaluate, tasks))
    if reference:
        for row, path in zip(results, (reference, checkpoint) * (len(results) // 2)):
            row["actor"] = f"{path.parent.name}/{path.stem}"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for robot in profiles:
        for k, z in grid:
            rows = [r for r in results if (r["robot"], r["terrain"], r["size"]) == (robot, k, z)]
            print(robot, k, z, [sum(r["passed"] for r in rows[j::2]) for j in range(2)])
    print(
        "Passes per condition",
        len(results) // 2,
        [sum(r["passed"] for r in results[j::2]) for j in range(2)],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--reference", type=Path, help="Use a frozen actor instead of zero correction"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--first", type=int, default=910001)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument(
        "--wheel-probe", action="store_true", help="Separate exploratory L2 Ultra grid"
    )
    args = parser.parse_args()
    if args.first < 900000 or args.count < 1:
        parser.error("Reserve training seeds and request at least one test seed")
    path = args.checkpoint
    suffix = "_wheel" if args.wheel_probe else ""
    if args.reference:
        suffix += f"_vs_{args.reference.parent.name}_{args.reference.stem}"
    out = path.with_name(f"{path.stem}{suffix}_{args.first}_{args.count}.csv")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        compare(
            pool,
            path,
            range(args.first, args.first + args.count),
            out,
            wheel_probe=args.wheel_probe,
            reference=args.reference,
        )
