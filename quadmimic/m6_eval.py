"""Compare a frozen M6 checkpoint to unchanged controllers on matched disturbances."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .fusion import resolve
from .m6 import ACT, BRANCHES, OBS, Episode, embedding
from .terrain import TEST
from .wheel import WHEELED


class Actor:
    """NumPy inference with PyTorch parity samples saved by the trainer."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.branch = str(data["branch"]) if "branch" in data else "shared"
            if self.branch not in BRANCHES:
                raise ValueError("Unknown controller branch")
            if tuple(data["robots"]) != embedding(self.branch):
                raise ValueError("Unexpected embedding order")
            self.profiles = BRANCHES[self.branch]
            self.run = str(data["tracker_run"]) if "tracker_run" in data else ""
            self.hashes = (
                json.loads(str(data["tracker_hashes"])) if "tracker_hashes" in data else {}
            )
            if set(self.hashes) != (set(self.profiles) - {"l2_ultra"} if self.run else set()):
                raise ValueError("Missing tracker identity")
            self.park_kp = float(data["park_kp"]) if "park_kp" in data else 2.0
            if (
                self.park_kp not in (2.0, 6.0)
                or (self.branch == "point" and self.park_kp != 2.0)
                or (
                    self.run
                    and (not self.run.isidentifier() or self.branch in ("wheel", "wheel_l2"))
                )
            ):
                raise ValueError("Invalid controller contract")
            self.reflex = bool(data["reflex"]) if "reflex" in data else False
            if self.reflex and self.branch != "point":
                raise ValueError("Riser reflex requires point feet")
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

    def settings(self, robot):
        if robot not in self.profiles:
            raise ValueError(f"Checkpoint does not support {robot}")
        tracker = resolve(robot, self.run, self.hashes[robot]) if robot in self.hashes else None
        return {"reflex": self.reflex, "tracker": tracker, "park_kp": self.park_kp}

    def __call__(self, obs):
        x = obs
        for i in (0, 2, 4):
            x = x @ self.params[i].T + self.params[i + 1]
            if i < 4:
                x = np.tanh(x)
        return x


load_actor = lru_cache(maxsize=16)(Actor)


def evaluate(task, *, controller=None, pitch_park=False):
    robot, kind, size, seed, checkpoint = task
    policy = load_actor(checkpoint) if checkpoint else None
    control = load_actor(controller) if controller else policy
    sim = Episode(robot, kind, size, seed, **(control.settings(robot) if control else {}))
    if pitch_park:
        if robot not in WHEELED:
            raise ValueError("Parking requires wheels")
        sim.sim.pitch_park = True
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
        "retractions": sim.adapter.impacts,
        "return": total,
        "tracker": (control.run if control and control.run else "m3")
        if robot not in WHEELED
        else "rolling",
        "park_kp": (
            sim.sim.latched_kp if pitch_park and sim.sim.park is not None else sim.sim.park_kp
        )
        if robot in WHEELED
        else "",
        "stop_span": float(np.linalg.norm(np.ptp(sim.tail, axis=0))) if len(sim.tail) == 20 else "",
        "friction": sim.friction,
        "delay_ms": sim.delay,
        "push_n": sim.push,
        "onset": sim.onset,
    }


def compare(pool, checkpoint, seeds, out, *, wheel_probe=False, reference=None):
    profiles = load_actor(checkpoint).profiles
    if wheel_probe:
        profiles = tuple(r for r in profiles if r in WHEELED)
        if not profiles:
            raise ValueError("Wheel probe needs a wheel-capable checkpoint")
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
        "--wheel-probe", action="store_true", help="Separate exploratory L2 wheel grid"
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
