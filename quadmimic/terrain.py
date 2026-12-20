"""M5 pilot: train bounded proprioceptive residuals with paired policy gradients."""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property, lru_cache

import mujoco as mj
import numpy as np

from .catalog import LEGS
from .gait import OUT, PROFILES, ROBOTS, SimulationFault
from .live import Library, Session

DIR = OUT.with_name("terrain")
TRAIN = (("flat", 0), ("slope", 5), ("rough", 0.025), ("stairs", 0.035), ("stairs", 0.055))
TEST = (("flat", 0), ("slope", 7), ("rough", 0.032), ("stairs", 0.045), ("stairs", 0.065))


@dataclass(frozen=True)
class Terrain:
    kind: str
    size: float

    @cached_property
    def blocks(self):
        if self.kind == "stairs":
            return [
                (0.38, 0.68, self.size),
                (0.68, 0.98, 2 * self.size),
                (0.98, 5.0, 3 * self.size),
            ]
        if self.kind == "rough":
            return [
                (0.38 + i * 0.08, 0.38 + (i + 1) * 0.08, h * self.size)
                for i, h in enumerate((0.6, 0.15, 1.0, 0.3, 0.75, 0.2, 0.9, 0.45))
            ]
        return []

    def height(self, x):
        if self.kind == "slope":
            return max(0.0, x - 0.38) * math.tan(math.radians(self.size))
        for a, b, h in self.blocks:
            if a <= x < b:
                return h
        return 0.0

    def add_to(self, spec):
        def box(i, center, half, angle=0.0):
            spec.worldbody.add_geom(
                name=f"terrain_{i}",
                type=mj.mjtGeom.mjGEOM_BOX,
                size=[half, 2.0, 0.10],
                pos=center,
                quat=[math.cos(angle / 2), 0, -math.sin(angle / 2), 0],
                rgba=[0.32, 0.55, 0.61, 0.1 * i + 0.45 if i < 5 else 0.95],
            )

        if self.kind == "slope":
            t = math.radians(self.size)
            box(
                0,
                [
                    0.38 + 2.5 * math.cos(t) + 0.1 * math.sin(t),
                    0.0,
                    2.5 * math.sin(t) - 0.1 * math.cos(t),
                ],
                2.5,
                t,
            )
        else:
            for i, (a, b, h) in enumerate(self.blocks):
                box(i, [(a + b) / 2, 0, h - 0.1], (b - a) / 2)


class Residual:
    """Shared, bounded hip/knee action offsets. No ground geometry or global position."""

    def __init__(self, cfg, model, weights):
        self.w = np.asarray(weights, dtype=float)
        if self.w.shape != (6,) or not np.isfinite(self.w).all():
            raise ValueError("Expected six finite residual parameters")
        sides = {cfg.legs[l][0]: (1 if l.endswith("L") else -1) for l in LEGS}
        self.side = np.array([sides[model.joint(i).name] for i in range(1, 13, 3)])

    def __call__(self, target, d, amount):
        w = self.w
        legs = target.reshape(4, 3)
        hip, knee = legs[:, 1], legs[:, 2]
        swing = np.clip((-knee - 1.55) * 2.0, 0, 1)
        pitch = np.clip(d.xmat[1, 6] * 5, -1, 1)
        roll = np.clip(d.xmat[1, 7] * 5, -1, 1)
        stride = np.clip((hip + 0.5 * knee + 0.04) * 5, -1, 1)
        bend = 0.20 * np.tanh(w[0] * swing + w[1] * pitch * swing + w[2] * roll * self.side)
        sweep = 0.11 * np.tanh(w[3] * stride + w[4] * swing + w[5] * pitch)
        delta = np.column_stack([np.zeros(4), 0.5 * bend + sweep, -bend])
        return target + amount * delta.ravel()


@lru_cache(maxsize=15)
def get_lib(robot, kind, size, tracker=None):
    return Library(robot, Terrain(kind, size), tracker=tracker)


def episode(task):
    robot, kind, size, seed, weights = task
    lib = get_lib(robot, kind, size)
    rng = np.random.default_rng(seed)
    delay = int(rng.integers(0, 16)) * 2
    friction = float(rng.uniform(0.65, 1.1))
    lib.model.geom_friction[:, 0] = friction
    force = float(rng.choice([-1, 1]) * rng.uniform(12, 36))
    at = int(rng.integers(47, 102))
    residual = Residual(lib.cfg, lib.model, weights) if weights is not None else None
    session = Session(lib, delay, residual=residual)
    session.plan.command("fast")
    d = session.plant.data
    fault = ""
    collision = {}
    tilt = 0.0
    cost = 0.0
    last = []
    try:
        for i in range(245):
            if i == 175:
                session.plan.command("stand")
            session.step(force if at <= i < at + 5 else 0.0)
            theta = math.acos(min(1.0, max(-1.0, d.xmat[1, 8])))
            tilt = max(tilt, theta)
            cost += theta**2 + 0.001 * np.mean(d.qvel[6:] ** 2)
            if i >= 225:
                last.append(d.qpos[:2].copy())
    except SimulationFault as err:
        fault = str(err)
        # Capture the triggering contact before mj_forward recomputes the contact set.
        if fault.startswith("nonfoot"):
            for contact in d.contact:
                surface, link = sorted(contact.geom)
                body = lib.model.geom_bodyid[link]
                if surface < session.plant.surface_count and body not in session.plant.feet:
                    collision = {
                        "link": lib.model.body(body).name,
                        "surface": lib.model.geom(surface).name,
                        "contact_z": float(contact.pos[2]),
                        "normal_z_abs": float(abs(contact.frame[2])),
                    }
                    break
    mj.mj_forward(lib.model, d)
    x, y = map(float, d.qpos[:2])
    rear = float(d.xpos[session.plant.feet, 0].min())
    finish = rear > 1.02 and abs(y) < 0.35
    stopped = not fault and np.linalg.norm(np.ptp(last, axis=0)) < 0.025
    passed = bool(not fault and stopped and finish)
    reward = (
        min(rear, 1.2)
        - abs(y)
        - cost / 245
        - 0.4 * tilt
        + (0.5 if passed else 0.0)
        - (1.5 if fault else 0.0)
    )
    return {
        "robot": robot,
        "terrain": kind,
        "size": size,
        "seed": seed,
        "delay_ms": delay,
        "friction": friction,
        "push_n": force,
        "onset": at,
        "x": x,
        "y": y,
        "last_foot_x": rear,
        "peak_tilt": tilt,
        "passed": passed,
        "reason": fault
        or (
            "short"
            if rear <= 1.02
            else "drift"
            if abs(y) >= 0.35
            else "stop"
            if not stopped
            else ""
        ),
        "reward": reward,
        **collision,
    }


def train(pool, robots, epochs, seed):
    def sample(rng, step, j):
        robot = robots[(step + j) % len(robots)]
        kind, size = TRAIN[int(rng.choice(len(TRAIN), p=[0.1, 0.2, 0.2, 0.25, 0.25]))]
        return robot, kind, size, int(rng.integers(1, 900000))

    return {"robots": robots, **optimize(pool, epochs, seed, sample, episode)}


def optimize(pool, epochs, seed, sample, rollout):
    # Antithetic parameter-space REINFORCE: each +/- pair sees identical disturbances.
    rng = np.random.default_rng(seed)
    mean = np.zeros(6)
    trace = []
    for step in range(epochs):
        sigma = 0.32 - 0.18 * step / max(epochs - 1, 1)
        tasks = []
        noise = rng.normal(size=(8, len(mean)))
        for j, eps in enumerate(noise):
            case = sample(rng, step, j)
            tasks.extend((*case, mean + sign * sigma * eps) for sign in (1, -1))
        scores = list(pool.map(rollout, tasks))
        returns = np.array([s["reward"] for s in scores]).reshape(-1, 2)
        gradient = (returns[:, 0] - returns[:, 1]) @ noise / (2 * sigma * len(noise))
        mean = np.clip(mean + 0.16 * gradient / max(0.25, np.linalg.norm(gradient)), -1.5, 1.5)
        trace.append(
            {"epoch": step + 1, "mean_return": float(returns.mean()), "weights": mean.tolist()}
        )
        print(step + 1, round(returns.mean(), 3), mean.round(3), flush=True)
    return {"seed": seed, "history": trace, "weights": mean.tolist()}


def select(pool, robot, policy):
    # Validation uses training geometries, separate seeds and the zero residual as a fallback.
    trace = policy["history"]
    epochs = sorted({0, len(trace) // 3, 2 * len(trace) // 3, len(trace)})
    options = [([0.0] * 6 if not e else trace[e - 1]["weights"]) for e in epochs]
    trials = [(robot, k, size, seed) for k, size in TRAIN for seed in range(900101, 900105)]
    results = list(pool.map(episode, [(*t, w) for w in options for t in trials]))
    wins = np.array([r["passed"] for r in results]).reshape(len(epochs), -1)
    valid = np.all(wins[:, :4] | ~wins[0, :4], axis=1)
    best = int(np.argmax(np.where(valid, wins.sum(axis=1), -1)))
    policy.update(
        weights=options[best],
        selected_epoch=epochs[best],
        validation=[
            {"epoch": e, "passed": int(row.sum()), "flat": int(row[:4].sum())}
            for e, row in zip(epochs, wins)
        ],
    )
    print(robot, policy["validation"], "selected", epochs[best], flush=True)


def fit(pool, robots, args):
    if args.per_robot:
        policies = {}
        for name in robots:
            policy = train(pool, (name,), args.epochs, args.seed)
            select(pool, name, policy)
            policies[name] = policy
        return {"robots": robots, "policies": policies}
    return train(pool, robots, args.epochs, args.seed)


def weights_for(policy, robot):
    if robot not in policy.get("robots", []):
        raise ValueError(f"No residual for {robot}")
    profile = policy["policies"][robot] if "policies" in policy else policy
    return profile["weights"] if "weights" in profile else profile["history"][-1]["weights"]


def evaluate(pool, robots, policies, directory, seeds):
    names = ["baseline", *policies]
    tasks = [
        (robot, k, size, seed, weights_for(policies[name], robot) if name != "baseline" else None)
        for robot in robots
        for k, size in TEST
        for seed in seeds
        for name in names
    ]
    rows = list(pool.map(episode, tasks))
    print("Policies:", names)
    for i, row in enumerate(rows):
        row["policy"] = names[i % len(names)]
    with (directory / "scores.csv").open("w", newline="") as file:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for robot in robots:
        for kind, size in TEST:
            matches = [
                r for r in rows if (r["robot"], r["terrain"], r["size"]) == (robot, kind, size)
            ]
            print(
                robot,
                kind,
                size,
                [sum(r["passed"] for r in matches[i :: len(names)]) for i in range(len(names))],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--include-xg2", action="store_true")
    group.add_argument("--robot", choices=PROFILES)
    parser.add_argument("--per-robot", action="store_true")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=31)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument(
        "--compare", action="store_true", help="Evaluate both saved variants on new matched trials"
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    robots = (args.robot,) if args.robot else (PROFILES if args.include_xg2 else ROBOTS)
    if args.compare and (args.per_robot or args.robot):
        parser.error("--compare reads the two multi-robot checkpoints")
    directory = DIR / "per_robot" if args.per_robot else DIR
    if args.robot:
        directory = directory / args.robot
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "policy.json"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.compare:
            policies = {
                k: json.loads((d / "policy.json").read_text())
                for k, d in (("shared", DIR), ("per_robot", DIR / "per_robot"))
            }
            if any(list(robots) != p["robots"] for p in policies.values()):
                parser.error("Use the same set of profiles as in both training runs")
            output = DIR / "comparison"
            output.mkdir(exist_ok=True)
            evaluate(pool, robots, policies, output, range(902001, 902013))
        else:
            if args.evaluate:
                policy = json.loads(path.read_text())
            else:
                policy = fit(pool, robots, args)
                path.write_text(json.dumps(policy, indent=2))
            start = 901001 if args.per_robot else 900001
            evaluate(pool, robots, {"residual": policy}, directory, range(start, start + 6))
