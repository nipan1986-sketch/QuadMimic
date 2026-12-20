"""Replay asynchronous commands and matched lateral pushes through the M4 keyboard runner."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np

from .gait import OUT, PROFILES, RATE, ROBOTS, SimulationFault, path_of
from .live import Library, Session

DIR = OUT.with_name("live")
library = lru_cache(maxsize=2)(Library)


def run(lib, delay, events, n, force=0, onset=0, stabilize=True):
    sim = Session(lib, delay, stabilize)
    poses, labels, forces = [], [], []
    for i in range(n):
        if i in events:
            sim.plan.command(events[i])
        sim.step(force if onset <= i < onset + 5 else 0.0)
        poses.append(sim.plant.data.qpos.copy())
        labels.append(sim.label)
        forces.append(sim.plant.loads())
    return np.array(poses), np.array(labels), np.array(forces)


def standing(path):
    return np.linalg.norm(np.ptp(path[-20:, :2], axis=0)) < 0.015 and np.min(path[-20:, 2]) > 0.29


def commands(case):
    robot, delay, offset = case
    lib = library(robot)
    row = {"robot": robot, "delay_ms": delay, "offset": offset}
    events = {
        15: "walk",
        100: "fast",
        185: "left",
        280: "right",
        380 + offset: "crouch",
        535 + offset: "paw",
        735 + offset: "walk",
        925 + offset: "stand",
    }
    try:
        q, labels, f = run(lib, delay, events, 1010 + offset)
    except SimulationFault as err:
        return dict(**row, passed=False, reason=str(err))
    path = path_of(q)

    def speed(a, b):
        return np.linalg.norm(path[b, :2] - path[a, :2]) * RATE / (b - a)

    slow, fast = speed(45, 99), speed(130, 184)
    left, right = np.rad2deg([path[279, 3] - path[185, 3], path[379, 3] - path[280, 3]])
    low = np.count_nonzero((labels == "low") & (q[:, 2] < 0.17)) / RATE
    valid = (labels == "offer") & (f[:, 0] < 1) & (f[:, 1:] > 1).all(axis=1)
    tripod = (np.diff(np.flatnonzero(~np.r_[False, valid, False])) - 1).max() / RATE
    resume = speed(850 + offset, 924 + offset)
    checks = {
        "speed": fast > slow + 0.06 and slow > 0.22,
        "left": left > 40,
        "right": right < -40,
        "crouch": low >= 0.4,
        "paw": tripod >= 0.5,
        "resume": resume > 0.22,
        "stop": standing(path),
    }
    if not offset and not delay:
        np.savez(DIR / (robot + ".npz"), qpos=q, phase=labels, forces=f)
    return dict(
        **row,
        passed=all(checks.values()),
        reason=" ".join(k for k, v in checks.items() if not v),
        slow_mps=slow,
        fast_mps=fast,
        left_deg=left,
        right_deg=right,
        low_s=low,
        tripod_s=tripod,
        resume_mps=resume,
    )


def push_batch(case):
    robot, delay, stabilize, held = case
    lib = library(robot)
    events = {0: "walk", 175: "stand"}
    base = path_of(run(lib, delay, events, 245, stabilize=stabilize)[0])
    rows = []
    grid = (
        product((69, 84), (-80, -55, 55, 80))
        if held
        else product((65, 77), (-90, -60, -30, 30, 60, 90))
    )
    for onset, force in grid:
        row = {
            "robot": robot,
            "delay_ms": delay,
            "tick": onset,
            "force_n": force,
            "stabilize": stabilize,
            "holdout": held,
        }
        try:
            q, _, _ = run(lib, delay, events, 245, force, onset, stabilize)
        except SimulationFault as err:
            rows.append(dict(**row, passed=False, reason=str(err)))
            continue
        path = path_of(q)
        # Compare with the same delayed controller, not an ideal straight line.
        yaw_gap = np.abs(np.rad2deg(path[-1, 3] - base[-1, 3]))
        deviation = np.linalg.norm(path[-1, :2] - base[-1, :2])
        speed = path[174, 0] - path[124, 0]
        _w, x, y, _z = q[:, 3:7].T
        tilt = np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))
        checks = {
            "speed": speed > 0.22,
            "tilt": np.max(tilt[onset + 55 :]) < 0.18,
            "heading": yaw_gap < 15,
            "position": deviation < 0.25,
            "stop": standing(path),
        }
        rows.append(
            dict(
                **row,
                passed=all(checks.values()),
                reason=" ".join(k for k, v in checks.items() if not v),
                peak_tilt_rad=tilt.max(),
                heading_gap_deg=yaw_gap,
                endpoint_gap_m=deviation,
                recovered_vx_mps=speed,
            )
        )
    return rows


def save(name, results):
    fields = list(dict.fromkeys(k for row in results for k in row))
    with (DIR / (name + ".csv")).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(name, sum(r["passed"] for r in results), "/", len(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--robot", choices=PROFILES)
    args = parser.parse_args()
    robots = (args.robot,) if args.robot else ROBOTS
    prefix = args.robot + "-" if args.robot else ""
    DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        trials = list(pool.map(commands, product(robots, (0, 10, 20, 30), (0, 7, 14))))
        save(prefix + "commands", trials)
        grid = list(product(robots, (0, 10, 20, 30), (False, True), (False,)))
        grid.extend(product(robots, (16, 26), (False, True), (True,)))
        pushes = [r for batch in pool.map(push_batch, grid) for r in batch]
        save(prefix + "pushes", pushes)
    if not all(r["passed"] for r in trials):
        raise SystemExit(f"Command gate failed; see {prefix}commands.csv")
    if not all(r["passed"] for r in pushes if r["stabilize"]):
        raise SystemExit(f"Push gate failed; see {prefix}pushes.csv")
