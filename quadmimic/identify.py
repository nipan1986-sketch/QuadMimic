"""Estimate a parameter ensemble for the synthetic CPU motion lab."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .catalog import load
from .contract import KD, KP
from .sysid import Parameters, Replay, fit
from .sysid_lab import SYNTHETIC_PLANT, build_rig, synthetic

SEEDS = (11, 29, 47, 61, 83)
ALPHA = .22
ROBOTS = ("ffr_aegis_ultra", "go2", "l2f")


def envelope(profiles):
    """Descriptive spans only. Sample whole profiles, not independent extrema."""
    if len(profiles) < 2:
        raise ValueError("Need at least two fits")
    items = [asdict(profile) for profile in profiles]
    spans = {}
    for key in items[0]:
        x = np.stack([item[key] for item in items])
        spans[key] = [x.min(axis=0).tolist(), x.max(axis=0).tolist()]
    return spans


def identify(robot, fetch, seeds, generations):
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("Use distinct optimizer seeds")
    cfg = load(robot)
    rig, digest = build_rig(robot, fetch, kp=KP, kd=KD, alpha=ALPHA)
    train = Replay(rig, [synthetic(rig, cfg.home, SYNTHETIC_PLANT, False)])
    test = Replay(rig, [synthetic(rig, cfg.home, SYNTHETIC_PLANT, True)])
    results = []
    profiles = []
    for seed in seeds:
        params, info = fit(train, generations, seed)
        profiles.append(params)
        results.append(dict(fit=info, holdout=test.score(params)))
        print("Seed", seed, "delay (ticks)", params.delay_ticks, flush=True)
    return dict(protocol="synthetic-v1", robot=robot, urdf_sha256=digest,
                hardware_authorized=False, alpha=ALPHA, kp=KP, kd=KD,
                spans=envelope(profiles), runs=results,
                baseline_holdout=test.score(Parameters()))


def read_profiles(path, robot, digest):
    doc = json.loads(path.read_text())
    if (doc["protocol"] != "synthetic-v1" or doc["robot"] != robot
            or doc["urdf_sha256"] != digest or doc["hardware_authorized"] is not False
            or (doc["alpha"], doc["kp"], doc["kd"]) != (ALPHA, KP, KD)):
        raise ValueError("Identification and motion experiments do not match")
    runs = doc["runs"]
    profiles = [Parameters(**r["fit"]["parameters"]) for r in runs]
    if len({r["fit"]["seed"] for r in runs}) != len(runs) or envelope(profiles) != doc["spans"]:
        raise ValueError("Invalid ensemble")
    return profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=ROBOTS, default=ROBOTS[0])
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--generations", type=int, default=35)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", type=Path, default=Path("outputs/ensemble.json"))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = identify(args.robot, args.fetch, args.seeds, args.generations)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(args.out)


if __name__ == "__main__":
    main()
