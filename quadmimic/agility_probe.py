"""Frozen CPU actor interpolation checks on additional amplitudes and reset seeds."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .agility_eval import sequence_trial
from .contract import sha
from .quickstart import (
    TEST_VARIATION,
    TRAIN_VARIATIONS,
    TRANSITIONS,
    demonstration,
    load_actor,
    prepare_profile,
    reference_clip,
    verify_run,
)
from .skills import clips

GRIDS = {
    "development": ((-0.5, 0.5), (201, 202, 203, 204)),
    "confirmation": ((-0.375, 0.375), (311, 312, 313, 314)),
}


def probe(robot, folder, actor_sha, previous):
    model, cfg, order, _ = prepare_profile(robot, previous=previous)
    if sha(folder / "actor.onnx") != actor_sha:
        raise ValueError("Actor differs from the original run")
    actor = load_actor(folder / "actor.onnx")
    spec = next(
        spec for split, key, spec in clips(True) if split == "holdout" and key == "walk"
    )
    walk, _, _ = demonstration(model, cfg, spec)
    rows = []
    for split, (variations, seeds) in GRIDS.items():
        for variation in variations:
            if variation in (*TRAIN_VARIATIONS, TEST_VARIATION):
                raise ValueError(
                    "Probe parameters overlap with fitting or nominal checks"
                )
            for skill in TRANSITIONS:
                clip = reference_clip(model, cfg, skill, variation)
                ref = {k: clip[k] for k in ("qpos", "qvel")}
                for seed in seeds:
                    row, _ = sequence_trial(
                        actor, model, cfg, skill, seed, ref, walk, order=order
                    )
                    rows.append(
                        {
                            "robot": robot,
                            "split": split,
                            "variation": variation,
                            **row,
                            "actor_sha256": actor_sha,
                        }
                    )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if args.out.exists() or args.workers < 1:
        p.error("Use a new file and a positive worker count")
    meta = verify_run(args.folder)
    if not meta.get("agility"):
        p.error("Use a run fitted with --agility")
    with ProcessPoolExecutor(min(len(meta["robots"]), args.workers)) as pool:
        jobs = [
            pool.submit(probe, name, args.folder, meta["actor_sha256"], robot)
            for name, robot in meta["robots"].items()
        ]
        rows = [row for job in jobs for row in job.result()]
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    for split in GRIDS:
        checks = [r["passed"] for r in rows if r["split"] == split]
        print(f"{split}: {sum(checks)}/{len(checks)}")
    if not all(r["passed"] for r in rows):
        raise SystemExit(f"One or more failed trials. Inspect {args.out}")


if __name__ == "__main__":
    main()
