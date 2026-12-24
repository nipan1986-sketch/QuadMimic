"""One actor, uninterrupted MuJoCo state and observation history across segments."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .agility import SKILLS, rollout
from .catalog import load
from .contract import sha as digest
from .features import goals
from .gait import OUT, Plant, SimulationFault
from .gait_eval import evaluate, tracker
from .pd_baseline import build

ROBOT = "ffr_aegis_ultra"


def trial(net, model, cfg, skill, seed, *, references=None, drive=None):
    path = (references or OUT.with_name("agility")) / (skill + ".npz")
    walk = (references or OUT.with_name("skills") / ROBOT / "holdout") / "walk.npz"
    with np.load(path) as clip, np.load(walk) as steps:
        # Historical M10 reports use 0 for the nominal start.
        row, frames = sequence_trial(
            net, model, cfg, skill, seed or None, clip, steps, drive=drive,
        )
        row["seed"] = seed
        return row, frames


def sequence_trial(net, model, cfg, skill, seed, clip, walk, *, order=None, drive=None):
    """Keep the same plant, tracking history and actor through each transition."""
    def reference(c):
        q, v = c["qpos"], c["qvel"]
        if order is not None:
            q, v = q[:, order.qpos], v[:, order.qvel]
        return goals(q, v)

    plant = Plant(model, cfg, drive=drive)
    d = plant.data
    track = tracker(net, order=order)
    goal = reference(clip)
    if skill != "jump":
        d.qpos[:] = clip["qpos"][0]
        d.qvel[:] = clip["qvel"][0]
    if seed is not None:
        rng = np.random.default_rng(seed)
        d.qpos[7:] += rng.uniform(-0.01, 0.01, 12)
        d.qvel[:3] += rng.uniform(-0.03, 0.03, 3)
        d.qvel[3:6] += rng.uniform(-0.05, 0.05, 3)
    steps = reference(walk)
    frames = []

    def walk_once():
        start = d.qpos[0]
        for i, g in enumerate(steps):
            mj.mj_forward(model, d)
            frames.append(d.qpos.copy())
            plant.step(track(d, g), i)
        return float(d.qpos[0] - start)

    def commands():
        for g in goal:
            mj.mj_forward(model, d)
            yield track(d, g)

    report = {"skill": skill, "seed": seed, "passed": False}
    try:
        if skill == "jump":
            report["before_m"] = walk_once()
        metrics, attempt = rollout(plant, skill, commands(), settle=0)
        frames.extend(attempt["qpos"])
        report.update(metrics)
        if skill != "hind_hold" and report["passed"]:
            report["after_m"] = walk_once()
            report["passed"] = report["after_m"] > 1.5 and report.get("before_m", 2) > 1.5
    except (SimulationFault, ValueError) as error:
        report.update(passed=False, reason=str(error))
    return report, np.array(frames)


def main():
    import onnxruntime as ort

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--original", action="store_true")
    args = p.parse_args()
    folder = args.folder
    cfg = load(ROBOT)
    model, asset = build(cfg)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    actor = folder / "actor.onnx"
    net = ort.InferenceSession(str(actor), opts, providers=["CPUExecutionProvider"])
    results = []
    for skill in SKILLS:
        for seed in range(4):
            row, frames = trial(net, model, cfg, skill, seed)
            results.append(row)
            if not seed and row["passed"]:
                np.savez_compressed(folder / f"{skill}_sequence.npz", qpos=frames)
            print(row, flush=True)
    info = {"actor": digest(actor), "urdf": asset, "sequences": results}
    if args.original:
        info["original"] = []
        for seed in (None, 1, 2, 3):
            try:
                gate = evaluate(ROBOT, seed, True, candidate=folder)
                info["original"].append(sum(r["passed"] for r in gate["clips"].values()))
            except SimulationFault as e:
                info["original"].append(str(e))
    (folder / "sequences.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    print(sum(r["passed"] for r in results), "/16", info.get("original"))


if __name__ == "__main__":
    main()
