"""M16: train three CPU trackers, then compare on matched synthetic drives."""
import argparse
import copy
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import mujoco as mj
import numpy as np

from .contract import KD, KP, SUBSTEPS, sha
from .drive import Drive
from .features import examples, goals
from .gait import SimulationFault, motions, simulate
from .gait_eval import controller, foot_positions, score
from .identify import ALPHA, ROBOTS, read_profiles
from .quickstart import demonstration, export, fit, load_actor, prepare_profile
from .sysid_lab import SYNTHETIC_PLANT

ARMS = ("nominal", "timing", "ensemble")
METRICS = ("xy_rmse_m", "foot_rmse_m", "joint_rmse_rad", "max_yaw_error_deg",
           "torque_rms_nm", "saturation_fraction")


def plant(source, order, profile):
    """Copy before editing: references and all other domains must stay immutable."""
    model = copy.copy(source)
    idx = order.joints + 6
    model.dof_frictionloss[idx] = np.tile(profile.friction_nm, 4)
    model.dof_damping[idx] = np.tile(profile.damping_nms, 4)
    model.dof_armature[idx] = np.tile(profile.armature_kgm2, 4)
    mj.mj_setConst(model, mj.MjData(model))
    return model


def drive(model, profile):
    low, high = model.jnt_range[1:].T
    return Drive(kp=KP, kd=KD, lower=low, upper=high, alpha=ALPHA,
                 delay_ms=2*profile.delay_ticks)


def lead(target, ticks):
    """Shift labels by the FIFO and low-frequency group delay of the one-pole filter."""
    shift = (ticks + (1 - ALPHA) / ALPHA) / SUBSTEPS
    t = np.minimum(np.arange(len(target)) + shift, len(target)-1)
    i = t.astype(int)
    return target[i] + (t-i)[:, None] * (target[np.ceil(t).astype(int)] - target[i])


def learn(model, cfg, order, profiles, folder):
    # Balanced assignment. One demonstration per training clip in each arm.
    specs = [s for s in motions() if s[0] == "train"]
    if len(profiles) > len(specs):
        raise ValueError("More profiles than training clips")
    assignment = np.random.default_rng(201).permutation(np.arange(len(specs)) % len(profiles))
    rows = {arm: [] for arm in ARMS}
    for (_, _, spec), index in zip(specs, assignment):
        ref, target, _ = demonstration(model, cfg, spec)
        profile = profiles[index]
        shifted = lead(target, profile.delay_ticks)
        proxy = plant(model, order, profile)
        states, _ = simulate(proxy, cfg, len(target), lambda i, _: shifted[i],
                             drive=drive(proxy, profile))
        q, v = map(np.stack, zip(*states))
        for arm in ARMS:
            # Only the ensemble sees off-nominal histories. Goals never change.
            x, y = (q, v) if arm == "ensemble" else (ref["qpos"], ref["qvel"])
            label = target if arm == "nominal" else shifted
            obs, _, action = examples(dict(qpos=x[:, order.qpos], qvel=y[:, order.qvel],
                                           target=label[:, order.joints]))
            rows[arm].append((obs, goals(ref["qpos"][:, order.qpos],
                                        ref["qvel"][:, order.qvel]), action))
    for arm in ARMS:
        export(folder / f"{arm}.onnx", *fit(rows[arm]))
    return {name: int(i) for (_, name, _), i in zip(specs, assignment)}


def evaluate(model, cfg, order, folder, seeds):
    nets = {arm: load_actor(folder / f"{arm}.onnx") for arm in ARMS}
    rows = []
    for split, key, spec in motions():
        if split != "holdout":
            continue
        ref, _, _ = demonstration(model, cfg, spec)
        goal = goals(ref["qpos"][:, order.qpos], ref["qvel"][:, order.qvel])
        feet = foot_positions(model, cfg, ref["qpos"])
        for offset in (0, -2, 2):
            profile = replace(SYNTHETIC_PLANT, delay_ticks=SYNTHETIC_PLANT.delay_ticks+offset)
            proxy = plant(model, order, profile)
            for seed in seeds:
                poses = {"reference": ref["qpos"]}
                for arm, net in nets.items():
                    motor = drive(proxy, profile)
                    row = dict(arm=arm, skill=key, seed=seed, delay_ms=2*profile.delay_ticks)
                    try:
                        states, _ = simulate(proxy, cfg, len(goal),
                                             controller(net, goal, order=order),
                                             seed, drive=motor)
                    except SimulationFault as error:
                        row["fault"] = str(error)
                    else:
                        poses[arm] = np.stack([q for q, _ in states])
                        row.update(score(model, cfg, poses[arm], ref, feet))
                    row.update(motor.metrics())
                    rows.append(row)
                if not offset and seed == seeds[0] and len(poses) == 4:
                    np.savez_compressed(folder / f"{key}.npz", **poses)
    return rows


def summarize(rows):
    # Never infer an improvement from only the survivors.
    summary = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        failures = sum("fault" in r for r in subset)
        result = {"faults": failures, "trials": len(subset)}
        if subset and not failures:
            for key in METRICS:
                result[key] = float(np.median([r[key] for r in subset]))
        summary[arm] = result
    return summary


def write_trials(path, robot, rows):
    """Export only the paired trial keys, comparison metrics and any fault."""
    fields = ("robot", "skill", "delay_ms", "seed", "arm", *METRICS, "fault")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, robot=robot))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", choices=ROBOTS, default=ROBOTS[0])
    p.add_argument("--ensemble", type=Path, default=Path("outputs/ensemble.json"))
    p.add_argument("--out", type=Path, default=Path("outputs/robust-motion"))
    p.add_argument("--resets", type=int, default=5)
    args = p.parse_args()
    if args.resets < 1:
        p.error("At least one reset required")
    model, cfg, order, identity = prepare_profile(args.robot)
    profiles = read_profiles(args.ensemble, args.robot, identity["urdf_sha256"])
    args.out.mkdir(exist_ok=False, parents=True)
    assignment = learn(model, cfg, order, profiles, args.out)
    print("Fit complete", flush=True)
    rows = evaluate(model, cfg, order, args.out, range(101, 101+args.resets))
    report = dict(robot=cfg.name, identity=identity, hardware_authorized=False,
                  mujoco=mj.__version__, numpy=np.__version__,
                  synthetic_test_plant=asdict(SYNTHETIC_PLANT), alpha=ALPHA,
                  ensemble_sha256=sha(args.ensemble), training_assignment=assignment,
                  actors={k: sha(args.out / f"{k}.onnx") for k in ARMS},
                  summary=summarize(rows), trials=rows)
    (args.out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    write_trials(args.out/"trials.csv", cfg.name, rows)
    print(json.dumps(report["summary"], indent=2))
    if any("fault" in r for r in rows):
        raise SystemExit("Simulation fault: inspect report.json")


if __name__ == "__main__":
    main()
