"""CPU system identification exercise on public quadruped models."""
import argparse
import csv
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from .catalog import load
from .pd_baseline import robot_spec
from .sources import ensure_inputs
from .sysid import DT, Parameters, Replay, Rig, Trial, filtered, fit

SYNTHETIC_PLANT = Parameters((.13, .26, .10), (.12, .18, .09), (.004, .006, .003), 5)


def build_rig(robot, fetch, **drive):
    cfg = load(robot)
    if robot == "l2f":
        ensure_inputs(fetch, "genisom.sha256", profile="genisom_l2")
    else:
        ensure_inputs(fetch, profile=robot)
    spec, _, digest = robot_spec(cfg)
    base, = [j for j in spec.joints if j.type == mj.mjtJoint.mjJNT_FREE]
    spec.delete(base)
    # Welding the trunk to world removes MuJoCo's default parent-child filtering.
    for name in cfg.vendor_joint_names[::3]:
        spec.add_exclude(bodyname1=cfg.base_link, bodyname2=spec.joint(name).parent.name)
    model = spec.compile()
    model.opt.timestep = DT
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    return Rig(model, cfg.vendor_joint_names, **drive), digest


def synthetic(rig, home, truth, holdout):
    t = np.arange(1000)[:, None] * DT
    phase = np.arange(12) * 1.7
    if holdout:
        wave = (.7 * np.sin(2*np.pi*t*2.3 + phase)
                + .3 * np.sin(2*np.pi*t*6.7 - phase))
    else:
        wave = np.sin(2*np.pi*(.4*t + 1.8*t*t) + phase)
    target = np.tile(home, 4) + .11 * np.minimum(t/.2, 1) * wave
    q, dq = rig.simulate(truth, filtered(target, rig.alpha), target[0], np.zeros(12))
    rng = np.random.default_rng(43 if holdout else 42)
    q[1:] += rng.normal(0, .00025, q[1:].shape)
    dq[1:] += rng.normal(0, .01, dq[1:].shape)
    return Trial(target, q, dq)


def columns(names):
    return ["t"] + [f"{key}_{name}" for key in ("q_des", "q", "dq") for name in names]


def save_trial(path, names, trial):
    # The last row closes the final transition. Its command is ignored on import.
    target = np.vstack([trial.target, trial.target[-1]])
    values = np.column_stack([np.arange(len(target))*DT, target, trial.q, trial.dq])
    np.savetxt(path, values, delimiter=",", header=",".join(columns(names)), comments="")


def read_trial(path, names):
    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        expected = columns(names)
        if sorted(header) != sorted(expected):
            raise ValueError("Expected t and one q_des, q, dq column per named joint")
        values = np.asarray(list(reader), dtype=float)
    if (values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != len(header)
            or not np.isfinite(values).all()):
        raise ValueError("Expected finite numeric rows")
    values = values[:, [header.index(key) for key in expected]]
    if not np.allclose(np.diff(values[:, 0]), DT, atol=1e-6, rtol=0):
        raise ValueError("Expected uniform 2 ms timestamps without gaps")
    return Trial(values[:-1, 1:13], values[:, 13:25], values[:, 25:])


def datasets(rig, train, holdout):
    a, b = (read_trial(p, rig.names) for p in (train, holdout))
    if np.array_equal(a.target, b.target):
        raise ValueError("Choose a distinct holdout command sequence")
    return Replay(rig, [a]), Replay(rig, [b])


def plot(path, replay, params, title):
    from matplotlib.figure import Figure

    trial, q, dq = next(replay.predictions(params))
    _, q0, dq0 = next(replay.predictions(Parameters()))
    # Always show the first knee, never the best-fit axis.
    t = np.arange(len(q)) * DT
    fig = Figure(figsize=(9, 4.8), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True)
    top.set_title(f"{title}  |  Held-out replay  |  {replay.rig.names[2]}", loc="left")
    for ax, obs, baseline, candidate, label in [
        (top, trial.q, q0, q, "Angle (rad)"),
        (bottom, trial.dq, dq0, dq, "Velocity (rad/s)"),
    ]:
        ax.plot(t, obs[:, 2], color="#15243b", lw=2.7, label="Reference")
        ax.plot(t, baseline[:, 2], color="#da5239", lw=1.4, label="Baseline")
        ax.plot(t, candidate[:, 2], color="#03a585", lw=1.4, label="Fitted", ls="--")
        ax.set_ylabel(label)
        ax.grid(alpha=.18)
    top.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.16),
               fontsize=9, frameon=False)
    bottom.set_xlabel("Time (s)")
    fig.savefig(path, dpi=140)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", choices=("ffr_aegis_ultra", "go2", "l2f"), default="ffr_aegis_ultra")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--out", type=Path, default=Path("outputs/sysid"))
    p.add_argument("--generations", type=int, default=35)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--train-csv", type=Path)
    p.add_argument("--holdout-csv", type=Path)
    p.add_argument("--kp", type=float, default=80.)
    p.add_argument("--kd", type=float, default=3.)
    p.add_argument("--effort", type=float, default=28.)
    p.add_argument("--alpha", type=float, default=.22)
    args = p.parse_args()
    if bool(args.train_csv) != bool(args.holdout_csv):
        p.error("Provide both CSVs or neither")
    if args.generations < 1 or not 0 <= args.seed < 2**32:
        p.error("Use positive generations and an unsigned 32-bit seed")
    drive = dict(kp=args.kp, kd=args.kd, effort=args.effort, alpha=args.alpha)
    rig, digest = build_rig(args.robot, args.fetch, **drive)
    args.out.mkdir(parents=True, exist_ok=False)
    truth = None
    train, holdout = args.train_csv, args.holdout_csv
    if train is None:
        truth = SYNTHETIC_PLANT
        train, holdout = args.out/"train.csv", args.out/"holdout.csv"
        for path in (train, holdout):
            trial = synthetic(rig, load(args.robot).home, truth, path == holdout)
            save_trial(path, rig.names, trial)
    training, test = datasets(rig, train, holdout)
    best, info = fit(training, args.generations, args.seed)
    scores = {split: {"baseline": batch.score(Parameters()), "fitted": batch.score(best)}
              for split, batch in (("train", training), ("holdout", test))}
    source = "Synthetic" if truth else "CSV"
    report = dict(robot=args.robot, urdf_sha256=digest, drive=drive, dt_s=DT,
                  joint_names=rig.names, source=source, mujoco=mj.__version__, numpy=np.__version__,
                  train_sha256=sha256(train.read_bytes()).hexdigest(),
                  holdout_sha256=sha256(holdout.read_bytes()).hexdigest(),
                  synthetic_truth=asdict(truth) if truth else None,
                  baseline=asdict(Parameters()), fit=info, scores=scores,
                  diagnostic_only=True, hardware_authorized=False)
    (args.out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    plot(args.out/"holdout.png", test, best, f"{load(args.robot).display_name} ({source})")
    print(json.dumps(scores["holdout"], indent=2))
    print(f"{source} replay only: {args.out}/report.json and holdout.png")


if __name__ == "__main__":
    main()
