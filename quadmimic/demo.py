"""Small CPU reference-tracking experiment, not a locomotion or hardware policy."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .catalog import LEGS, load
from .pd_baseline import build, simulate
from .sources import ensure_inputs

TRAIN = ((0.75, 0.012), (1.25, 0.020))
HOLDOUT = (1., 0.016)


def retarget(model, cfg, hz, lift):
    """Track diagonal toe-link displacements in the trunk frame using damped IK."""
    def goals(home):
        for t in np.arange(100)/50:
            wave = np.sin(2*np.pi*hz*t) * np.array([1., -1., -1., 1.])
            goal = home.copy()
            goal[:, 0] += 0.5*lift*wave
            goal[:, 2] += lift*np.maximum(wave, 0)**2
            yield goal
    return solve_feet(model, cfg, goals)


def solve_feet(model, cfg, goals):
    data = mj.MjData(model)
    joints = [model.joint(n).id for n in cfg.vendor_joint_names]
    qidx, vidx = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    feet = [model.body(cfg.legs[l][3]).id for l in LEGS]
    data.qpos[qidx] = np.tile(cfg.home, 4)
    mj.mj_forward(model, data)
    home = data.xpos[feet].copy()
    clip = []
    for goal in goals(home):
        for _ in range(12):
            mj.mj_forward(model, data)
            err = goal - data.xpos[feet]
            if np.max(np.abs(err)) < 1e-6:
                break
            for i, foot in enumerate(feet):
                jac = np.empty((3, model.nv))
                mj.mj_jacBody(model, data, jac, None, foot)
                idx = slice(i*3, i*3+3)
                j = jac[:, vidx[idx]]
                data.qpos[qidx[idx]] += j.T @ np.linalg.solve(j@j.T + 1e-6*np.eye(3), err[i])
        else:
            raise ValueError("IK did not converge")
        clip.append(data.qpos[qidx])
    return np.stack(clip)


def features(q, home):
    return np.column_stack([np.ones(len(q)), q-home, np.diff(q, axis=0, prepend=q[:1])])


def rollout(cfg, model, ref, residual=None):
    trajectory = []
    result = simulate(cfg, model, reference=ref, correction=residual, samples=trajectory)
    if not result["contact_gate_pass"]:
        raise RuntimeError(f"Contact gate failed: {result}")
    return result, np.stack(trajectory)


def demo(name, out):
    cfg = replace(load(name), kp=80., kd=3.)
    model, digest = build(cfg)
    out.mkdir(parents=True, exist_ok=True)
    home = np.tile(cfg.home, 4)
    train, holdout = TRAIN, HOLDOUT
    xs, ys = [], []
    for params in train:
        ref = retarget(model, cfg, *params)
        _, actual = rollout(cfg, model, ref)
        xs.append(features(ref, home))
        ys.append(ref - actual.reshape(100, 10, 12).mean(axis=1))
    # A supervised feed-forward residual: learn nominal PD tracking bias
    # from the training rollouts only. No held-out feedback enters the fit.
    x, y = np.vstack(xs), np.vstack(ys)
    weights = np.linalg.solve(x.T@x + 0.01*np.eye(x.shape[1]), x.T@y)
    np.savez(out/"fit.npz", weights=weights, urdf_sha256=digest, train=train)
    ref = retarget(model, cfg, *holdout)
    baseline, _ = rollout(cfg, model, ref)
    with np.load(out/"fit.npz", allow_pickle=False) as checkpoint:
        delta = np.clip(features(ref, home) @ checkpoint["weights"], -0.12, 0.12)
    result, actual = rollout(cfg, model, ref, delta)
    np.savez(out/"replay.npz", joint_names=cfg.vendor_joint_names, desired_50hz=ref,
             target_50hz=ref+delta, measured_500hz=actual)
    report = dict(robot=name, urdf_sha256=digest, train_hz_lift_m=train,
                  holdout_hz_lift_m=holdout, pd=baseline, fitted=result)
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f"{name}: held-out joint RMSE (rad), PD {baseline['joint_rmse_rad']:.5f}, "
          f"PD + fitted residual {result['joint_rmse_rad']:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing pinned public inputs")
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args()
    ensure_inputs(args.fetch)
    for robot in ("ffr_aegis_ultra", "go2"):
        demo(robot, args.output/robot)
