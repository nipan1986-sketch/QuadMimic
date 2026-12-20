"""Simulation-only joint tracking comparator with gravity, contacts and ideal torques."""
import argparse
import json
from pathlib import Path
from dataclasses import replace

import mujoco as mj
import numpy as np

from .asset_gate import import_urdf
from .catalog import LEGS, load, robot_names


def robot_spec(cfg, raw=False):
    spec, source, digest = import_urdf(cfg)
    capsule = cfg.notes.get("thigh_capsule") if not raw else None
    if capsule:
        for leg in LEGS:
            thigh = spec.joint(cfg.legs[leg][1]).parent
            geom, = thigh.geoms
            if geom.type != mj.mjtGeom.mjGEOM_MESH:
                raise ValueError("Expected a single thigh mesh")
            # Retyping a previously compiled mesh can retain its fitted transform.
            spec.delete(geom)
            thigh.add_geom(name=f"{leg}_thigh_proxy", type=mj.mjtGeom.mjGEOM_CAPSULE,
                           size=[capsule["radius"], capsule["half_length"], 0],
                           pos=[0, 0, capsule["center_z"]])
    return spec, source, digest


def build(cfg, raw=False, *, terrain=None):
    spec, source, digest = robot_spec(cfg, raw)
    capsule = cfg.notes.get("thigh_capsule") if not raw else None
    spec.worldbody.add_geom(name="ground", type=mj.mjtGeom.mjGEOM_PLANE,
                            size=[2, 2, 0.1])
    if terrain is not None:
        terrain.add_to(spec)
    model = spec.compile()
    model.opt.timestep = 0.002
    if capsule:
        for leg in LEGS:
            geom = model.geom(f"{leg}_thigh_proxy")
            np.testing.assert_allclose(geom.size[:2], [capsule["radius"], capsule["half_length"]])
            np.testing.assert_allclose(geom.pos, [0, 0, capsule["center_z"]])
    for field in ("body_mass", "body_ipos", "body_inertia", "body_iquat"):
        np.testing.assert_allclose(getattr(model, field), getattr(source, field), atol=1e-12)
    return model, digest


def contact_frame(model, data, tick, base, ground):
    pairs = []
    force = np.empty(6)
    for i, c in enumerate(data.contact):
        mj.mj_contactForce(model, data, i, force)
        bodies = [model.body(model.geom_bodyid[g]).name for g in c.geom]
        pairs.append(dict(bodies=bodies, geoms=[model.geom(g).name for g in c.geom],
                          ground=ground in c.geom,
                          distance_m=float(c.dist), normal_N=float(force[0])))
    return dict(tick=tick, t_s=tick*model.opt.timestep,
                tilt_rad=float(np.arccos(np.clip(data.xmat[base, 8], -1, 1))),
                height_m=float(data.xpos[base, 2]), contacts=pairs)


def simulate(cfg, model, *, z0=None, trace=None, foot_geoms=None,
             reference=None, correction=None, samples=None, states=None):
    data = mj.MjData(model)
    ids = [model.joint(name).id for name in cfg.vendor_joint_names]
    qi, vi = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    base = model.body(cfg.base_link).id
    home, effort = np.tile(cfg.home, 4), np.tile(cfg.effort, 4)
    ground = model.geom("ground").id
    if foot_geoms is None:
        feet = [model.body(cfg.legs[l][3]).id for l in LEGS]
        foot_geoms = set(np.flatnonzero(np.isin(model.geom_bodyid, feet)))
    elif z0 is None:
        raise ValueError("External model needs an explicit initial height")
    data.qpos[qi] = home
    if z0 is None:
        mj.mj_forward(model, data)
        # Probe actual sole geometry on disposable data, not the initial solver state.
        probe = mj.MjData(model)
        probe.qpos[:] = data.qpos
        probe.qpos[2] += -0.025 - np.min(data.xpos[feet, 2])
        mj.mj_forward(model, probe)
        gaps = [float(c.dist) for c in probe.contact if ground in c.geom]
        if not gaps:
            raise ValueError(f"{cfg.name}: cannot establish ground height")
        z0 = probe.qpos[2] + 0.001 - min(gaps)
    data.qpos[2] = z0
    mj.mj_forward(model, data)
    height0 = data.xpos[base, 2]
    initial_ground_gap = min((float(c.dist) for c in data.contact
                              if ground in (c.geom1, c.geom2)), default=None)
    errors, saturations, tilts, contacts = [], [], [], []
    self_contacts = sum(ground not in c.geom for c in data.contact)
    first_nonfoot = None
    first_ground = None
    failure = None
    for tick in range(1500):
        # One second of standing, then two cycles of diagonal joint motion.
        if tick % 10 == 0:
            if states is not None and tick >= 500:
                states.append((data.qpos.copy(), data.qvel.copy()))
            phase = 2*np.pi*(tick-500)/500
            wave = np.sin(phase) * np.array([1, -1, -1, 1]) if tick >= 500 else np.zeros(4)
            desired = home + (wave[:, None] * [0, 0.08, -0.12]).ravel()
            if reference is not None and tick >= 500:
                desired = reference[(tick-500)//10]
            delta = correction[(tick-500)//10] if correction is not None and tick >= 500 else 0
            target = desired + delta
            if np.any(target < model.jnt_range[ids, 0]) or np.any(target > model.jnt_range[ids, 1]):
                raise ValueError("Target outside joint range")
        err = desired - data.qpos[qi]
        if samples is not None and tick >= 500:
            samples.append(data.qpos[qi].copy())
        tau = cfg.kp * (target - data.qpos[qi]) - cfg.kd * data.qvel[vi]
        data.qfrc_applied[vi] = np.clip(tau, -effort, effort)
        mj.mj_step(model, data)
        # Euler mj_step leaves contacts, xmat and forces at the pre-integration tick.
        if trace is not None:
            trace.append(contact_frame(model, data, tick, base, ground))
        for c in data.contact:
            if ground not in c.geom or c.efc_address < 0:
                continue
            if first_ground is None:
                first_ground = contact_frame(model, data, tick, base, ground)
            if first_nonfoot is None and not foot_geoms.intersection(c.geom):
                first_nonfoot = tick
        tilt = np.arccos(np.clip(data.xmat[base, 8], -1, 1))
        if not np.isfinite(data.qpos).all() or data.xpos[base, 2] < 0.45*height0 or tilt > 0.8:
            failure = dict(tick=tick, height_m=float(data.xpos[base, 2]),
                           initial_height_m=float(height0), tilt_rad=float(tilt))
            break
        if tick >= 500:
            errors.append(err)
            saturations.append(np.abs(tau) >= effort)
            tilts.append(tilt)
            contacts.append(any(ground in (c.geom1, c.geom2) for c in data.contact))
    return dict(robot=cfg.display_name, initial_height_m=float(height0), failure=failure,
                kp=cfg.kp, kd=cfg.kd, initial_self_contacts=self_contacts,
                first_nonfoot_tick=first_nonfoot, first_ground=first_ground,
                contact_gate_pass=bool(not self_contacts and first_nonfoot is None
                                       and failure is None and first_ground and all(contacts)),
                initial_ground_contact_distance_m=initial_ground_gap,
                evaluated_tracking_ticks=len(errors),
                joint_rmse_rad=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                saturated_joint_fraction=float(np.mean(saturations)) if errors else None,
                max_tilt_rad=max(tilts, default=None),
                ground_contact_tick_fraction=float(np.mean(contacts)) if errors else None)


def run(cfg, raw=False, trace_dir=None):
    model, digest = build(cfg, raw)
    trace = [] if trace_dir else None
    result = simulate(cfg, model, trace=trace)
    shape = "thigh_capsules" if cfg.notes.get("thigh_capsule") and not raw else "source"
    if trace_dir:
        trace_dir.mkdir(parents=True, exist_ok=True)
        path = trace_dir / f"{cfg.name}_{shape}_{cfg.kp:g}_{cfg.kd:g}.jsonl"
        with path.open("w") as out:
            for frame in trace:
                print(json.dumps(frame, allow_nan=False), file=out)
    return dict(result, urdf_sha256=digest, collision_profile=shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=robot_names(), action="append")
    parser.add_argument("--raw", action="store_true", help="Use unmodified URDF collisions")
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--stand-pd", action="store_true", help="Separate 80/3 simulation comparator")
    args = parser.parse_args()
    configs = [load(n) for n in (args.robot or robot_names())]
    if args.stand_pd:
        configs = [replace(cfg, kp=80., kd=3.) for cfg in configs]
    print(json.dumps([run(cfg, args.raw, args.trace_dir) for cfg in configs], indent=2))
