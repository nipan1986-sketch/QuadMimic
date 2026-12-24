"""Simulation-only point-foot reference authoring and contact checks."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .catalog import load
from .gait import SUBSTEPS, Plant, SimulationFault
from .pd_baseline import build
from .prepare import export_model, pack

SKILLS = ("recover_left", "recover_right", "jump", "hind_hold")
SHARED_SETTLE = 50


def pose(hip, knee, abad=0.0):
    return np.tile([abad, hip, knee], 4)


def targets(skill, plant, *, variation=None):
    """Keep the historical M10 references intact unless a shared variant is requested."""
    d = plant.data
    home = plant.home
    d.qvel[:] = 0
    start = home
    if variation is not None and (not np.isfinite(variation) or abs(variation) > 1):
        raise ValueError("Expected a motion variation in [-1, 1]")
    if skill.startswith("recover"):
        sign = 1 if skill == "recover_right" else -1
        d.qpos[3:7] = [2**-0.5, sign * 2**-0.5, 0, 0]
        d.qpos[2] = 0.25
        settle, finish = 30, 45
        folded = pose(2.65, -2.63, 0.44 * sign)
        if variation is not None:
            settle, finish = SHARED_SETTLE, 70
            d.qpos[2] = 0.235
            # Without abduction the L2F rolls onto its back while settling.
            if plant.cfg.name == "l2f":
                start = pose(0.8, -1.5, 0.19 * sign)
            d.qpos[7:] = start
            folded[1::3] += 0.05 * variation
        segments = [
            (settle, start),
            (20, folded),
            (25, folded),
            (25, pose(1.3, -2.57, 0.45 * sign)),
            (25, home),
            (finish, home),
        ]
    elif skill == "jump":
        extension = pose(0.45, -0.8)
        extension[[1, 4]] = 0.75
        if variation is not None:
            # The original -0.8 rad extension is outside the Go2 knee window.
            extension[2::3] = -1.0 + 0.055 * variation
            extension[[1, 4]] += 0.02 * variation
        segments = [
            (30, pose(1.1, -2.1)), (10, extension), (8, home),
            (90 if variation is None else 95, home),
        ]
    elif skill == "hind_hold":
        # Start in balance; this is NOT a learned transition onto the hind feet.
        x = 1.1
        d.qpos[3:7] = [np.cos(x / 2), 0, -np.sin(x / 2), 0]
        d.qpos[7:] = pose(0.8, -2.1)
        d.qpos[13:] = [0, 1.61, -1.5] * 2
        mj.mj_forward(plant.model, d)
        d.qpos[2] += 0.032 - d.xpos[plant.feet[2:], 2].mean()
        for _ in range(60):
            pitch = np.arctan2(d.xmat[1, 6], d.xmat[1, 8])
            hip = 1.52 - 3 * (pitch - x) + 0.15 * d.qvel[4]
            q = pose(0.8, -2.1)
            q[6:] = [0, hip, -1.35] * 2
            yield q
        return
    else:
        raise ValueError(skill)
    prev = start
    for n, end in segments:
        for i in range(n):
            yield prev + (end - prev) * (0.5 - 0.5 * np.cos(np.pi * (i + 1) / n))
        prev = end


def generate(model, cfg, skill, *, variation=None):
    plant = Plant(model, cfg)
    return rollout(
        plant, skill, targets(skill, plant, variation=variation),
        settle=30 if variation is None else SHARED_SETTLE,
    )


def side_state(plant, skill):
    """Measure the reset before the first recovery action, without advancing the plant."""
    model = plant.model
    state = mj.MjData(model)
    state.qpos[:] = plant.data.qpos
    state.qvel[:] = plant.data.qvel
    state.qfrc_applied[:] = plant.data.qfrc_applied
    mj.mj_forward(model, state)
    normal = []
    wrench = np.empty(6)
    for i, c in enumerate(state.contact):
        if min(c.geom1, c.geom2) < plant.surface_count and c.efc_address >= 0:
            mj.mj_contactForce(model, state, i, wrench)
            normal.append(float(wrench[0]))
    sign = 1 if skill == "recover_right" else -1
    tilt = float(sign * state.xmat[1, 7])
    speed = float(np.linalg.norm(state.qvel[:6]))
    return {
        "side_start": max(normal, default=0) > 1 and tilt > 0.94 and speed < 0.25,
        "start_normal_n": sum(normal),
        "start_side_alignment": tilt,
        "start_base_speed_norm": speed,
    }


def rollout(plant, skill, commands, *, settle=30):
    model = plant.model
    d = plant.data
    frames = []
    air = hold = stable = longest_air = longest_hold = 0
    start = {"side_start": False}
    nonfoot = False
    lo, hi = model.jnt_range[1:].T
    for tick, q in enumerate(commands):
        if not np.isfinite(q).all() or np.any(q < lo) or np.any(q > hi):
            raise SimulationFault(f"{skill}: invalid reference at {tick}")
        if skill.startswith("recover") and tick == settle:
            start = side_state(plant, skill)
        frames.append((d.qpos.copy(), d.qvel.copy(), q))
        for substep in range(SUBSTEPS):
            plant.physics(q, substep)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise SimulationFault("nonfinite simulation")
            support = set()
            # Loaded feet, not just proximity of collision shapes.
            loaded = set()
            wrench = np.empty(6)
            for i, c in enumerate(d.contact):
                if min(c.geom1, c.geom2) < plant.surface_count and c.efc_address >= 0:
                    support.add(int(model.geom_bodyid[max(c.geom1, c.geom2)]))
                    mj.mj_contactForce(model, d, i, wrench)
                    if wrench[0] > 1:
                        loaded.add(int(model.geom_bodyid[max(c.geom1, c.geom2)]))
            if not skill.startswith("recover") or tick >= settle + 95:
                nonfoot |= bool(support.difference(plant.feet))
            air = air + 1 if not support and d.qpos[2] > 0.36 else 0
            longest_air = max(longest_air, air)
            rear = loaded == set(plant.feet[2:]) and d.xpos[plant.feet[:2], 2].min() > 0.15
            hold = (
                hold + 1
                if rear
                and d.xmat[1, 6] > 0.78
                and d.xmat[1, 8] > 0
                and np.linalg.norm(d.qvel[:6]) < 0.5
                else 0
            )
            longest_hold = max(longest_hold, hold)
            still = d.xmat[1, 8] > 0.98 and d.qpos[2] > 0.28 and np.linalg.norm(d.qvel[:6]) < 0.12
            stable = stable + 1 if still and loaded == set(plant.feet) else 0
    dt = model.opt.timestep
    passed = {
        "jump": longest_air * dt >= 0.06 and stable * dt >= 0.3,
        "hind_hold": longest_hold * dt >= 0.8,
    }.get(skill, start["side_start"] and stable * dt >= 0.3)
    if skill.startswith("recover"):
        frames = frames[settle:]
    arrays = {k: np.stack(v) for k, v in zip(("qpos", "qvel", "target"), zip(*frames))}
    report = {
        "skill": skill,
        "passed": bool(passed and not nonfoot),
        **start,
        "air_s": longest_air * dt,
        "hind_s": longest_hold * dt,
        "stable_end_s": stable * dt,
        "unexpected_contact": nonfoot,
    }
    return report, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", help="Fetch missing pinned Aegis inputs")
    p.add_argument("--out", type=Path, default=Path("outputs/agility"))
    from .sources import ensure_inputs

    args = p.parse_args()
    ensure_inputs(args.fetch, profile="ffr_aegis_ultra")
    out = args.out
    cfg = load("ffr_aegis_ultra")
    model, _ = build(cfg)
    out.mkdir(parents=True, exist_ok=False)
    export = export_model(cfg, out / "model.xml")
    clips = out / "references"
    clips.mkdir()
    names = [model.joint(i).name for i in range(1, model.njnt)]
    records = []
    for skill in SKILLS:
        record, frames = generate(model, cfg, skill)
        print(record)
        records.append(record)
        if record["passed"]:
            np.savez_compressed(
                out / f"{skill}.npz", names=names, fps=1 / (SUBSTEPS * model.opt.timestep), **frames
            )
            clip = pack(export, model, zip(frames["qpos"], frames["qvel"]))
            np.savez_compressed(clips / f"{skill}.npz", **clip)
    (out / "report.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
