"""Flat-ground, fixed-frequency synthetic gait expert for simulation only."""

import argparse
import json
from collections import deque

import mujoco as mj
import numpy as np

from .catalog import LEGS, ROOT, load
from .contract import HZ as RATE
from .contract import KD, KP, SUBSTEPS
from .demo import solve_feet
from .pd_baseline import build
from .sources import ensure_inputs

OUT = ROOT / "outputs" / "gait"
ROBOTS = ("ffr_aegis_ultra", "go2")
PROFILES = (*ROBOTS, "xg2", "l2f")


def commands(segments):
    raw = np.concatenate(
        [np.tile([speed, turn], (round(seconds * RATE), 1)) for seconds, speed, turn in segments]
    )
    padded = np.pad(raw, ((10, 10), (0, 0)), mode="edge")
    return np.stack([np.convolve(x, np.ones(21) / 21, "valid") for x in padded.T], axis=1)


def targets(model, cfg, command, frequency=2.0, lift=0.075, bias=-0.028, lead=-0.045):
    stride = cfg.notes.get("stride_scale", 1.0)

    def goals(home):
        for i, (vx, yaw) in enumerate(command):
            phase = (i * frequency / RATE + np.array([0, 0.5, 0.5, 0])) % 1.0
            swing = np.maximum(0.0, -np.sin((phase + lead) * 2 * np.pi))
            sweep = np.cos(phase * 2 * np.pi) / (4 * frequency)
            ramp = min(1.0, i / 20, (len(command) - 1 - i) / 20)
            goal = home.copy()
            goal[:, 0] += ramp * ((stride * vx - yaw * home[:, 1]) * sweep + bias)
            goal[:, 1] += ramp * yaw * home[:, 0] * sweep
            goal[:, 2] += ramp * lift * swing
            yield goal

    canonical = solve_feet(model, cfg, goals)
    order = [cfg.vendor_joint_names.index(model.joint(i).name) for i in range(1, 13)]
    return canonical[:, order]


class SimulationFault(ValueError):
    """The simulated robot violated a rollout constraint."""


class Plant:
    """Shared 500 Hz plant. Delay applies to targets, not measured PD feedback."""

    def __init__(self, model, cfg, delay_ms=0, terrain=None, *, drive=None):
        if drive is not None and delay_ms:
            raise ValueError("Use only the drive's delay")
        self.drive = None
        if delay_ms < 0 or delay_ms % 2:
            raise ValueError("Delay must be a non-negative multiple of 2 ms")
        self.model = model
        self.cfg = cfg
        self.data = mj.MjData(model)
        self.feet = [model.body(cfg.legs[l][3]).id for l in LEGS]
        self.terrain = terrain
        self.riser_callback = None
        self.surface_count = int(model.body_geomnum[0])
        self.home = np.tile(cfg.home, 4)
        self.effort = np.tile(cfg.effort, 4)
        self.data.qpos[7:] = self.home
        self.data.qpos[2] = 0.34
        self.pending = deque([self.home] * (delay_ms // 2))
        for i in range(-25, 0):
            mj.mj_forward(model, self.data)
            self.step(self.home, i)
        # All ablations start from the same settled plant. The drive starts at takeover.
        self.drive = drive

    def physics(self, target, substep, damping=KD):
        d = self.data
        if self.drive is not None:
            if substep == 0:
                self.drive.command(target)
            self.applied, torque = self.drive.tick(d.qpos[7:], d.qvel[6:], self.effort)
        else:
            self.pending.append(target)
            self.applied = self.pending.popleft()
            torque = np.clip(
                KP * (self.applied - d.qpos[7:]) - damping * d.qvel[6:], -self.effort, self.effort
            )
        d.qfrc_applied[6:] = torque
        mj.mj_step(self.model, d)

    def step(self, target, i, crouching=False, *, damping=KD):
        model, d = self.model, self.data
        if (
            not np.isfinite(target).all()
            or np.any(target < model.jnt_range[1:, 0])
            or np.any(target > model.jnt_range[1:, 1])
        ):
            raise SimulationFault(f"joint limit at {i}")
        for substep in range(SUBSTEPS):
            self.physics(target, substep, damping)
            if (
                not np.isfinite(d.qpos).all()
                or d.qpos[2]
                < (0.09 if crouching else 0.19)
                + (self.terrain.height(d.qpos[0]) if self.terrain else 0.0)
                or d.xmat[1, 8] < np.cos(0.65)
            ):
                raise SimulationFault(f"fall at {i}")
            for c in d.contact:
                if (
                    self.riser_callback is not None
                    and c.efc_address >= 0
                    and abs(c.frame[0]) > 0.55
                    and min(c.geom1, c.geom2) < self.surface_count
                ):
                    self.riser_callback(int(model.geom_bodyid[max(c.geom1, c.geom2)]))
                if (
                    min(c.geom1, c.geom2) < self.surface_count
                    and model.geom_bodyid[max(c.geom1, c.geom2)] not in self.feet
                ):
                    raise SimulationFault(f"nonfoot at {i}")

    def loads(self):
        forces = np.zeros(4)
        wrench = np.empty(6)
        for j, c in enumerate(self.data.contact):
            if min(c.geom1, c.geom2) < self.surface_count and c.efc_address >= 0:
                mj.mj_contactForce(self.model, self.data, j, wrench)
                body = self.model.geom_bodyid[max(c.geom1, c.geom2)]
                if body not in self.feet:
                    raise SimulationFault("nonfoot at load sampling")
                forces[self.feet.index(body)] += wrench[0]
        return forces


def simulate(model, cfg, n, controller, seed=None, *, low_window=None, contacts=None, drive=None):
    plant = Plant(model, cfg, drive=drive)
    d = plant.data
    if seed is not None:
        rng = np.random.default_rng(seed)
        d.qpos[7:] += rng.uniform(-0.01, 0.01, 12)
        d.qvel[:3] += rng.uniform(-0.03, 0.03, 3)
        d.qvel[3:6] += rng.uniform(-0.05, 0.05, 3)
    states, actions = [], []
    for i in range(n):
        mj.mj_forward(model, d)
        states.append((d.qpos.copy(), d.qvel.copy()))
        target = controller(i, d)
        actions.append(target)
        plant.step(target, i, low_window is not None and low_window[0] <= i < low_window[1])
        if contacts is not None:
            contacts.append(plant.loads())
    return states, np.array(actions)


def path_of(q):
    w, x, y, z = q[:, 3:7].T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return np.column_stack([q[:, :3], yaw])


def motions():
    # Stride parameters are inputs to the IK expert, not measured body speeds.
    for i, (v, turn) in enumerate(
        [
            (0.54, 0),
            (0.63, 0),
            (0.72, 0),
            (0.77, 0),
            (0.46, 0.7),
            (0.46, -0.7),
            (0.55, 1.1),
            (0.55, -1.1),
            (0.48, 1.3),
            (0.48, -1.3),
        ]
    ):
        yield "train", f"constant{i}", [(3.5, v, turn)]
    for i, sign in enumerate([1, -1]):
        for j, v in enumerate([0.54, 0.62, 0.74]):
            yield (
                "train",
                f"switch{i}_{j}",
                [
                    (1.5, v, 0),
                    (1.5, 0.49, 0.8 * sign),
                    (1.0, 0.6, 0),
                    (1.5, 0.52, -sign * 1.12),
                    (1.0, v, 0),
                ],
            )
    yield "holdout", "walk", [(4.0, 0.685, 0)]
    for name, sign in [("left", 1), ("right", -1)]:
        yield "holdout", name, [(3.0, 0.505, 0.91 * sign)]
    yield (
        "holdout",
        "route",
        [(2.5, 0.68, 0), (2.0, 0.51, 0.95), (1.5, 0.665, 0), (2.0, 0.51, -0.95), (1.5, 0.64, 0)],
    )


def generate(robot, skills=False):
    cfg = load(robot)
    model, digest = build(cfg)
    folder = (OUT.with_name("skills") if skills else OUT) / robot
    records = []
    from .skills import clips, sequence

    for split, name, segments in clips(skills):
        q, windows = sequence(model, cfg, segments)
        states, a = simulate(
            model, cfg, len(q), lambda i, d, targets=q: targets[i], low_window=windows.get("crouch")
        )
        path = folder / split / (name + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            qpos=np.stack([p for p, _ in states]),
            qvel=np.stack([v for _, v in states]),
            target=a,
            windows=json.dumps(windows),
            names=[model.joint(i).name for i in range(1, 13)],
        )
        records.append(
            {
                "split": split,
                "name": name,
                "path": str(path.relative_to(folder)),
                "segments": segments,
                "frames": len(q),
            }
        )
        print(robot, name, path_of(np.stack([s[0] for s in states]))[-1].round(3), flush=True)
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "urdf": digest,
                "stride_scale": cfg.notes.get("stride_scale", 1.0),
                "records": records,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", choices=PROFILES)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--skills", action="store_true")
    args = parser.parse_args()
    if args.robot == "l2f":
        ensure_inputs(args.fetch, "genisom.sha256", profile="genisom_l2")
    elif args.robot != "xg2":
        ensure_inputs(args.fetch)
    for robot in [args.robot] if args.robot else ROBOTS:
        generate(robot, args.skills)
