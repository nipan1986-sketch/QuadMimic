"""Genisom L2 wheels: simulation-only rolling baseline, separate from point-foot ONNX."""

import argparse
import csv
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import mujoco as mj
import numpy as np

from . import genisom
from .gait import OUT, RATE, SUBSTEPS, SimulationFault, path_of
from .terrain import TEST, TRAIN, Terrain, optimize

DIR = OUT.with_name("wheel") / "l2_ultra"
# Order for both the four leg triplets and the four wheel rates: FL, FR, RL, RR.
LEGS = genisom.LEGS
SIDE = np.array([1.0, -1.0, 1.0, -1.0])
RADIUS = 0.08
PARK_KP = 2.0
COMMANDS = {
    "stand": (0.0, 0.0),
    "walk": (0.38, 0.0),
    "fast": (0.65, 0.0),
    "reverse": (-0.32, 0.0),
    "left": (0.35, 0.65),
    "right": (0.35, -0.65),
}


WHEELED = ("l2", "l2_ultra")


class Chassis:
    def __init__(self, terrain, visuals=False, *, robot="l2_ultra"):
        if robot not in WHEELED:
            raise ValueError("Expected a wheeled L2 profile")
        self.model, self.report = genisom.build(robot, visuals=visuals, terrain=terrain)
        self.terrain = terrain
        m = self.model
        self.feet = {m.body(l + "_FOOT_LINK").id for l in LEGS}
        self.names = [f"{l}_{part}_JOINT" for l in LEGS for part in ("ABAD", "HIP", "KNEE")]
        self.names.extend(l + "_FOOT_JOINT" for l in LEGS)
        ids = [m.joint(n).id for n in self.names]
        self.pos = m.jnt_qposadr[ids[:12]]
        self.axles = m.jnt_qposadr[ids[12:]]
        self.vel = m.jnt_dofadr[ids]
        self.limits = m.jnt_range[ids[:12]]
        self.home = genisom.stance(m).qpos.copy()
        self.torque = np.array([75.0] * 12 + [11.0] * 4)
        if visuals:
            genisom.style(m)


class Rolling:
    def __init__(
        self,
        lib,
        weights=None,
        delay_ms=0,
        *,
        residual=None,
        park_kp=PARK_KP,
        gains=(110.0, 4.0, 0.85),
    ):
        if delay_ms < 0 or delay_ms % 2:
            raise ValueError("Expected a nonnegative multiple of 2 ms")
        self.lib = lib
        if np.shape(gains) != (3,) or not np.isfinite(gains).all() or min(gains) <= 0:
            raise ValueError("Expected positive leg kp, leg kd and wheel kd")
        self.leg_kp, self.leg_kd, self.wheel_kd = gains
        m = lib.model
        self.data = mj.MjData(m)
        self.data.qpos[:] = lib.home
        self.weights = np.zeros(6) if weights is None else np.asarray(weights, dtype=float)
        if self.weights.shape != (6,) or not np.isfinite(self.weights).all():
            raise ValueError("Expected six finite policy coefficients")
        self.cmd = np.zeros(2)
        self.goal = np.zeros(2)
        self.error = 0.0
        self.park = None
        if park_kp not in (PARK_KP, 6.0):
            raise ValueError("Unknown simulated parking setting")
        self.park_kp = park_kp
        self.pitch_park = False
        self.residual = residual
        self.pending = deque([np.r_[lib.home[lib.pos], np.zeros(4)]] * (delay_ms // 2))
        for _ in range(25):
            self.step()

    def command(self, name):
        self.goal[:] = COMMANDS[name]

    def action(self):
        d = self.data
        w = self.weights
        self.cmd += np.clip(self.goal - self.cmd, [-0.03, -0.06], [0.03, 0.06])
        speed, yaw = self.cmd
        gyro = d.qvel[5]
        self.error = np.clip(self.error + (yaw - gyro) / RATE, -0.4, 0.4) if self.cmd.any() else 0.0
        legs = self.lib.home[self.lib.pos].reshape(4, 3)
        legs[:, 0] += 0.08 * w[0] * d.xmat[1, 7]
        legs[:, 1] += 0.16 * w[1] * d.xmat[1, 6]
        legs[:, 2] += 0.08 * w[2] * abs(speed)
        diff = (0.40 + 0.15 * w[3]) * yaw + (0.08 + 0.05 * w[4]) * (yaw - gyro) + 0.45 * self.error
        rates = ((1 + 0.1 * w[5]) * speed - SIDE * diff) / RADIUS
        if not self.cmd.any():
            rates.fill(0)
        return np.r_[legs.ravel(), rates]

    def step(self, push=0.0):
        lib, d = self.lib, self.data
        m = lib.model
        mj.mj_forward(m, d)
        cmd = self.action()
        if self.residual is not None:
            cmd = self.residual(cmd, d, min(1.0, abs(self.cmd[0]) / 0.3))
        if (
            not np.isfinite(cmd).all()
            or np.any(cmd[:12] < lib.limits[:, 0])
            or np.any(cmd[:12] > lib.limits[:, 1])
            or np.max(abs(cmd[12:])) > 178
        ):
            raise SimulationFault("invalid target")
        d.xfrc_applied[1, 1] = push
        for _ in range(SUBSTEPS):
            self.pending.append(cmd)
            target = self.pending.popleft()
            rate = d.qvel[lib.vel]
            torque = -rate
            torque[:12] = self.leg_kp * (target[:12] - d.qpos[lib.pos]) - self.leg_kd * rate[:12]
            torque[12:] = self.wheel_kd * (target[12:] - rate[12:])
            # Capture after the delayed stop arrives. No world-frame pose feedback.
            if target[12:].any():
                self.park = None
            else:
                if self.park is None:
                    self.park = d.qpos[lib.axles].copy()
                    # Latch once, never change gain during a stop.
                    self.latched_kp = (
                        (6.0 if abs(d.xmat[1, 6]) >= np.sin(np.deg2rad(8.5)) else PARK_KP)
                        if self.pitch_park
                        else self.park_kp
                    )
                torque[12:] += self.latched_kp * (self.park - d.qpos[lib.axles])
            d.qfrc_applied[lib.vel] = np.clip(torque, -lib.torque, lib.torque)
            mj.mj_step(m, d)
            if (
                not np.isfinite(d.qpos).all()
                or d.xmat[1, 8] < np.cos(0.65)
                or d.qpos[2] < 0.22 + lib.terrain.height(d.qpos[0])
            ):
                raise SimulationFault("fall")
            for c in d.contact:
                if (
                    min(c.geom1, c.geom2) < m.body_geomnum[0]
                    and m.geom_bodyid[max(c.geom1, c.geom2)] not in lib.feet
                ):
                    raise SimulationFault("nonwheel")
        return cmd


@lru_cache(maxsize=8)
def chassis(terrain, robot="l2_ultra"):
    return Chassis(terrain, robot=robot)


def trial(task):
    name, terrain, seed, weights = task
    lib = chassis(terrain)
    rng = np.random.default_rng(seed)
    delay = int(rng.integers(0, 16)) * 2
    friction = float(rng.uniform(0.65, 1.1))
    lib.model.geom_friction[:, 0] = friction
    force = float(rng.choice([-1, 1]) * rng.uniform(12, 36))
    tick = int(rng.integers(47, 102))
    sim = Rolling(lib, weights, delay)
    sim.command(name)
    d = sim.data
    poses = [d.qpos.copy()]
    fault = ""
    peak = 0.0
    try:
        for i in range(245):
            if i == 175:
                sim.command("stand")
            sim.step(force if tick <= i < tick + 5 else 0.0)
            poses.append(d.qpos.copy())
            peak = max(peak, np.arccos(np.clip(d.xmat[1, 8], -1, 1)))
    except SimulationFault as err:
        fault = str(err)
    p = path_of(np.array(poses))
    dx, dy, _, heading = p[-1] - p[0]
    vx, yaw = COMMANDS[name]
    stop = np.linalg.norm(np.ptp(p[-20:, :2], axis=0))
    mj.mj_forward(lib.model, d)
    rear = min(d.xpos[i, 0] for i in lib.feet)
    # Score the complete command including the braking interval.
    turn_error = abs(heading - 3.5 * yaw)
    travel = abs(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum() - 3.5 * abs(vx))
    if yaw:
        motion = turn_error < 0.65 and dy * yaw > 0.18 and abs(dx) < 1.1
    elif name == "stand":
        motion = np.hypot(dx, dy) < 0.06 and turn_error < 0.15
    elif terrain.kind == "flat":
        motion = abs(dx - 3.5 * vx) < 0.2 and abs(dy) < 0.2 and turn_error < 0.2
    else:
        motion = rear > 1.02 and abs(dy) < 0.35
    passed = bool(not fault and motion and stop < 0.025)
    reward = float(0.6 * passed - 1.5 * bool(fault) - travel - turn_error - 0.45 * peak - 2 * stop)
    return {
        "name": name,
        "terrain": terrain.kind,
        "size": terrain.size,
        "seed": seed,
        "delay_ms": delay,
        "friction": friction,
        "push_n": force,
        "onset": tick,
        "dx": dx,
        "dy": dy,
        "yaw": heading,
        "tilt": peak,
        "stop": stop,
        "rear": rear,
        "fault": fault,
        "passed": passed,
        "reward": reward,
    }


def sample(rng, step, j):
    name = ("walk", "left", "right", "reverse", "fast", "fast", "fast", "fast")[j]
    kind, size = TRAIN[int(rng.integers(1, len(TRAIN)))] if name == "fast" else TRAIN[0]
    return name, Terrain(kind, size), int(rng.integers(1, 900000))


def grid(terrains):
    return [(n, Terrain(*terrains[0])) for n in COMMANDS] + [
        ("fast", Terrain(*t)) for t in terrains[1:]
    ]


def fit(pool, epochs, seed):
    policy = optimize(pool, epochs, seed, sample, trial)
    lib = chassis(Terrain("flat", 0))
    policy.update(profile="l2_ultra", sha256=lib.report["sha256"], order=lib.names)
    candidates = {0: [0.0] * 6}
    for e in (epochs // 2, epochs):
        if e:
            candidates[e] = policy["history"][e - 1]["weights"]
    cases = [(n, t, i) for n, t in grid(TRAIN) for i in range(900101, 900104)]
    stats = []
    for epoch, w in candidates.items():
        rows = list(pool.map(trial, [(*case, w) for case in cases]))
        flat = [r["passed"] for r in rows if r["terrain"] == "flat"]
        if not epoch:
            baseline = flat
        stats.append(
            {
                "epoch": epoch,
                "passed": sum(r["passed"] for r in rows),
                "mean": float(np.mean([r["reward"] for r in rows])),
                "valid": all(b or not a for a, b in zip(baseline, flat)),
            }
        )
    best = max((s for s in stats if s["valid"]), key=lambda s: (s["passed"], s["mean"]))
    policy.update(selected_epoch=best["epoch"], weights=candidates[best["epoch"]], validation=stats)
    print(stats, "selected", best["epoch"], flush=True)
    (DIR / "policy.json").write_text(json.dumps(policy, indent=2))
    return policy["weights"]


def load_weights(lib, file=None):
    p = json.load(file) if file else json.loads((DIR / "policy.json").read_text())
    if (p.get("profile"), p.get("sha256"), p.get("order")) != (
        lib.report["profile"],
        lib.report["sha256"],
        lib.names,
    ):
        raise ValueError("Wrong profile, asset or actuator order")
    return p["weights"]


def evaluate(pool, w):
    cases = [(n, t, i, v) for n, t in grid(TEST) for i in range(901001, 901007) for v in (None, w)]
    results = list(pool.map(trial, cases))
    for i, r in enumerate(results):
        r["policy"] = "selected" if i % 2 else "baseline"
    with (DIR / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for name, t in grid(TEST):
        rows = [
            r for r in results if (r["name"], r["terrain"], r["size"]) == (name, t.kind, t.size)
        ]
        print(name, t, [sum(r["passed"] for r in rows[i::2]) for i in range(2)])


def play_wheel(terrain, delay_ms, visuals, file):
    from .live import drive

    lib = Chassis(terrain or Terrain("flat", 0))
    weights = None
    if file:
        with file:
            weights = load_weights(lib, file)
    sim = Rolling(lib, weights, delay_ms)
    model = genisom.display_model("l2_ultra", lib.model, terrain) if visuals else lib.model
    keys = {
        "W": "walk",
        "F": "fast",
        "S": "reverse",
        "A": "left",
        "D": "right",
        " ": "stand",
        "R": "stand",
    }

    def advance(push):
        sim.step(push)
        return sim.data, "park" if sim.park is not None else "roll"

    drive(
        model,
        "L2 Ultra",
        delay_ms,
        keys,
        "W/F forward | S reverse | A/D arcs | Space park | J/K push | Q quit",
        sim.command,
        advance,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.workers) < 1:
        parser.error("epochs and workers must be positive")
    if args.fetch:
        genisom.ensure_inputs(True, "genisom.sha256", profile="genisom_l2_w_ultra")
    DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        weights = (
            fit(pool, args.epochs, args.seed)
            if args.train
            else load_weights(chassis(Terrain("flat", 0)))
        )
        evaluate(pool, weights)
