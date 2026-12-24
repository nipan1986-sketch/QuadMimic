"""M6: shared residual policy task. Oracle terrain, MuJoCo only; no hardware interface."""

import mujoco as mj
import numpy as np

from . import wheel
from .catalog import LEGS
from .gait import OUT, ROBOTS, SimulationFault
from .live import Session
from .terrain import Terrain, get_lib

DIR = OUT.with_name("m6")
PROFILES = (*ROBOTS, "l2f", "l2_ultra")
BRANCHES = {"shared": PROFILES, "point": PROFILES[:-1], "wheel": PROFILES[-1:], "wheel_l2": ("l2",)}


def embedding(branch):
    # Keep the original four slots for old checkpoints. Standard L2 has its own branch.
    return (*PROFILES[:-1], "l2") if branch == "wheel_l2" else PROFILES


TRAIN = (
    ("flat", 0),
    ("slope", 5),
    ("rough", 0.025),
    ("stairs", 0.02),
    ("stairs", 0.035),
    ("stairs", 0.055),
)
STRIDE = 5  # policy decisions per 100 ms: one; interpolate over five tracker ticks
ACT = 16
OBS = 85


class Adapter:
    """Canonical FL, FR, RL, RR leg corrections plus four optional wheel rates."""

    def __init__(self, name, lib):
        self.name = name
        self.rolling = name in wheel.WHEELED
        m = lib.model
        if self.rolling:
            self.feet = [m.body(l + "_FOOT_LINK").id for l in wheel.LEGS]
            self.pos = lib.pos
            self.vel = lib.vel
        else:
            self.feet = [m.body(lib.cfg.legs[l][3]).id for l in LEGS]
            ids = [m.joint(n).id for n in lib.cfg.vendor_joint_names]
            self.pos = m.jnt_qposadr[ids]
            self.vel = m.jnt_dofadr[ids]
        self.order = np.arange(12) if self.rolling else np.argsort(self.pos)
        self.last = np.zeros(ACT)
        self.action = self.last.copy()
        self.tick = 0
        self.retract = np.zeros(4, dtype=int)
        self.impacts = 0

    def riser(self, body):
        if body in self.feet:
            i = self.feet.index(body)
            if not self.retract[i]:
                self.retract[i] = 6
                self.impacts += 1

    def set(self, act):
        if np.shape(act) != (ACT,) or not np.isfinite(act).all():
            raise ValueError("Expected a finite M6 action")
        self.last = self.action
        self.action = np.tanh(act)
        if not self.rolling:
            self.action[12:] = 0
        self.tick = 0

    def __call__(self, target, d, amount):
        self.tick += 1
        a = self.last + (self.action - self.last) * min(1.0, self.tick / STRIDE)
        # Coupling knee flexion with hip rotation shortens a leg without a large sweep.
        delta = a[:12].reshape(4, 3) * [0.055, 0.12, -0.26]
        delta[:, 1] -= 0.5 * delta[:, 2]
        if self.retract.any():
            # Six 50 Hz ticks. Shorten the contacting leg before extending again.
            pulse = np.array([0.0, 0.0, 0.25, 0.6, 1.0, 0.85, 0.45])[self.retract]
            delta[:, 1] += 0.22 * pulse
            delta[:, 2] -= 0.40 * pulse
            np.maximum(0, self.retract - 1, out=self.retract)
        out = target.copy()
        out[:12] += amount * delta.ravel()[self.order]
        if self.rolling:
            out[12:] += amount * 2.0 * a[12:]
        return out


class Episode:
    def __init__(
        self, robot, kind, size, seed, *, tracker=None, park_kp=wheel.PARK_KP, reflex=False
    ):
        terrain = Terrain(kind, size)
        rolling = robot in wheel.WHEELED
        lib = wheel.chassis(terrain, robot) if rolling else get_lib(robot, kind, size, tracker)
        self.model = lib.model
        self.terrain = terrain
        self.adapter = Adapter(robot, lib)
        rng = np.random.default_rng(seed)
        self.delay = int(rng.integers(0, 16)) * 2
        self.friction = float(rng.uniform(0.65, 1.1))
        self.model.geom_friction[:, 0] = self.friction
        self.push = float(rng.choice([-1, 1]) * rng.uniform(12, 36))
        self.onset = int(rng.integers(47, 102))
        if rolling:
            self.sim = wheel.Rolling(
                lib, delay_ms=self.delay, residual=self.adapter, park_kp=park_kp
            )
            self.data = self.sim.data
            self.request = self.sim.command
        else:
            self.sim = Session(lib, self.delay, residual=self.adapter)
            if reflex:
                self.sim.plant.riser_callback = self.adapter.riser
            self.data = self.sim.plant.data
            self.request = self.sim.plan.command
        self.request("fast")
        self.tick = 0
        self.foot_min = 0.0
        self.peak = 0.0
        self.tail = []
        self.reason = ""
        self.passed = False
        slots = embedding("wheel_l2" if robot == "l2" else "shared")
        self.code = np.eye(len(slots))[slots.index(robot)]
        mj.mj_forward(self.model, self.data)

    def obs(self):
        a, d = self.adapter, self.data
        phase = 2 * np.pi * self.tick / 25
        ground = self.terrain.height
        feet = d.xpos[a.feet]
        # Terrain samples include the next riser; no camera or estimator is simulated.
        h = ground(d.qpos[0])
        scan = [(ground(x + off) - h) * 10 for x in feet[:, 0] for off in (0.0, 0.07, 0.16, 0.30)]
        contacts = {
            self.model.geom_bodyid[max(c.geom1, c.geom2)]
            for c in d.contact
            if min(c.geom1, c.geom2) < self.model.body_geomnum[0]
        }
        rates = d.qvel[a.vel]
        return np.concatenate(
            (
                self.code,
                [self.tick < 175, np.sin(phase), np.cos(phase), (d.qpos[2] - h - 0.34) * 5],
                d.xmat[1, 6:9],
                d.qvel[:3],
                d.qvel[3:6] * 0.25,
                d.qpos[a.pos] - np.tile([0, 0.7, -1.4], 4),
                rates[:12] * 0.1,
                rates[12:] * 0.1 if a.rolling else np.zeros(4),
                (feet[:, 2] - h) * 5,
                [i in contacts for i in a.feet],
                scan,
                a.action,
            )
        ).astype(np.float32)

    def step(self, action, *, record=None):
        self.adapter.set(action)
        d = self.data
        x = d.qpos[0]
        before = self.foot_min
        try:
            for _ in range(STRIDE):
                if self.tick == 175:
                    self.request("stand")
                self.sim.step(self.push if self.onset <= self.tick < self.onset + 5 else 0.0)
                self.peak = max(self.peak, np.arccos(np.clip(d.xmat[1, 8], -1, 1)))
                if self.tick >= 225:
                    self.tail.append(d.qpos[:2].copy())
                self.tick += 1
                if record is not None:
                    record.append(d.qpos.copy())
        except SimulationFault as e:
            self.reason = str(e)
            return -6.0, True
        mj.mj_forward(self.model, d)
        self.foot_min = float(min(d.xpos[self.adapter.feet, 0]))
        progress = np.clip((d.qpos[0] - x) * 10, -0.5, 0.8)
        reward = (
            progress + 1.5 * np.clip(self.foot_min - before, -0.1, 0.1)
            if self.tick <= 175
            else -0.5 * np.linalg.norm(d.qvel[:2])
        )
        reward -= (
            0.25 * abs(d.qpos[1])
            + 0.6 * (1 - d.xmat[1, 8])
            + 0.04 * np.mean(self.adapter.action**2)
        )
        reward -= 0.05 * np.mean((self.adapter.last - self.adapter.action) ** 2)
        if self.tick == 245:
            if self.foot_min <= 1.02:
                self.reason = "short"
            elif abs(d.qpos[1]) >= 0.35:
                self.reason = "drift"
            elif np.linalg.norm(np.ptp(self.tail, axis=0)) >= 0.025:
                self.reason = "stop"
            self.passed = not self.reason
            return float(reward + (3 if self.passed else -1)), True
        return float(reward), False
