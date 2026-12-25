"""Fixed-base, offline actuator identification. No hardware interfaces."""
from dataclasses import asdict, dataclass

import mujoco as mj
import numpy as np

from .contract import HZ, SUBSTEPS

DT = 1 / (HZ * SUBSTEPS)


@dataclass(frozen=True)
class Parameters:
    """Effective model, ordered by abduction, hip, knee. Not measured constants."""

    friction_nm: tuple = (0.2,) * 3
    damping_nms: tuple = (0.0,) * 3
    armature_kgm2: tuple = (0.0,) * 3
    delay_ticks: int = 0

    def __post_init__(self):
        a = np.asarray([self.friction_nm, self.damping_nms, self.armature_kgm2])
        if a.shape != (3, 3) or not np.isfinite(a).all() or a.min() < 0:
            raise ValueError("Expected three finite nonnegative values per parameter")
        if not isinstance(self.delay_ticks, int) or not 0 <= self.delay_ticks <= 15:
            raise ValueError("Expected 0-15 whole extra command ticks")


# Search box, not specifications or recommended hardware settings.
MAXIMA = np.repeat([0.6, 0.8, 0.012], 3)


def decode(unit):
    f, b, j = (unit[:9] * MAXIMA).reshape(3, 3).tolist()
    return Parameters(tuple(f), tuple(b), tuple(j), int(round(15 * unit[9])))


@dataclass
class Trial:
    """State i precedes command i. T commands require T+1 measured states."""

    target: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    joints: tuple = tuple(range(12))

    def __post_init__(self):
        n = len(self.target)
        if (not n or self.target.shape != (n, 12) or self.q.shape != (n+1, 12)
                or self.dq.shape != self.q.shape
                or not all(np.isfinite(x).all() for x in (self.target, self.q, self.dq))):
            raise ValueError("Expected finite 12-axis transitions")
        if (not self.joints or len(set(self.joints)) != len(self.joints)
                or not all(isinstance(j, (int, np.integer)) and 0 <= j < 12 for j in self.joints)):
            raise ValueError("Invalid scoring joints")


def filtered(target, alpha):
    """Steady prehistory at the first command; a fixed LPF commutes with a FIFO."""
    if not 0 < alpha <= 1:
        raise ValueError("Invalid smoothing factor")
    y = np.empty_like(target, dtype=float)
    y[0] = target[0]
    for k in range(1, len(y)):
        y[k] = alpha * target[k] + (1-alpha) * y[k-1]
    return np.vstack([np.repeat(y[:1], 15, axis=0), y])


class Rig:
    """Fixed base, four 3-DoF legs in caller-specified order, no ground."""

    def __init__(self, model, names, *, kp=80., kd=3., alpha=.22, effort=28.):
        if (model.nq != 12 or model.nv != 12 or model.njnt != 12 or len(names) != 12
                or np.any(model.jnt_type != mj.mjtJoint.mjJNT_HINGE)
                or len(set(names)) != 12 or abs(model.opt.timestep-DT) > 1e-10):
            raise ValueError("Need twelve unique fixed-base joints and a 2 ms step")
        if (not np.isfinite([kp, kd, alpha, effort]).all() or kp <= 0 or kd < 0
                or not 0 < alpha <= 1 or effort <= 0):
            raise ValueError("Invalid drive configuration")
        self.indices = np.array([model.joint(n).id for n in names])
        self.names = list(names)
        self.model = model
        self.kp, self.kd, self.alpha, self.effort = kp, kd, alpha, effort

    def simulate(self, params, commands, q0, dq0):
        # The dedicated model never feeds back into a policy or a hardware runner.
        m, idx = self.model, self.indices
        if (commands.ndim != 2 or commands.shape[1] != 12 or len(commands) <= 15
                or np.shape(q0) != (12,) or np.shape(dq0) != (12,)
                or not all(np.isfinite(v).all() for v in (commands, q0, dq0))):
            raise ValueError("Expected padded commands and finite initial states")
        m.dof_frictionloss[idx] = np.tile(params.friction_nm, 4)
        m.dof_damping[idx] = np.tile(params.damping_nms, 4)
        m.dof_armature[idx] = np.tile(params.armature_kgm2, 4)
        d = mj.MjData(m)
        # Refresh inverse weights used by friction constraints after changing inertia.
        mj.mj_setConst(m, d)
        d.qpos[idx], d.qvel[idx] = q0, dq0
        mj.mj_forward(m, d)
        start = 15 - params.delay_ticks
        cmd = commands[start:start+len(commands)-15, np.argsort(idx)]
        states = np.empty((len(cmd)+1, 2, 12))
        q, v, force = d.qpos, d.qvel, d.qfrc_applied
        states[0, 0], states[0, 1] = q, v
        for i, target in enumerate(cmd, 1):
            force[:] = np.clip(self.kp*(target-q) - self.kd*v, -self.effort, self.effort)
            mj.mj_step(m, d)
            if d.ncon:
                raise ValueError("Unexpected contact in a suspended replay")
            states[i, 0], states[i, 1] = q, v
        if d.time < (len(cmd)-.5)*DT or not np.isfinite(states).all() or any(d.warning.number):
            raise ValueError("Invalid replay or solver reset")
        return states[:, 0, :][:, idx], states[:, 1, :][:, idx]


class Replay:
    def __init__(self, rig, trials):
        self.rig = rig
        self.trials = [(t, filtered(t.target, rig.alpha)) for t in trials]
        if not self.trials:
            raise ValueError("No trials")

    def predictions(self, params):
        for trial, cmds in self.trials:
            q, dq = self.rig.simulate(params, cmds, trial.q[0], trial.dq[0])
            yield trial, q, dq

    def score(self, params):
        """Equal weight per transition on the selected axes, never count reset state."""
        q2 = v2 = n = 0
        for t, q, dq in self.predictions(params):
            a = (q[1:] - t.q[1:])[:, t.joints]
            b = (dq[1:] - t.dq[1:])[:, t.joints]
            q2 += float(np.sum(a*a))
            v2 += float(np.sum(b*b))
            n += a.size
        return dict(q_rmse_rad=(q2/n)**.5, dq_rmse_rad_s=(v2/n)**.5, joint_samples=n)


def fit(training, generations, seed):
    """Only angle residuals from the training set enter the optimizer."""
    from cmaes import CMA

    if generations < 1:
        raise ValueError("Need at least one generation")
    mean = np.r_[np.full(3, .35), np.full(3, .23), np.full(3, .35), .2]
    optimizer = CMA(mean=mean, sigma=.20, bounds=np.tile([0., 1.], (10, 1)), seed=seed)
    best = Parameters()
    loss = training.score(best)["q_rmse_rad"]
    history = [loss]
    for _ in range(generations):
        population = []
        for _ in range(optimizer.population_size):
            x = optimizer.ask()
            params = decode(x)
            value = training.score(params)["q_rmse_rad"]
            population.append((x, value))
            if value < loss:
                best, loss = params, value
        optimizer.tell(population)
        history.append(loss)
    return best, dict(seed=seed, population=optimizer.population_size,
                      generations=generations, best_train_rmse_rad=history,
                      parameters=asdict(best))
