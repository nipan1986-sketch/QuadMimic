"""SuperMimic motion interface for native-order, floating-base MuJoCo trajectories."""

import numpy as np

from .contract import FUTURE, HISTORY, HOME, SCALE


def gravity(q):
    w, x, y, z = q[..., 3:7].T
    return np.stack([2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1], axis=-1)


def goals(q, v):
    w, x, y, z = q[:, 3:7].T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(yaw), np.sin(yaw)
    vx, vy, vz = v[:, :3].T
    frame = np.column_stack(
        [
            q[:, 7:] - HOME,
            v[:, 6:],
            gravity(q),
            v[:, 3:6],
            c * vx + s * vy,
            c * vy - s * vx,
            vz,
            q[:, 2],
        ]
    )
    indices = np.minimum(np.arange(len(q))[:, None] + np.arange(FUTURE), len(q) - 1)
    return frame[indices].reshape(len(q), 34 * FUTURE).astype(np.float32)


def observation(q, v, previous):
    return np.concatenate(
        [q[..., 7:] - HOME, v[..., 6:], v[..., 3:6], gravity(q), previous], axis=-1
    )


def flatten(history):
    # mjlab concatenates the ten frames of each term before the next term.
    return np.concatenate(
        [
            part.reshape(*part.shape[:-2], -1)
            for part in np.split(history, [12, 24, 27, 30], axis=-1)
        ],
        axis=-1,
    ).astype(np.float32)


def examples(clip):
    q, v = clip["qpos"], clip["qvel"]
    actions = (clip["target"] - HOME) / SCALE
    previous = np.vstack([np.zeros(12), actions[:-1]])
    frame = observation(q, v, previous)
    indices = np.maximum(np.arange(len(q))[:, None] + np.arange(1 - HISTORY, 1), 0)
    return flatten(frame[indices]), goals(q, v), actions.astype(np.float32)
