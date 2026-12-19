"""M3: add scheduled deep crouch, rise and front paw offer to the M2 repertoire."""

import numpy as np

from .features import HOME
from .gait import RATE, commands, motions, targets


def clips(skills):
    yield from motions()
    if not skills:
        return
    for i, factor in enumerate([0.85, 1.0, 1.18]):
        yield "train", f"fold{i}", {"depth": [2.44, 2.5, 2.56][i], "speed": factor}
        yield "train", f"paw{i}", {"reach": [0.06, 0.13, 0.19][i], "speed": factor}
    yield "holdout", "crouch", {"depth": 2.53, "speed": 1.06}
    yield "holdout", "offer", {"reach": 0.09, "speed": 0.93}
    yield (
        "holdout",
        "routine",
        {
            "depth": 2.48,
            "reach": 0.11,
            "speed": 1.10,
            "before": [(1.5, 0.65, 0), (1.0, 0.5, 0.83)],
            "after": [(1.0, 0.5, -0.83), (1.5, 0.65, 0)],
        },
    )


def sequence(model, cfg, spec):
    if not isinstance(spec, dict):
        return targets(model, cfg, commands(spec)), {}
    chunks, windows = [], {}
    cursor = 0
    pose = HOME

    def add(key, trajectory):
        nonlocal pose, cursor
        chunks.append(trajectory)
        windows[key] = (cursor, cursor + len(trajectory))
        cursor += len(trajectory)
        pose = trajectory[-1]

    def move(key, seconds, end):
        n = round(seconds * RATE * spec["speed"])
        w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))[:, None]
        add(key, pose + w * (end - pose))

    if "before" in spec:
        add("approach", targets(model, cfg, commands(spec["before"])))
        move("settle", 0.5, HOME)
    if "depth" in spec:
        k = spec["depth"]
        low = np.tile([0.0, k / 2 + 0.05, -k], 4)
        start = cursor
        move("down", 1.1, low)
        move("low", 0.72, low)
        move("rise", 1.1, HOME)
        windows["crouch"] = (start, cursor)
        move("upright", 0.6, HOME)
    if "reach" in spec:
        # Load FR, RL and RR before folding FL. Joint coordinates use native model order.
        support = np.tile([0.22, 0.69, -1.50], (4, 1))
        rr = 0.045 if cfg.name == "ffr_aegis_ultra" else 0.062
        support[:, 1:] += np.outer([0, 0.01, -0.03, rr], [1.0, -2.0])
        fold = support.copy()
        fold[0] = [0.16, 0.85, -2.3]
        paw = fold.copy()
        paw[0] = [0.12, spec["reach"], -2.09]
        order = [cfg.vendor_joint_names.index(model.joint(i).name) for i in range(1, 13)]

        def native(a):
            return a.ravel()[order]

        move("shift", 0.60, native(support))
        move("lift", 0.36, native(fold))
        move("extend", 0.34, native(paw))
        move("offer", 0.80, native(paw))
        move("retract", 0.34, native(fold))
        move("lower", 0.36, native(support))
        move("center", 0.60, HOME)
        move("ready", 0.6, HOME)
    if "after" in spec:
        add("exit", targets(model, cfg, commands(spec["after"])))
    return np.vstack(chunks), windows
