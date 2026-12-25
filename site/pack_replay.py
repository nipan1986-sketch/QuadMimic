"""Pack measured simulation poses only; no vendor meshes, weights or hardware logs."""
import json
import sys
from pathlib import Path

import numpy as np

from quadmimic.quickstart import HZ, prepare_profile, sha, verify_run

PROFILES = ("ffr_aegis_ultra", "go2", "l2f")
# Clip ranges in the original 50 Hz recordings, end exclusive.
CLIPS = {"routine": (0, 570), "jump": (140, 355), "recover_left": (0, 245)}


def rig_and_map(model):
    # Reconstruct a front-left, front-right, rear-left, rear-right rig.
    # Each model has its own native order, even when the joint axes agree.
    ids = model.jnt_bodyid[1:].reshape(4, 3)
    offsets = model.body_pos[ids]
    order = sorted(range(4), key=lambda i: tuple(-offsets[i, 0, :2]))
    xyz = offsets[order]
    lengths = np.array([xyz[0, 0, 0], xyz[0, 0, 1], xyz[0, 1, 1], -xyz[0, 2, 2]])
    x, y, w, thigh = lengths
    for i, row in enumerate(xyz):
        side = 1 if i % 2 == 0 else -1
        np.testing.assert_allclose(row, [[x if i < 2 else -x, side*y, 0],
                                         [0, side*w, 0], [0, 0, -thigh]], atol=0.0001)
    np.testing.assert_allclose(model.jnt_pos[1:], 0)
    np.testing.assert_allclose(model.jnt_axis[1:], np.tile(np.eye(3)[[0, 1, 1]], (4, 1)))
    np.testing.assert_allclose(model.body_quat[ids].reshape(-1, 4), np.tile([1, 0, 0, 0], (12, 1)))
    feet = [i for i in range(model.nbody) if "foot" in model.body(i).name.lower()]
    if len(feet) != 4 or set(model.body_parentid[feet]) != set(ids[:, 2]):
        raise ValueError("Unknown foot hierarchy")
    shin = -model.body_pos[feet[0], 2]
    np.testing.assert_allclose(model.body_pos[feet], np.tile([0, 0, -shin], (4, 1)))
    indices = np.arange(7, 19).reshape(4, 3)[order].ravel()
    return [*lengths, shin], np.r_[0:7, indices]


def pack(folder):
    report = verify_run(folder)
    if set(report["robots"]) != set(PROFILES) or not report["agility"] or HZ != 50:
        raise ValueError("Expected the full 50 Hz agility run")
    result = {"actor": report["actor_sha256"], "hz": HZ, "profiles": []}
    for name in PROFILES:
        record = report["robots"][name]
        model, *_ = prepare_profile(name, previous=record)
        rig, indices = rig_and_map(model)
        clips = {}
        for key, (start, end) in CLIPS.items():
            path = folder / (name + ("" if key == "routine" else "_" + key) + ".npz")
            trial = record["checks"]["nominal"][key]
            expected = (record if key == "routine" else trial)["replay_sha256"]
            if not trial["passed"] or sha(path) != expected:
                raise ValueError(f"Invalid replay: {path}")
            with np.load(path) as raw:
                poses = raw["qpos"][start:end, indices]
                if int(raw["fps"]) != HZ or poses.shape != (end-start, 19):
                    raise ValueError(f"Bad frame count or rate: {path}")
            # 0.1 mm / 0.0001 rad quantization for the web visualizer only.
            clips[key] = np.rint(poses * 10000).astype(int).tolist()
        result["profiles"].append({"id": name, "rig": rig, "clips": clips})
    return result


if __name__ == "__main__":
    payload = pack(Path(sys.argv[1]))
    Path(__file__).with_name("poses.json").write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    )
