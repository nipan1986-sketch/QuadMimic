"""Paired 50 Hz ONNX controller / 500 Hz MuJoCo closed-loop test."""

import csv
import json
from hashlib import sha256

import mujoco as mj
import numpy as np
import onnxruntime as ort

from .catalog import LEGS, load
from .features import HOME, SCALE, flatten, goals, observation
from .gait import OUT, ROBOTS, motions, path_of, simulate
from .pd_baseline import build


def controller(net, goal):
    history = []
    previous = np.zeros(12)

    def step(i, data):
        history.append(observation(data.qpos, data.qvel, previous))
        idx = np.maximum(0, np.arange(i - 9, i + 1))
        obs = flatten(np.stack([history[j] for j in idx]))
        act = net.run(None, {"history": obs[None], "goal": goal[i : i + 1]})[0][0]
        previous[:] = act
        return HOME + SCALE * act

    return step


def foot_positions(model, cfg, poses):
    data = mj.MjData(model)
    feet = [model.body(cfg.legs[l][3]).id for l in LEGS]
    result = []
    for q in poses:
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        result.append((data.xpos[feet] - data.qpos[:3]) @ data.xmat[1].reshape(3, 3))
    return np.stack(result)


def score(model, cfg, q, ref, feet):
    path = path_of(q)
    expected = path_of(ref["qpos"])
    xy = path[:, :2] - expected[:, :2]
    foot = foot_positions(model, cfg, q)
    return {
        "dx_m": float(path[-1, 0] - path[0, 0]),
        "yaw_deg": float(np.rad2deg(path[-1, 3] - path[0, 3])),
        "xy_rmse_m": float(np.sqrt(np.mean(np.sum(xy**2, axis=1)))),
        "max_yaw_error_deg": float(np.rad2deg(np.abs(path[:, 3] - expected[:, 3]).max())),
        "joint_rmse_rad": float(np.sqrt(np.mean((q[:, 7:] - ref["qpos"][:, 7:]) ** 2))),
        "foot_rmse_m": float(np.sqrt(np.mean(np.sum((foot - feet) ** 2, axis=-1)))),
    }


def evaluate(name, seed=None):
    folder = OUT / name
    cfg = load(name)
    model, digest = build(cfg)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    net = ort.InferenceSession(str(folder / "actor.onnx"), opts, providers=["CPUExecutionProvider"])
    rows = {}
    for split, key, _ in motions():
        if split != "holdout":
            continue
        with np.load(folder / split / (key + ".npz")) as f:
            ref = {k: f[k] for k in ("qpos", "qvel", "names")}
        if list(ref["names"]) != [model.joint(i).name for i in range(1, 13)]:
            raise ValueError("Wrong joint order")
        goal = goals(ref["qpos"], ref["qvel"])
        feet = foot_positions(model, cfg, ref["qpos"])
        record = {"reference": score(model, cfg, ref["qpos"], ref, feet)}
        frozen = np.tile(goal[0, :34], (len(goal), 10))
        for label, actor in [
            ("zero", lambda i, d: HOME),
            ("frozen", controller(net, frozen)),
            ("actor", controller(net, goal)),
        ]:
            states, _ = simulate(model, cfg, len(goal), actor, seed)
            poses = np.stack([p for p, _ in states])
            record[label] = score(model, cfg, poses, ref, feet)
            if label == "actor" and seed is None:
                np.savez(folder / f"{key}_replay.npz", qpos=poses, reference=ref["qpos"])
                record["replay_sha256"] = sha256(
                    (folder / f"{key}_replay.npz").read_bytes()
                ).hexdigest()
        a, b = record["actor"], record["zero"]
        f = record["frozen"]
        passed = (
            a["xy_rmse_m"] < 0.25
            and a["max_yaw_error_deg"] < 18
            and a["joint_rmse_rad"] < min(0.1, b["joint_rmse_rad"] * 0.5)
            and a["foot_rmse_m"] < min(0.03, b["foot_rmse_m"] * 0.5, f["foot_rmse_m"] * 0.5)
            and a["xy_rmse_m"] < f["xy_rmse_m"] * 0.5
        )
        if key == "walk":
            passed &= a["dx_m"] > 1.5
        elif key in ("left", "right"):
            passed &= a["yaw_deg"] * (1 if key == "left" else -1) > 75
        record["passed"] = bool(passed)
        rows[key] = record
        print(name, key, passed, {k: round(v, 4) for k, v in a.items()}, flush=True)
    report = {
        "urdf_sha256": digest,
        "actor_sha256": sha256((folder / "actor.onnx").read_bytes()).hexdigest(),
        "clips": rows,
    }
    report["seed"] = seed
    path = folder / ("gate.json" if seed is None else f"gate_{seed}.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    results = []
    for robot in ROBOTS:
        for seed in (None, 1, 2, 3):
            report = evaluate(robot, seed)
            for clip, record in report["clips"].items():
                results.append(
                    dict(
                        robot=robot,
                        reset=seed or "nominal",
                        clip=clip,
                        passed=record["passed"],
                        **record["actor"],
                        zero_xy_rmse_m=record["zero"]["xy_rmse_m"],
                        frozen_xy_rmse_m=record["frozen"]["xy_rmse_m"],
                    )
                )
    with (OUT / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    if not all(row["passed"] for row in results):
        raise SystemExit("Tracking gate did not pass")
