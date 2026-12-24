"""Paired 50 Hz ONNX controller / 500 Hz MuJoCo closed-loop test."""

import argparse
import csv
import json
from collections import deque
from hashlib import sha256

import mujoco as mj
import numpy as np

from .catalog import LEGS, load
from .contract import FUTURE, HISTORY, policy_names
from .features import HOME, SCALE, flatten, goals, observation
from .gait import OUT, PROFILES, RATE, ROBOTS, path_of, simulate
from .pd_baseline import build
from .skills import clips


def tracker(net, *, order=None):
    history = deque(maxlen=HISTORY)
    previous = np.zeros(12)

    def step(data, goal):
        q, v = data.qpos, data.qvel
        if order is not None:
            q, v = q[order.qpos], v[order.qvel]
        current = observation(q, v, previous)
        if not history:
            history.extend([current] * (HISTORY - 1))
        history.append(current)
        obs = flatten(np.stack(history))
        act = net.run(None, {"history": obs[None], "goal": goal[None]})[0][0]
        previous[:] = act
        target = HOME + SCALE * act
        return target if order is None else target[order.native]

    return step


def controller(net, goal, *, order=None):
    track = tracker(net, order=order)
    return lambda i, data: track(data, goal[i])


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


def skill_metrics(model, cfg, q, ref, windows, loads):
    """Check physical outcomes at prescribed times, not just joint similarity."""
    stats = {}
    passed = True
    if "low" in windows:
        low = slice(*windows["low"])
        restored = slice(windows["upright"][1] - 15, windows["upright"][1])
        stats["low_height_m"] = float(np.median(q[low, 2]))
        stats["rise_height_m"] = float(np.min(q[restored, 2]))
        stats["height_error_m"] = float(np.max(np.abs(q[:, 2] - ref[:, 2])))
        passed &= (
            np.all(q[low, 2] < 0.165)
            and stats["rise_height_m"] > 0.29
            and stats["height_error_m"] < 0.035
        )
    if "offer" in windows:
        start, stop = windows["offer"]
        data = mj.MjData(model)
        fl = model.body(cfg.legs["FL"][3]).id
        raised = []
        for pose in q[start:stop]:
            data.qpos[:] = pose
            mj.mj_kinematics(model, data)
            raised.append(data.xpos[fl, 2])
        stats["paw_height_m"] = float(np.median(raised))
        # The forces are sampled at the last physics tick of the preceding action.
        f = loads[start - 1 : stop - 1]
        valid = (np.asarray(raised) > 0.105) & (f[:, 0] < 1.0) & (f[:, 1:] > 1.0).all(axis=1)
        boundaries = np.flatnonzero(~np.r_[False, valid, False])
        stats["tripod_s"] = float((np.diff(boundaries) - 1).max() / RATE)
        ready = windows["ready"][1]
        passed &= stats["tripod_s"] >= 0.5 and np.all(loads[ready - 11 : ready - 1] > 1.0)
    if "exit" in windows:
        start = windows["exit"][0]
        stats["exit_m"] = float(np.linalg.norm(q[-1, :2] - q[start, :2]))
        passed &= stats["exit_m"] > 0.65
    return stats, bool(passed)


def compare(model, cfg, net, key, ref, windows, seed=None, *, order=None):
    """Use the same zero, frozen-reference and live-tracking tests for both actor types."""
    q, v = ref["qpos"], ref["qvel"]
    if order is not None:
        q, v = q[:, order.qpos], v[:, order.qvel]
    goal = goals(q, v)
    feet = foot_positions(model, cfg, ref["qpos"])
    record = {"reference": score(model, cfg, ref["qpos"], ref, feet)}
    frozen = np.tile(goal[0, :34], (len(goal), FUTURE))
    for label, actor in [
        ("zero", lambda i, d: HOME),
        ("frozen", controller(net, frozen, order=order)),
        ("actor", controller(net, goal, order=order)),
    ]:
        loads = [] if windows and label == "actor" else None
        states, _ = simulate(
            model, cfg, len(goal), actor, seed, low_window=windows.get("crouch"), contacts=loads
        )
        poses = np.stack([p for p, _ in states])
        record[label] = score(model, cfg, poses, ref, feet)
        if loads is not None:
            record["skills"], record["skills_passed"] = skill_metrics(
                model, cfg, poses, ref["qpos"], windows, np.asarray(loads)
            )
            record["windows"] = windows
    a, b = record["actor"], record["zero"]
    f = record["frozen"]
    passed = (
        a["xy_rmse_m"] < 0.25
        and a["max_yaw_error_deg"] < 18
        and a["joint_rmse_rad"] < min(0.1, b["joint_rmse_rad"] * 0.5)
        and a["foot_rmse_m"] < min(0.03, b["foot_rmse_m"] * 0.5, f["foot_rmse_m"] * 0.5)
        and (
            a["xy_rmse_m"] < 0.05
            if key in ("crouch", "offer")
            else a["xy_rmse_m"] < f["xy_rmse_m"] * 0.5
        )
        and record.get("skills_passed", True)
    )
    if key == "walk":
        passed &= a["dx_m"] > 1.5
    elif key in ("left", "right"):
        passed &= a["yaw_deg"] * (1 if key == "left" else -1) > 75
    record["passed"] = bool(passed)
    return record, poses, loads


def evaluate(name, seed=None, skills=False, *, candidate=None):
    import onnxruntime as ort

    references = (OUT.with_name("skills") if skills else OUT) / name
    folder = candidate if candidate is not None else references
    cfg = load(name)
    model, digest = build(cfg)
    if name in ROBOTS:
        policy_names(cfg, model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    net = ort.InferenceSession(str(folder / "actor.onnx"), opts, providers=["CPUExecutionProvider"])
    rows = {}
    for split, key, _ in clips(skills):
        if split != "holdout":
            continue
        with np.load(references / split / (key + ".npz")) as f:
            ref = {k: f[k] for k in ("qpos", "qvel", "names")}
            windows = json.loads(str(f["windows"])) if skills else {}
        required = {
            "crouch": {"low", "crouch", "upright"},
            "offer": {"offer", "ready"},
            "routine": {"low", "crouch", "upright", "offer", "ready", "exit"},
        }.get(key, set())
        if not required.issubset(windows) or bool(required) != bool(windows):
            raise ValueError(f"Unexpected skill windows for {key}")
        if any(not 0 <= a < b <= len(ref["qpos"]) for a, b in windows.values()):
            raise ValueError(f"Invalid skill timing for {key}")
        if list(ref["names"]) != [model.joint(i).name for i in range(1, 13)]:
            raise ValueError("Wrong joint order")
        record, poses, _ = compare(model, cfg, net, key, ref, windows, seed)
        if seed is None:
            replay = folder / f"{key}_replay.npz"
            np.savez(replay, qpos=poses, reference=ref["qpos"])
            record["replay_sha256"] = sha256(replay.read_bytes()).hexdigest()
        a, passed = record["actor"], record["passed"]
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--skills", action="store_true")
    parser.add_argument("--robot", choices=PROFILES)
    args = parser.parse_args()
    results = []
    for robot in [args.robot] if args.robot else ROBOTS:
        for seed in (None, 1, 2, 3):
            report = evaluate(robot, seed, args.skills)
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
                        **record.get("skills", {}),
                    )
                )
    output = OUT.with_name("skills") if args.skills else OUT
    if args.robot:
        output = output / args.robot
    with (output / "scores.csv").open("w", newline="") as file:
        fields = list(dict.fromkeys(k for row in results for k in row))
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    if not all(row["passed"] for row in results):
        raise SystemExit("Tracking gate did not pass")
