"""Run the release motions in closed-loop CPU MuJoCo without training dependencies."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from .agility_eval import trial
from .catalog import ROOT, load
from .contract import HOME, SCALE, FUTURE, HISTORY, HZ, manifest, sha
from .features import goals
from .gait import ROBOTS, simulate
from .gait_eval import controller, skill_metrics
from .pd_baseline import build
from .sources import ensure_inputs

EXTRA = ("jump", "recover_left")


def references(robot):
    return ("walk", "offer", "routine") + (EXTRA if robot == ROBOTS[0] else ())


def validate(folder, cfg, model):
    expected = manifest(cfg, model, folder / "actor.onnx")
    expected["references"] = {k: sha(folder / f"{k}.npz") for k in references(cfg.name)}
    if json.loads((folder / "contract.json").read_text()) != expected:
        raise ValueError("Inconsistent profile, actor, URDF or references")
    for key in expected["references"]:
        with np.load(folder / f"{key}.npz") as f:
            if list(f["names"]) != expected["policy_joints"] or int(f["fps"]) != HZ:
                raise ValueError(f"Reference order/rate mismatch: {key}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    net = ort.InferenceSession(str(folder / "actor.onnx"), opts, providers=["CPUExecutionProvider"])
    signature = [(i.name, i.type, i.shape) for i in net.get_inputs() + net.get_outputs()]
    if signature != [
        ("history", "tensor(float)", [1, 42 * HISTORY]),
        ("goal", "tensor(float)", [1, 34 * FUTURE]),
        ("action", "tensor(float)", [1, 12]),
    ]:
        raise ValueError("Unexpected ONNX signature")
    return net


def verify_probes(net, folder):
    contract = json.loads((folder / "contract.json").read_text())
    probes = json.loads((folder / "golden.json").read_text())
    if [p["reference_frame"] for p in probes] != [0, 80]:
        raise ValueError("Expected two reference probes")
    for probe in probes:
        inputs = {k: np.asarray(probe[k], dtype=np.float32)[None] for k in ("history", "goal")}
        raw = net.run(None, inputs)[0][0]
        np.testing.assert_allclose(raw, probe["raw_action"], rtol=1e-5, atol=1e-5)
        target = HOME + SCALE * raw
        np.testing.assert_allclose(target, probe["policy_target_rad"], rtol=1e-5, atol=1e-5)
        if "runner_from_policy" in contract:
            order = contract["policy_from_runner"]
            obs = inputs["history"][0]
            for k, offset, home in (
                ("runner_q_rad", 0, HOME),
                ("runner_dq_rad_s", 12 * HISTORY, 0),
            ):
                end = offset + 12 * HISTORY
                np.testing.assert_allclose(
                    np.asarray(probe[k])[order] - home, obs[end - 12 : end], atol=1e-6
                )
            np.testing.assert_allclose(
                target[contract["runner_from_policy"]],
                probe["runner_target_rad"],
                rtol=1e-5,
                atol=1e-5,
            )


def run(net, model, cfg, folder, key, *, drive=None, seed=0):
    if key in EXTRA:
        return trial(net, model, cfg, key, seed, references=folder, drive=drive)
    with np.load(folder / f"{key}.npz") as clip:
        ref = clip["qpos"]
        windows = json.loads(str(clip["windows"]))
        goal = goals(ref, clip["qvel"])
    contacts = []
    states, _ = simulate(
        model,
        cfg,
        len(goal),
        controller(net, goal),
        seed=seed or None,
        drive=drive,
        low_window=windows.get("crouch"),
        contacts=contacts,
    )
    q = np.stack([p for p, _ in states])
    metrics, ok = skill_metrics(model, cfg, q, ref, windows, np.asarray(contacts))
    if key == "walk":
        metrics["dx_m"] = float(q[-1, 0] - q[0, 0])
        ok = metrics["dx_m"] > 1.5
    elif "offer" not in windows or (key == "routine" and "exit" not in windows):
        raise ValueError("Missing skill windows")
    return dict(skill=key, passed=ok, **metrics), q


def watch(model, frames):
    from mujoco.viewer import launch_passive

    d = mj.MjData(model)
    with launch_passive(model, d) as viewer:
        viewer.cam.distance = 1.8
        viewer.cam.elevation = -20
        start = time.monotonic()
        for i, q in enumerate(frames):
            if not viewer.is_running():
                break
            with viewer.lock():
                d.qpos[:] = q
                mj.mj_forward(model, d)
                viewer.cam.lookat[:] = [*q[:2], 0.23]
            viewer.sync()
            time.sleep(max(0, start + (i + 1) / HZ - time.monotonic()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=ROOT / "pretrained")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--viewer", action="store_true", help="Replay simulated states after inference")
    p.add_argument("--robot", choices=(*ROBOTS, "both"), default="both")
    p.add_argument("--skill", choices=("all", *references(ROBOTS[0])), default="all")
    args = p.parse_args()
    if args.skill in EXTRA and args.robot != ROBOTS[0]:
        p.error("Jump and side recovery require --robot ffr_aegis_ultra")
    passed = True
    for robot in ROBOTS if args.robot == "both" else (args.robot,):
        folder = args.models / robot
        if not (folder / "contract.json").exists():
            p.error(f"No CPU bundle in {folder}. Run from the extracted bundle root.")
        ensure_inputs(args.fetch, profile=robot)
        cfg = load(robot)
        model, _ = build(cfg)
        net = validate(folder, cfg, model)
        verify_probes(net, folder)
        for key in references(robot) if args.skill == "all" else (args.skill,):
            row, q = run(net, model, cfg, folder, key)
            print(json.dumps(dict(robot=robot, frames=len(q), **row), allow_nan=False), flush=True)
            passed &= row["passed"]
            if args.viewer:
                watch(model, q)
    if not passed:
        raise SystemExit("One or more nominal skill checks failed")


if __name__ == "__main__":
    main()
