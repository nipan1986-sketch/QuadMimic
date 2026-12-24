"""Fit one CPU motion tracker from synthetic demonstrations and test it in MuJoCo."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from .catalog import JOINT_NAMES, ROOT, load
from .contract import (
    HZ,
    PROFILE,
    SUBSTEPS,
    check_graph,
    input_scales,
    mapping,
    policy_names,
    sha,
)
from .features import JointOrder, examples
from .gait import ROBOTS, SimulationFault, simulate
from .gait_eval import compare
from .pd_baseline import build
from .skills import clips, sequence
from .sources import ensure_inputs

PROFILES = (*ROBOTS, "l2f")
RIDGE = 0.2


def demonstration(model, cfg, spec):
    target, windows = sequence(model, cfg, spec)
    states, _ = simulate(
        model,
        cfg,
        len(target),
        lambda i, _: target[i],
        low_window=windows.get("crouch"),
    )
    q, v = map(np.stack, zip(*states))
    return {"qpos": q, "qvel": v}, target, windows


def training_rows(model, cfg, order):
    for split, key, spec in clips(True):
        if split != "train":
            continue
        ref, target, _ = demonstration(model, cfg, spec)
        yield (
            key,
            examples(
                {
                    "qpos": ref["qpos"][:, order.qpos],
                    "qvel": ref["qvel"][:, order.qvel],
                    "target": target[:, order.joints],
                }
            ),
        )


def fit(rows):
    """Solve regularized least squares in float64, with an unpenalized bias."""
    h, g = input_scales()
    history, goal, actions = (np.vstack(part) for part in zip(*rows))
    x = np.column_stack((history * h, goal * g)).astype(np.float64)
    y = actions.astype(np.float64)
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    x -= xm
    w = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ (y - ym))
    b = ym - xm @ w
    if not np.isfinite(w).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite actor")
    return w.astype(np.float32), b.astype(np.float32)


def export(path, weights, bias):
    """Save only the affine actor and input scales. No references or teacher targets."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    h, g = input_scales()
    params = {"decoder.scale": h, "encoders.motion.scale": g, "w": weights, "b": bias}

    def tensor(name, n):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, n])

    graph = helper.make_graph(
        [
            helper.make_node("Mul", ["history", "decoder.scale"], ["obs"]),
            helper.make_node("Mul", ["goal", "encoders.motion.scale"], ["ref"]),
            helper.make_node("Concat", ["obs", "ref"], ["inputs"], axis=1),
            helper.make_node("Gemm", ["inputs", "w", "b"], ["action"]),
        ],
        "quadmimic_cpu_ridge",
        [tensor("history", len(h)), tensor("goal", len(g))],
        [tensor("action", 12)],
        [numpy_helper.from_array(value, name) for name, value in params.items()],
    )
    actor = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    helper.set_model_props(
        actor, {"scope": "simulation-only", "joint_order": ",".join(JOINT_NAMES)}
    )
    onnx.checker.check_model(actor)
    onnx.save(actor, path)
    check_graph(path)


def load_actor(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def evaluate(model, cfg, order, net, seeds, folder):
    results = {}
    for split, key, spec in clips(True):
        if split != "holdout":
            continue
        # The tracker is conditioned on measured motion, not the expert's PD targets.
        ref, _, windows = demonstration(model, cfg, spec)
        for seed in (None, *seeds):
            run = "nominal" if seed is None else str(seed)
            try:
                row, qpos, loads = compare(
                    model, cfg, net, key, ref, windows, seed, order=order
                )
            except SimulationFault as exc:
                row = {"passed": False, "error": str(exc)}
            else:
                if seed is None and key == "routine":
                    np.savez_compressed(
                        folder / f"{cfg.name}.npz",
                        qpos=qpos,
                        loads=np.asarray(loads),
                        windows=json.dumps(windows),
                        fps=HZ,
                    )
            results.setdefault(run, {})[key] = row
            if not row["passed"]:
                print(f"FAIL {cfg.name} {run} {key}: {row}", flush=True)
    return results


def verify_run(folder):
    report = json.loads((folder / "report.json").read_text())
    if (
        report.get("actor_sha256") != sha(folder / "actor.onnx")
        or report.get("tracking_config_sha256") != sha(ROOT / "configs/tracking.json")
        or report.get("canonical_joints") != list(JOINT_NAMES)
        or report.get("hardware_deployment_authorized") is not False
        or not report.get("robots")
        or not set(report["robots"]) <= set(PROFILES)
    ):
        raise ValueError("Inconsistent quickstart actor, profiles or tracking contract")
    return report


def run(profiles, folder, *, fetch=False, seeds=(), preview=True, replay=None):
    previous = verify_run(replay) if replay is not None else None
    if previous:
        if profiles is not None:
            raise ValueError("Replay uses the profiles in the original run")
        profiles = tuple(previous["robots"])
    elif profiles is None:
        profiles = ROBOTS
    if (
        not profiles
        or not set(profiles) <= set(PROFILES)
        or len(profiles) != len(set(profiles))
    ):
        raise ValueError("Choose distinct supported point-foot profiles")
    if len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be unique non-negative integers")
    if folder.exists():
        raise FileExistsError(folder)
    start = time.perf_counter()
    robots, rows, records = {}, [], {}
    for name in profiles:
        print(f"{name}: checking assets", flush=True)
        if name == "l2f":
            ensure_inputs(fetch, "genisom.sha256", profile="genisom_l2")
        else:
            ensure_inputs(fetch, profile=name)
        cfg = load(name)
        model, digest = build(cfg)
        native = policy_names(cfg, model)
        order = JointOrder.from_indices(mapping(native, cfg.vendor_joint_names))
        robots[name] = model, cfg, order
        records[name] = {
            "urdf_sha256": digest,
            "native_joints": native,
            "policy_from_native": order.joints.tolist(),
        }
        if previous:
            source = previous["robots"][name]
            if any(source[k] != v for k, v in records[name].items()):
                raise ValueError(f"{name}: URDF or joint layout changed")
            records[name]["training_frames"] = source["training_frames"]
        else:
            print(f"{name}: generating training demonstrations", flush=True)
            counts = {}
            for key, block in training_rows(model, cfg, order):
                counts[key] = len(block[0])
                rows.append(block)
            records[name]["training_frames"] = counts

    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "actor.onnx"
    if previous:
        path.write_bytes((replay / "actor.onnx").read_bytes())
        if sha(path) != previous["actor_sha256"]:
            raise ValueError("Actor changed during replay")
    else:
        export(path, *fit(rows))
        rows.clear()
    net = load_actor(path)
    print(f"One CPU actor: {path} ({path.stat().st_size:,} bytes)", flush=True)
    passed = True
    for name, (model, cfg, order) in robots.items():
        cases = evaluate(model, cfg, order, net, seeds, folder)
        records[name]["checks"] = cases
        if (folder / f"{name}.npz").exists():
            records[name]["replay_sha256"] = sha(folder / f"{name}.npz")
        rows_passed = [
            r["passed"] for caseset in cases.values() for r in caseset.values()
        ]
        passed &= all(rows_passed)
        print(
            f"{name}: {sum(rows_passed)}/{len(rows_passed)} held-out checks passed",
            flush=True,
        )

    report = {
        "method": "affine behavior cloning",
        "ridge": previous["ridge"] if previous else RIDGE,
        "mode": "replay" if previous else "train",
        "passed": passed,
        "actor_sha256": sha(path),
        "canonical_joints": JOINT_NAMES,
        "tracking_config_sha256": sha(ROOT / "configs/tracking.json"),
        "policy_hz": HZ,
        "physics_hz": HZ * SUBSTEPS,
        "simulation_pd": PROFILE["simulation_pd"],
        "mujoco": mj.__version__,
        "hardware_deployment_authorized": False,
        "robots": records,
    }
    report_path = folder / "report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if preview and all(
        r["checks"]["nominal"]["routine"]["passed"] for r in records.values()
    ):
        from .quick_preview import render

        render(folder, robots)
        print(f"Open {folder / 'preview.gif'}", flush=True)
    print(f"{report_path}  |  {time.perf_counter() - start:.1f} seconds", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--robot", nargs="+", choices=PROFILES, help="Default: Aegis and Go2"
    )
    source.add_argument(
        "--replay", type=Path, help="Re-evaluate a local run without fitting"
    )
    p.add_argument(
        "--fetch", action="store_true", help="Fetch missing pinned public inputs"
    )
    p.add_argument(
        "--seeds", nargs="+", type=int, default=[], help="Extra perturbed resets"
    )
    p.add_argument(
        "--out", type=Path, help="New output folder; never overwrite an earlier run"
    )
    p.add_argument(
        "--no-preview", action="store_true", help="Skip the contact replay GIF"
    )
    args = p.parse_args()
    folder = args.out or Path("outputs/quickstart")
    if args.out and folder.exists():
        p.error(f"{folder} already exists; select a new --out")
    n = 1
    while folder.exists():
        n += 1
        folder = Path(f"outputs/quickstart-{n}")
    report = run(
        args.robot,
        folder,
        fetch=args.fetch,
        seeds=args.seeds,
        preview=not args.no_preview,
        replay=args.replay,
    )
    if not report["passed"]:
        raise SystemExit("One or more holdout checks failed; inspect report.json")


if __name__ == "__main__":
    main()
