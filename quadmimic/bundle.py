"""Build a private, simulation-only CPU bundle after the M10 and Go2 M3 gates."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .catalog import ROOT, load
from .contract import HOME, SCALE, HZ, HISTORY, check_graph, manifest, sha
from .cpu import EXTRA, references, run, validate
from .gait import OUT, ROBOTS
from .pd_baseline import build
from .sources import ensure_inputs

MODULES = "agility agility_eval asset_gate catalog contract cpu demo features gait gait_eval pd_baseline prepare skills sources".split()


def golden_vectors(net, folder, info):
    """Probe the graph with reference states, separately from physical rollouts."""
    samples = []
    with np.load(folder / "walk.npz") as walk:
        from .features import flatten, goals, observation

        q, v = walk["qpos"], walk["qvel"]
        goal = goals(q, v)
        previous = np.zeros(12)
        history = []
        for i in range(81):
            frame = observation(q[i], v[i], previous)
            if not history:
                history = [frame] * HISTORY
            history = history[1:] + [frame]
            obs = flatten(np.stack(history))
            previous = net.run(None, {"history": obs[None], "goal": goal[i : i + 1]})[0][0]
            if i in (0, 80):
                target = HOME + SCALE * previous
                sample = dict(
                    reference_frame=i,
                    history=obs.tolist(),
                    goal=goal[i].tolist(),
                    raw_action=previous.tolist(),
                    policy_target_rad=target.tolist(),
                )
                if "runner_from_policy" in info:
                    order = info["runner_from_policy"]
                    sample.update(
                        runner_target_rad=target[order].tolist(),
                        runner_q_rad=q[i, 7:][order].tolist(),
                        runner_dq_rad_s=v[i, 6:][order].tolist(),
                    )
                samples.append(sample)
    return samples


def package(dst, robot, source):
    cfg = load(robot)
    model, _ = build(cfg)
    dst.mkdir(parents=True)
    actor = source / "actor.onnx"
    check_graph(actor)
    info = manifest(cfg, model, actor)
    gate = json.loads((source / "gate.json").read_text())
    if any(gate[k] != info[k] for k in ("actor_sha256", "urdf_sha256")):
        raise ValueError("Stale gate")
    copyfile(actor, dst / "actor.onnx")
    info["references"] = {}
    for key in references(robot):
        if key in EXTRA:
            report = json.loads((source / "sequences.json").read_text())
            if (
                report["actor"] != info["actor_sha256"]
                or report["urdf"] != info["urdf_sha256"]
                or not any(
                    r["skill"] == key and r["seed"] == 0 and r["passed"]
                    for r in report["sequences"]
                )
            ):
                raise ValueError(f"Unverified {key} sequence")
            path = OUT.with_name("agility") / f"{key}.npz"
        else:
            if not gate["clips"][key]["passed"]:
                raise ValueError(f"Failed gate: {key}")
            path = OUT.with_name("skills") / robot / "holdout" / f"{key}.npz"
        with np.load(path) as clip:
            data = {k: clip[k] for k in ("qpos", "qvel", "names", "windows") if k in clip}
            np.savez_compressed(dst / path.name, **data, fps=clip.get("fps", HZ))
        info["references"][key] = sha(dst / path.name)
    (dst / "contract.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    net = validate(dst, cfg, model)
    probes = golden_vectors(net, dst, info)
    (dst / "golden.json").write_text(json.dumps(probes, allow_nan=False) + "\n")
    for key in references(robot):
        row, q = run(net, model, cfg, dst, key)
        if not row["passed"]:
            raise ValueError(f"Failed replay: {key}")
        suffix = "sequence" if key in EXTRA else "replay"
        with np.load(source / f"{key}_{suffix}.npz") as replay:
            delta = np.max(np.abs(q - replay["qpos"]))
            np.testing.assert_allclose(q, replay["qpos"], atol=1e-6, rtol=0)
            print(robot, key, len(q), "max |qpos difference|", delta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs/QuadMimic-CPU.zip")
    p.add_argument(
        "--aegis", type=Path, default=OUT.with_name("world") / ROBOTS[0] / "runs/skills10"
    )
    p.add_argument("--go2", type=Path, default=OUT.with_name("skills") / ROBOTS[1])
    args = p.parse_args()
    ensure_inputs(False)
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name, source in zip(ROBOTS, [args.aegis, args.go2]):
            package(stage / "pretrained" / name, name, source)
        with ZipFile(args.out, "x", compression=ZIP_DEFLATED) as z:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(stage))
            for file in [
                "configs/tracking.json",
                "configs/demo.sha256",
                *(f"configs/robots/{r}.yaml" for r in ROBOTS),
                *(f"quadmimic/{m}.py" for m in MODULES),
            ]:
                z.write(ROOT / file, file)
            z.write(ROOT / "CPU.md", "README.md")
            z.write(ROOT / "requirements-cpu.txt", "requirements-cpu.txt")
    print(args.out, sha(args.out))


if __name__ == "__main__":
    main()
