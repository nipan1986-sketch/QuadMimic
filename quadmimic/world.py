"""Train a multi-skill tracker through the upstream SuperMimic world model."""

import argparse
import json
from copy import deepcopy
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from .catalog import ROOT, load
from .contract import FUTURE, HISTORY, PROFILE
from .features import HOME, SCALE, examples
from .pd_baseline import build
from .prepare import export_model, pack
from .skills import clips
from .tracker import make_spec, validate_inputs

WORLD = ROOT / "outputs/world"
SKILLS = ROOT / "outputs/skills"
PROFILES = ("ffr_aegis_ultra", "go2", "l2f")
aegis = partial(make_spec, PROFILES[0], data=WORLD)
go2 = partial(make_spec, PROFILES[1], data=WORLD)
l2f = partial(make_spec, PROFILES[2], data=WORLD)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(robot):
    cfg = load(robot)
    sim, urdf = build(cfg)
    src = SKILLS / robot
    if json.loads((src / "manifest.json").read_text())["urdf"] != urdf:
        raise ValueError("M3 reference asset differs")
    if not np.array_equal(np.tile(cfg.home, 4), HOME) or cfg.action_scale != SCALE:
        raise ValueError("M3 action contract differs")
    folder = WORLD / robot
    if (folder / "manifest.json").exists() or (folder / "runs").exists():
        raise FileExistsError(f"Already prepared: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    model = export_model(cfg, folder / "model.xml")
    joints = [model.joint(j).name for j in range(1, model.njnt)]
    records = []
    for split, key, _ in clips(True):
        rel = f"{split}/{key}.npz"
        path = folder / rel
        path.parent.mkdir(exist_ok=True)
        with np.load(src / rel, allow_pickle=False) as data:
            q, v = data["qpos"], data["qvel"]
            if list(data["names"]) != joints or len(q) != len(v) or len(q) < 40:
                raise ValueError(f"Invalid M3 clip: {rel}")
            if key == "constant0":
                height = float(q[0, 2])
            np.savez(path, **pack(model, sim, zip(q, v)))
        records.append(
            {"path": rel, "sha256": digest(path), "source": digest(src / rel), "frames": len(q)}
        )
    meta = {
        "urdf_sha256": urdf,
        "initial_height": height,
        "records": records,
        "model_sha256": digest(folder / "model.xml"),
        "actor_sha256": digest(src / "actor.onnx"),
    }
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2))
    validate_inputs(folder, robot)
    print(robot, model.body_mass.sum(), len(records), "clips", flush=True)


def verify(robot, *, evaluation=False):
    folder = WORLD / robot
    meta = validate_inputs(folder, robot)
    src = SKILLS / robot
    if meta["model_sha256"] != digest(folder / "model.xml") or meta["actor_sha256"] != digest(
        src / "actor.onnx"
    ):
        raise ValueError("Model or baseline changed")
    if meta["urdf_sha256"] != digest(load(robot).urdf):
        raise ValueError("Robot asset changed")
    expected = {f"{s}/{k}.npz" for s, k, _ in clips(True)}
    if {r["path"] for r in meta["records"]} != expected:
        raise ValueError("Unexpected multi-skill split")
    for r in meta["records"]:
        if (evaluation or r["path"].startswith("train/")) and r["source"] != digest(
            src / r["path"]
        ):
            raise ValueError("M3 source changed")


def parity(path, policy, samples):
    import onnxruntime as ort
    import torch

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    net = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    obs, goals = samples
    with torch.no_grad():
        expected = torch.cat([policy(o[None], g[None]) for o, g in zip(obs, goals)]).cpu().numpy()
    result = np.vstack(
        [
            net.run(None, {"history": o[None], "goal": g[None]})[0]
            for o, g in zip(obs.cpu().numpy(), goals.cpu().numpy())
        ]
    )
    err = float(np.max(abs(result - expected)))
    if not err < 1e-4:
        raise ValueError(f"Actor does not match {path.name}: {err}")
    return err


def train(args, run):
    import torch
    from supermimic import robots
    from supermimic.config import TrainConfig
    from supermimic.policy.nets import PolicyCfg
    from supermimic.training.loop import Trainer

    verify(args.robot)
    if args.compare:
        run = run / (("stress_vs_" if args.stress else "probe_vs_") + args.compare)
    src = SKILLS / args.robot
    folder = WORLD / args.robot
    robots.ROBOTS.update(
        {r: f"quadmimic.world:{fn}" for r, fn in zip(PROFILES, ("aegis", "go2", "l2f"))}
    )
    robots.ROBOT_NAMES = tuple(robots.ROBOTS)
    warm = args.warm or src / "warm.pt"
    extra = {}
    if args.agility_run:
        from .agility import SKILLS as extras

        agility = WORLD.parent / "agility"
        warm = agility / "runs" / args.agility_run / "warm.pt"
        extra = {name: agility / "references" / f"{name}.npz" for name in extras}
    state = torch.load(warm, map_location="cpu", weights_only=True)
    if state["config"]["robot"] != args.robot:
        raise ValueError("Wrong warm-start robot")
    cfg = TrainConfig(robot=args.robot, run_name=run.name, log_root=run.parent, seed=args.seed)
    cfg.data.npz_dir = folder / "train"
    cfg.policy = PolicyCfg(**state["config"]["policy"])
    if (
        list(cfg.policy.obs_term_scale) != PROFILE["history_divisors"]
        or list(cfg.policy.goal_term_scale) != PROFILE["goal_divisors"]
        or cfg.policy.history != HISTORY
        or cfg.policy.goal_dim != FUTURE * 34
    ):
        raise ValueError("Warm start violates the tracking profile")
    cfg.env.num_envs = args.envs
    cfg.wm_trainer.batch_size = args.envs // 2
    cfg.policy_trainer.batch_size = args.envs
    cfg.policy_trainer.lr = args.actor_lr
    if args.eager:
        cfg.policy_trainer.compile = cfg.wm_trainer.compile = None
    cfg.schedule.total_iterations = args.iterations
    cfg.schedule.log_interval = 25
    cfg.schedule.checkpoint_interval = args.iterations
    batches = []
    for split, key, _ in clips(True):
        if split != "train":
            continue
        path = src / "train" / f"{key}.npz"
        with np.load(path, allow_pickle=False) as clip:
            batches.append([x[:: max(1, len(x) // 4)][:4] for x in examples(clip)[:2]])
    for name in extra:
        with np.load(agility / f"{name}.npz", allow_pickle=False) as clip:
            batches.append([x[:4] for x in examples(clip)[:2]])
    samples = tuple(torch.from_numpy(np.vstack(x)) for x in zip(*batches))
    run.mkdir(parents=True, exist_ok=False)
    if extra:
        from shutil import copyfile

        combined = run / "training_clips"
        combined.mkdir()
        for source in [*cfg.data.npz_dir.glob("*.npz"), *extra.values()]:
            copyfile(source, combined / source.name)
        cfg.data.npz_dir = combined
    trainer = Trainer(cfg)
    trainer.policy.load_state_dict(state["policy"], strict=True)
    # Environment setup may change global matmul precision after Trainer sets it.
    torch.set_float32_matmul_precision("highest")
    cpu = deepcopy(trainer.policy).cpu().eval()
    with torch.no_grad():
        cuda_diff = float(
            (cpu(*samples) - trainer.policy(*(x.cuda() for x in samples)).cpu()).abs().max()
        )
    print("GPU batch vs CPU batch", cuda_diff, flush=True)
    if not cuda_diff < 1e-4:
        raise ValueError("GPU batch parity failed")
    audit = {
        "gpu_batch_error": cuda_diff,
        "robot": args.robot,
        "warm_sha256": digest(warm),
        "manifest": digest(folder / "manifest.json"),
        "agility": {name: digest(path) for name, path in extra.items()},
        "initial_error": parity((warm.parent if extra else src) / "actor.onnx", cpu, samples),
        "horizon": cfg.policy_trainer.horizon,
        "window": cfg.wm_trainer.window,
    }
    if args.compare:
        from .prediction import probe

        return probe(trainer, run, args.compare, audit, args.stress)
    start = perf_counter()
    if args.term_prior:
        from .prediction import initialize_head

        initialize_head(trainer.wm.term_head)
    if args.failure_replay:
        from .prediction import with_failure_replay

        trainer.act = with_failure_replay(trainer.act, args.seed)
    audit.update(
        failure_replay=args.failure_replay,
        term_prior=args.term_prior,
        seed=args.seed,
        envs=args.envs,
        iterations=args.iterations,
        gpu=torch.cuda.get_device_name(),
        actor_lr=args.actor_lr,
    )
    modules = {"world": trainer.wm, "actor": trainer.policy, "critic": trainer.critic}

    def params(module):
        return torch.nn.utils.parameters_to_vector(module.parameters()).detach()

    before = {k: params(m) for k, m in modules.items()}
    trainer.run()
    torch.cuda.synchronize()
    audit["train_seconds"] = perf_counter() - start
    if args.failure_replay:
        b = trainer.buffer
        e, t = torch.where(b.window_mask(1))
        events = b.done[e, (t + 1) % b.T]
        audit["replay_events"] = int(events.sum())
        audit["disturbed_events"] = int(events[e % 4 == 0].sum())
        if not audit["disturbed_events"] or trainer.wm_trainer.nan_skips:
            raise RuntimeError("No disturbed terminations or invalid world update")
    for k, m in modules.items():
        delta = float(torch.linalg.vector_norm(params(m) - before[k]))
        if not np.isfinite(delta) or delta <= 0:
            raise RuntimeError(f"No finite parameter update for {k}")
        audit[k + "_l2_change"] = delta
    if trainer.policy_trainer.nan_skips or not trainer.num_updates:
        raise RuntimeError("Invalid or missing imagination updates")
    audit["updates"] = trainer.num_updates
    actor = trainer.policy.eval().cpu()
    torch.onnx.export(
        actor,
        tuple(x[:1] for x in samples),
        str(run / "actor.onnx"),
        input_names=["history", "goal"],
        output_names=["action"],
        dynamo=False,
        opset_version=17,
    )
    audit["export_error"] = parity(run / "actor.onnx", actor, samples)
    audit["actor_sha256"] = digest(run / "actor.onnx")
    (run / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    print(audit, flush=True)


def evaluate(robot, run):
    from concurrent.futures import ProcessPoolExecutor
    from shutil import copyfile

    from .gait import SimulationFault
    from .gait_eval import evaluate as gate

    verify(robot, evaluation=True)
    audit = json.loads((run / "audit.json").read_text())
    if (
        audit["manifest"] != digest(WORLD / robot / "manifest.json")
        or audit["actor_sha256"] != digest(run / "actor.onnx")
        or audit["robot"] != robot
    ):
        raise ValueError("Training audit mismatch")
    baseline = run / "baseline"
    baseline.mkdir(exist_ok=True)
    copyfile(SKILLS / robot / "actor.onnx", baseline / "actor.onnx")
    results = {}
    for name, folder in (("baseline", baseline), ("world", run)):
        rows = []
        with ProcessPoolExecutor(max_workers=4) as pool:
            jobs = {
                seed: pool.submit(gate, robot, seed, True, candidate=folder)
                for seed in (None, 1, 2, 3)
            }
            for seed, job in jobs.items():
                try:
                    report = job.result()
                except SimulationFault as exc:
                    (run / "fault.json").write_text(
                        json.dumps({"actor": name, "seed": seed, "reason": str(exc)})
                    )
                    raise
                rows.extend(
                    record["actor"] | {"passed": record["passed"]}
                    for record in report["clips"].values()
                )
        results[name] = {
            "passed": sum(r["passed"] for r in rows),
            "cases": len(rows),
            "median_foot_rmse_m": float(np.median([r["foot_rmse_m"] for r in rows])),
            "median_xy_rmse_m": float(np.median([r["xy_rmse_m"] for r in rows])),
        }
    (run / "paired.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(robot, results, flush=True)
    if any(r["passed"] != r["cases"] for r in results.values()):
        raise SystemExit("Multi-skill gate failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", required=True, choices=PROFILES)
    parser.add_argument("--stage", choices=("prepare", "train", "eval"), default="train")
    parser.add_argument("--run", default="wm01")
    parser.add_argument("--warm", type=Path)
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--actor-lr", type=float, default=2e-6)
    parser.add_argument(
        "--stress",
        action="store_true",
        help="Disturb simulation actions during a paired prediction probe",
    )
    parser.add_argument(
        "--term-prior", action="store_true", help="Fit analytic termination examples before replay"
    )
    parser.add_argument(
        "--compare", help="Instead of training, probe this run against another run on fresh replay"
    )
    parser.add_argument("--agility-run", help="Warm-start a dedicated Aegis agility experiment")
    parser.add_argument(
        "--failure-replay",
        action="store_true",
        help="Perturb one quarter of the collection environments",
    )
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args(argv)
    if (
        not args.run.isidentifier()
        or (
            args.agility_run is not None
            and (
                args.robot != PROFILES[0]
                or args.warm
                or not args.agility_run.isidentifier()
                or args.stage != "train"
                or args.compare
            )
        )
        or (args.failure_replay and (args.stage != "train" or args.compare))
        or (args.stress and not args.compare)
        or (
            args.compare is not None
            and (
                not args.compare.isidentifier() or args.compare == args.run or args.stage != "train"
            )
        )
        or args.envs < 2
        or args.iterations < 45
        or not 0 < args.actor_lr < 1
    ):
        parser.error(
            "Expected a run identifier, >=2 envs, >=45 iterations and a positive actor LR below 1"
        )
    run = WORLD / args.robot / "runs" / args.run
    if args.stage == "prepare":
        prepare(args.robot)
    elif args.stage == "train":
        train(args, run)
    else:
        evaluate(args.robot, run)
