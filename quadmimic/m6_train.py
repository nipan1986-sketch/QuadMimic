"""Train a shared residual with RSL-RL. CPU MuJoCo workers, GPU PPO updates."""

import argparse
import json
import multiprocessing as mp
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from .fusion import checked_tracker
from .m6 import ACT, BRANCHES, DIR, TRAIN, Episode, embedding
from .m6_eval import Actor
from .world import digest

# Hold out the 45/65 mm stair and 7/10/12 degree evaluation geometries.
COURSES = {
    "shared": (TRAIN, [0.2, 0.2, 0.2, 0.15, 0.15, 0.1]),
    "point": (
        TRAIN[:3] + (("stairs", 0.025), ("stairs", 0.035), ("stairs", 0.04), ("stairs", 0.05)),
        [0.15, 0.1, 0.1, 0.1, 0.15, 0.25, 0.15],
    ),
    "wheel": (
        TRAIN[:3]
        + (("slope", 8), ("slope", 9), ("slope", 11), ("stairs", 0.025), ("stairs", 0.035)),
        [0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.1, 0.1],
    ),
}


def shaping(ep, branch):
    """Training only. Leave terminal faults and evaluation unchanged."""
    if branch == "point" and ep.tick <= 175 and ep.terrain.kind == "stairs":
        # Penalize low feet immediately before an upward edge, not during level stance.
        cost = 0.0
        for x, _, z in ep.data.xpos[ep.adapter.feet]:
            ahead = ep.terrain.height(x + 0.055)
            if ahead > ep.terrain.height(x):
                cost += np.clip((ahead + 0.035 - z) * 10, 0, 1)
        return -0.15 * cost
    if branch == "wheel" and ep.tick > 175:
        # Suppress residual translation and spinning axles as the drive request fades.
        rate = ep.data.qvel[ep.adapter.vel[12:]]
        return -min(1.0, 1.5 * np.linalg.norm(ep.data.qvel[:2]) + 0.025 * np.mean(abs(rate)))
    return 0.0


def stair_height(progress, rng):
    # No 45 or 65 mm evaluation steps in the training pool.
    values = (0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.050, 0.055, 0.060)
    end = min(len(values), 3 + int(8 * progress))
    return float(rng.choice(values[max(0, end - 4) : end]))


def worker(conn, robot, seed, branch, tracker, park_kp, stair_steps):
    rng = np.random.default_rng(seed)

    decisions = 0

    def reset():
        courses, probs = COURSES[branch]
        k, z = courses[rng.choice(len(courses), p=probs)]
        if stair_steps and rng.random() < 0.85:
            k, z = "stairs", stair_height(decisions / stair_steps, rng)
        return Episode(
            robot,
            k,
            z,
            int(rng.integers(1, 800000)),
            tracker=tracker,
            park_kp=park_kp,
            reflex=bool(stair_steps),
        )

    ep = reset()
    conn.send(ep.obs())
    while True:
        a = conn.recv()
        if a is None:
            return
        decisions += 1
        reward, done = ep.step(a)
        if not done:
            reward += shaping(ep, branch)
        passed = ep.passed
        if done:
            ep = reset()
        conn.send((ep.obs(), reward, done, passed))


@contextmanager
def workers(n, seed, branch, trackers, park_kp, stair_steps):
    profiles = BRANCHES[branch]
    ctx = mp.get_context("spawn")
    conns = []
    jobs = []
    try:
        for i in range(n):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=worker,
                args=(
                    child,
                    profiles[i % len(profiles)],
                    seed + i,
                    "wheel" if branch == "wheel_l2" else branch,
                    trackers.get(profiles[i % len(profiles)]),
                    park_kp,
                    stair_steps,
                ),
                daemon=True,
            )
            proc.start()
            child.close()
            conns.append(parent)
            jobs.append(proc)
        yield conns
    finally:
        for conn in conns:
            try:
                conn.send(None)
            except (BrokenPipeError, ConnectionResetError):
                pass
            conn.close()
        for job in jobs:
            job.join(2)
            if job.is_alive():
                job.terminate()
                job.join()


def train(args, conns):
    import torch
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage
    from tensordict import TensorDict

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = args.device

    def pack(xs):
        return TensorDict(
            {"state": torch.as_tensor(np.stack(xs), device=device)},
            batch_size=[args.envs],
            device=device,
        )

    obs = pack([c.recv() for c in conns])
    groups = {"actor": ["state"], "critic": ["state"]}
    dist = {
        "class_name": "rsl_rl.modules:GaussianDistribution",
        "init_std": 0.20 if args.init else 0.38,
        "std_range": (0.10, 0.6),
    }
    actor = MLPModel(
        obs, groups, "actor", ACT, hidden_dims=[128, 64], activation="tanh", distribution_cfg=dist
    ).to(device)
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[128, 64], activation="tanh").to(device)
    with torch.no_grad():
        last = [m for m in actor.mlp if isinstance(m, torch.nn.Linear)][-1]
        last.weight.zero_()
        last.bias.zero_()
        if args.init:
            source = Actor(args.init)
            if not set(BRANCHES[args.branch]).issubset(source.profiles):
                raise ValueError("Incompatible warm start")
            for target, value in zip(actor.mlp.parameters(), source.params, strict=True):
                target.copy_(torch.from_numpy(value))
    storage = RolloutStorage("rl", args.envs, args.horizon, obs, [ACT], device=device)
    alg = PPO(
        actor,
        critic,
        storage,
        num_learning_epochs=4,
        num_mini_batches=4,
        schedule="fixed",
        learning_rate=args.learning_rate or (0.0002 if args.init else 0.0006),
        entropy_coef=0.002,
        gamma=0.985,
        lam=0.95,
        device=device,
    )
    out = DIR / args.run
    out.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    if args.init:
        config["init_sha256"] = sha256(Path(args.init).read_bytes()).hexdigest()
    (out / "config.json").write_text(json.dumps(config, indent=2))
    start = monotonic()
    for step in range(1, args.updates + 1):
        passed = ended = 0
        total = 0.0
        with torch.inference_mode():
            for _ in range(args.horizon):
                actions = alg.act(obs)
                for conn, a in zip(conns, actions.cpu().numpy()):
                    conn.send(a)
                xs, rewards, dones, wins = zip(*(c.recv() for c in conns))
                obs = pack(xs)
                alg.process_env_step(
                    obs,
                    torch.tensor(rewards, device=device, dtype=torch.float32),
                    torch.tensor(dones, device=device, dtype=torch.bool),
                    {},
                )
                total += sum(rewards)
                ended += sum(dones)
                passed += sum(wins)
            alg.compute_returns(obs)
        alg.update()
        elapsed = monotonic() - start
        print(
            step,
            round(elapsed, 1),
            round(total / args.envs / args.horizon, 4),
            f"completed {passed}/{ended}",
            flush=True,
        )
        if step == 1 or step % args.save_every == 0 or step == args.updates:
            with torch.no_grad():
                candidate = actor.mlp(obs["state"])
                if not torch.isfinite(candidate).all():
                    raise ValueError("Non-finite policy")
                arrays = {
                    f"p{i}": p.detach().cpu().numpy() for i, p in enumerate(actor.mlp.parameters())
                }
                np.savez(
                    out / f"actor_{step}.npz",
                    **arrays,
                    inputs=obs["state"].cpu().numpy(),
                    outputs=candidate.cpu().numpy(),
                    robots=embedding(args.branch),
                    branch=args.branch,
                    tracker_run=args.tracker_run,
                    tracker_hashes=json.dumps(args.tracker_hashes),
                    park_kp=args.park_kp,
                    reflex=args.stair_course,
                )
                torch.save(alg.save(), out / "training.pt")
                (out / "budget.json").write_text(
                    json.dumps(
                        {
                            "steps": step * args.envs * args.horizon,
                            "updates": step,
                            "seconds": elapsed,
                            "device": torch.cuda.get_device_name(device)
                            if device.startswith("cuda")
                            else device,
                        },
                        indent=2,
                    )
                )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=BRANCHES, default="shared")
    parser.add_argument("--init", help="Warm start actor only from a checked NumPy export")
    parser.add_argument(
        "--tracker-run",
        default="",
        help="Freeze a gate-passing SuperMimic run for each point-foot profile",
    )
    parser.add_argument("--park-kp", type=float, choices=(2.0, 6.0), default=2.0)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--stair-course", action="store_true")
    parser.add_argument("--envs", type=int)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--updates", type=int, default=48)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--save-every", type=int, default=12)
    parser.add_argument("--run", default="pilot")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if not args.run or Path(args.run).name != args.run or args.run == "..":
        parser.error("Choose a new run name, not a path")
    count = len(BRANCHES[args.branch])
    if args.envs is None:
        args.envs = {"shared": 16, "point": 12, "wheel": 8, "wheel_l2": 8}[args.branch]
    if (
        args.envs % count
        or args.envs * args.horizon % 4
        or min(args.envs, args.horizon, args.updates, args.save_every) < 1
    ):
        parser.error(
            f"Use multiples of {count} workers, a rollout divisible by four, and positive counts"
        )
    if (args.branch in ("wheel", "wheel_l2") and args.tracker_run) or (
        args.branch == "point" and args.park_kp != 2.0
    ):
        parser.error("Point trackers and wheel parking have distinct contracts")
    if args.learning_rate is not None and not 0 < args.learning_rate < 1:
        parser.error("Invalid learning rate")
    trackers = {
        r: checked_tracker(r, args.tracker_run)
        for r in BRANCHES[args.branch]
        if args.tracker_run and r != "l2_ultra"
    }
    args.tracker_hashes = {r: digest(p) for r, p in trackers.items()}
    if args.stair_course and args.branch != "point":
        parser.error("The riser response requires point feet")
    with workers(
        args.envs,
        args.seed,
        args.branch,
        trackers,
        args.park_kp,
        args.updates * args.horizon if args.stair_course else 0,
    ) as conns:
        train(args, conns)


if __name__ == "__main__":
    main()
