"""Train a shared residual with RSL-RL. CPU MuJoCo workers, GPU PPO updates."""

import argparse
import json
import multiprocessing as mp
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

import numpy as np

from .m6 import ACT, DIR, PROFILES, TRAIN, Episode


def worker(conn, robot, seed):
    rng = np.random.default_rng(seed)

    def reset():
        k, z = TRAIN[rng.choice(len(TRAIN), p=[0.2, 0.2, 0.2, 0.15, 0.15, 0.10])]
        return Episode(robot, k, z, int(rng.integers(1, 800000)))

    ep = reset()
    conn.send(ep.obs())
    while True:
        a = conn.recv()
        if a is None:
            return
        reward, done = ep.step(a)
        passed = ep.passed
        if done:
            ep = reset()
        conn.send((ep.obs(), reward, done, passed))


@contextmanager
def workers(n, seed):
    ctx = mp.get_context("spawn")
    conns = []
    jobs = []
    try:
        for i in range(n):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=worker, args=(child, PROFILES[i % len(PROFILES)], seed + i), daemon=True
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
        "init_std": 0.38,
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
    storage = RolloutStorage("rl", args.envs, args.horizon, obs, [ACT], device=device)
    alg = PPO(
        actor,
        critic,
        storage,
        num_learning_epochs=4,
        num_mini_batches=4,
        schedule="fixed",
        learning_rate=0.0006,
        entropy_coef=0.002,
        gamma=0.985,
        lam=0.95,
        device=device,
    )
    out = DIR / args.run
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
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
                    robots=PROFILES,
                )
                torch.save(alg.save(), out / "training.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--updates", type=int, default=48)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--save-every", type=int, default=12)
    parser.add_argument("--run", default="pilot")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not args.run or Path(args.run).name != args.run or args.run == "..":
        parser.error("Choose a new run name, not a path")
    if args.envs % 4 or min(args.envs, args.horizon, args.updates, args.save_every) < 1:
        parser.error("Use a multiple of four workers and positive counts")
    with workers(args.envs, args.seed) as conns:
        train(args, conns)
