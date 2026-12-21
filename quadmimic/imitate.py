"""Supervised warm start of the upstream motion-conditioned policy, without OEM weights."""

import argparse
import json
from dataclasses import asdict

import numpy as np

from .contract import FUTURE, HISTORY, HZ, PROFILE
from .features import examples
from .gait import OUT, PROFILES, ROBOTS
from .skills import clips


def train(robot, device, steps, skills=False, agility_run=None):
    import torch
    from supermimic.policy.nets import Policy, PolicyCfg

    torch.set_num_threads(1)
    root = (OUT.with_name("skills") if skills else OUT) / robot
    if robot in PROFILE["joint_order"]:
        from .catalog import load

        cfg = load(robot)
        names = [n for leg in PROFILE["joint_order"][robot] for n in cfg.legs[leg][:3]]
    else:
        names = None
    inputs = []
    for split, name, _ in clips(skills):
        if split == "train":
            with np.load(root / split / (name + ".npz"), allow_pickle=False) as clip:
                if names and list(clip["names"]) != names:
                    raise ValueError("Training reference joint order mismatch")
                inputs.append(examples(clip))
    if agility_run is not None:
        from .agility import SKILLS

        if not skills or robot != "ffr_aegis_ultra" or not agility_run.isidentifier():
            raise ValueError("Use --skills --robot ffr_aegis_ultra and a fresh agility run name")
        refs = OUT.with_name("agility")
        approved = {
            r["skill"] for r in json.loads((refs / "report.json").read_text()) if r["passed"]
        }
        if approved != set(SKILLS):
            raise ValueError("Missing qualified references")
        with np.load(root / "train/constant0.npz", allow_pickle=False) as base:
            names = base["names"]
        for name in SKILLS:
            with np.load(refs / (name + ".npz"), allow_pickle=False) as clip:
                if clip["fps"] != HZ or not np.array_equal(clip["names"], names):
                    raise ValueError("Reference order or rate changed")
                inputs.extend([examples(clip)] * 4)
        root = refs / "runs" / agility_run
        root.mkdir(parents=True, exist_ok=False)
    obs, goal, action = [torch.tensor(np.vstack(a), device=device) for a in zip(*inputs)]
    torch.manual_seed(31)
    cfg = PolicyCfg(
        nj=12,
        history=HISTORY,
        goal_dim=34 * FUTURE,
        encoder_hidden=(384, 256),
        decoder_hidden=(256, 192),
        latent_dim=48,
        obs_term_scale=tuple(PROFILE["history_divisors"]),
        goal_term_scale=tuple(PROFILE["goal_divisors"]),
    )
    model = Policy(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-5)
    for i in range(steps):
        ids = torch.randint(len(goal), (256,), device=device)
        # Prevent the decoder from solving the task by extrapolating past actions.
        mask = torch.rand(256, 1, device=device) > 0.35
        noise = torch.randn_like(obs[ids]) * 0.08
        pred = model((obs[ids] + noise) * mask, goal[ids])
        loss = (pred - action[ids]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if (i + 1) % 500 == 0:
            print(robot, i + 1, "action_rmse", loss.sqrt().item(), flush=True)
    model.eval()
    with torch.no_grad():
        rmse = (model(obs, goal) - action).square().mean().sqrt().item()
    print(robot, "train rmse", rmse, flush=True)
    torch.save(
        {
            "policy": model.state_dict(),
            "config": {"robot": robot, "policy": asdict(cfg), "env": {"future_frames": 10}},
        },
        root / "warm.pt",
    )
    model.cpu()
    torch.onnx.export(
        model,
        (obs[:1].cpu(), goal[:1].cpu()),
        str(root / "actor.onnx"),
        input_names=["history", "goal"],
        output_names=["action"],
        dynamo=False,
        opset_version=17,
    )
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    runner = ort.InferenceSession(
        str(root / "actor.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    errors = []
    for idx in np.linspace(0, len(obs) - 1, 64, dtype=int):
        a, b = obs[idx : idx + 1].cpu(), goal[idx : idx + 1].cpu()
        result = runner.run(None, {"history": a.numpy(), "goal": b.numpy()})[0]
        errors.append(float(np.max(np.abs(result - model(a, b).detach().numpy()))))
    if not max(errors) < 1e-4:
        raise RuntimeError("ONNX parity failed")
    (root / "fit.json").write_text(
        json.dumps(
            {
                "robot": robot,
                "steps": steps,
                "frames": len(obs),
                "action_rmse": rmse,
                "max_export_error": max(errors),
            },
            indent=2,
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agility-run", help="Train one experimental actor with M3 and M9 references"
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--skills", action="store_true")
    parser.add_argument("--robot", choices=PROFILES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.agility_run is not None and (
        not args.agility_run.isidentifier() or args.robot != "ffr_aegis_ultra" or not args.skills
    ):
        parser.error("Specify --skills --robot ffr_aegis_ultra and a fresh run identifier")
    for name in [args.robot] if args.robot else ROBOTS:
        train(
            name,
            args.device,
            args.steps or (8000 if args.skills else 4000),
            args.skills,
            args.agility_run,
        )


if __name__ == "__main__":
    main()
