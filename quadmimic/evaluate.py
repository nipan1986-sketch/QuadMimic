"""Paired SuperMimic smoke evaluation. Use only locally trained, trusted checkpoints."""
import argparse
import json

from .catalog import load
from .tracker import DATA, ROBOTS, register, validate_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=ROBOTS)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error("Expected a local run identifier")
    folder = DATA/args.robot
    manifest = validate_inputs(folder, args.robot)
    register()
    import torch
    from supermimic.eval.benchmark import load_policy_from_checkpoint, run_benchmark, save_results, summarize

    run = folder/"runs"/args.run
    policy, cfg = load_policy_from_checkpoint(run/"ckpt_latest.pt", "cuda:0")
    if cfg["robot"] != args.robot:
        raise ValueError("Checkpoint robot mismatch")
    files = [str(folder/r["path"]) for r in manifest["records"] if r["path"].startswith("holdout/")]
    if not files:
        raise ValueError("Missing holdout")

    reports = {}
    for name in ("zero", "trained"):
        actions = []

        def actor(obs, goal):
            action = policy(obs, goal) if name == "trained" else obs.new_zeros((obs.shape[0], 12))
            actions.append(action.detach().clone())
            return action

        torch.manual_seed(0)
        result = run_benchmark(actor, files, robot=args.robot, future_frames=cfg["env"]["future_frames"],
                               anchor_obs=cfg["env"].get("anchor_obs", False), verbose=False)
        save_results(result, run/f"{name}.json")
        reports[name] = summarize(result)
        flat = torch.cat(actions)
        reports[name]["action_rms"] = float(flat.square().mean().sqrt())
        reports[name]["target_offset_rms_rad"] = load(args.robot).action_scale * reports[name]["action_rms"]
        print(name, reports[name])
    (run/"paired.json").write_text(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
