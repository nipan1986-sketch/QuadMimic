"""Paired CPU drive sensitivity checks on scripted Aegis tasks. No learned weights."""

import argparse
import json

import mujoco as mj
import numpy as np

from .agility import rollout, targets
from .catalog import load
from .contract import KD, KP, PROFILE, policy_names, sha
from .drive import Drive
from .gait import Plant, SimulationFault
from .pd_baseline import build
from .sources import ensure_inputs

# Fix the demo scope before simulation. Never filter rows by outcome.
DEMO_SKILLS = ("jump", "recover_left", "recover_right")


def simulate(cfg, model, skill, delay, alpha):
    lower, upper = model.jnt_range[1:].T
    drive = Drive(kp=KP, kd=KD, lower=lower, upper=upper, delay_ms=delay, alpha=alpha)
    plant = Plant(model, cfg, drive=drive)
    try:
        result, frames = rollout(plant, skill, targets(skill, plant))
    except SimulationFault as exc:
        result, frames = {"skill": skill, "passed": False, "fault": str(exc)}, None
    return {"delay_ms": delay, **result, **drive.metrics()}, frames


def benchmark(cfg, model, delays, alpha):
    if not delays or len(set(delays)) != len(delays) or min(delays) <= 0:
        raise ValueError(
            "Provide distinct positive delays; the zero-delay baseline is automatic"
        )
    policy_names(cfg, model)
    rows = [
        simulate(cfg, model, skill, delay, alpha)[0]
        for delay in (0, *delays)
        for skill in DEMO_SKILLS
    ]
    return {
        "robot": cfg.name,
        "controller": "scripted",
        "skills": list(DEMO_SKILLS),
        "hardware_deployment_authorized": False,
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "urdf_sha256": sha(cfg.urdf),
        "profile": PROFILE["profile"],
        "simulation_pd": PROFILE["simulation_pd"],
        "command_hz": PROFILE["policy_hz"],
        "physics_hz": PROFILE["physics_hz"],
        "alpha": alpha,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch pinned Aegis inputs"
    )
    parser.add_argument("--delays", type=int, nargs="+", default=[8, 16, 24, 32])
    parser.add_argument(
        "--alpha", type=float, default=1.0, help="Per-physics-tick filter factor"
    )
    args = parser.parse_args()
    ensure_inputs(args.fetch, profile="ffr_aegis_ultra")
    cfg = load("ffr_aegis_ultra")
    model, _ = build(cfg)
    print(
        json.dumps(
            benchmark(cfg, model, args.delays, args.alpha), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
