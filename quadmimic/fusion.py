"""Resolve a local, evaluated SuperMimic tracker without replacing M3."""

import json
from functools import lru_cache

from .world import WORLD, digest, verify


def checked_tracker(robot, run, expected=None):
    if not run.isidentifier():
        raise ValueError("Expected a tracker run ID")
    folder = WORLD / robot / "runs" / run
    audit = json.loads((folder / "audit.json").read_text())
    path = folder / "actor.onnx"
    actual = digest(path)
    if (
        audit["robot"] != robot
        or audit["actor_sha256"] != actual
        or audit["manifest"] != digest(WORLD / robot / "manifest.json")
        or (expected is not None and actual != expected)
    ):
        raise ValueError("Unmatched world tracker")
    meta = json.loads((WORLD / robot / "manifest.json").read_text())
    verify(robot, evaluation=True)
    from .skills import clips

    required = {name for split, name, _ in clips(True) if split == "holdout"}
    for reset in ("", "_1", "_2", "_3"):
        gate = json.loads((folder / f"gate{reset}.json").read_text())
        if (
            gate["actor_sha256"] != actual
            or gate["urdf_sha256"] != meta["urdf_sha256"]
            or gate["seed"] != (int(reset[1:]) if reset else None)
            or set(gate["clips"]) != required
            or not all(r["passed"] is True for r in gate["clips"].values())
        ):
            raise ValueError("World tracker did not pass all skill checks")
    return path


resolve = lru_cache(maxsize=12)(checked_tracker)
