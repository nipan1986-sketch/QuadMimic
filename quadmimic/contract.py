"""Release contract for simulation. A runner must not silently inherit simulated gains."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .catalog import ROOT

PROFILE = json.loads((ROOT / "configs/tracking.json").read_text())
KP, KD = PROFILE["simulation_pd"]["kp"], PROFILE["simulation_pd"]["kd"]
HZ = PROFILE["policy_hz"]
if (HZ, PROFILE["physics_hz"], PROFILE["history_frames"], PROFILE["goal_frames"]) != (
    50,
    500,
    10,
    10,
):
    raise ValueError("Tracking v1 requires 50/500 Hz and ten history/goal frames")
if PROFILE["history_terms"] != [
    "q_minus_home",
    "dq",
    "body_gyro",
    "gravity_body",
    "previous_raw_action",
] or PROFILE["goal_terms"] != [
    "q_minus_home",
    "dq",
    "gravity_body",
    "body_gyro",
    "heading_velocity",
    "base_height",
]:
    raise ValueError("Term order must match the tracking v1 feature builder")
SUBSTEPS = PROFILE["physics_hz"] // HZ
HOME = np.tile(PROFILE["home_per_leg"], 4)
SCALE = PROFILE["action_scale"]
HISTORY = PROFILE["history_frames"]
FUTURE = PROFILE["goal_frames"]


def sha(path: Path):
    return sha256(path.read_bytes()).hexdigest()


def mapping(source, target):
    if (
        len(source) != 12
        or len(target) != 12
        or len(set(source)) != 12
        or set(source) != set(target)
    ):
        raise ValueError("Expected identical sets of 12 unique joints")
    return [source.index(name) for name in target]


def policy_names(cfg, model):
    names = [model.joint(i).name for i in range(1, model.njnt)]
    order = PROFILE["joint_order"].get(cfg.name)
    if order and names != [n for leg in order for n in cfg.legs[leg][:3]]:
        raise ValueError("Model joint order differs from tracking profile")
    if not np.array_equal(np.tile(cfg.home, 4), HOME) or cfg.action_scale != SCALE:
        raise ValueError("Incompatible pose or action scaling")
    if not np.isclose(model.opt.timestep * HZ * SUBSTEPS, 1):
        raise ValueError("Wrong tracking timestep")
    return names


def manifest(cfg, model, actor):
    names = policy_names(cfg, model)
    result = {
        **PROFILE,
        "robot": cfg.name,
        "urdf_sha256": sha(cfg.urdf),
        "actor_sha256": sha(actor),
        "policy_joints": names,
        "effort_per_leg": list(cfg.effort),
        "hardware_deployment_authorized": False,
    }
    if cfg.name == "ffr_aegis_ultra":
        runner = [n for leg in ("FR", "FL", "RR", "RL") for n in cfg.legs[leg][:3]]
        result.update(
            runner_joints=runner,
            policy_from_runner=mapping(runner, names),
            runner_from_policy=mapping(names, runner),
        )
    return result


def input_scales():
    h = np.repeat(1 / np.array(PROFILE["history_divisors"]), np.array([12, 12, 3, 3, 12]) * HISTORY)
    g = np.tile(np.repeat(1 / np.array(PROFILE["goal_divisors"]), [12, 12, 3, 3, 3, 1]), FUTURE)
    return h.astype(np.float32), g.astype(np.float32)


def check_graph(path):
    """Export time only. The CPU end user needs ONNX Runtime, not onnx."""
    import onnx

    graph = onnx.load(path, load_external_data=False).graph
    weights = {
        item.name: onnx.numpy_helper.to_array(item)
        for item in graph.initializer
        if item.name in ("decoder.scale", "encoders.motion.scale")
    }
    h, g = input_scales()
    for name, expected in (("decoder.scale", h), ("encoders.motion.scale", g)):
        if name not in weights or not np.array_equal(weights[name], expected.astype(np.float32)):
            raise ValueError(f"Graph scales differ: {name}")
