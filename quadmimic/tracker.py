"""External SuperMimic adapter. No pretrained weights or vendor runtime required."""
import argparse
import json
import sys
from dataclasses import replace
from functools import partial
from hashlib import sha256

import mujoco as mj
import numpy as np

from .catalog import FOOT_GEOM_REGEX, LEGS, MIRROR_LEG, ROOT, load
from .contract import HZ, KD, KP, SUBSTEPS, policy_names

ROBOTS = ("ffr_aegis_ultra", "go2")

DATA = ROOT/"outputs"/"tracker"


def entity(domain_randomization, *, cfg, xml, height):
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    actuators = tuple(
        BuiltinPositionActuatorCfg(target_names_expr=tuple(cfg.legs[l][i] for l in LEGS),
                                   stiffness=KP, damping=KD, effort_limit=limit)
        for i, limit in enumerate(cfg.effort)
    )
    home = {cfg.legs[l][i]: cfg.home[i] for l in LEGS for i in range(3)}
    return EntityCfg(
        spec_fn=partial(mj.MjSpec.from_file, str(xml)),
        init_state=EntityCfg.InitialStateCfg(pos=(0., 0., height), joint_pos=home,
                                            joint_vel={".*": 0.}),
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=1.),
    )


def make_spec(name, *, data=DATA):
    from supermimic.robots.rover import ROVER_SPEC
    cfg = load(name)
    xml = data/name/"model.xml"
    height = json.loads((xml.parent/"manifest.json").read_text())["initial_height"]
    model = mj.MjModel.from_xml_path(str(xml))
    joints = tuple(model.joint(i).name for i in range(1, model.njnt))
    indices = {cfg.legs[l][k]: (l, k) for l in LEGS for k in range(3)}
    perm = tuple(joints.index(cfg.legs[MIRROR_LEG[l]][k]) for l, k in map(indices.__getitem__, joints))
    mirror = {}
    prefixes = {cfg.legs[l][0].split("_")[0]: cfg.legs[MIRROR_LEG[l]][0].split("_")[0]
                for l in LEGS}
    for i in range(1, model.nbody):
        body = model.body(i).name
        prefix, _, suffix = body.partition("_")
        mirror[body] = prefixes[prefix]+"_"+suffix if prefix in prefixes else body
    if name == "l2f":
        mirror.update(L_STCAM_LINK="R_STCAM_LINK", R_STCAM_LINK="L_STCAM_LINK")
    tracked = (cfg.base_link,) + tuple(
        model.body(model.joint(cfg.legs[l][k]).bodyid[0]).name
        for k in (1, 2) for l in LEGS
    )
    spec = replace(
        ROVER_SPEC, name=name, xml_path=xml, joint_names=joints,
        root_body=cfg.base_link, anchor_body=cfg.base_link, com_body=cfg.base_link,
        tracked_bodies=tracked, foot_geom_regex=FOOT_GEOM_REGEX, stand_height=height,
        action_scale=cfg.action_scale, mirror_joint_perm=perm,
        mirror_joint_sign=tuple(-1. if indices[j][1] == 0 else 1. for j in joints),
        mirror_body_map=mirror, sim=replace(ROVER_SPEC.sim, timestep=1/(HZ*SUBSTEPS), decimation=SUBSTEPS),
        entity_cfg_fn=partial(entity, cfg=cfg, xml=xml, height=height),
    )
    spec.load_model()
    return spec


aegis_spec = partial(make_spec, "ffr_aegis_ultra")
go2_spec = partial(make_spec, "go2")


def register():
    import supermimic.robots as robots
    robots.ROBOTS.update(ffr_aegis_ultra="quadmimic.tracker:aegis_spec",
                         go2="quadmimic.tracker:go2_spec")
    robots.ROBOT_NAMES = tuple(robots.ROBOTS)


def validate_inputs(folder, robot):
    manifest = json.loads((folder/"manifest.json").read_text())
    model = mj.MjModel.from_xml_path(str(folder/"model.xml"))
    joints = [model.joint(j).name for j in range(1, model.njnt)]
    if robot in ROBOTS:
        policy_names(load(robot), model)
    if set(joints) != set(load(robot).vendor_joint_names):
        raise ValueError("MJCF does not match robot")
    seen = set()
    for split in ("train", "holdout"):
        records = [r for r in manifest["records"] if r["path"].startswith(split+"/")]
        paths = {folder/r["path"] for r in records}
        if not paths or paths != set((folder/split).glob("*.npz")):
            raise ValueError(f"Unexpected files in {split}")
        for record in records:
            path = folder/record["path"]
            digest = sha256(path.read_bytes()).hexdigest()
            if digest != record["sha256"] or digest in seen:
                raise ValueError(f"Modified or duplicate reference: {path.name}")
            seen.add(digest)
            with np.load(path, allow_pickle=False) as clip:
                if list(clip["joint_names"]) != joints or clip["fps"] != HZ:
                    raise ValueError(f"Wrong joint order or frequency: {path.name}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=ROBOTS)
    parser.add_argument("--run", required=True)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--envs", type=int, default=512)
    args = parser.parse_args()
    if not args.run.isidentifier() or args.envs < 2 or args.iterations <= 40:
        parser.error("Use an identifier as run name, at least 2 envs and over 40 iterations")
    folder = DATA/args.robot
    if (folder/"runs"/args.run).exists():
        parser.error("Run exists; choose a fresh name")
    validate_inputs(folder, args.robot)
    register()
    from supermimic.scripts.train import main as train
    sys.argv = ["sm-train", "--robot", args.robot, "--run-name", args.run,
                "--log-root", str(folder/"runs"), "--data.npz-dir", str(folder/"train"),
                "--env.num-envs", str(args.envs), "--wm-trainer.batch-size", str(args.envs//2),
                "--policy-trainer.batch-size", str(args.envs),
                "--schedule.total-iterations", str(args.iterations),
                "--schedule.checkpoint-interval", str(args.iterations), "--schedule.log-interval", "25"]
    train()


if __name__ == "__main__":
    main()
