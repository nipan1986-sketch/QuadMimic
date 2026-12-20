"""Export simulation-only 50 Hz references and MJCF for the optional GPU trainer."""
from dataclasses import replace
from hashlib import sha256
import json
import os
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .catalog import ROOT, LEGS, load
from .demo import TRAIN, HOLDOUT, retarget
from .pd_baseline import build, robot_spec, simulate
from .sources import ensure_inputs


def export_model(cfg, path):
    spec, source, _ = robot_spec(cfg)
    for leg in LEGS:
        foot, = spec.body(cfg.legs[leg][3]).geoms
        foot.name = leg + "_foot_collision"
    spec.compile()
    root = ET.fromstring(spec.to_xml())
    root.find("compiler").set("inertiafromgeom", "false")
    # Warp compiles the straight-leg qpos0 before applying the tracking reset.
    # Keep even that temporary pose clear of the floor.
    root.find("worldbody/body").set("pos", "0 0 0.60")
    # MjSpec serializes floats to six significant digits, losing mass on larger bodies.
    for body in root.iter("body"):
        inertial = body.find("inertial")
        if inertial is not None:
            inertial.set("mass", repr(float(source.body(body.attrib["name"]).mass[0])))
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", os.path.relpath(cfg.mesh_dir / mesh.attrib["file"], path.parent))
    ET.ElementTree(root).write(path, encoding="unicode")
    model = mj.MjModel.from_xml_path(str(path))
    np.testing.assert_allclose(model.body_mass, source.body_mass, atol=1e-5)
    return model


def pack(model, sim, states):
    # Use native MJCF order, including the different ordering of rear legs.
    joints = [model.joint(j).name for j in range(1, model.njnt)]
    bodies = [model.body(i).name for i in range(1, model.nbody)]
    if joints != [sim.joint(j).name for j in range(1, sim.njnt)]:
        raise ValueError("MJCF joint order changed")
    data, check = mj.MjData(model), mj.MjData(sim)
    frames = []
    for q, v in states:
        for m, d in ((model, data), (sim, check)):
            d.qpos[:] = q
            d.qvel[:] = v
            mj.mj_forward(m, d)
        np.testing.assert_allclose(data.xpos, check.xpos, atol=2e-6)
        world = np.empty((len(bodies), 6))
        for i, row in enumerate(world):
            mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_XBODY, i+1, row, 0)
        frames.append((q[7:], v[6:], data.xpos[1:].copy(), data.xquat[1:].copy(),
                       world[:, 3:], world[:, :3]))
    keys = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
            "body_lin_vel_w", "body_ang_vel_w")
    arrays = {k: np.array(a, dtype=np.float32) for k, a in zip(keys, zip(*frames))}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Non-finite reference")
    return dict(arrays, body_names=bodies, joint_names=joints, fps=50)


def prepare(name):
    cfg = replace(load(name), kp=80., kd=3.)
    dest = ROOT/"outputs"/"tracker"/name
    dest.mkdir(parents=True, exist_ok=True)
    sim, digest = build(cfg)
    model = export_model(cfg, dest/"model.xml")
    records = []
    for split, motions in (("train", TRAIN), ("holdout", (HOLDOUT,))):
        (dest/split).mkdir(exist_ok=True)
        for i, params in enumerate(motions):
            states = []
            report = simulate(cfg, sim, reference=retarget(sim, cfg, *params), states=states)
            if not report["contact_gate_pass"] or len(states) != 100:
                raise RuntimeError(report)
            clip = pack(model, sim, states)
            path = dest/split/f"diagonal_{split}_{i}.npz"
            np.savez(path, **clip)
            records.append(dict(path=str(path.relative_to(dest)), hz_lift=params,
                                frames=len(states), sha256=sha256(path.read_bytes()).hexdigest()))
    meta = dict(urdf_sha256=digest, records=records, initial_height=report["initial_height_m"])
    (dest/"manifest.json").write_text(json.dumps(meta, indent=2))
    print(name, model.body_mass.sum(), len(records), "clips")


if __name__ == "__main__":
    ensure_inputs(False)
    for robot in ("ffr_aegis_ultra", "go2"):
        prepare(robot)
