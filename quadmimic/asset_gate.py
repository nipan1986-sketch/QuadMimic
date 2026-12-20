"""Headless point-foot URDF checks. Run: python -m quadmimic.asset_gate"""
from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .catalog import LEGS, load, robot_names


def import_urdf(cfg):
    if cfg.name == "l2f":
        from .sources import ensure_inputs
        ensure_inputs(False, "genisom.sha256", profile="genisom_l2")
    raw = cfg.urdf.read_bytes()
    root = ET.fromstring(raw)
    urdf_mass = sum(float(m.attrib["value"]) for m in root.findall("link/inertial/mass"))
    if not np.isclose(urdf_mass, cfg.notes["expected_mass_kg"], rtol=0, atol=1e-5):
        raise ValueError(f"{cfg.name}: unexpected source mass {urdf_mass}")
    moving = {j.get("name") for j in root.findall("joint") if j.get("type") != "fixed"}
    if len(moving) != 12 or moving != set(cfg.vendor_joint_names):
        raise ValueError(f"{cfg.name}: unexpected moving joints")
    # A normal fixed-root URDF can lose the entire trunk on MuJoCo import.
    ET.SubElement(root, "link", name="world")
    joint = ET.SubElement(root, "joint", name="floating_base", type="floating")
    ET.SubElement(joint, "parent", link="world")
    ET.SubElement(joint, "child", link=cfg.base_link)
    compiler = root.find("mujoco/compiler")
    if compiler is None:
        compiler = ET.SubElement(ET.SubElement(root, "mujoco"), "compiler")
    compiler.set("inertiafromgeom", "false")
    compiler.set("fusestatic", "false")
    assets = {}
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
        for mesh in link.findall("collision/geometry/mesh"):
            path = (cfg.urdf.parent / mesh.attrib["filename"]).resolve()
            assets[path.name] = path.read_bytes()
            mesh.set("filename", path.name)
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"), assets=assets)
    model = spec.compile()
    if (model.nq, model.nv) != (19, 18) or not np.isclose(
        model.body_mass.sum(), urdf_mass, rtol=0, atol=1e-5
    ):
        raise ValueError(f"{cfg.name}: floating-base DoFs or compiled mass changed")
    return spec, model, hashlib.sha256(raw).hexdigest()


def check(cfg):
    _, model, digest = import_urdf(cfg)
    ids = [model.joint(name).id for name in cfg.vendor_joint_names]
    dofs = model.jnt_dofadr[ids]
    qidx = model.jnt_qposadr[ids]
    reference = np.tile(cfg.home, 4)
    ranges = model.jnt_range[ids]
    data = mj.MjData(model)
    feet = [model.body(cfg.legs[leg][3]).id for leg in LEGS]
    for phase in np.linspace(0, 2*np.pi, 101):
        # Same original analytic joint-space reference for all three bodies.
        offsets = np.sin(phase + np.array([0, np.pi, np.pi, 0]))
        q = reference + (offsets[:, None] * [0, 0.08, -0.12]).ravel()
        if np.any(q <= ranges[:, 0]) or np.any(q >= ranges[:, 1]):
            raise ValueError(f"{cfg.name}: reference outside URDF limits")
        data.qpos[qidx] = q
        mj.mj_forward(model, data)
        xyz = data.xpos[feet] - data.xpos[model.body(cfg.base_link).id]
        if not (np.all(np.isfinite(xyz)) and np.all(xyz[:, 2] < 0)
                and np.all(xyz[:, 1] * [1, -1, 1, -1] > 0)
                and np.all(xyz[:, 0] * [1, 1, -1, -1] > 0)):
            raise ValueError(f"{cfg.name}: foot mapping failed")
        for i, foot in enumerate(feet):
            jac = np.zeros((3, model.nv))
            mj.mj_jacBody(model, data, jac, None, foot)
            support = np.linalg.norm(jac[:, dofs], axis=0) > 1e-7
            if not np.array_equal(support, np.repeat(np.arange(4) == i, 3)):
                raise ValueError(f"{cfg.name}: joint-to-foot chain mismatch")
    return dict(robot=cfg.display_name, urdf_sha256=digest,
                mass_kg=round(float(model.body_mass.sum()), 6), nq=model.nq, nv=model.nv,
                reference_frames=101, gate="kinematic_only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=robot_names(), action="append",
                        help="Check only this asset (repeatable); default: all profiles.")
    names = parser.parse_args().robot or robot_names()
    print(json.dumps([check(load(name)) for name in names], indent=2))
