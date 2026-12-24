"""Check official Genisom L2 models, independently of the 12-action tracker."""

import argparse
import json
import xml.etree.ElementTree as ET
from hashlib import sha256

import mujoco as mj
import numpy as np

from .catalog import ROOT
from .sources import GENISOM_REV, ensure_inputs

# The SDK uses L2 for wheels, while the model repository uses a _w suffix.
MODELS = {
    "l2": ("genisom_l2_w", 27.71159288, 4),
    "l2_ultra": ("genisom_l2_w_ultra", 28.46669488, 4),
    "l2f": ("genisom_l2", 22.276968964, 0),
}
LEGS = ("FBL", "FAR", "RBL", "RAR")


def build(robot, fetch=False, visuals=False, *, terrain=None, studio=False):
    folder, expected_mass, wheels = MODELS[robot]
    ensure_inputs(fetch, "genisom.sha256", profile=folder)
    path = ROOT / "assets/source" / folder / "urdf" / (folder + ".urdf")
    raw = path.read_bytes()
    root = ET.fromstring(raw)
    if root.get("name") != folder:
        raise ValueError("Unexpected URDF identity")
    compiler = root.find("mujoco/compiler")
    compiler.attrib.update(
        fusestatic="false",
        discardvisual="false" if visuals else "true",
        strippath="true",
        inertiafromgeom="false",
    )
    ET.SubElement(root, "link", name="world")
    j = ET.SubElement(root, "joint", name="floating_base", type="floating")
    ET.SubElement(j, "parent", link="world")
    ET.SubElement(j, "child", link="BASE_LINK")
    meshes = {p.name: p.read_bytes() for p in (path.parent.parent / "meshes").glob("*.STL")}
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"), assets=meshes)
    floor = spec.worldbody.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[2, 2, 0.1],
        rgba=[0.30, 0.36, 0.43, 1],
        group=2,
    )
    if studio and visuals:
        # Match the point-foot film's floor and light on the display copy only.
        spec.add_texture(
            name="tiles", type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
            rgb1=[0.82, 0.855, 0.89], rgb2=[0.88, 0.91, 0.94], width=256, height=256,
        )
        mat = spec.add_material(name="tiles", texrepeat=[1.25, 1.25], texuniform=True, specular=0.05)
        mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
        floor.material, floor.rgba = "tiles", [0.5, 0.5, 0.5, 1.0]
        spec.worldbody.add_light(
            pos=[1, -2, 4], dir=[-0.25, 0.55, -1], type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.56] * 3, specular=[0.22] * 3,
        )
    if terrain is not None:
        terrain.add_to(spec)
    m = spec.compile()
    m.opt.timestep = 0.002
    names = [m.joint(i).name for i in range(1, m.njnt)]
    legs = {f"{leg}_{part}_JOINT" for leg in LEGS for part in ("ABAD", "HIP", "KNEE")}
    rims = {f"{leg}_FOOT_JOINT" for leg in LEGS} if wheels else set()
    if set(names) != legs | rims or (m.nq, m.nv) != (19 + wheels, 18 + wheels):
        raise ValueError("Unexpected active joints")
    for name in rims:
        joint = m.joint(name)
        if joint.limited[0] or not np.allclose(joint.axis, [0, 1, 0]):
            raise ValueError(f"Invalid wheel axis or limits: {name}")
    if not np.isclose(m.body_mass.sum(), expected_mass, rtol=0, atol=1e-6):
        raise ValueError("Compiled mass changed")
    return m, {
        "profile": robot,
        "revision": GENISOM_REV,
        "urdf": path.name,
        "sha256": sha256(raw).hexdigest(),
        "mass_kg": float(m.body_mass.sum()),
        "joints": names,
        "wheels": wheels,
        "collisions": len(root.findall("link/collision")),
        "visuals": len(root.findall("link/visual")),
        "scope": "asset inspection only",
    }


def stance(m):
    d = mj.MjData(m)
    for leg in LEGS:
        d.joint(leg + "_HIP_JOINT").qpos[0] = 0.6
        d.joint(leg + "_KNEE_JOINT").qpos[0] = -1.2
    mj.mj_forward(m, d)
    feet = [m.body(leg + "_FOOT_LINK").id for leg in LEGS]
    xyz = d.xpos[feet]
    if not np.all(xyz[:, :2] * [[1, 1], [1, -1], [-1, 1], [-1, -1]] > 0):
        raise ValueError("Wrong foot quadrants")
    floor = m.geom("floor").id
    # At z=0 the foot-floor penetration gives the offset to first contact.
    contacts = [
        c for c in d.contact if floor in c.geom and m.geom_bodyid[c.geom1 + c.geom2 - floor] in feet
    ]
    d.qpos[2] = -min(c.dist for c in contacts) - 1e-5
    mj.mj_forward(m, d)
    support = {m.geom_bodyid[c.geom1 + c.geom2 - floor] for c in d.contact if floor in c.geom}
    if support != set(feet):
        raise ValueError(f"Unexpected ground contact: {support}")
    return d


def style(m):
    m.vis.headlight.ambient[:] = 0.55
    m.vis.headlight.diffuse[:] = 0.8
    m.vis.headlight.specular[:] = 0.15
    for i in np.flatnonzero(m.geom_group == 1):
        name = m.body(m.geom_bodyid[i]).name
        if name.endswith(("_FOOT_LINK", "CAM_LINK", "AIRY_LINK")):
            m.geom_rgba[i, :3] = [0.16, 0.18, 0.20]
        else:
            m.geom_rgba[i, :3] = [0.85, 0.84, 0.8]


def display_model(robot, physics, terrain=None, *, studio=False):
    """Visual-only copy for playback; never step it or feed it to the controller."""
    m, _ = build(robot, visuals=True, terrain=terrain, studio=studio)
    if [m.joint(i).name for i in range(m.njnt)] != [
        physics.joint(i).name for i in range(physics.njnt)
    ]:
        raise ValueError("Viewer and physics joint orders differ")
    style(m)
    if studio:
        m.stat.center[:] = [1.2, 0, 0.2]
        m.stat.extent = 4.2
        m.vis.map.shadowscale = 1.5
        m.vis.map.zfar = 50
        m.vis.global_.fovy = 34
        m.vis.headlight.ambient[:] = 0.43
        m.vis.headlight.diffuse[:] = 0.36
        for i in np.flatnonzero(m.geom_group == 1):
            link = m.body(m.geom_bodyid[i]).name
            if link.endswith("_KNEE_LINK"):
                m.geom_rgba[i, :3] = [0.14, 0.18, 0.23]
            elif link.endswith("_HIP_LINK"):
                m.geom_rgba[i, :3] = [0.82, 0.36, 0.08] if robot == "l2f" else [0.27, 0.38, 0.49]
    m.geom_rgba[(m.geom_group == 0) & (m.geom_bodyid != 0), 3] = 0
    return m


def render(robot, m, d):
    from PIL import Image

    camera = mj.MjvCamera()
    camera.lookat[:] = [0.035, 0, d.qpos[2] * 0.6]
    camera.distance, camera.azimuth, camera.elevation = 1.38, 223, -18
    option = mj.MjvOption()
    option.geomgroup[0] = 0
    style(m)
    m.vis.global_.offwidth = 960
    m.vis.global_.offheight = 720
    with mj.Renderer(m, height=720, width=960) as renderer:
        renderer.update_scene(d, camera=camera, scene_option=option)
        pixels = renderer.render()
        option.geomgroup[0:2] = [1, 0]
        renderer.update_scene(d, camera=camera, scene_option=option)
        collision = renderer.render()
    output = ROOT / "outputs" / "genisom" / (robot + ".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(output)
    Image.fromarray(np.hstack([pixels, collision])).save(output.with_stem(robot + "-comparison"))
    return str(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=MODELS, action="append")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    for robot in args.robot or MODELS:
        model, report = build(robot, args.fetch, visuals=args.preview)
        pose = stance(model)
        report["height_m"] = float(pose.qpos[2])
        if args.preview:
            report["preview"] = render(robot, model, pose)
        print(json.dumps(report, indent=2))
