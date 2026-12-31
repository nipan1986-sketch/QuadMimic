"""Render the recorded nominal ONNX rollouts. No policy or physics changes here."""

import argparse
import itertools
import json
import subprocess
import xml.etree.ElementTree as ET
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .catalog import load
from .gait import OUT, RATE, ROBOTS
from .pd_baseline import robot_spec
from .sources import ensure_inputs

WIDTH, HEIGHT = 768, 594
NAVY = "#101b29"
COLORS = ("#007866", "#205ab1")


def visuals(cfg, color):
    spec, _, _ = robot_spec(cfg)
    spec.compile()
    root = ET.fromstring(spec.to_xml())
    old = root.find("asset")
    if old is not None:
        root.remove(old)
    assets = ET.SubElement(root, "asset")
    world = root.find("worldbody")
    urdf = ET.parse(cfg.urdf)
    meshes = {}
    for body in world.iter("body"):
        for geom in body.findall("geom"):
            body.remove(geom)
        name = body.get("name")
        for visual in urdf.findall(f".//link[@name='{name}']/visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            path = cfg.mesh_dir / Path(mesh.get("filename")).name
            if path.name not in meshes:
                shape = path
                if path.suffix == ".dae":
                    shape = OUT / (path.stem + ".stl")
                    if not shape.exists():
                        import trimesh

                        OUT.mkdir(parents=True, exist_ok=True)
                        trimesh.load(path, force="mesh").export(shape)
                meshes[path.name] = "mesh" + str(len(meshes))
                ET.SubElement(assets, "mesh", name=meshes[path.name], file=str(shape))
            origin = visual.find("origin")
            tone = "0.14 0.18 0.23"
            if name == cfg.base_link:
                tone = "0.84 0.9 0.94" if cfg.name != "go2" else "0.42 0.51 0.60"
            elif "HIP_LINK" in name or "thigh" in name:
                tone = color
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=meshes[path.name],
                rgba=tone + " 1",
                pos=origin.get("xyz", "0 0 0"),
                euler=origin.get("rpy", "0 0 0"),
                density="0",
            )
    ET.SubElement(
        assets,
        "texture",
        name="tiles",
        type="2d",
        builtin="checker",
        rgb1=".82 .855 .89",
        rgb2=".88 .91 .94",
        mark="edge",
        markrgb=".69 .74 .8",
        width="256",
        height="256",
    )
    ET.SubElement(
        assets,
        "material",
        name="floor",
        texture="tiles",
        texrepeat="1.25 1.25",
        texuniform="true",
        specular=".05",
    )
    ET.SubElement(world, "geom", type="plane", size="0 0 .1", material="floor")
    ET.SubElement(
        world,
        "light",
        pos="1 -2 4",
        dir="-.25 .55 -1",
        directional="true",
        diffuse=".56 .56 .56",
        specular=".22 .22 .22",
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(WIDTH), offheight=str(HEIGHT), fovy="34")
    ET.SubElement(
        visual, "headlight", ambient=".43 .43 .43", diffuse=".36 .36 .36", specular=".15 .15 .15"
    )
    ET.SubElement(visual, "map", zfar="50", shadowscale="1.5")
    ET.SubElement(root, "statistic", center="1.2 1 .2", extent="4.2")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


@lru_cache(None)
def font(size, weight="Bold"):
    return ImageFont.truetype(f"/usr/share/fonts/truetype/lato/Lato-{weight}.ttf", size)


class Panel:
    def __init__(self, name, side, skills=False):
        cfg = load(name)
        self.name, self.color = cfg.display_name, COLORS[side]
        self.model = visuals(cfg, [".02 .55 .45", ".1 .37 .85"][side])
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, width=WIDTH, height=HEIGHT)
        folder = (OUT.with_name("skills") if skills else OUT) / name
        report = json.loads((folder / "gate.json").read_text())
        if not all(c["passed"] for c in report["clips"].values()):
            raise ValueError("Failed evaluation")
        key = "routine" if skills else "route"
        self.windows = report["clips"][key].get("windows")
        path = folder / f"{key}_replay.npz"
        if (
            report["clips"][key]["replay_sha256"] != sha256(path.read_bytes()).hexdigest()
            or report["actor_sha256"] != sha256((folder / "actor.onnx").read_bytes()).hexdigest()
        ):
            raise ValueError("Actor or route changed; rerun gait_eval")
        with np.load(path) as replay:
            self.actual = replay["qpos"]
            self.ref = replay["reference"]
        self.cam = mj.MjvCamera()
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 1.62, -25, 117
        if skills:
            self.cam.azimuth, self.cam.elevation = -123, -18
        w, x, y, z = self.actual[:, 3:7].T
        self.yaw = np.rad2deg(np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
        self.distance = np.r_[
            0, np.linalg.norm(np.diff(self.actual[:, :2], axis=0), axis=1).cumsum()
        ]

    def line(self, points, rgba, size):
        scene = self.renderer.scene
        for a, b in itertools.pairwise(points):
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                geom,
                mj.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3),
                np.zeros(3),
                np.eye(3).flatten(),
                np.array(rgba, dtype=np.float32),
            )
            mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, size, a, b)
            scene.ngeom += 1

    def frame(self, i):
        self.data.qpos[:] = self.actual[i]
        mj.mj_forward(self.model, self.data)
        xy = self.actual[max(0, i - 8) : i + 9, :2].mean(axis=0)
        self.cam.lookat[:] = [*xy, 0.205]
        self.renderer.update_scene(self.data, camera=self.cam)

        def on_floor(path, z):
            return np.column_stack([path[:, :2], np.full(len(path), z)])

        self.line(on_floor(self.ref[::5], 0.001), [0.36, 0.44, 0.53, 1], 0.008)
        self.line(on_floor(self.actual[: i + 1 : 4], 0.010), [0.98, 0.4, 0.035, 1], 0.007)
        return Image.fromarray(self.renderer.render())

    def minimap(self, i):
        thumb = Image.new("RGB", (420, 330), "#f6f9fc")
        draw = ImageDraw.Draw(thumb)
        if self.windows:
            # Height strip for the crouch, where horizontal travel is near zero.
            draw.text((25, 15), "BODY HEIGHT", font=font(40), fill=NAVY)
            for data, color, width in [
                (self.ref, "#718299", 12),
                (self.actual[: i + 1], "#e86912", 7),
            ]:
                pts = [
                    (25 + 370 * j / len(self.actual), 310 - 650 * z)
                    for j, z in enumerate(data[:, 2])
                ]
                if len(pts) > 1:
                    draw.line(pts, fill=color, width=width)
            x, y = pts[-1]
            draw.ellipse((x - 13, y - 13, x + 13, y + 13), fill=self.color)
            return thumb.resize((140, 110), Image.Resampling.LANCZOS)

        def points(path):
            return [tuple(p) for p in (path[:, :2] * [120, -120] + [45, 292])]

        guide, actual = points(self.ref), points(self.actual[: i + 1])
        draw.line(guide, fill="#718299", width=11)
        draw.line(actual, fill="#e86912", width=7)
        x, y = actual[-1]
        draw.ellipse((x - 15, y - 15, x + 15, y + 15), fill=self.color, outline="white", width=3)
        return thumb.resize((140, 110), Image.Resampling.LANCZOS)


def compose(panels, i):
    windows = panels[0].windows
    duration = len(panels[0].actual)
    image = Image.new("RGB", (WIDTH * 2, 864), NAVY)
    d = ImageDraw.Draw(image)
    d.text((34, 18), "QuadMimic", font=font(42, "Black"), fill="white")
    title = "MULTI-SKILL" if windows else "WALK + TURN"
    d.text((286, 30), title + "    /    MUJOCO CLOSED LOOP", font=font(21), fill="#bdd0e2")
    d.text(
        (WIDTH * 2 - 32, 26),
        f"{i / RATE:04.2f} s    /    {duration / RATE:.2f} s",
        anchor="ra",
        font=font(25),
        fill="white",
    )
    for side, panel in enumerate(panels):
        x = side * WIDTH
        d.rectangle((x, 82, x + WIDTH, 157), fill="#f6f9fc")
        d.rectangle((x + 29, 103, x + 36, 136), fill=panel.color)
        d.text((x + 51, 98), panel.name, font=font(32, "Black"), fill=panel.color)
        d.text(
            (x + WIDTH - 28, 108),
            f"{panel.distance[i]:.2f} m    /    {panel.yaw[i]:+.0f}°",
            anchor="ra",
            font=font(24),
            fill=NAVY,
        )
        image.paste(panel.frame(i), (x, 158))
        image.paste(panel.minimap(i), (x + WIDTH - 157, 624))
    d.line((WIDTH, 82, WIDTH, 751), fill="#718299", width=2)
    d.text((30, 771), "REFERENCE", font=font(18), fill="#b9cce0")
    d.text((185, 771), "ACTUAL", font=font(18), fill="#ffa24d")
    d.text(
        (1505, 771),
        "ONNX   50 Hz     /     PHYSICS   500 Hz",
        font=font(18),
        fill="#b9cce0",
        anchor="ra",
    )
    timeline = [
        (0, 125, "WALK"),
        (125, 225, "LEFT"),
        (225, 300, "WALK"),
        (300, 400, "RIGHT"),
        (400, 475, "WALK"),
    ]
    if windows:
        down, rise, shift, lower, leave = (
            windows[k][0] for k in ("down", "rise", "shift", "lower", "exit")
        )
        timeline = [
            (0, down, "WALK + TURN"),
            (down, rise, "CROUCH"),
            (rise, shift, "RISE"),
            (shift, lower, "OFFER PAW"),
            (lower, leave, "STAND"),
            (leave, duration, "TURN + WALK"),
        ]
    for start, end, text in timeline:
        x0, x1 = 30 + 1476 * start / duration, 30 + 1476 * end / duration
        active = start <= i < end
        d.rectangle((x0, 806, x1 - 6, 811), fill="#47596b")
        if i >= start:
            d.rectangle((x0, 806, min(x1 - 6, 30 + 1476 * i / duration), 811), fill="#ff9c43")
        d.text(
            ((x0 + x1) / 2, 833),
            text,
            anchor="mm",
            fill="white" if active else "#93abc2",
            font=font(21, "Black"),
        )
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", type=int)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--skills", action="store_true")
    args = parser.parse_args()
    ensure_inputs(args.fetch)
    ensure_inputs(args.fetch, "visuals.sha256")
    output = OUT.with_name("skills") if args.skills else OUT
    panels = [Panel(n, i, args.skills) for i, n in enumerate(ROBOTS)]
    try:
        if args.preview is not None:
            compose(panels, args.preview).save(output / "preview.png")
        else:
            command = [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1536x864",
                "-r",
                "25",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output / "tracking.mp4"),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
                for i in range(0, len(panels[0].actual), 2):
                    process.stdin.write(compose(panels, i).tobytes())
                process.stdin.close()
                if process.wait():
                    raise RuntimeError("Video encoding failed")
    finally:
        for p in panels:
            p.renderer.close()
