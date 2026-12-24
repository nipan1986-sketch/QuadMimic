"""Four matched M6 rollouts. Hold the last valid pose on a simulation fault."""

import argparse
import subprocess
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import genisom
from .catalog import load
from .film import visuals
from .m6 import PROFILES, Episode
from .m6_eval import Actor
from .sources import ensure_inputs

W, H = 640, 312
NAMES = ("FFR-Aegis-Ultra", "Go2", "L2F", "L2 Ultra   /   Wheels")
CASES = (
    ("slope", 7, "7 degree incline"),
    ("rough", 0.032, "32 mm ridges"),
    ("stairs", 0.045, "3 x 45 mm steps"),
)
NAVY = "#101c28"


def rollout(name, kind, size, seed, actor):
    sim = Episode(name, kind, size, seed, **actor.settings(name))
    poses = [sim.data.qpos.copy()]
    while True:
        _, done = sim.step(actor(sim.obs()), record=poses)
        if done:
            return poses, sim


def view(name, physics, stack, *, studio=False):
    if name.startswith("l2"):
        model = genisom.display_model(name, physics, studio=studio)
        model.geom_size[model.geom("floor").id, :2] = 0 if studio else 20
        if not studio:
            model.geom_rgba[model.geom("floor").id, :3] = [0.52, 0.59, 0.63]
    else:
        model = visuals(load(name), ".06 .46 .52" if name == "ffr_aegis_ultra" else ".12 .37 .81")
    if [model.joint(i).name for i in range(1, model.njnt)] != [
        physics.joint(i).name for i in range(1, physics.njnt)
    ]:
        raise ValueError("Playback order mismatch")
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation = 112, -22 if studio else -14
    cam.distance = (0.9 if name.startswith("l2") else 0.78) / (
        2 * np.tan(np.deg2rad(model.vis.global_.fovy) / 2)
    )
    renderer = stack.enter_context(mj.Renderer(model, width=W, height=H))

    def frame(q, sim=None):
        data.qpos[:] = q
        mj.mj_forward(model, data)
        if sim is None:
            cam.azimuth = -101
            cam.lookat[:] = [q[0], q[1], 0.20]
        else:
            cam.azimuth = 112
            cam.lookat[:] = [q[0] + (0.06 if studio else 0.10), q[1], q[2] * (0.7 if studio else 0.73)]
        renderer.update_scene(data, camera=cam)
        if sim is None:
            return Image.fromarray(renderer.render())
        scene = renderer.scene
        # Reuse only the fixed terrain transforms. Visual models never run physics.
        for i in range(sim.model.body_geomnum[0]):
            g = sim.model.geom(i)
            if not g.name.startswith("terrain_"):
                continue
            color = np.array([0.23, 0.52 + 0.06 * (i % 2), 0.61, 1], np.float32)
            mj.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mj.mjtGeom.mjGEOM_BOX,
                g.size,
                sim.data.geom_xpos[i],
                sim.data.geom_xmat[i],
                color,
            )
            scene.ngeom += 1
        for x in np.arange(-0.75, 4, 0.25):
            for y in (-0.55, 0.55):
                pos = np.array([x, y, sim.terrain.height(x)])
                mj.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mj.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, 0.013),
                    pos,
                    np.eye(3).ravel(),
                    np.array([0.96, 0.74, 0.25, 1], np.float32),
                )
                scene.ngeom += 1
        return Image.fromarray(renderer.render())

    return frame


def film(path, seed, wheel_path=None):
    point = Actor(path)
    rolling = Actor(wheel_path) if wheel_path else point
    actors = [point, point, point, rolling]
    if not all(n in a.profiles for n, a in zip(PROFILES, actors)):
        raise ValueError(
            "Provide a shared checkpoint or a point checkpoint plus --wheel-checkpoint"
        )
    stage = "M7" if wheel_path else "M6"
    suffix = "_split" if wheel_path else ""
    output = path.with_name(f"{path.stem}{suffix}_{seed}.mp4")
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    small = ImageFont.truetype("DejaVuSans.ttf", 18)
    with ExitStack() as stack:
        ff = stack.enter_context(
            subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "1280x768",
                    "-r",
                    "25",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "4",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(output),
                ],
                stdin=subprocess.PIPE,
            )
        )
        views = []
        for kind, size, label in CASES:
            trials = [
                rollout(name, kind, size, seed, actor) for name, actor in zip(PROFILES, actors)
            ]
            if not views:
                views = [view(n, s.model, stack) for n, (_, s) in zip(PROFILES, trials)]
            print(label, [s.reason or "pass" for _, s in trials], flush=True)
            for tick in [*range(0, 245, 2), 245]:
                image = Image.new("RGB", (1280, 768), NAVY)
                draw = ImageDraw.Draw(image)
                draw.text(
                    (16, 14),
                    f"QuadMimic   /   {stage}     +     " + label,
                    font=title,
                    fill="white",
                )
                draw.text(
                    (1262, 17),
                    f"MuJoCo    |    PPO residual    |    seed {seed}    |    {tick / 50:.2f} s",
                    font=small,
                    fill="white",
                    anchor="ra",
                )
                for i, (poses, sim) in enumerate(trials):
                    x = i % 2 * W
                    y = 56 + i // 2 * (H + 44)
                    q = poses[min(tick, len(poses) - 1)]
                    image.paste(views[i](q, sim), (x, y + 44))
                    state = "DRIVE" if tick < 175 else "BRAKE"
                    color = "#a7cbff"
                    if tick >= sim.tick:
                        state = "PASS" if sim.passed else "STOP: " + sim.reason.upper()
                        color = "#69efd0" if sim.passed else "#ffb889"
                    draw.text((x + 16, y + 8), NAMES[i], font=title, fill="white")
                    draw.text(
                        (x + W - 18, y + 11),
                        f"x {q[0]:.2f} m     {state}",
                        font=small,
                        fill=color,
                        anchor="ra",
                    )
                draw.line((640, 56, 640, 768), width=2, fill=NAVY)
                if tick == 124:
                    image.save(output.with_suffix(f".{kind}.png"))
                for _ in range(22 if tick == 245 else 1):
                    ff.stdin.write(image.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Video encoding failed")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--wheel-checkpoint", type=Path, help="Use a separate residual for L2 Ultra"
    )
    parser.add_argument("--seed", type=int, default=910001)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    ensure_inputs(args.fetch, "visuals.sha256")
    film(args.checkpoint, args.seed, args.wheel_checkpoint)
