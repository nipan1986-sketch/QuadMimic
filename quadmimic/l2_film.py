"""Render the two official controllers under a common sequence of requests."""

import subprocess
from contextlib import ExitStack

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import genisom, wheel
from .gait import OUT, RATE
from .live import Library, Session
from .terrain import Terrain

W, H = 640, 480
EVENTS = {0: "stand", 25: "walk", 120: "fast", 205: "left", 300: "right", 395: "stand"}


def view(name, physics, stack):
    model = genisom.display_model(name, physics)
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 1.53, 122, -18
    renderer = stack.enter_context(mj.Renderer(model, width=W, height=H))
    floor = model.geom("floor").id
    model.geom_size[floor, :2] = 20.0
    model.geom_rgba[floor, :3] = [0.48, 0.53, 0.61]
    model.vis.headlight.diffuse[:] = 0.63

    def frame(q):
        data.qpos[:] = q
        mj.mj_forward(model, data)
        camera.lookat[:] = [q[0] + 0.04, q[1], q[2] * 0.65]
        renderer.update_scene(data, camera=camera)
        # Fixed ground marks make travel visible with a following camera.
        scene = renderer.scene
        for x in range(-7, 19):
            for y in range(-8, 13):
                geom = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(
                    geom,
                    mj.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, 0.007),
                    np.array([x * 0.4, y * 0.4, 0.0]),
                    np.eye(3).ravel(),
                    np.array([0.52, 0.60, 0.71, 1.0], np.float32),
                )
                scene.ngeom += 1
        return Image.fromarray(renderer.render())

    return frame


def main():
    point = Session(Library("l2f"))
    lib = wheel.Chassis(Terrain("flat", 0))
    rolling = wheel.Rolling(lib, wheel.load_weights(lib))
    folder = OUT.with_name("genisom")
    folder.mkdir(exist_ok=True)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 25)
    text = ImageFont.truetype("DejaVuSans.ttf", 20)
    with ExitStack() as stack:
        left = view("l2f", point.plant.model, stack)
        right = view("l2_ultra", lib.model, stack)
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
                    "1280x624",
                    "-r",
                    "25",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "3",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(folder / "l2-pair.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        )
        for tick in range(480):
            if tick in EVENTS:
                label = EVENTS[tick]
                point.plan.command(label)
                rolling.command(label)
            point.step()
            rolling.step()
            if tick % 2:
                continue
            image = Image.new("RGB", (2 * W, H + 144), "#132134")
            draw = ImageDraw.Draw(image)
            draw.text((24, 14), "QuadMimic   /   MuJoCo", font=title, fill="white")
            draw.text(
                (1250, 17),
                f"REQUEST   {label.upper()}      |      {tick / RATE:.2f} s",
                font=text,
                fill="white",
                anchor="ra",
            )
            for i, (render, name, d, ctrl, color) in enumerate(
                [
                    (
                        left,
                        "L2F   /   Point feet",
                        point.plant.data,
                        "12 joint targets   +   ONNX tracking",
                        "#65edd0",
                    ),
                    (
                        right,
                        "L2 Ultra   /   Wheels",
                        rolling.data,
                        "12 joint targets   +   4 wheel rates",
                        "#9bc8ff",
                    ),
                ]
            ):
                x = i * W
                draw.text((x + 24, 66), name, font=title, fill=color)
                image.paste(render(d.qpos), (x, 104))
                draw.text((x + 24, 591), ctrl, font=text, fill=color)
            draw.line((W, 58, W, H + 144), fill="#465465", width=2)
            if tick == 90:
                image.save(folder / "l2-pair.png")
            ff.stdin.write(image.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Video encoder failed")


if __name__ == "__main__":
    main()
