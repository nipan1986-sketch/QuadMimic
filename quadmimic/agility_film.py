"""Render two slices of nominal M10 closed-loop recordings at real time."""

import argparse
import json
from pathlib import Path

from .film import Image, ImageDraw, font, load, mj, np, visuals
from .world import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("gif", type=Path)
    args = parser.parse_args()
    report = json.loads((args.run / "sequences.json").read_text())
    if report["actor"] != digest(args.run / "actor.onnx"):
        raise ValueError("Wrong actor")
    model = visuals(load("ffr_aegis_ultra"), ".02 .55 .45")
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = -114, -17, 1.76
    tracks = []
    for name, start in [("recover_left", 0), ("jump", 150)]:
        row = next(
            item for item in report["sequences"] if item["skill"] == name and item["seed"] == 0
        )
        if not row["passed"]:
            raise ValueError("Expected nominal sequence to pass")
        with np.load(args.run / f"{name}_sequence.npz") as seq:
            tracks.append(seq["qpos"][start : start + 260])
    frames = []
    with mj.Renderer(model, width=448, height=320) as renderer:
        for i in range(0, 260, 2):
            canvas = Image.new("RGB", (900, 404), "#112333")
            draw = ImageDraw.Draw(canvas)
            draw.text((18, 12), "QuadMimic    /    One Aegis policy", font=font(22), fill="white")
            draw.text(
                (880, 23),
                "MuJoCo    /    ONNX    /    50 Hz",
                font=font(16),
                anchor="rm",
                fill="#8ee6da",
            )
            for j, (q, label) in enumerate(
                zip(tracks, ("Side recovery to walk", "Walk, jump and resume"))
            ):
                data.qpos[:] = q[i]
                mj.mj_forward(model, data)
                camera.lookat[:] = [*q[max(i - 10, 0) : i + 11, :2].mean(axis=0), 0.235]
                renderer.update_scene(data, camera=camera)
                canvas.paste(Image.fromarray(renderer.render()), (452 * j, 48))
                draw.text((452 * j + 15, 375), label, font=font(18), fill="white")
            frames.append(canvas.quantize(colors=96))
    frames[0].save(args.gif, save_all=True, append_images=frames[1:], loop=0, duration=40)


if __name__ == "__main__":
    main()
