"""Render the 30 s release cut from measured MuJoCo states, never targets."""

import argparse
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .catalog import load
from .film import font, visuals
from .gait import OUT, ROBOTS
from .sources import ensure_inputs
from .world import digest

INK = "#102334"
MINT = "#51e6bb"
W, H = 1280, 548
CUTS = (0, 197, 290, 460, 750)


def read(folder, name, actor):
    if digest(folder / "actor.onnx") != actor:
        raise ValueError("Actor changed")
    if name in ("jump", "recover_left"):
        report = json.loads((folder / "sequences.json").read_text())
        row = next(r for r in report["sequences"] if r["skill"] == name and r["seed"] == 0)
        if not row["passed"] or report["actor"] != actor:
            raise ValueError("Missing passing sequence")
        path = folder / f"{name}_sequence.npz"
    else:
        report = json.loads((folder / "gate.json").read_text())
        path = folder / f"{name}_replay.npz"
        row = report["clips"][name]
        if (
            not row["passed"]
            or digest(path) != row["replay_sha256"]
            or report["actor_sha256"] != actor
        ):
            raise ValueError("Stale replay")
    with np.load(path) as data:
        return data["qpos"]


class Studio:
    def __init__(self, stack, robot, width):
        self.model = visuals(load(robot), ".01 .59 .43" if robot == ROBOTS[0] else ".07 .32 .88")
        self.model.vis.global_.offwidth = W
        self.model.vis.quality.shadowsize = 2048
        self.d = mj.MjData(self.model)
        self.renderer = stack.enter_context(mj.Renderer(self.model, height=H, width=width))
        self.cam = mj.MjvCamera()

    def shot(self, qs, t, angle, distance, elevation=-14, height=0.215):
        self.d.qpos[:] = qs[t]
        mj.mj_forward(self.model, self.d)
        self.cam.elevation = elevation
        self.cam.azimuth = angle
        self.cam.distance = distance
        xy = qs[max(t - 8, 0) : t + 9, :2].mean(0)
        self.cam.lookat[:] = [*xy, height]
        self.renderer.update_scene(self.d, camera=self.cam)
        return Image.fromarray(self.renderer.render())


def render(stack, folder):
    go = OUT.with_name("skills") / "go2"
    actor = digest(folder / "actor.onnx")
    jump, offer, rise, routine = [
        read(folder, k, actor) for k in ("jump", "offer", "recover_left", "routine")
    ]
    other = read(go, "routine", digest(go / "actor.onnx"))
    if [len(q) for q in [jump, offer, rise, routine, other]] != [538, 187, 340, 694, 694]:
        raise ValueError("Expected the M10 nominal sequences")
    full = Studio(stack, ROBOTS[0], W)
    left = Studio(stack, ROBOTS[0], W // 2)
    right = Studio(stack, ROBOTS[1], W // 2)
    for i in range(750):
        canvas = Image.new("RGB", (1280, 720), INK)
        dr = ImageDraw.Draw(canvas)

        def text(x, y, value, sz, color="white", weight="Bold", anchor="lm"):
            dr.text((x, y), value, fill=color, font=font(sz, weight), anchor=anchor)

        text(34, 35, "QuadMimic", 33, MINT, "Black")
        text(235, 36, "One Policy, Many Skills.", 25)
        text(1246, 36, "MuJoCo   /   ONNX   /   50 Hz", 21, "#b6c8d8", "Bold", "rm")
        if i < 197:
            t = 70 + 2 * i
            canvas.paste(full.shot(jump, t, 117 - i * 0.095, 1.84, -22, 0.28), (0, 72))
            title = "Walk" if t < 200 else "Jump" if t < 311 else "Resume walking"
            detail = (
                "Single Aegis policy"
                if t < 200
                else "0.29 s airborne"
                if 237 <= t < 311
                else "Continuous control"
            )
        elif i < 290:
            t = 2 * (i - 197)
            canvas.paste(full.shot(offer, t, 145 - 0.20 * (i - 197), 1.51, -23), (0, 72))
            title, detail = "Offer a paw", "Three-foot balance"
        elif i < 460:
            t = 2 * (i - 290)
            canvas.paste(full.shot(rise, t, 127 - 0.18 * (i - 290), 1.62, -21), (0, 72))
            title = "Side recovery" if t < 140 else "Back to walking"
            detail = (
                "New start: lying on one side"
                if t < 140
                else "Same policy, no reset after recovery"
            )
        else:
            t = 114 + 2 * (i - 460)
            # Track heading during the turning exit, keeping the raised paw visible.
            for j, (studio, q, label) in enumerate(
                [(left, routine, "Aegis"), (right, other, "Go2")]
            ):
                w, x, y, z = q[t, 3:7]
                yaw = np.rad2deg(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
                canvas.paste(studio.shot(q, t, 141 + yaw, 1.96, -23), (640 * j, 72))
                text(640 * j + 26, 108, label, 26, INK, "Heavy")
            dr.line((639, 72, 639, 619), INK, 3)
            title = "Two robots, one routine"
            detail = "Robot-specific policies"
        if i < 460:
            text(34, 110, "Aegis   /   skills10", 22, INK, "Heavy")
        text(34, 667, title, 32, "white", "Heavy")
        if i >= 460:
            text(1246, 651, detail, 19, "#b6c8d8", "Bold", "rm")
            text(1246, 682, "github.com/nipan1986-sketch/QuadMimic", 23, MINT, "Heavy", "rm")
        else:
            text(1246, 666, detail, 23, "#cddfe9", "Bold", "rm")
        for a, b in zip(CUTS, CUTS[1:]):
            x0, x1 = int(a * 1280 / 750), int(b * 1280 / 750) - 3
            dr.rectangle((x0, 713, x1, 719), "#355065")
            if i >= a:
                dr.rectangle((x0, 713, min(x1, int((i + 1) * 1280 / 750)), 719), MINT)
        yield canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--actor-dir", type=Path, default=OUT.with_name("world") / ROBOTS[0] / "runs/skills10"
    )
    p.add_argument("--out", type=Path, default=Path("media/quadmimic-30s.mp4"))
    args = p.parse_args()
    ensure_inputs(args.fetch)
    ensure_inputs(args.fetch, "visuals.sha256")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.out),
    ]
    with ExitStack() as stack, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, frame in enumerate(render(stack, args.actor_dir)):
            if i in (35, 85, 237, 313, 599, 710):
                frame.save(args.actor_dir / f"preview-{i}.jpg", quality=93)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
