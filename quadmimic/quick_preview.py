"""Display-independent replay of measured MuJoCo joints and loaded feet."""

import json
from functools import lru_cache

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .catalog import LEGS
from .contract import HZ
from .gait import path_of

NAMES = {
    "ffr_aegis_ultra": ("Aegis", "#047d7b"),
    "go2": ("Go2", "#2a65c3"),
    "l2f": ("L2F", "#bd5426"),
}
INK, MINT, PAPER = "#122438", "#53e1b8", "#f3f7f9"
WIDTH, HEIGHT = 424, 322
STRIDE = 4


@lru_cache(None)
def font(size):
    return ImageFont.load_default(size=size)


def phase(windows, i):
    for end, title in (
        ("settle", "Approach"),
        ("low", "Crouch"),
        ("upright", "Rise"),
        ("ready", "Paw offer"),
        ("exit", "Walk away"),
    ):
        if i < windows[end][1]:
            return title
    raise ValueError("Replay outside skill windows")


class Panel:
    def __init__(self, folder, model, cfg, transition=None):
        suffix = f"_{transition}" if transition else ""
        self.transition = transition
        with np.load(folder / f"{cfg.name}{suffix}.npz", allow_pickle=False) as clip:
            self.q = clip["qpos"]
            if (
                int(clip["fps"]) != HZ
                or self.q.shape[1:] != (19,)
                or not np.isfinite(self.q).all()
            ):
                raise ValueError("Invalid motion replay")
            if transition:
                self.loads = None
                walk, motion = int(clip["walk_frames"]), int(clip["motion_frames"])
                start = walk if transition == "jump" else 0
                self.windows = (start, start + motion)
                if min(motion, walk) < 1 or len(self.q) != start + motion + walk:
                    raise ValueError("Incomplete transition")
            else:
                self.loads = clip["loads"]
                self.windows = json.loads(str(clip["windows"]))
                if self.loads.shape != (len(self.q), 4):
                    raise ValueError("Expected four foot loads per policy step")
        self.name, self.color = NAMES[cfg.name]
        self.model = model
        self.data = mj.MjData(model)
        self.path = path_of(self.q)
        self.joints = np.array(
            [model.joint(n).id for n in cfg.vendor_joint_names]
        ).reshape(4, 3)
        self.feet = [model.body(cfg.legs[leg][3]).id for leg in LEGS]

    def label(self, i):
        if not self.transition:
            return phase(self.windows, i)
        start, end = self.windows
        if i < start:
            return "Approach"
        if i >= end:
            return "Walk away"
        return {
            "jump": "Jump and settle",
            "recover_left": "Left recovery",
            "recover_right": "Right recovery",
        }[self.transition]

    def frame(self, i):
        d = self.data
        d.qpos[:] = self.q[i]
        mj.mj_kinematics(self.model, d)
        x, y, z, yaw = self.path[i]
        # Follow the heading while the grid stays in world coordinates.
        a = yaw + 1.42
        c, s = np.cos(a), np.sin(a)
        camera = np.array([[-s, c, 0], [0.33 * c, 0.33 * s, -0.944]])
        origin = np.array([x, y, 0.0])

        def project(p):
            xy = (np.asarray(p) - origin) @ camera.T * 432 + [WIDTH / 2 - 10, 238]
            return tuple(np.rint(xy).astype(int))

        image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
        draw = ImageDraw.Draw(image)
        for u in np.arange(-2, 6, 0.25):
            for ends in (((u, -3, 0), (u, 6, 0)), ((-3, u, 0), (6, u, 0))):
                draw.line([project(p) for p in ends], fill="#dbe5ea", width=1)
        draw.rectangle((0, 0, WIDTH, 44), fill=PAPER)
        draw.text((14, 9), self.name, fill=self.color, font=font(24))
        draw.text(
            (WIDTH - 14, 14), f"height  {z:.2f} m", anchor="ra", fill=INK, font=font(17)
        )

        def dot(p, r, color):
            u, v = p
            draw.ellipse((u - r, v - r, u + r, v + r), fill=color)

        def link(p, q, r, color):
            draw.line([p, q], fill=color, width=2 * r)
            dot(p, r, color)
            dot(q, r, color)

        joints = [[project(p) for p in leg] for leg in d.xanchor[self.joints]]
        feet = [project(p) for p in d.xpos[self.feet]]
        # qpos[i] is the state before action i; loads[i] follow that action.
        loads = self.loads[i - 1] if i and self.loads is not None else np.zeros(4)

        def leg(k, far):
            hip, thigh, knee = joints[k]
            tint = "#718598" if far else INK
            link(hip, thigh, 10, tint)
            link(thigh, knee, 10, tint if far else self.color)
            link(knee, feet[k], 6, tint)
            dot(thigh, 6, PAPER)
            dot(knee, 4, PAPER)
            dot(feet[k], 10, tint)
            if loads[k] > 1:
                dot(feet[k], 6, MINT)

        for k in (3, 1):
            leg(k, True)
        corners = d.xanchor[self.joints[[0, 1, 3, 2], 0]]
        top = [project(p + [0, 0, 0.047]) for p in corners]
        bottom = [project(p - [0, 0, 0.046]) for p in corners]
        draw.polygon([top[0], top[1], bottom[1], bottom[0]], fill=INK)
        draw.polygon([top[0], top[3], bottom[3], bottom[0]], fill=self.color)
        draw.polygon(top, fill="#cfdee6", outline=INK, width=2)
        for k in (2, 0):
            leg(k, False)

        draw.rectangle((0, HEIGHT - 38, WIDTH, HEIGHT), fill=INK)
        if self.transition:
            # The agility rollouts record poses, not per-foot loads.
            draw.text((14, HEIGHT - 27), "Base height", font=font(15), fill="white")
            points = list(
                zip(
                    np.linspace(118, WIDTH - 12, len(self.q)),
                    HEIGHT - 5 - self.q[:, 2] * 58,
                )
            )
            draw.line(points, fill="#526477", width=2)
            draw.line(points[: i + 1], fill=MINT, width=2)
            dot(points[i], 3, "white")
            return image
        draw.text(
            (14, HEIGHT - 27),
            "Foot load > 1 N" if i else "First sample",
            font=font(15),
            fill="white",
        )
        for k, name in enumerate(LEGS):
            left = WIDTH - 61 * (4 - k)
            dot((left, HEIGHT - 19), 6, MINT if loads[k] > 1 else "#526477")
            draw.text((left + 12, HEIGHT - 27), name, font=font(15), fill="white")
        return image


def render(folder, robots, transition=None):
    panels = [
        Panel(folder, model, cfg, transition) for model, cfg, _ in robots.values()
    ]
    n, windows = len(panels[0].q), panels[0].windows
    if any(len(p.q) != n or p.windows != windows for p in panels):
        raise ValueError("Robot timelines do not match")
    width = WIDTH * len(panels)
    frames = []
    for i in range(0, n, STRIDE):
        canvas = Image.new("RGB", (width, HEIGHT + 56), INK)
        draw = ImageDraw.Draw(canvas)
        draw.text((14, 11), "QuadMimic", fill=MINT, font=font(23))
        if len(panels) > 1:
            draw.text(
                (width // 2, 15),
                "One ONNX   /   CPU   /   50 Hz",
                anchor="ma",
                fill="#c8dbe8",
                font=font(16),
            )
        draw.text(
            (width - 14, 13),
            f"{panels[0].label(i)}     {i / HZ:.2f} s",
            font=font(20),
            fill="white",
            anchor="ra",
        )
        draw.rectangle((0, 47, int(width * (i + 1) / n), 50), fill=MINT)
        for j, panel in enumerate(panels):
            canvas.paste(panel.frame(i), (WIDTH * j, 54))
            if j:
                draw.line((WIDTH * j, 54, WIDTH * j, HEIGHT + 54), fill=INK, width=2)
        frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=96))
    durations = [round(1000 * min(STRIDE, n - i) / HZ) for i in range(0, n, STRIDE)]
    frames[0].save(
        folder / f"{transition or 'preview'}.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )
