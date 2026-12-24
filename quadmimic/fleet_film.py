"""Matched M6 rollouts for the four-panel feature or five-profile comparison."""

import argparse
import hashlib
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .film import font
from .m6_eval import Actor
from .m6_film import NAVY, H, W, rollout, view

NAMES = {
    "ffr_aegis_ultra": "Aegis",
    "go2": "Go2",
    "l2f": "L2F",
    "l2": "L2",
    "l2_ultra": "L2 Ultra",
}
SCENES = (("slope", 7, "7° incline"), ("rough", 0.032, "32 mm ridges"))
MINT, BLUE, INK = "#68e6c6", "#9ecbff", "#08121c"
FEATURE = ("ffr_aegis_ultra", "go2", "l2f", "l2")
SIZES = {"four": (2 * W, 832), "five": (3 * W, 960)}


def compose_four(shots, views, tick, number, terrain):
    width, height = SIZES["four"]
    canvas = Image.new("RGB", (width, height), INK)
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 10), "QuadMimic", font=font(32, "Black"), fill=MINT)
    draw.text((216, 16), "MuJoCo  /  Matched trials", font=font(23), fill="white")
    draw.text(
        (width - 18, 11),
        f"0{number}   /   02      {terrain}",
        font=font(29, "Black"),
        anchor="ra",
        fill=MINT,
    )
    for i, (robot, (poses, sim), render) in enumerate(
        zip(FEATURE, shots, views, strict=True)
    ):
        x, y = i % 2 * W, 58 + i // 2 * (H + 42)
        label = "L2W" if robot == "l2" else NAMES[robot]
        feet, color = ("WHEELS", BLUE) if robot == "l2" else ("POINT FEET", MINT)
        draw.rectangle((x + 2, y, x + W - 3, y + 39), fill=NAVY)
        draw.text((x + 16, y + 4), label, font=font(24, "Black"), fill="white")
        draw.text((x + 112, y + 10), feet, font=font(16), fill=color)
        dx = poses[tick][0] - poses[0][0]
        draw.text(
            (x + W - 16, y + 6),
            f"x   {dx:+.2f} m",
            anchor="ra",
            font=font(21),
            fill="white",
        )
        frame = render(poses[tick], sim)
        canvas.paste(frame.crop((2, 0, W - 2, H)), (x + 2, y + 40))

    sim = shots[0][1]
    span = width - 36
    draw.rectangle((18, 775, width - 18, 780), fill="#35455a")
    draw.rectangle((18, 775, 18 + int(span * tick / 245), 780), fill=MINT)
    events = (
        (0, "Drive"),
        (sim.onset, f"Push   {abs(sim.push):.1f} N"),
        (175, "Brake"),
    )
    for start, label in events:
        x = 18 + int(span * start / 245)
        draw.rectangle((x, 771, x + 2, 785), fill="white")
        draw.text(
            (x, 793), label, font=font(21), fill=MINT if tick >= start else "#a2b5c6"
        )
    draw.text(
        (width - 18, 793),
        f"{tick / 50:.2f}  /  4.90 s",
        font=font(21),
        anchor="ra",
        fill="white",
    )
    return canvas


def compose(shots, views, tick, number, terrain, seed):
    canvas = Image.new("RGB", (1920, 960), INK)
    draw = ImageDraw.Draw(canvas)
    draw.text((26, 18), "QuadMimic", font=font(38, "Black"), fill=MINT)
    draw.text((245, 21), "One Policy, Many Skills.", font=font(34), fill="white")
    draw.text(
        (1890, 26),
        f"0{number}  /  02      {terrain}",
        font=font(29),
        anchor="ra",
        fill=MINT,
    )
    for i, ((poses, sim), render, name) in enumerate(zip(shots, views, NAMES.values())):
        x, y = i % 3 * W, 86 + i // 3 * (H + 66)
        draw.rectangle((x + 2, y, x + W - 3, y + H + 61), fill=NAVY)
        draw.text((x + 20, y + 11), name, font=font(28, "Black"), fill="white")
        kind = "POINT FEET" if i < 3 else "WHEELS"
        draw.text(
            (x + W - 20, y + 19),
            kind,
            font=font(18),
            anchor="ra",
            fill=MINT if i < 3 else BLUE,
        )
        image = render(poses[tick], sim)
        canvas.paste(image.crop((2, 0, W - 2, H)), (x + 2, y + 53))

    sim = shots[0][1]
    x, y = 2 * W + 32, 86 + H + 86
    draw.text((x, y), "CLOSED-LOOP MUJOCO", font=font(22, "Black"), fill=BLUE)
    draw.text((x, y + 45), "Five robot profiles", font=font(42, "Black"), fill="white")
    for i, line in enumerate(
        (
            "PPO residuals over profile controllers",
            f"Command delay      {sim.delay} ms",
            f"Lateral push            {abs(sim.push):.1f} N for 100 ms",
            f"Ground friction        {sim.friction:.2f}",
            f"Matched seed         {seed}",
        )
    ):
        draw.text((x, y + 119 + i * 41), line, font=font(24), fill="#c6d2df")
    draw.rectangle((24, 861, 1896, 868), fill="#35455a")
    draw.rectangle((24, 861, 24 + int(1872 * tick / 245), 868), fill=MINT)
    for start, label in ((0, "Drive"), (sim.onset, "Push"), (175, "Brake")):
        x = 24 + int(1872 * start / 245)
        draw.rectangle((x, 857, x + 3, 875), fill="white")
        draw.text(
            (x, 887),
            f"{label}   {start / 50:.2f} s",
            font=font(25),
            fill=MINT if tick >= start else "#a2b5c6",
        )
    draw.text(
        (1896, 885),
        f"{tick / 50:.2f}  /  4.90 s",
        font=font(26),
        fill="white",
        anchor="ra",
    )
    return canvas


def encoder(output, width, height, fps=25):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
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
            str(output),
        ],
        stdin=subprocess.PIPE,
    )


def render_fleet(shared, standard, output, seed, layout="five"):
    width, height = SIZES[layout]
    profiles = FEATURE if layout == "four" else tuple(NAMES)
    actors = {"shared": Actor(shared), "l2": Actor(standard)}
    assigned = {p: "l2" if p == "l2" else "shared" for p in profiles}
    report = {
        "mujoco": mj.__version__,
        "seed": seed,
        "hardware": False,
        "layout": layout,
        "residual_by_profile": assigned,
        "sha256": {
            k: hashlib.sha256(p.read_bytes()).hexdigest()
            for k, p in (("shared", shared), ("l2", standard))
        },
        "scenes": {},
    }
    scenes = []
    for kind, size, label in SCENES:
        trials = [rollout(n, kind, size, seed, actors[assigned[n]]) for n in profiles]
        rows = {}
        for name, (poses, sim) in zip(profiles, trials, strict=True):
            if not sim.passed or len(poses) != 246 or not np.isfinite(poses).all():
                raise ValueError(f"{name}/{kind}: incomplete rollout or {sim.reason}")
            rows[name] = {
                "dx_m": float(poses[-1][0] - poses[0][0]),
                "stop_span_m": float(np.linalg.norm(np.ptp(sim.tail, axis=0))),
                "delay_ms": sim.delay,
                "push_n": sim.push,
                "onset_tick": sim.onset,
                "friction": sim.friction,
                "passed": True,
            }
        if len({(s.delay, s.push, s.onset, s.friction) for _, s in trials}) != 1:
            raise ValueError("The profiles did not receive matched conditions")
        report["scenes"][label] = rows
        scenes.append((label, trials))

    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        views = [
            view(n, s.model, stack, studio=layout == "four")
            for n, (_, s) in zip(profiles, scenes[0][1], strict=True)
        ]
        ff = stack.enter_context(encoder(output, width, height))
        for i, (label, shots) in enumerate(scenes, 1):
            for tick in [*range(0, 245, 2), 245]:
                frame = (
                    compose_four(shots, views, tick, i, label)
                    if layout == "four"
                    else compose(shots, views, tick, i, label, seed)
                )
                if tick == 120:
                    frame.save(output.with_suffix(f".{i}.png"))
                pixels = frame.tobytes()
                for _ in range(27 if tick == 245 else 1):
                    ff.stdin.write(pixels)
            print(label, flush=True)
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Encoding failed")
    output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared", type=Path)
    parser.add_argument("standard", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=910001)
    parser.add_argument("--layout", choices=SIZES, default="five")
    args = parser.parse_args()
    render_fleet(args.shared, args.standard, args.output, args.seed, args.layout)
