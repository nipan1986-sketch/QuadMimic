"""Thirty seconds of verified three-profile CPU trajectories at simulation speed."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .contract import HZ, sha
from .film import font
from .fleet_film import BLUE, INK, MINT, encoder
from .m6_film import H, W
from .quick_film import PANEL, panels
from .quick_preview import phase
from .quickstart import PROFILES, verify_run

# The clips are separate nominal trials. Times are measured 50 Hz state indices.
SHOTS = (
    ("jump", 100, 542, "Walk, jump and resume"),
    ("recover_left", 0, 364, "Start on the left side, recover and walk"),
    ("routine", 0, 694, "Crouch, rise and offer a paw"),
)
SIZE = (PANEL * len(PROFILES), H + 286)
GRAY = "#445c70"


def motions(folder, report, views, shot):
    skill, start, stop, _ = shot
    if not report.get("agility") or not report["passed"]:
        raise ValueError("Expected a passing --agility run")
    recordings = []
    for name, (panel, renderer) in zip(PROFILES, views, strict=True):
        row = report["robots"][name]["checks"]["nominal"][skill]
        if not row["passed"]:
            raise ValueError(f"{name}: failed {skill} trial")
        if skill == "routine":
            q = panel.q
            metric = f"Tripod support   {row['skills']['tripod_s']:.2f} s"
        else:
            path = folder / f"{name}_{skill}.npz"
            if sha(path) != row["replay_sha256"]:
                raise ValueError(f"Replay mismatch: {path}")
            with np.load(path, allow_pickle=False) as clip:
                q = clip["qpos"]
                walk = int(clip["walk_frames"])
                n = int(clip["motion_frames"])
                if (int(clip["fps"]), walk, n) != (
                    HZ,
                    200,
                    143 if skill == "jump" else 165,
                ):
                    raise ValueError("Unexpected sequence timing")
                if len(q) != n + (2 if skill == "jump" else 1) * walk:
                    raise ValueError("Incomplete sequence")
            metric = (
                f"Air time   {row['air_s'] * 1000:.0f} ms"
                if skill == "jump"
                else f"Stable stance   {row['stable_end_s']:.2f} s"
            )
        if q.shape[1:] != (19,) or len(q) < stop or not np.isfinite(q).all():
            raise ValueError("Expected finite 12-DoF poses")
        recordings.append((panel, renderer, q[start:stop], metric))
    return recordings


def caption(skill, i, windows):
    if skill == "routine":
        return phase(windows, i)
    if skill == "recover_left":
        return "Side recovery" if i < 165 else "Walk away"
    return "Approach" if i < 200 else "Jump and settle" if i < 343 else "Resume walk"


def frame(recordings, number, i, elapsed):
    skill, start, _, title = SHOTS[number]
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image)
    width, height = SIZE
    draw.text((18, 12), "QuadMimic", font=font(35, "Black"), fill=MINT)
    draw.text((230, 16), "One Policy, Many Skills.", font=font(30), fill="white")
    draw.text(
        (width - 18, 22),
        "One ONNX   /   Three robots   /   MuJoCo",
        font=font(23),
        fill=BLUE,
        anchor="ra",
    )
    draw.text(
        (18, 68), f"Trial 0{number + 1}   /   03", font=font(24, "Black"), fill=MINT
    )
    draw.text((230, 67), title, font=font(25), fill="white")
    draw.text(
        (width - 18, 70),
        "Independent starts   /   Real time",
        font=font(21),
        fill=BLUE,
        anchor="ra",
    )
    for j, (panel, render, q, metric) in enumerate(recordings):
        x = j * PANEL
        draw.rectangle((x + 2, 112, x + PANEL - 3, 155), fill="#162938")
        draw.text((x + 16, 118), panel.name, font=font(25, "Black"), fill="white")
        draw.text((x + PANEL - 16, 123), metric, anchor="ra", font=font(20), fill=MINT)
        pad = (W - PANEL) // 2 + 2
        image.paste(render(q[i]).crop((pad, 0, W - pad, H)), (x + 2, 156))
        draw.text((x + 16, H + 174), "Base height", font=font(18), fill=BLUE)
        draw.text(
            (x + 16, H + 195), f"{q[i, 2]:.2f} m", font=font(21, "Black"), fill="white"
        )
        xs = np.linspace(x + 142, x + PANEL - 17, len(q))
        heights = list(zip(xs, H + 223 - 119 * q[:, 2]))
        draw.line(heights, fill=GRAY, width=2)
        draw.line(heights[: i + 1], fill=MINT, width=3)
        u, v = heights[i]
        draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill="white")
    draw.rectangle((0, height - 48, width - 1, height - 45), fill=GRAY)
    draw.rectangle(
        (0, height - 48, int(width * (elapsed + 2) / (HZ * 30)), height - 45), fill=MINT
    )
    label = caption(skill, start + i, recordings[0][0].windows)
    draw.text((18, height - 38), label, font=font(23, "Black"), fill=MINT)
    draw.text(
        (width - 18, height - 38),
        f"{elapsed / HZ:05.2f} s    /    30.00 s",
        font=font(22),
        fill="white",
        anchor="ra",
    )
    return image


def render(folder, output, fetch):
    report = verify_run(folder)
    if output.exists() or output.with_suffix(".png").exists():
        raise FileExistsError("Choose a new output filename")
    with ExitStack() as stack:
        views = panels(folder, stack, fetch)
        trials = [motions(folder, report, views, shot) for shot in SHOTS]
        ff = stack.enter_context(encoder(output, *SIZE, fps=HZ // 2))
        elapsed = 0
        for number, shot in enumerate(trials):
            for i in range(0, len(shot[0][2]), 2):
                image = frame(shot, number, i, elapsed)
                if elapsed == 144:
                    image.save(output.with_suffix(".png"))
                ff.stdin.write(image.tobytes())
                elapsed += 2
            print(SHOTS[number][0], elapsed / HZ, flush=True)
        ff.stdin.close()
        if ff.wait() or elapsed != 30 * HZ:
            raise RuntimeError("Incomplete showcase")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    render(args.folder, args.output, args.fetch)
