"""Optional studio replay of a verified three-profile CPU quickstart run."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .catalog import LEGS, load
from .contract import HZ, policy_names, sha
from .film import font
from .fleet_film import BLUE, INK, MINT, encoder
from .gait import OUT
from .m6_film import H, W, view
from .pd_baseline import build
from .quick_preview import Panel, phase
from .quickstart import PROFILES, verify_run
from .sources import ensure_inputs

PANEL = 484
SIZE = (3 * PANEL, H + 206)


def panels(folder, stack, fetch):
    report = verify_run(folder)
    if set(report["robots"]) != set(PROFILES) or not report["passed"]:
        raise ValueError("A passing three-profile quickstart run is required")
    ensure_inputs(fetch)
    ensure_inputs(fetch, "genisom.sha256", profile="genisom_l2")
    ensure_inputs(fetch, "visuals.sha256")
    OUT.mkdir(exist_ok=True, parents=True)
    result = []
    for name in PROFILES:
        cfg = load(name)
        model, digest = build(cfg)
        record = report["robots"][name]
        if (
            digest != record["urdf_sha256"]
            or policy_names(cfg, model) != record["native_joints"]
            or record["replay_sha256"] != sha(folder / f"{name}.npz")
            or not record["checks"]["nominal"]["routine"]["passed"]
        ):
            raise ValueError(f"Unverified actor replay for {name}")
        panel = Panel(folder, model, cfg)
        if not np.isfinite(panel.q).all() or not np.isfinite(panel.loads).all():
            raise ValueError("Nonfinite replay")
        result.append((panel, view(name, model, stack, studio=True)))
    first = result[0][0]
    if any(p.windows != first.windows or len(p.q) != len(first.q) for p, _ in result):
        raise ValueError("Replays are not synchronized")
    return result


def frame(trials, i):
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image)
    width = SIZE[0]
    first = trials[0][0]
    draw.text((18, 13), "QuadMimic", font=font(35, "Black"), fill=MINT)
    draw.text((230, 17), "One Policy, Many Skills.", font=font(30), fill="white")
    draw.text(
        (width - 18, 22),
        "One ONNX   /   Three robots   /   MuJoCo",
        font=font(23),
        fill=BLUE,
        anchor="ra",
    )
    for j, (panel, render) in enumerate(trials):
        x = j * PANEL
        draw.text((x + 18, 73), panel.name, font=font(26, "Black"), fill="white")
        draw.text(
            (x + PANEL - 18, 79),
            f"Height   {panel.q[i, 2]:.2f} m",
            anchor="ra",
            font=font(19),
            fill="#ccd8e2",
        )
        pad = (W - PANEL) // 2 + 2
        image.paste(render(panel.q[i]).crop((pad, 0, W - pad, H)), (x + 2, 112))
        for k, leg in enumerate(LEGS):
            u = x + 196 + 72 * k
            color = MINT if i and panel.loads[i - 1, k] > 1 else "#51667a"
            draw.ellipse((u, H + 131, u + 12, H + 143), fill=color)
            draw.text((u + 20, H + 125), leg, font=font(19), fill="white")
        draw.text((x + 18, H + 125), "Foot load > 1 N", font=font(19), fill=BLUE)
    draw.rectangle((0, H + 163, width - 1, H + 167), fill="#354559")
    draw.rectangle(
        (0, H + 163, int(width * (i + 1) / len(first.q)), H + 167), fill=MINT
    )
    draw.text((18, H + 171), phase(first.windows, i), font=font(23, "Black"), fill=MINT)
    draw.text(
        (width - 18, H + 171),
        f"{i / HZ:.2f} s    /    {len(first.q) / HZ:.2f} s",
        anchor="ra",
        font=font(22),
        fill="white",
    )
    return image


def render_film(folder, output, fetch=False):
    with ExitStack() as stack:
        trials = panels(folder, stack, fetch)
        ff = stack.enter_context(encoder(output, *SIZE, fps=HZ // 2))
        for i in range(0, len(trials[0][0].q), 2):
            image = frame(trials, i)
            if i == 2 * (sum(trials[0][0].windows["offer"]) // 4):
                image.save(output.with_suffix(".png"))
            ff.stdin.write(image.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    render_film(args.folder, args.output, args.fetch)
