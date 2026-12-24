"""Render the scripted 32 ms CPU lab replay; captions use measured rollout data."""

from pathlib import Path

import mujoco as mj
from PIL import Image, ImageDraw

from .catalog import load
from .contract import policy_names
from .drive_eval import simulate
from .film import NAVY, font, visuals
from .pd_baseline import build
from .sources import ensure_inputs

PANELS = (
    ("recover_left", "Left recovery", 155),
    ("jump", "Jump", 115),
    ("recover_right", "Right recovery", 205),
)
W, H = 340, 262


def main():
    ensure_inputs(False, profile="ffr_aegis_ultra")
    cfg = load("ffr_aegis_ultra")
    model, _ = build(cfg)
    policy_names(cfg, model)
    template = Image.new("RGB", (3 * W, H + 138), NAVY)
    draw = ImageDraw.Draw(template)
    draw.text(
        (20, 12),
        "AEGIS   /   COMMAND DELAY LAB",
        font=font(19, "Black"),
        fill="#70e7c8",
    )
    draw.text(
        (3 * W - 20, 12),
        "MuJoCo    /    Scripted    /    32 ms delay",
        font=font(18),
        anchor="ra",
        fill="white",
    )
    trajectories = []
    for col, (skill, label, _) in enumerate(PANELS):
        baseline, _ = simulate(cfg, model, skill, 0, 1.0)
        row, frames = simulate(cfg, model, skill, 32, 1.0)
        if not (baseline["passed"] and row["passed"]):
            raise ValueError(f"Check drive_eval before rendering {skill}")
        trajectories.append(frames["qpos"])
        x = col * W + W // 2
        draw.text((x, H + 66), label, font=font(23, "Black"), fill="white", anchor="mm")
        before, after = (round(r["stable_end_s"] * 1000) for r in (baseline, row))
        draw.text(
            (x, H + 94),
            f"Settled at end: {before} to {after} ms",
            anchor="mm",
            font=font(17),
            fill="#70e7c8",
        )
        draw.text(
            (x, H + 117),
            "0 ms vs 32 ms delay",
            font=font(15),
            fill="#b8c9d6",
            anchor="mm",
        )

    scene = visuals(cfg, ".02 .55 .45")
    data = mj.MjData(scene)
    camera = mj.MjvCamera()
    camera.distance, camera.elevation = 1.8, -19
    images = []
    with mj.Renderer(scene, height=H, width=W) as renderer:
        for tick in range(0, max(map(len, trajectories)), 2):
            frame = template.copy()
            for col, sequence in enumerate(trajectories):
                q = sequence[min(tick, len(sequence) - 1)]
                data.qpos[:] = q
                mj.mj_forward(scene, data)
                camera.azimuth = PANELS[col][2]
                camera.lookat[:] = [*q[:2], 0.32 if col == 1 else 0.21]
                renderer.update_scene(data, camera=camera)
                frame.paste(Image.fromarray(renderer.render()), (col * W, 45))
            images.append(frame)
    images[0].save(
        Path("media/drive-lab.gif"),
        save_all=True,
        append_images=images[1:],
        duration=40,
        loop=0,
    )


if __name__ == "__main__":
    main()
