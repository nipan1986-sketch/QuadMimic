"""Render M16's first paired route without rerunning or editing the physics."""
import argparse
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .contract import HZ
from .film import NAVY, font, visuals
from .gait import path_of
from .gait_eval import foot_positions
from .quickstart import prepare_profile

WIDTH, HEIGHT = 400, 300
PANELS = (("reference", "Reference", "#b4c8e4"),
          ("nominal", "Nominal training", "#ffb476"),
          ("ensemble", "After identification", "#5ce8b3"))


def render(folder):
    report = json.loads((folder/"report.json").read_text())
    model, cfg, _, identity = prepare_profile(report["robot"])
    if identity != report["identity"]:
        raise ValueError("Asset or joint order changed")
    with np.load(folder/"route.npz") as archive:
        poses = {k: archive[k] for k, _, _ in PANELS}
    n = len(poses["reference"])
    if not all(q.shape == (n, 19) and np.isfinite(q).all() for q in poses.values()):
        raise ValueError("Invalid replay")
    feet = {k: foot_positions(model, cfg, q) for k, q in poses.items()}
    seed = report["trials"][0]["seed"]
    delay = report["synthetic_test_plant"]["delay_ticks"]*2
    traces = {}
    for key in ("nominal", "ensemble"):
        foot = np.sum((feet[key]-feet["reference"])**2, axis=2).mean(axis=1)
        base = np.sum((poses[key][:, :2]-poses["reference"][:, :2])**2, axis=1)
        traces[key] = [1000*np.sqrt(np.cumsum(x)/np.arange(1, n+1)) for x in (foot, base)]
        row, = [r for r in report["trials"] if r["arm"] == key and r["seed"] == seed
                and r["delay_ms"] == delay and r["skill"] == "route"]
        np.testing.assert_allclose([v[-1] for v in traces[key]],
                                   np.array([row["foot_rmse_m"], row["xy_rmse_m"]])*1000)
    scene = visuals(cfg, ".02 .53 .47")
    data, cam = mj.MjData(scene), mj.MjvCamera()
    cam.distance, cam.elevation = 1.64, -21
    yaw = path_of(poses["reference"])[:, 3]
    canvas = Image.new("RGB", (WIDTH*3, 580), NAVY)
    title = ImageDraw.Draw(canvas)
    title.text((22, 15), "QuadMimic   /   Does a better fit improve walking?",
               fill="white", font=font(27, "Black"))
    title.text((1178, 21), f"{cfg.display_name}   /   MuJoCo", anchor="ra",
               fill="#b4c8e4", font=font(18))
    for col, (_, label, color) in enumerate(PANELS):
        title.text((col*WIDTH+WIDTH//2, 76), label, font=font(21), fill=color, anchor="mm")
    title.text((22, 542), f"Synthetic drive: {delay} ms FIFO + filter    |    Reset {seed}"
               "    |    Running RMSE, lower is better", font=font(17), fill="#bacce0")
    cmd = ["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1200x580", "-r", str(HZ//2), "-i", "-", "-c:v", "libx264", "-crf", "18",
           "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(folder/"route.mp4")]
    with mj.Renderer(scene, height=HEIGHT, width=WIDTH) as renderer, subprocess.Popen(
        cmd, stdin=subprocess.PIPE
    ) as proc:
        for i in range(0, n, 2):
            image = canvas.copy()
            draw = ImageDraw.Draw(image)
            cam.azimuth = 110 + np.degrees(yaw[i])
            for col, (key, _, color) in enumerate(PANELS):
                data.qpos[:] = poses[key][i]
                cam.lookat[:] = [*data.qpos[:2], .2]
                mj.mj_forward(scene, data)
                renderer.update_scene(data, camera=cam)
                image.paste(Image.fromarray(renderer.render()), (col*WIDTH, 100))
                if not col:
                    draw.text((24, 421), "Foot position  /  body frame", font=font(21), fill="white")
                    draw.text((24, 473), "Base path  /  world XY", font=font(21), fill="white")
                    continue
                for j, curve in enumerate(traces[key]):
                    x, y = col*WIDTH+28, 419+52*j
                    draw.text((x, y), f"{curve[i]:.1f} mm", font=font(22), fill=color)
                    scale = max(max(traces[k][j]) for k in traces)
                    draw.line((x+130, y+14, x+332, y+14), fill="#354759", width=6)
                    draw.line((x+130, y+14, x+130+202*curve[i]/max(scale, 1e-8), y+14),
                              fill=color, width=6)
            draw.line((0, 522, 1200*(i+1)/n, 522), fill="#5ce8b3", width=3)
            draw.text((1178, 542), f"{i/HZ:.2f} s", font=font(17), fill="white", anchor="ra")
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
