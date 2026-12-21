"""M4: causal keyboard control of the M3 ONNX tracker, MuJoCo only."""

import argparse
import json
import time
from copy import copy
from queue import SimpleQueue

import mujoco as mj
import numpy as np

from .catalog import load
from .contract import KD
from .features import goals
from .gait import OUT, PROFILES, RATE, ROBOTS, Plant, SimulationFault
from .gait_eval import tracker
from .pd_baseline import build

DRIVE = ("walk", "fast", "left", "right")
KEYS = {
    "W": "walk",
    "F": "fast",
    "A": "left",
    "D": "right",
    "C": "crouch",
    "P": "paw",
    " ": "stand",
    "R": "stand",
}
HELP = "W walk | F faster | A/D left/right arc | C crouch | P offer paw | Space/R stand | J/K lateral push | Q quit"


class Library:
    def __init__(self, name, terrain=None, *, tracker=None):
        import onnxruntime as ort

        self.cfg = load(name)
        self.terrain = terrain
        self.model, digest = build(self.cfg, terrain=terrain)
        directory = OUT.with_name("skills") / name
        if json.loads((directory / "manifest.json").read_text())["urdf"] != digest:
            raise ValueError("M3 reference model changed")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(tracker or directory / "actor.onnx"), options, providers=["CPUExecutionProvider"]
        )
        names = [self.model.joint(i).name for i in range(1, 13)]

        def read(key):
            with np.load(directory / "train" / (key + ".npz")) as clip:
                if list(clip["names"]) != names:
                    raise ValueError("M3 joint order changed")
                frames = goals(clip["qpos"], clip["qvel"])[:, :34].copy()
                return frames, json.loads(str(clip["windows"]))

        # One phase-aligned, settled 2 Hz cycle per stride. Never load an evaluation route.
        self.cycles = np.stack([read("constant" + str(i))[0][75:100] for i in (0, 3, 6, 7)])
        self.clips, self.windows = {}, {}
        for key, source in (("crouch", "fold1"), ("paw", "paw1")):
            self.clips[key], self.windows[key] = read(source)
        self.stand = self.clips["crouch"][0]


class Planner:
    """Latest request wins. Finish support transfers before changing skills."""

    def __init__(self, library):
        self.lib = library
        self.request = "stand"
        self.active = None
        self.index = self.phase = 0
        self.weights = np.zeros(len(DRIVE), dtype=np.float32)
        self.quiet = 0
        self.trim = 0.0

    def command(self, request):
        if request not in (*DRIVE, "stand", "paw", "crouch"):
            raise ValueError(request)
        self.request = request

    def advance(self):
        if self.active is None and self.request in ("crouch", "paw") and self.quiet >= 15:
            self.active = self.request
            self.index = 0
        if self.active:
            key, i = self.active, self.index
            frames = self.lib.clips[key]
            windows = self.lib.windows[key]
            label = next(k for k, (start, end) in windows.items() if start <= i < end)
            if not (key == "crouch" and self.request == "crouch" and i == windows["low"][1] - 1):
                self.index += 1
            if self.index == len(frames):
                self.active = None
                self.quiet = 0
                if self.request == key:
                    self.request = "stand"
            return frames[i], label
        target = np.array([self.request == k for k in DRIVE], dtype=np.float32)
        if self.request in ("walk", "fast") and self.trim:
            target *= 1.0 - abs(self.trim)
            target[2 if self.trim > 0 else 3] = abs(self.trim)
        delta = target - self.weights
        self.weights = self.weights + delta / max(1.0, float(np.abs(delta).max()) * 20)
        amount = float(self.weights.sum())
        if not amount:
            self.phase = 0
            return self.lib.stand, "stand"
        frame = self.weights @ self.lib.cycles[:, self.phase] + (1.0 - amount) * self.lib.stand
        self.phase = (self.phase + 1) % 25
        return frame, "brake" if not target.any() else self.request

    def preview(self, settled):
        self.quiet = self.quiet + 1 if settled and not self.weights.any() and not self.active else 0
        frame, label = self.advance()
        # Predict under the current request only. Future keyboard events are unknown.
        future = copy(self)
        return np.concatenate([frame] + [future.advance()[0] for _ in range(9)]), label


class Session:
    def __init__(self, library, delay_ms=0, stabilize=True, residual=None):
        self.plant = Plant(library.model, library.cfg, delay_ms, library.terrain)
        self.residual = residual
        self.plan = Planner(library)
        self.track = tracker(library.net)
        self.tick = 0
        self.label = "stand"
        self.stabilize = stabilize
        self.heading_error = 0.0

    def step(self, push_n=0.0):
        d = self.plant.data
        mj.mj_forward(self.plant.model, d)
        if (
            self.stabilize
            and self.label in ("walk", "fast")
            and self.plan.request in ("walk", "fast")
        ):
            # Convert body gyro to yaw rate using the gravity direction, not world XY or a path.
            sy, cz = d.xmat[1, 7:9]
            yaw_rate = (sy * d.qvel[4] + cz * d.qvel[5]) / (sy * sy + cz * cz)
            self.heading_error += yaw_rate / RATE
        else:
            self.heading_error = 0.0
        self.plan.trim = float(np.clip(-1.5 * self.heading_error, -0.32, 0.32))
        settled = np.linalg.norm(d.qvel[:6]) < 0.16 and np.all(self.plant.loads() > 1.0)
        goal, self.label = self.plan.preview(settled)
        target = self.track(d, goal)
        if self.residual is not None:
            target = self.residual(target, d, float(self.plan.weights.sum()))
        d.xfrc_applied[1, 1] = push_n
        # Dampen L2F body oscillation only after the planner has finished braking.
        damping = 6.0 if self.label == "stand" and self.plan.lib.cfg.name == "l2f" else KD
        self.plant.step(target, self.tick, self.label in ("down", "low", "rise"), damping=damping)
        self.tick += 1
        return target


def play(lib, delay_ms, visuals=False, residual=None):
    session = Session(lib, delay_ms, residual=residual)
    model = lib.model
    if visuals and lib.cfg.name == "l2f":
        from .genisom import display_model

        model = display_model("l2f", lib.model, lib.terrain)
    elif visuals:
        from .film import visuals as mesh_model
        from .sources import ensure_inputs

        if lib.cfg.name not in ("xg2", "l2f"):
            ensure_inputs(True, "visuals.sha256")
        OUT.mkdir(parents=True, exist_ok=True)
        model = mesh_model(lib.cfg, ".02 .55 .45" if lib.cfg.name == ROBOTS[0] else ".1 .37 .85")

    def advance(push):
        session.step(push)
        return session.plant.data, session.label

    drive(model, lib.cfg.display_name, delay_ms, KEYS, HELP, session.plan.command, advance)


def drive(model, name, delay_ms, keys, help_text, command, advance):
    import glfw

    queue = SimpleQueue()
    force, end, tick = 0.0, 0, 0
    request = phase = "stand"
    print(help_text, flush=True)
    display = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.65, -123, -20
    opt = mj.MjvOption()
    scene = mj.MjvScene(model, maxgeom=2000)
    if not glfw.init():
        raise RuntimeError("No GLFW display; use quadmimic.live_eval on a headless machine")
    window = None
    ctx = None
    try:
        window = glfw.create_window(1080, 720, "QuadMimic | " + name, None, None)
        if not window:
            raise RuntimeError("Failed to create OpenGL window")
        glfw.make_context_current(window)
        glfw.swap_interval(0)

        def on_key(window, key, scancode, action, mods):
            if action == glfw.PRESS and 32 <= key < 128:
                queue.put(chr(key))

        glfw.set_key_callback(window, on_key)
        ctx = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        deadline = time.monotonic()
        while not glfw.window_should_close(window):
            glfw.poll_events()
            while not queue.empty():
                key = queue.get()
                if key == "Q":
                    return
                if key in keys:
                    request = keys[key]
                    command(request)
                    print("Request:", request, flush=True)
                elif key in ("J", "K"):
                    force, end = (30 if key == "J" else -30), tick + 5
            previous = phase
            push = force if tick < end else 0.0
            data, phase = advance(push)
            tick += 1
            if previous != phase:
                print("Phase:", phase, flush=True)
            display.qpos[:] = data.qpos
            mj.mj_forward(model, display)
            cam.lookat[:] = display.qpos[:3]
            rect = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
            mj.mjv_updateScene(model, display, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
            mj.mjr_render(rect, scene, ctx)
            status = (
                f"{name}   /   SIM   {tick / RATE:.2f} s\n"
                f"Request: {request}   Phase: {phase}\n"
                f"Height: {data.qpos[2]:.2f} m   Delay: {delay_ms} ms   Push: {push:+.0f} N"
            )
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, rect, status, "", ctx
            )
            glfw.swap_buffers(window)
            deadline = max(deadline + 1 / RATE, time.monotonic())
            time.sleep(max(0, deadline - time.monotonic()))
    finally:
        if ctx is not None:
            ctx.free()
        if window:
            glfw.destroy_window(window)
        glfw.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=HELP + "; Ultra: S reverse, no C/P"
    )
    parser.add_argument("--robot", choices=(*PROFILES, "l2_ultra"), default=ROBOTS[0])
    parser.add_argument("--delay-ms", type=int, default=0)
    parser.add_argument(
        "--visuals", action="store_true", help="Use optional M3 meshes; fetch missing visuals"
    )
    parser.add_argument("--terrain", choices=("flat", "slope", "rough", "stairs"), default="flat")
    parser.add_argument("--residual", type=argparse.FileType("r"), help="Optional M5 policy.json")
    args = parser.parse_args()
    terrain = residual = None
    if args.terrain != "flat":
        if args.visuals and args.robot not in ("l2f", "l2_ultra"):
            parser.error("Terrain playback requires collision geometry; omit --visuals")
        from .terrain import Terrain

        terrain = Terrain(args.terrain, {"slope": 7, "rough": 0.032, "stairs": 0.045}[args.terrain])
    if args.robot == "l2_ultra":
        from .wheel import play_wheel

        try:
            play_wheel(terrain, args.delay_ms, args.visuals, args.residual)
        except SimulationFault as fault:
            raise SystemExit(str(fault)) from fault
        raise SystemExit(0)
    lib = Library(args.robot, terrain)
    if args.residual:
        from .terrain import Residual, weights_for

        with args.residual as file:
            residual = Residual(lib.cfg, lib.model, weights_for(json.load(file), args.robot))
    try:
        play(lib, args.delay_ms, args.visuals, residual)
    except SimulationFault as fault:
        raise SystemExit(str(fault)) from fault
