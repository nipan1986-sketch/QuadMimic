# QuadMimic v0.2.1 | Explore one CPU tracker across three robots

[Explore in 3D](https://nipan1986-sketch.github.io/QuadMimic/) · [Run in Colab](https://colab.research.google.com/github/nipan1986-sketch/QuadMimic/blob/v0.2.1/quickstart.ipynb) · [Watch 30 seconds](https://github.com/nipan1986-sketch/QuadMimic/blob/v0.2.1/media/quadmimic-agility.mp4)

Fit a 40 KB reference-conditioned ONNX tracker for Aegis, Go2 and L2F. No
GPU or external weights required. Choose **Run all** in the notebook for
three robots, 30 nominal checks and four GIFs. The smaller command-line
walking example is unchanged.

The new **Motion lab** replays measured MuJoCo poses with orbit controls,
frame seeking and slow motion. Its schematic robot shells are not vendor
meshes. The viewer is a replay, not inference in the browser.
For offline playback, extract `QuadMimic-Lab-v0.2.1.zip` from the release
assets and open `index.html` in a WebGL 2 browser. No Python install required.

The [210 recorded checks](https://github.com/nipan1986-sketch/QuadMimic/blob/v0.2.1/AGILITY.md)
are ten motion checks on three robots at seven initial conditions each.
All robots contributed training examples. These flat-ground simulations
start separately, including recovery from a side-lying pose. No new policy,
hardware validation or zero-shot transfer is claimed in this patch.

## QuadMimic v0.2.0 | One tracker learns to jump and get up

Watch [Aegis, Go2 and L2F side by side](https://github.com/nipan1986-sketch/QuadMimic/blob/v0.2.0/media/quadmimic-agility.mp4).
One 40 KB ONNX model follows robot-specific references for walking, turning,
jumping, rising from either side, crouching, and offering a paw. Each
sequence starts independently. Simulation only.

Enable **agility** in [Colab](https://colab.research.google.com/github/nipan1986-sketch/QuadMimic/blob/v0.2.0/quickstart.ipynb)
or, in a fresh Python 3.10 checkout:

```sh
python -m pip install -r requirements-quickstart.txt
python -m quadmimic.quickstart --fetch --agility
```

The example trains on all three profiles, exports one model, runs 30 nominal
checks and produces four headless GIFs. Omit `--agility` to keep the two-robot
walking example. No external training weights or GPU are needed.

The [protocol and per-case data](https://github.com/nipan1986-sketch/QuadMimic/blob/v0.2.0/AGILITY.md)
cover 210 reset checks and two 72-case interpolation grids. All passed for
this one fit. Aegis and Go2 straight-line XY errors increased versus the
earlier three-body fit. These are not hardware trials, autonomous fall
detection, or zero-shot robot transfer. The terrain and scripted delay
experiments use other controllers.

## QuadMimic v0.1.1 | One CPU tracker, three robots

Fit one small ONNX policy from scratch and watch it walk, turn, crouch, rise
and offer a paw in closed-loop MuJoCo. No GPU, private weights or robot
connection required.

[Run the notebook](https://colab.research.google.com/github/nipan1986-sketch/QuadMimic/blob/v0.1.1/quickstart.ipynb)
or use a clean Python 3.10 environment from this checkout:

```sh
python -m pip install -r requirements-quickstart.txt
python -m quadmimic.quickstart --fetch
```

Open the printed `preview.gif`. The default run trains on Aegis and Go2.
For all three point-foot profiles, add `--robot ffr_aegis_ultra go2 l2f`.
Use `--replay` with the output folder to evaluate the same local actor again.

**Patch note:** v0.1.1 fixes notebook startup on Git 2.34, where a sparse
checkout could omit the requirements files. The tracker, videos and
evaluation records are unchanged from v0.1.0.

## What was tested

- [One ONNX, three profiles](https://github.com/nipan1986-sketch/QuadMimic/blob/v0.1.0/media/quadmimic-cpu.mp4):
  a 13.88 s routine without resetting the policy or physics. One affine
  behavior-cloning actor follows robot-specific references. All three
  robots contributed training data.
- [147 flat-ground checks](https://github.com/nipan1986-sketch/QuadMimic/blob/v0.1.0/results/quickstart-v0.1.0.csv):
  seven held-out motions per robot, each with a nominal start and six
  perturbed starts. All passed on the recorded three-profile fit. This
  measures that fit, not independent training runs or hardware reliability.
- [Feet vs wheels](https://github.com/nipan1986-sketch/QuadMimic/blob/v0.1.0/media/quadmimic-four.mp4):
  selected matched simulations on a 7-degree incline and 32 mm ridges.
  These use profile controllers plus PPO corrections, not the CPU tracker.
  Standard L2W and L2W Ultra have separate assets and checkpoints.
- [Command delay lab](https://github.com/nipan1986-sketch/QuadMimic/blob/v0.1.0/DRIVE.md):
  change a simulated delay and inspect contact and settling metrics.
  Jump and side recovery in this lab are scripted, not learned by the
  quickstart policy.

The checkout contains no vendor weights, hardware SDK, raw robot assets or
hardware logs. The first run fetches and checks public model inputs.
See the [quickstart protocol](https://github.com/nipan1986-sketch/QuadMimic/blob/v0.1.0/QUICKSTART.md)
and [model credits](https://github.com/nipan1986-sketch/QuadMimic/blob/v0.1.0/MEDIA.md).
