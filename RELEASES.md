# QuadMimic v0.1.1 | One CPU tracker, three robots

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
