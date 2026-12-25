# One CPU tracker, multiple point-foot robots

This is the original seven-motion fit. For the three-profile jump and
side recovery example use [the optional agility protocol](AGILITY.md).

[![Same ONNX, three robots offering a paw in MuJoCo](media/quadmimic-cpu.png)](media/quadmimic-cpu.mp4)

**Simulation only.** The [13.88 s film](media/quadmimic-cpu.mp4) follows a held-out
routine without resetting the actor or physics: approach, crouch, rise, offer
a paw, walk away. The actor is shared. Each robot has its own dynamics, motion
reference and joint mapping. This is not the [terrain film](M6.md#five-profile-film)
or the [Aegis jump and side recovery actor](M10.md).

## First run

From the repository root on Linux with Python 3.10:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-quickstart.txt
.venv/bin/python -m quadmimic.quickstart --fetch
```

Open the printed `preview.gif` (normally `outputs/quickstart/preview.gif`).
The GIF draws the simulated joint positions, not the teacher targets. Green
marks feet loaded above 1 N at the last physics substep before the shown pose.
It needs no GPU, desktop, FFmpeg or pre-existing weights. The [notebook](quickstart.ipynb)
also displays the GIF inline.

The CLI default fits **one actor on Aegis and Go2** and evaluates seven held-out
clips per robot. In one Linux run with a fresh environment, no pip cache, no
display and no GPU, setup took 22 s and asset fetching, fitting, evaluation
and GIF generation took 79 s. This excludes cloning the repository. Network
and CPU speed vary. For a smaller run, append `--robot go2`.

The first run verifies pinned public inputs against the repository manifests.
Reuse `assets/source` offline by omitting `--fetch`. If a download is interrupted,
repeat the command. Existing files with unexpected hashes are not overwritten.
New runs choose a free output directory, or use a fresh path with `--out`.

## Reproduce the three-body comparison

The optional L2F profile is a **point-foot** model. Do not use either
16-command wheel profile with this 12-output actor.

```sh
.venv/bin/python -m quadmimic.quickstart --fetch --robot ffr_aegis_ultra go2 l2f \
  --seeds 1 2 3 --out outputs/cpu-shared-three
.venv/bin/python -m quadmimic.quickstart --replay outputs/cpu-shared-three \
  --seeds 101 102 103 --no-preview --out outputs/cpu-shared-recheck
```

The first command refits on all three robots. The second verifies the actor,
tracking configuration, URDFs and joint maps and reruns the **same weights**
without fitting. The held-out reference motions are generated again.
Use local runs you trust. The output directory contains:

- `actor.onnx`: one affine behavior-cloning model, including its input scaling.
- `report.json`: SHA-256 values, joint order, training frame counts and every
  evaluation, including zero-action and frozen-reference comparisons.
- `<robot>.npz`: measured nominal routine poses, foot loads, skill windows
  and sample rate. The replay hash is recorded in the report.
- `preview.gif`: headless schematic replay, unless disabled or a nominal
  routine failed. Check the report and exit status, not just the GIF.

## What the scores mean

[22 synthetic demonstrations per robot](quadmimic/skills.py) supply 4,838
training frames each. A ridge fit predicts 12 actions from 420 history and
340 future reference features. State and motion features use FL, FR, RL, RR;
joint names map to and from each native MuJoCo order. At test time the model
receives the robot's current history and the reference motion, **not** the
teacher's action sequence. ONNX Runtime runs at 50 Hz of simulated time;
MuJoCo and PD run at 500 Hz. The actor is not a velocity planner or an RL
policy. Neither SuperMimic nor PPO is needed for this small baseline.

The [M3 checks](quadmimic/gait_eval.py) cover straight walking, left and
right turns, a mixed route, crouch and rise, paw offer, and the combined
routine. In addition to tracking errors, the tests measure progress, heading,
recovery of standing height and three-foot support.

| Robot | Checks passed | Nominal walk, 4 s | Routine: three-foot support | Routine: exit distance |
|---|---:|---:|---:|---:|
| Aegis | 49/49 | 2.000 m | 0.88 s | 0.937 m |
| Go2 | 49/49 | 1.906 m | 0.88 s | 0.922 m |
| L2F | 49/49 | 1.622 m | 0.88 s | 0.702 m |

Download the [per-case results](results/quickstart-v0.1.0.csv). Both commands
include nominal resets. Count those once: 3 bodies x 7 clips
x (nominal + 6 perturbed resets) = **147 distinct checks**. Reset seeds change
initial joint positions and base velocities, not the terrain or the training
data. These are development checks on flat ground for one fit, not 147
independent training runs, a hardware success rate or zero-shot transfer.

The v0.2.1 Colab notebook starts in three-robot agility mode. Uncheck
`agility` to reproduce the smaller CLI example on this page.

## Optional studio rendering

The GIF is sufficient for verification. For the mesh-based MP4, use a
rendering environment with MuJoCo 3.4, Pillow, trimesh, pycollada, Lato fonts,
FFmpeg and an EGL context. This step checks saved replay hashes before rendering.
Use a new output filename.

```sh
MUJOCO_GL=egl python -m quadmimic.quick_film outputs/cpu-shared-three outputs/cpu.mp4 --fetch
```

[Model sources and scope](MEDIA.md) · [Shared tracking settings](configs/tracking.json)
