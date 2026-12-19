# M2: Learn a walk and two turning arcs

[Video](media/quadmimic-walk-turn.mp4) | [Per-clip scores](results/walk-turn.csv)

The two robots share code, stride schedules, training settings and evaluation
criteria. They do not share weights. Each robot keeps **one network** throughout
the continuous 9.5 s route. No policy switch or state reset occurs at a turn.

## Setup

Run from the QuadMimic root on Linux. Keep CPU MuJoCo separate from the
upstream Python 3.12 CUDA environment. The asset fetcher checks SHA-256 hashes
against [the model list](configs/demo.sha256) and, for rendering only,
[the extra visuals](configs/visuals.sha256). See [model sources](README.md#quick-start-cpu-only-baseline).
Use a new checkout or archive previous outputs before training again.

```sh
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt onnxruntime==1.23.2
git clone https://github.com/Houserz/supermimic-quadruped.git ../supermimic-quadruped
git -C ../supermimic-quadruped checkout --detach 46a81c248f4eff8eb595e63ac2d3d84d1e30e444
uv sync --project ../supermimic-quadruped --frozen
GPU_PY=../supermimic-quadruped/.venv/bin/python
uv pip install --python "$GPU_PY" onnx onnxruntime
```

For video, install FFmpeg with libx264, EGL and the Lato fonts
(`fonts-lato` on Ubuntu), then run:

```sh
.venv/bin/python -m pip install pillow trimesh pycollada
MUJOCO_GL=egl .venv/bin/python -m quadmimic.walk_turn --trainer "$GPU_PY" --fetch --video
```

Omit `--video` to skip the rendering dependencies. Omit `--fetch` with local
inputs. The pipeline stops if a stage fails. The video is written to
`outputs/gait/tracking.mp4` and the table to `outputs/gait/scores.csv`.

## Separate CPU and GPU machines

These are the individual stages used for the published experiment. Use the
same checkout revision on both machines. Run the first step on CPU. Only the
two `outputs/gait/<robot>/train/` directories need to reach the training
machine. Return `actor.onnx` and `fit.json` to each robot's directory on CPU.

```sh
.venv/bin/python -m quadmimic.gait --fetch
"$GPU_PY" -m quadmimic.imitate
.venv/bin/python -m quadmimic.gait_eval
MUJOCO_GL=egl .venv/bin/python -m quadmimic.film --fetch
```

The recorded run used an RTX A6000, PyTorch 2.14.1+cu130 and a pre-existing
training environment, with MuJoCo 3.4.0 and ONNX Runtime 1.23.2 for CPU evaluation.
We tested the stages separately, not a clean installation of the GPU stack.

## What the policy learns

1. Generate a diagonal trot at 2 Hz with 75 mm nominal swing lift. Convert
   foot offsets to joint targets with damped IK and reorder by joint name.
   Simulate each body on a plane with bounded PD torque (80/3 simulation
   gains), 0.5 s settling and ten 2 ms physics steps per command. These
   simulated states are the reference, not measured hardware trajectories.
2. Fit the [upstream Policy network](https://github.com/Houserz/supermimic-quadruped/tree/46a81c248f4eff8eb595e63ac2d3d84d1e30e444)
   to the expert actions. Each robot gets 16 training clips (3,700 frames),
   random initialization, seed 31, AdamW and 4,000 updates with batches of
   256. Noise and 35% history dropout discourage extrapolating previous actions.
   No OEM teacher, pretrained weights or world-model optimization are used.
3. At 50 Hz, the network sees ten frames of observed joint offsets, joint
   velocities, angular velocity, projected gravity and previous actions
   (420 values). Its goal is the current and next nine reference frames
   (340 values), with joint offsets and velocities, gravity, angular velocity,
   heading-relative linear velocity and height. It does not receive global XY,
   the clip ID or the expert's commanded targets. The output is 12 offsets:
   target = home + 0.25 x action. The exported ONNX model is checked against
   PyTorch on 64 training frames (maximum absolute tolerance 0.0001).
4. In evaluation only the policy updates the targets. MuJoCo integrates the
   free base and joints. The renderer reads the nominal policy poses saved
   during evaluation and checks the replay and actor hashes against the report.

## Held-out evaluation

| Clip | Duration | Test |
| --- | ---: | --- |
| walk | 4 s | Forward displacement above 1.5 m |
| left, right | 3 s each | Heading change above 75 degrees in the requested direction while moving |
| route | 9.5 s | Walk 2.5 s, left 2 s, walk 1.5 s, right 2 s, walk 1.5 s |

The input stride parameters are not calibrated speed commands. Each robot
has its own dynamically simulated reference, so the two turn angles need not
be identical. All four clips interpolate within the same synthetic gait
family. They are excluded from training, not a test of unrelated motion.

For each clip, compare the actor, zero action (home PD) and the same actor
with a frozen first-frame goal, starting from identical conditions. Test a
nominal reset plus seeds 1, 2 and 3 with joint offsets up to 0.01 rad, base
velocity offsets up to 0.03 m/s and angular velocity offsets up to 0.05 rad/s
per axis. This gives 32 paired cases, not 32 independent training runs.

The simulation rejects invalid targets, falls, excessive tilt and non-foot
ground contacts. On every clip, require XY RMSE below 25 cm, peak heading
error below 18 degrees, joint RMSE below 0.1 rad and body-frame foot RMSE
below 3 cm. Joint and foot errors must be less than half the zero-action
errors; foot and XY errors must be less than half the frozen-goal errors.

| Nominal route | Actor XY RMSE | Home PD | Frozen goal | Joint RMSE | Foot RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFR-Aegis-Ultra | 1.11 cm | 1.942 m | 1.945 m | 0.0022 rad | 0.96 mm |
| Unitree Go2 | 1.40 cm | 2.024 m | 2.026 m | 0.0026 rad | 1.16 mm |

All 32 cases passed. Worst XY RMSE was 2.69 cm and worst peak heading error
was 2.82 degrees. The frozen-goal control tests dependence on the reference;
it does not establish disturbance rejection or superiority to direct IK
replay. These tests do not cover terrain, latency, physical actuators or
hardware. The earlier [world-model smoke test](TRAINING.md) is a separate
experiment and did not outperform home PD.
