# CPU lab: jumping and recovering with delayed commands

This CPU experiment measures three **selected scripted Aegis motions**, not the trained
ONNX actors or a hardware controller. It needs neither GPU nor weights.
Start at the checkout root, in a fresh Python 3.10 environment:

```sh
python -m pip install -r requirements.txt
python -m quadmimic.drive_eval --fetch
```

The command fetches missing pinned inputs, checks their hashes and prints
one JSON report. To test a different delay grid with a low-pass filter:

```sh
python -m quadmimic.drive_eval --delays 6 12 18 --alpha 0.5
```

The automatic 0 ms control uses **the same filter** as the delayed runs.
Compare only one factor at a time. Delays must be distinct positive
multiples of 2 ms, up to 1 s. Alpha is the fraction of the new target
admitted on each physics tick; 1 disables filtering.

## Reference run

One deterministic rollout per cell, MuJoCo 3.4.0, NumPy 1.26.4, alpha 1.
This is a sensitivity check, not a success probability.

| Measured time (seconds) | 0 ms | 8 ms | 16 ms | 24 ms | 32 ms |
|---|---|---|---|---|---|
| Jump: longest airborne interval | 0.296 | 0.296 | 0.296 | 0.296 | 0.296 |
| Jump: stable time at end | 0.898 | 0.888 | 0.878 | 0.870 | 0.858 |
| Left recovery: stable time at end | 0.514 | 0.506 | 0.498 | 0.490 | 0.482 |
| Right recovery: stable time at end | 0.514 | 0.506 | 0.498 | 0.490 | 0.482 |

All 15 selected cases passed in this reference run. The jump kept the
same airborne time, but the stable interval at the end of the fixed-length
clip was 40 ms shorter at 32 ms delay. This is consecutive settled time
before the clip ends, not time to first contact. A clip can meet a binary
task threshold while losing time available for the next transition.
See the contact and settling checks in [agility.py](quadmimic/agility.py).

## Replay the experiment

![Left recovery, jump and right recovery with 32 ms command delay](media/drive-lab.gif)

These are three independent MuJoCo runs, not a skill transition. Each camera
follows the base horizontally. The captions compare 0 ms with 32 ms; only
the delayed runs are shown. Rendering is optional. After the CPU check,
with Pillow, Lato fonts and a working MuJoCo graphics context, run
`python -m quadmimic.drive_film` from the repository root to regenerate
`media/drive-lab.gif`. The renderer uses simulated poses, not targets.

## Reading the report

Each cell starts with a fresh plant, command queue and filter state.
The queue is initialized from the starting joint pose. At 50 Hz the
controller generates targets; at 500 Hz the simulation applies transport
delay, position bounds, filtering and effort-limited PD using current
joint feedback. Gains come from [tracking.json](configs/tracking.json).
The experiment adds no observation delay and does not model a specific
motor or radio link.

- `passed` scores the task. The process can succeed while some rows fail.
  A `fault` identifies a terminated rollout. Inspect `physics_ticks`:
  its RMS values describe only the completed portion.
- `saturation_fraction` counts saturated joint-ticks divided by all
  joint-ticks. The nominal jump passed despite about 1.4% saturation.
- `torque_rms_nm` and `dq_rms` are across all joints and physics ticks.
  `max_target_delta_rad` is measured before transport and filtering.
  Invalid scripted targets are rejected **before** reaching the drive,
  so an invalid-target fault can coexist with zero `outside_frames`.

These results do not authorize hardware deployment or apply to wheel-legged profiles.
