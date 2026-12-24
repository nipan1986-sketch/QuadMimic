# One tracker, three robots, ten motion checks

[![One ONNX at the apex of three simulated jumps](media/quadmimic-agility.png)](media/quadmimic-agility.mp4)

In the [30 s film](media/quadmimic-agility.mp4) each column uses the same CPU
ONNX model. The three rows in the table below are independent **starts**, not
one continuous journey. Within each trial the simulation, controller and
history run continuously.

| Film time | Nominal rollout | What to watch |
|---|---|---|
| 0 to 8.84 s | Walk, jump, settle, walk again | The same policy resumes walking. The first two seconds of the approach are omitted. |
| 8.84 to 16.12 s | Left-side start, get up, walk | Each robot starts in settled contact on its side. The right-side start is tested separately. |
| 16.12 to 30 s | Approach, crouch, rise, offer a paw, walk | The other three feet support the robot during the gesture. |

## Run on CPU

In a fresh checkout on Linux, Python 3.10:

```sh
python -m pip install -r requirements-quickstart.txt
python -m quadmimic.quickstart --fetch --agility --out outputs/agility-cpu
```

Or enable **agility** in [Colab](https://colab.research.google.com/github/nipan1986-sketch/QuadMimic/blob/v0.2.0/quickstart.ipynb).
Use the replay selector to switch views without retraining. The final
command delay experiment in the notebook is **scripted** and separate.

The CLI fetches pinned assets, fits one actor and runs ten checks per
robot. In a fresh checkout with dependencies installed, the first run
including downloads and four GIFs took 144 s here. Times vary. Reuse the
asset cache offline by omitting `--fetch`. Give every new run a fresh path.
No rendering device or vendor weights are required.

- `preview.gif`: continuous routine, with sampled foot loads.
- `jump.gif`, `recover_left.gif`, `recover_right.gif`: measured poses and base
  heights from the three additional nominal trials.
- `report.json`: trial metrics, training split, joint maps and file hashes.
- `actor.onnx` and `*.npz`: local fitted model and measured nominal replays.

## Reproduce all checks without refitting

```sh
python -m quadmimic.quickstart --replay outputs/agility-cpu --seeds 1 2 3 101 102 103 --no-preview --out outputs/agility-resets
python -m quadmimic.agility_probe outputs/agility-cpu --out outputs/interpolation.csv
```

Use only locally trusted inputs. Replay verifies the actor, controller
settings, URDFs and named joint mappings. The second command runs up to
three CPU workers; use `--workers 1` for smaller machines.

| Profile | Checks incl. nominal | Jump air time | After jump | After left / right recovery |
|---|---:|---:|---:|---:|
| Aegis | 70/70 | 196 ms | 1.89 m | 1.90 / 1.88 m |
| Go2 | 70/70 | 242 ms | 1.87 m | 1.73 / 1.87 m |
| L2F | 70/70 | 170 ms | 1.57 m | 1.58 / 1.61 m |

Times and displacements above are nominal, not means. Distances measure
forward progress in the four-second walk after the transition.

- [210 measured checks](results/quickstart-agility.csv): three profiles,
  ten motions, one nominal plus six perturbed starts. The replay command
  includes the nominal cases; do not count those twice. The seeds vary
  initial joint angles and base velocities, not fitted weights.
- [Interpolation](results/quickstart-interpolation.csv): only the three new
  transitions. The development grid used for model selection passed 72/72
  (variation +/-0.5, seeds 201 to 204). The subsequent confirmation grid
  passed 72/72 (variation +/-0.375, seeds 311 to 314). Each grid is three
  profiles x three transitions x two variations x four starts. These are
  nearby interpolations, not unseen behaviors or new robot types.
- Recorded actor SHA-256:
  `3f00d8613f29896ec51bf512fc2c7d231990b00a29faf0cc65babcf8b5274a3f`.
  Numeric libraries can change the bytes of a fresh fit. Compare metrics
  as well as the local actor digest before and after replay.

## What is learned?

Each robot supplies 22 base demonstrations plus 12 jump and side-recovery
variants: **34 clips, 6,730 frames per robot**. For each extra skill, the
generator uses four training amplitudes (-1, -0.75, 0.75, 1); the nominal
check uses 0. The amplitude varies the extension knee and front hip angles
during a jump or the folded hip angle for recovery. It is not a policy input.

[Training](quadmimic/quickstart.py) fits one regularized affine mapping
(ridge 1.0) from 420 history and 340 future motion features to 12 actions.
Inference receives measured robot state history and a profile-specific
reference, not the demonstration's target commands. Joint names map each
native layout to FL, FR, RL, RR. ONNX runs at 50 Hz; MuJoCo and PD at 500 Hz.
This small supervised baseline does not use a world model, PPO or a teacher
checkpoint. All three profiles contributed demonstrations.

[Contact checks](quadmimic/agility.py) require at least 60 ms of continuous
flight above 0.36 m base height for a jump. Side recovery checks ground load,
orientation sign and base motion **before** the first command. Non-foot
contact is permitted only during the first 1.9 s of recovery. Each transition
must end with at least 300 ms of upright, slow, four-foot support.
[Sequence checks](quadmimic/agility_eval.py) also require over 1.5 m of
forward travel after each transition and before each jump. The seven
[original checks](QUICKSTART.md) retain their own criteria.

**Trade-off:** Passing a threshold does not mean better tracking. Across
comparable three-profile fits, nominal Aegis four-second walk XY RMSE went
from 2.08 cm to 6.13 cm; Go2 from 6.61 cm to 9.44 cm; L2F from 4.06 cm to
3.67 cm. Both the training set and ridge strength changed. For walking,
compare the [original fit](results/quickstart-v0.1.0.csv) before choosing.
Flat-ground reference following does not establish autonomous fall detection,
arbitrary-pose recovery, stair climbing, or hardware readiness.

## Optional mesh film

Use the [studio dependencies](QUICKSTART.md#optional-studio-rendering).
The renderer verifies recorded pose hashes and requires all three profiles
to have passed. The film samples every other 50 Hz pose at 25 fps. The GIF
in the README is an eight-second excerpt.

```sh
MUJOCO_GL=egl python -m quadmimic.agility_showcase outputs/agility-cpu outputs/agility-film.mp4 --fetch
```

[Model sources](MEDIA.md) · [Controller settings](configs/tracking.json)
