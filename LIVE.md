# M4: Keyboard control and lateral pushes

M4 adds a real-time reference planner and a straight-line heading correction
to the existing M3 actors. **No retraining or new weights.** Each robot uses
its own ONNX file. The commands select gait and skill references, not calibrated
velocity setpoints. This is a flat-ground simulator, not a robot interface.

## Start a session

First follow the [environment setup](WALK_TURN.md#setup) and
[generate both M3 actors](MULTI_SKILL.md#reproduce). If M3 was already run
in this checkout, reuse its `outputs/skills/<robot>/` directory including
`manifest.json`, `train/` and `actor.onnx`. Keep the downloaded model inputs.
No training GPU is needed at run time.

Run either command on a desktop with GLFW and an OpenGL display:

```sh
.venv/bin/python -m quadmimic.live --robot ffr_aegis_ultra --visuals
.venv/bin/python -m quadmimic.live --robot go2 --delay-ms 20 --visuals
```

Omit `--visuals` for collision geometry only. The optional full meshes need
the [video Python packages](WALK_TURN.md#setup) and may download missing
visual inputs. The CLI prints the key map. Focus the simulation window;
press a key once. Releasing a key **does not stop** the simulator.

| Key | Effect |
| --- | --- |
| W / F | Walk / faster forward gait |
| A / D | Left / right moving arc, not a pivot |
| C | Crouch and remain low |
| P | Offer the front left paw once, retract, then stand |
| Space or R | Request standing; brake or finish the current support transfer first |
| J / K | Apply +30 / -30 N in world Y for 100 ms at the trunk |
| Q | Exit immediately |

Try **W, F, A, D, C**. Wait for the low hold, then press **P**. While
the paw is raised press **W**. The robot finishes placing the foot before
walking. Press **Space** to stand. The display separates the pending request
from the current phase. New requests replace pending ones, not the active
support transfer. Repeating P while already offering a paw does not queue a
second offer.

## Controller

- The planner uses four phase-aligned 25-frame loops from M3's synthetic
  training clips plus the middle crouch and offer examples. It never opens
  a holdout route. It blends gait weights by up to 0.05 per policy tick
  and predicts nine more frames assuming the current request persists.
  Only one tick advances the planner. Sensor history remains continuous.
- Before entering a stationary skill, require 15 consecutive ticks at rest
  with four loaded feet. This interlock uses simulator velocities and
  contact forces, not an estimated hardware signal. Crouch height checks
  apply only during descent, low hold and rise.
- During forward walking the planner integrates yaw rate from body gyro
  and gravity direction. It blends in up to 32% of the opposite turn to
  correct heading error. It does not use absolute XY or a target route for
  steering. Intentional turns reset the heading correction. This is a
  controller change, not push recovery learned by the neural network.
- The simulator uses a 50 Hz ONNX actor and 500 Hz joint PD. Delay is an
  even number of milliseconds applied to joint targets only. Physics and
  PD feedback are not delayed. The interactive view can run slower than
  real time on a slow display; all durations use simulation time.

## Reproduce the tests

```sh
.venv/bin/python -m quadmimic.live_eval --workers 2
```

This headless test sends events to the same session as the viewer. Output:
`outputs/live/commands.csv`, `pushes.csv` and nominal trajectory files.
The command exits nonzero for a failed command case or a missed push gate
with stabilization enabled. Baseline failures are retained for comparison.

**[Command tests](results/live-commands.csv): 24/24.** Two robots, four
delays (0/10/20/30 ms) and three offsets (0/7/14 policy ticks) at the
transition from turning to crouching. One tested order: walk, accelerate,
turn both ways, crouch, offer, resume, stop. Nominal walking speeds across
these runs were 0.45-0.48 m/s and 0.66-0.73 m/s in the faster gait.
Tests require a speed increase, both signed heading changes, low hold,
three-foot loading, resumed travel and a stable stop. They do not cover
all command orders or an arbitrary stream of key presses.

**[Push tests](results/live-pushes.csv):** Each push lasts 100 ms while
walking forward. Compare each result with a no-push run using the same
robot, delay and correction setting. We require forward progress above
0.22 m/s over the last walking second, tilt below 0.18 rad from one second
after push release, final heading gap below 15 degrees, endpoint gap under
25 cm and a stable stop. The stop check requires base height above 29 cm
and XY bounding-box diagonal under 1.5 cm during the last 0.4 s.

| Conditions | Correction | Passed | Mean heading gap | Mean endpoint gap |
| --- | --- | ---: | ---: | ---: |
| Development | Off | 84/96 | 5.96° | 13.74 cm |
| Development | On | 96/96 | 1.10° | 8.94 cm |
| Held out | Off | 32/32 | 6.69° | 13.83 cm |
| Held out | On | 32/32 | 1.14° | 8.66 cm |

Development: both signs of 30/60/90 N at tick 65 or 77, delays as above.
Held out after selecting the correction: both signs of 55/80 N at tick
69 or 84, delays 16/26 ms. The 12 baseline failures exceeded the endpoint
threshold; none was a fall. Correction reduced drift, not peak tilt. The
worst corrected endpoint gap on the development grid was 21.71 cm.
These are deterministic paired simulation cases, not independent hardware
trials. Pushes during turns, crouching or paw offers, rough ground, motor
uncertainty and noisy sensing have not been validated.
