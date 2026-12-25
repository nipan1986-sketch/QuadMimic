# M15 | Can you recover a hidden 10 ms delay?

Fit a suspended quadruped in MuJoCo using just target positions and joint
feedback. Then predict a **different command sequence** without feeding its
observations back into the model. No GPU, robot, checkpoint or motion library.

![Synthetic Aegis front-left knee: reference, baseline and fitted angle and angular velocity on unseen commands](media/sysid-holdout.png)

## Reproduce on CPU

From the repository root in a fresh Python 3.10 environment:

```sh
python -m pip install -r requirements-sysid.txt
python -m quadmimic.sysid_lab --fetch
```

Open `outputs/sysid/holdout.png` and `outputs/sysid/report.json`. The
image always shows the front-left knee. Scores pool **all 12 joints**.
The report includes model and input hashes, the search history, the hidden
parameters and the fitted values. Each run requires a fresh output directory.

```sh
python -m quadmimic.sysid_lab --fetch --robot go2 --out outputs/sysid-go2
python -m quadmimic.sysid_lab --fetch --robot l2f --out outputs/sysid-l2f
```

Only the selected robot's [pinned public inputs](quadmimic/sources.py) are
downloaded and hash-checked. Once cached, omit `--fetch`.

### What happened?

Single seed 11, 35 generations of CMA-ES, 10 candidates per generation.
Python 3.10, NumPy 1.26.4, MuJoCo 3.4.0. Each row uses its own synthetic
data and independent fit. Lower RMSE is better.

| Robot | Angle (mrad), before → after | Velocity (rad/s), before → after | Estimated extra delay |
|---|---:|---:|---:|
| FFR-Aegis-Ultra | 9.383 → 0.407 | 0.2636 → 0.0144 | 10 ms |
| Go2 | 9.336 → 0.560 | 0.2622 → 0.0170 | 10 ms |
| L2F | 9.465 → 1.188 | 0.2657 → 0.0336 | 8 ms |

**A small tracking error does not uniquely identify a motor.** All three
synthetic plants have 10 ms of extra command delay. L2F missed it by one
tick despite a much better trajectory. Try `--seed 29` in a fresh directory
and compare the estimated parameters as well as the scores. These examples
use the same simulator for generation and fitting, not real robot data.
They do not rank the robots or establish walking performance.

## Protocol

- Generate 2 seconds of training data with a frequency sweep. Reserve
  2 seconds of mixed 2.3 and 6.7 Hz signals for testing. Add independent
  Gaussian feedback noise (0.25 mrad, 0.01 rad/s) after the initial sample.
- Fix the base, retain gravity and joint limits, omit the ground. Welding
  the trunk can make adjacent hip geometry collide with it. Restore the
  floating model's parent-child exclusions and reject unexpected contacts.
- Apply filtered position targets and a FIFO at 500 Hz. The first target
  initializes both. The illustrative PD model uses scalar defaults
  `--kp 80 --kd 3 --alpha 0.22 --effort 28`, with effort in Nm. These are
  test fixture values, not policy gains or hardware recommendations.
- Baseline: 0.2 Nm friction loss, zero damping, armature and extra delay.
  [Fit](quadmimic/sysid.py) three friction losses (0–0.6 Nm), three damping
  coefficients (0–0.8 Nm s/rad), three armatures (0–0.012 kg m²) and
  one shared delay (0–15 ticks). Legs share parameters by joint type.
  Recompute MuJoCo's derived inertia terms for each replay.
- Select the lowest **training angle RMSE**, counting the baseline as a
  candidate. Each replay starts from the first measured state. Score the
  next 1,000 states, including velocity as a separate outcome. Holdout
  scores never select candidates. Timing, effort scale, damping and friction
  can compensate for one another. A fitted FIFO is not end-to-end latency.

## Try your own recordings

First test the CSV path with the two files from the default example:

```sh
python -m quadmimic.sysid_lab --train-csv outputs/sysid/train.csv --holdout-csv outputs/sysid/holdout.csv --out outputs/sysid-import
```

For your own data use two separate contact-free, fixed-base recordings with
different commands and matching joint axes, zeros, PD gains and timing. Use
the chosen robot's generated CSV header as a template. The 37 columns
can be reordered by name:

| Column | Meaning |
|---|---|
| `t` | Seconds, uniformly spaced at 0.002 s (tolerance 1 microsecond) |
| `q_des_<joint>` | Absolute target in rad before filtering and delay |
| `q_<joint>` | Measured joint angle in rad |
| `dq_<joint>` | Measured joint velocity in rad/s |

State in row *i* precedes the command in row *i*. The last row closes the
last transition; its target is ignored. Use the exact vendor joint names
in `report.json`. If targets are already filtered, set `--alpha 1`. No
automatic timestamp repair or coordinate conversion is performed. The
loader rejects identical command sequences but cannot detect arbitrary
overlap between recordings. Split by session before fitting.

This tool reads files locally and writes diagnostics. It does not change a
robot profile, connect to a device or authorize deployment. It does not
model loaded ground contact, a floating base or wheel drives.

**Reproduction welcome:** [open an issue](https://github.com/nipan1986-sketch/QuadMimic/issues/new)
with the public example's robot, seed, generations, software versions,
estimated delay and held-out RMSE. Please omit private logs and hardware IDs.
