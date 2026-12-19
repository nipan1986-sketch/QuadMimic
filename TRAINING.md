# Experimental SuperMimic integration

This tests data and learning plumbing, not a walking skill. The references are
short in-place motions. A constant action may score well. Do not interpret
training return or a two-second survival as locomotion quality.

## Prepare on CPU

First follow the README quick start. Then run from the same checkout:

```sh
.venv/bin/python -m quadmimic.prepare
```

For each robot, this exports two 100-frame training clips and one 100-frame
holdout under `outputs/tracker/<robot>/`. The references come from ideal PD
simulations of the analytic IK motions, **not** the fitted residual, an OEM
checkpoint or a motion dataset. Each frame contains joint and body states
sampled before integration at 50 Hz. The exporter uses the native joint
order and checks body positions against CPU replay. It exports no ground
plane: the trainer adds terrain. The temporary free-root height in the MJCF
keeps the default straight-leg pose above ground during Warp compilation;
tracking resets use the reference state.

## Use a separate GPU environment

The CPU environment uses MuJoCo 3.4.0. Do not install the GPU dependencies
over it. Use Python 3.12, a compatible NVIDIA GPU and the upstream environment
from [supermimic-quadruped](https://github.com/Houserz/supermimic-quadruped).
The adapter imports the upstream trainer and configuration defaults; it does
not vendor upstream source, motion assets or pretrained weights.

```sh
git clone https://github.com/Houserz/supermimic-quadruped.git ../supermimic-quadruped
git -C ../supermimic-quadruped checkout --detach 46a81c248f4eff8eb595e63ac2d3d84d1e30e444
uv sync --project ../supermimic-quadruped --frozen
GPU_PY=../supermimic-quadruped/.venv/bin/python
```

Run one robot at a time from this repository, with the same relative
paths to the CPU-generated files and downloaded meshes. Use a new run name
for each repeat. Only open your own trusted checkpoints.

```sh
for robot in ffr_aegis_ultra go2; do
    "$GPU_PY" -m quadmimic.tracker "$robot" --run smoke01 --envs 512 --iterations 150 || break
    "$GPU_PY" -m quadmimic.evaluate "$robot" --run smoke01 || break
done
```

The two networks are trained separately from random initialization. The
robot spec carries its native joint mapping, effort limits and mirror map.
The simulator steps at 2 ms with ten substeps per policy update. The smoke
experiment keeps the 80/3 simulation PD comparator, with no identified
hardware delay. It reuses upstream Rover noise and reward settings as
initial hypotheses, not calibrated values for either robot.

The evaluator runs the same held-out motion with zero actions (PD around
the home pose) and with the trained actor. Look for `zero.json`,
`trained.json` and `paired.json` in `outputs/tracker/<robot>/runs/<run>/`.
Use matching robot IDs, source assets, input clips and training code when
comparing runs. A single short interpolated holdout does not test new skills,
long trajectories, terrain, pushes or hardware.

## First negative control

RTX A6000, 512 parallel environments per robot, 150 iterations,
44 policy updates, one two-second held-out motion per robot. This used an
existing GPU environment (Python 3.12, MuJoCo 3.16.0, PyTorch 2.14.1+cu130);
a fresh GPU installation has not been tested. Zero means the policy outputs
zero while the PD controller remains active.

| Robot | Zero return | Trained return | Trained action RMS | Nominal target offset RMS |
| --- | ---: | ---: | ---: | ---: |
| FFR-Aegis-Ultra | 0.996220 | 0.996133 | 0.002837 | 0.000709 rad |
| Go2 | 0.996538 | 0.996517 | 0.002418 | 0.000605 rad |

Both controllers finished both rollouts. Neither trained actor beat the
constant-action control. The near-ceiling scores and small action magnitudes
do not demonstrate learned imitation. Use a larger, time-varying motion that
separates PD from a valid tracker, and measure joint and foot trajectory
errors before scaling training. These returns cannot be compared to the CPU
demo's joint RMSE.
