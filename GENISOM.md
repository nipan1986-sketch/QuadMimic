# Genisom L2: point-foot tracking and wheel control in simulation

The [product image](https://www.genisomai.com/product-robot/L2) shows wheels.
Use the [SDK device type](https://github.com/zsibot/genisom_robot_sdk/blob/main/docs/en/sdk_api_capability_en.md)
to choose a variant. Do not infer an exact hardware revision from marketing images.
The [official URDF repository](https://github.com/zsibot/genisom_model/tree/4b288f7693e80d78b281001fb5125fb9cbc42106)
uses different names. The following mapping is based on wheel joints and sensor links.

| CLI | SDK family | URDF folder | Moving joints | URDF mass |
| --- | --- | --- | ---: | ---: |
| l2 | L2 (sport) | genisom_l2_w | 12 legs + 4 wheels | 27.711593 kg |
| l2_ultra | L2_ULTRA (panoramic) | genisom_l2_w_ultra | 12 legs + 4 wheels | 28.466695 kg |
| l2f | L2F (point foot) | genisom_l2 | 12 legs | 22.276969 kg |

The panoramic model includes four fisheye links and front/rear AIRY links.
The comparison film labels the standard model **L2W** (CLI `l2`) and
keeps **L2W Ultra** (CLI `l2_ultra`) in the extended cut. The 16 moving
joint origins match, but the URDF mass differs by 0.755102 kg. Do not
substitute one checkpoint or evaluation result for the other.
No distinct L2F_ULTRA model was identified in the pinned tree. The mass
numbers are URDF sums, not measurements of a delivered unit.

## Supported controls

- **L2F**: a new 12-action M3 tracker trained from synthetic references on the
  official point-foot URDF. No XG2 weights or vendor policies. The planner
  accepts the [M4 controls](LIVE.md), including crouch and paw offer.
- **L2 Ultra**: a 16-command rolling controller with joint PD, differential
  wheel rates, yaw feedback and an optional learned six-parameter correction.
  It has no neural gait tracker, leg stepping or recovery policy. Use W/F to
  drive, S to reverse, A/D for moving arcs, Space to park, J/K to push and Q
  to exit. Commands latch until replaced, including when a key is released.
- **L2 sport**: [separate rolling PPO smoke test](M6.md#m11-standard-l2-wheel-smoke-test).
  No model is validated for hardware.

## Verify and preview

In the QuadMimic environment with MuJoCo 3.4 and Pillow:

```sh
python -m quadmimic.genisom --robot l2_ultra --fetch
MUJOCO_GL=egl python -m quadmimic.genisom --robot l2_ultra --preview
```

Use `--robot l2` or `--robot l2f` for the other models, or omit the selector
for all three. Provide the upstream directories under `assets/source/` for
offline use. The SHA-256 manifest covers the URDFs and referenced STL files.
Visual meshes are for display. Compare them with the collision geometry in
`outputs/genisom/<profile>-comparison.png` (same pose and camera, illustrative
colors). A static contact check places all four feet or wheels on a plane at
hip 0.6 rad and knee -1.2 rad. This does not run a controller, establish balance
or verify SDK motor ordering, actuator dynamics or hardware compatibility.

The 12-action tracker accepts neither SDK L2 nor L2_ULTRA. It does not output
wheel commands. Historical 20.952 kg XG2 work is isolated under `xg2`, including
all previously reported M3, M4 and M5 numbers for that asset. Do not use those
results as a reference for the three assets above.

## Reproduce

After [setup](WALK_TURN.md#setup), run from the repository root. The first
command needs the training environment. All other commands run on CPU except
for optional graphics. Omit `--fetch` when the official models are installed.

```sh
.venv/bin/python -m quadmimic.walk_turn --skills --robot l2f --trainer ../supermimic-quadruped/.venv/bin/python --fetch
.venv/bin/python -m quadmimic.live_eval --robot l2f --workers 4
.venv/bin/python -m quadmimic.terrain --robot l2f --per-robot --workers 4 --epochs 18
.venv/bin/python -m quadmimic.wheel --fetch --train --workers 4
.venv/bin/python -m quadmimic.l2_check --workers 4
```

Interactive playback uses unmodified baselines unless a residual is specified.
The Ultra baseline needs only the verified asset. Use `--terrain slope`,
`--terrain rough` or `--terrain stairs` for non-flat scenes.

```sh
.venv/bin/python -m quadmimic.live --robot l2f --visuals
.venv/bin/python -m quadmimic.live --robot l2_ultra --visuals --residual outputs/wheel/l2_ultra/policy.json
MUJOCO_GL=egl .venv/bin/python -m quadmimic.l2_film
```

The 9.6 s film uses the L2F ONNX without terrain corrections and the selected
Ultra rolling controller. It needs Pillow, DejaVu Sans, FFmpeg and EGL. Find
`l2-pair.mp4` and `paired.csv` in `outputs/genisom/`. The two controllers
receive the same requests, not identical speed setpoints.

## Results and limitations

L2F: seed 31, 4,838 training frames, 8,000 supervised updates on one A6000.
On the initial validation grid the expert stride was short: 1.45 m forward
and 0.62 m exiting the routine. Scaling the longitudinal component of the IK
stride by 1.12 and retraining from scratch passed all 28 M3 checks (nominal
walk: 1.675 m in 4 s with 10.7 degrees of heading drift). Increasing the
simulation damping from 3 to 6 only in the online stand phase brought M4 push
replays from 103/128 to 128/128, including both heading correction settings.
All 12 command sequences passed. These grids were reused during development,
not independent estimates. The L2F terrain correction is optional:
`--residual outputs/terrain/per_robot/l2f/policy.json`.

Ultra: 50 Hz action and 500 Hz simulation. Targets are 12 leg angles in
radians followed by four wheel velocities in rad/s, each in FL/FR/RL/RR
order, mapped to the URDF by name. The simulated controller uses a nominal
80 mm radius, 110/4 leg PD, wheel velocity gain 0.85 and wheel position gain
2 when stopped, with torque clips of 75 and 11 Nm respectively. These are
simulation assumptions, not hardware settings. Zero wheel speed alone allowed
rollback on slopes; capturing axle angles after the delayed stop arrived
improved the 7 degree grid from 0/6 to 6/6 even without training. Both versions
with parking passed 36/36 flat command cases (six disturbances per command).
The parameter-space reinforcement learning loop optimizes posture, speed and
turning gains. As with L2F it does not update the tracker network.

### Additional disturbances

A separate 240-run grid uses seeds 903001-903012, identical delays, friction
and pushes across the [M5 terrain shapes](TERRAIN.md). Each cell is
**baseline / selected** passes out of 12. The candidates were fixed before
this grid (L2F epoch 6 of 18; Ultra epoch 12 of 12). One training seed only.

| Controller | Flat | 7 deg uphill | 32 mm ridges | 3 x 45 mm | 3 x 65 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| L2F | 10 / 11 | 0 / 0 | 6 / 6 | 0 / 0 | 0 / 0 |
| L2 Ultra | 12 / 12 | 12 / 12 | 12 / 12 | 0 / 0 | 0 / 0 |

Compare variants **within** a robot. Fast requests are gait references for
L2F and 0.65 m/s for Ultra. On non-flat terrain both require all foot or
axle origins past 1.02 m, final lateral error below 0.35 m, no abort, and a
final 0.4 s XY range diagonal below 25 mm. On flat ground Ultra checks signed
travel, drift and heading against the command instead. Clearance thresholds
also differ. L2F ended short on all incline runs. Neither robot solves steps.
No improvement in Ultra pass counts can be attributed to the learned correction.
