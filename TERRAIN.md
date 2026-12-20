# M5: Terrain robustness in MuJoCo

This pilot freezes each M3 tracker and trains **six parameters** that adjust hip
and knee targets during locomotion. It does not fine-tune the ONNX networks,
train a world model, or require a GPU once the trackers exist. No perception,
terrain height or world position enters the residual. The reward and evaluation
do use simulator state. The same runner still works without a residual.

## Legacy point-foot XG2

Correction to the original M5 report: the legacy asset and scores previously
labelled `l2` are **not** the official Genisom L2, L2 Ultra or L2F.
The old source path is retained for reproducibility only. Regenerate the
outputs under the new name; do not relabel old weights as official assets.
See [the separate model audit](GENISOM.md).

The optional third profile is the 12-joint XG2 (20.9521 kg). It is **not**
a wheel-legged robot. Supply a compatible model locally as described in
[the catalogue](configs/robots/xg2.yaml): `assets/source/l2/urdf/xg2.urdf`
and its meshes in `assets/source/l2/meshes/`. No XG2 asset or trained model
is distributed. After [environment setup](WALK_TURN.md#setup):

```sh
.venv/bin/python -m quadmimic.asset_gate --robot xg2
.venv/bin/python -m quadmimic.walk_turn --skills --robot xg2 --trainer ../supermimic-quadruped/.venv/bin/python
.venv/bin/python -m quadmimic.live_eval --robot xg2 --workers 4
.venv/bin/python -m quadmimic.live --robot xg2
```

Local XG2 run: 4,838 training frames, 8,000 supervised updates, train action
RMSE 0.00368 and maximum sampled ONNX export difference 1.67e-6. The frozen
actor passed 28/28 M3 cases (7 held-out clips, 4 resets), 12/12 M4 command
sequences and 128/128 flat-ground push replays (64 matched pairs with heading
correction off/on, including 16 held-out pairs). In the nominal M4 sequence,
slow and fast segments measured 0.33 and 0.53 m/s. These are not calibrated
velocity commands. See [M4 thresholds](LIVE.md).

## Train and compare

Generate [M3 actors](MULTI_SKILL.md#reproduce) for the two public profiles.
For the three-profile experiment below, also follow the XG2 steps above.
**Without XG2**, omit `--include-xg2` on all three lines; the shared result
will differ because it trains on a different mix.

```sh
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -m quadmimic.terrain --include-xg2 --epochs 20 --workers 8
.venv/bin/python -m quadmimic.terrain --include-xg2 --per-robot --epochs 18 --workers 8
.venv/bin/python -m quadmimic.terrain --include-xg2 --compare --workers 8
```

The first run trains one shared correction. The second trains separate
corrections. Each uses eight pairs of opposite Gaussian perturbations per
update, identical conditions within each pair and a reward-difference estimate
of the policy gradient. Training seed 31. Reward favors last-foot progress and
completion, penalizes lateral drift, tilt, joint speed and aborts. The two
runs have different total training budgets; this is not a sample-efficiency test.

For each separate fit, compare epochs 0 (no change), 6, 12 and 18 on 4 new
disturbances per training terrain. Reject any checkpoint losing a baseline
flat-ground pass. Maximize total passes, breaking ties in favor of the earliest
epoch. Aegis selected 12, Go2 18, XG2 **0**. The shared fit uses its final
epoch without this selection. The two preliminary six-seed evaluations are
separate from the final comparison.

Outputs under `outputs/terrain/`: shared `policy.json`, separate
`per_robot/policy.json`, and `comparison/scores.csv` with the paired trials.
Use `--evaluate` instead of retraining to replay each preliminary grid.
A single-profile run (`--robot xg2`, for example) writes under its own subdirectory.

## Paired comparison

Passes out of 12 per cell, **unchanged / shared / separate**. All three
variants see identical conditions for each robot and seed (902001-902012).
One training seed, 540 simulated episodes. These are repeated disturbances
on fixed shapes, not independent training runs or a measure of hardware reliability.

| Profile | Flat | 7 deg uphill | 32 mm ridges | 3 x 45 mm steps | 3 x 65 mm steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFR-Aegis-Ultra | 11 / 5 / 12 | 0 / 2 / 4 | 2 / 8 / 9 | 0 / 0 / 0 | 0 / 0 / 0 |
| Go2 | 12 / 12 / 12 | 12 / 12 / 12 | 11 / 12 / 12 | 0 / 1 / 1 | 0 / 0 / 0 |
| XG2 | 12 / 12 / 12 | 0 / 11 / 0 | 3 / 8 / 3 | 0 / 0 / 0 | 0 / 0 / 0 |

The shared correction helped XG2 but caused a flat-ground regression on
Aegis. No variant reliably cleared stairs. **No new default was promoted.**
Selecting the best column after inspecting this table would require another
independent test.

On the two stair heights, 19 of 24 Aegis separate-fit aborts involved the
left front lower leg contacting the first step. The other five were rear
lower legs contacting the floor. For shared XG2, 14 trials ended short and
10 aborted on rear lower-leg contact. Starting distance and initial gait
phase are fixed here; vary both before attributing the asymmetry to the robot.

Training uses flat ground, a 5 degree incline, transverse ridges up to 25 mm
and three steps of 35 or 55 mm each with 300 mm treads. Non-flat geometry
starts at x = 0.38 m. Per trial: target delay 0-30 ms in 2 ms increments,
sliding friction 0.65-1.10, and one 100 ms lateral trunk push of 12-36 N in
either direction. Command the fast gait for 3.5 s and stand for 1.4 s.
Require all four foot origins beyond x = 1.02 m, final absolute lateral
offset below 0.35 m and XY bounding-box diagonal below 25 mm during the
last 0.4 s. Non-foot surface contact, excessive tilt, insufficient trunk
clearance or invalid joint targets abort the run. This criterion does not
verify sustainable climbing or a stable stop under every possible load.

## Inspect a candidate

```sh
.venv/bin/python -m quadmimic.live --robot xg2 --terrain slope --residual outputs/terrain/policy.json
.venv/bin/python -m quadmimic.live --robot ffr_aegis_ultra --terrain rough --residual outputs/terrain/per_robot/policy.json
```

Press **F** for the faster gait, **Space** to stop and **Q** to quit. Omit
`--residual` to see the original controller. Terrain playback uses collision
geometry only and nominal parameters unless a delay or push is requested.
It is not a replay of a particular randomized trial. Use `--compare` for that grid.
