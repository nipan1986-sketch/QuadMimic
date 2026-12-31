# QuadMimic — One Policy, Many Skills.

Train **one 40 KB ONNX tracker for Aegis, Go2 and L2F** on a CPU.
Watch three different quadrupeds jump, recover from their sides and offer a paw in MuJoCo.

**[Explore in 3D](https://nipan1986-sketch.github.io/QuadMimic/)** · **[Run in Colab](https://colab.research.google.com/github/nipan1986-sketch/QuadMimic/blob/v0.2.1/quickstart.ipynb)** · **[Watch 30 seconds](media/quadmimic-agility.mp4)** · **[210 simulation checks](AGILITY.md)** · **[Feet vs wheels](media/quadmimic-four.mp4)**

[![Aegis, Go2 and L2F share one tracker across three separately started simulations: jump, side recovery and paw offer](media/quadmimic-agility.gif)](https://github.com/nipan1986-sketch/QuadMimic/raw/refs/heads/main/media/quadmimic-agility.mp4)

**Same weights, separate starts.** The three robots share one reference-conditioned
policy. Each contributes training data and uses its own joint map and motion
references. Recovery starts on the ground. The clips are flat-ground simulations,
not an unplanned fall or a hardware test. The [browser viewer](site/README.md)
replays recorded poses with simplified bodies. [Model credits](MEDIA.md)

### Try it without a GPU

From this checkout in a fresh Python 3.10 environment:

```sh
python -m pip install -r requirements-quickstart.txt
python -m quadmimic.quickstart --fetch --agility
```

Open **`jump.gif`**, **`recover_left.gif`**, **`recover_right.gif`** or
**`preview.gif`** in the printed output folder. In Colab, choose **Run all**
with the defaults. The command fetches pinned public assets, fits a 40 KB
affine model from synthetic demonstrations and runs 30 nominal checks.
The GIFs show the resulting poses, not scripted target animations.
No pretrained weights, GPU, display server or FFmpeg needed.

**Prefer a smaller walking example?** Omit `--agility` for the original
Aegis + Go2 fit. It tracks the nominal Aegis straight line more closely.
The CPU examples use supervised imitation, not the two RL backends below.
[Agility checks and trade-offs](AGILITY.md) · [Original quickstart](QUICKSTART.md) · [Release notes](RELEASES.md)

| What you can explore | Where to start |
|---|---|
| **Five robot profiles** | Point feet: Aegis, Go2 and L2F. Wheels: [L2W](M6.md#m11-standard-l2-wheel-smoke-test) and [L2W Ultra](GENISOM.md). Each profile has its own asset and control contract. |
| **Two training backends** | [SuperMimic](BACKENDS.md) learns reference tracking on point feet. [PPO](M6.md) trains terrain corrections for point feet and wheels. |
| **Sim-to-real checks** | [Sweep command delay on CPU](DRIVE.md) and inspect torque saturation. Check [joint order, scaling and timing](configs/tracking.json) before interpreting a simulation score. |
| **System Identification Lab** | [Can you recover a hidden 10 ms delay?](SYSID.md) Fit a suspended Aegis, Go2 or L2F in MuJoCo. Test on unseen commands using synthetic data or your own CSVs. |
| **From identification to motion** | [Does fitting a joint improve walking?](ROBUST_MOTION.md) Compare three CPU trackers in 360 simulation trials. [Aegis video](media/m16-aegis.mp4) · [Go2 video](media/m16-go2.mp4) · [Run in Colab](https://colab.research.google.com/github/nipan1986-sketch/QuadMimic/blob/main/robust_motion.ipynb) |

[Train the policy](M10.md) · [Compare results](M9.md) · [Stair challenge](M10.md#stair-challenge) · [CPU replay guide](CPU.md)

[![One Aegis ONNX policy recovering from its side and jumping between walking segments in MuJoCo](media/aegis-joint.gif)](media/quadmimic-30s.mp4)

**M10 · Aegis simulation.** Two real-time excerpts from one 50 Hz ONNX actor.
No physics or history reset within either sequence. Side recovery starts
already on the ground. Four resets per side and four walk-jump-walk resets
passed. [Full protocol and scope](M10.md).

### Separate Aegis experiments

Generate scripted Aegis references and check their contact outcomes:

```sh
python -m quadmimic.agility --fetch
```

Inspect `outputs/agility/report.json`. The command fetches pinned Aegis
inputs and checks their hashes. Weights are not bundled. For a second run
choose a fresh directory with `--out`.

**How sensitive are jumps and side recoveries to command delay?** Run
`python -m quadmimic.drive_eval --fetch` with the same CPU dependencies.
It compares three scripted Aegis motions at 0, 8, 16, 24 and 32 ms
and reports airborne time, settling time, torque saturation and joint speed.
At 32 ms, jump airtime was unchanged but the clip ended with 40 ms less
stable time. A binary pass alone misses that difference.
[Read the results and reproduce the experiment](DRIVE.md).

[![Three scripted Aegis simulations at 32 ms command delay, with settled time compared against zero delay](media/drive-lab.gif)](DRIVE.md)

**M10/M3 replay:** the [separate CPU preview](CPU.md) uses ONNX Runtime and MuJoCo.
The weights are pending distribution review. With your own local M10
`skills10` and Go2 M3 outputs, install `onnx` and run
`python -m quadmimic.bundle` to verify the recorded rollouts and build
`outputs/QuadMimic-CPU.zip`. Extract before running. Use
`python -m quadmimic.showcase --fetch` with the original M10 sequences,
Pillow, a working MuJoCo render context and FFmpeg to render the cut.

### More robots

[![Aegis, Go2, L2F and L2W climbing a 7-degree slope in four matched MuJoCo trials](media/quadmimic-four.1.png)](https://github.com/nipan1986-sketch/QuadMimic/raw/refs/heads/main/media/quadmimic-four.mp4)

**[Feet vs wheels, 12 s](media/quadmimic-four.mp4).** Matched terrain trials
use PPO corrections over profile-specific controllers, not the shared
point-foot ONNX. L2W here is the standard wheel model.
[Inspect the four runs per scene](media/quadmimic-four.json).

[Five profiles, two terrain tests](media/quadmimic-five.mp4). Watch the same lateral push and stop
request on a 7° incline and 32 mm ridges. These selected simulations use
PPO corrections over profile-specific controllers, not one set of weights
for five bodies. [Replay details](M6.md#five-profile-film) · [Run data](media/quadmimic-five.json)

Aegis, Go2 and L2F learn to walk, turn, crouch, rise and offer a paw.
L2 Ultra and standard L2 use separate wheel profiles.
[Standard L2 PPO smoke test](M6.md#m11-standard-l2-wheel-smoke-test) · [Backend guide](BACKENDS.md).

**Correction:** The earlier 20.952 kg point-foot experiment used a legacy
XG2 asset, not the wheeled L2. None of its scores establish L2 performance.
[Official Genisom models, controls and results](GENISOM.md).

[![Aegis and Go2 performing a continuous multi-skill routine in MuJoCo](media/quadmimic-skills.gif)](https://github.com/nipan1986-sketch/QuadMimic/raw/refs/heads/main/media/quadmimic-skills.mp4)

[Full video (MP4)](https://github.com/nipan1986-sketch/QuadMimic/raw/refs/heads/main/media/quadmimic-skills.mp4) · [Reproduce M3](MULTI_SKILL.md) · [All 56 results](results/multi-skill.csv)

### M9: SuperMimic to PPO and matched leaderboards

[Reproduce M9](M9.md) · [Skill quality](results/m9-skills.csv) · [Terrain](results/m9-terrain.csv) · [Parking](results/m9-parking.csv)

PPO can now learn a correction on top of a frozen, evaluated SuperMimic
tracker. Aegis passed 32/60 terrain trials versus 30/60 for the parent.
The other profiles did not beat their respective best controls. A separate
wheel parking experiment improved 10-degree stops from 1/12 to 5/12.
Stairs remain unsolved. M9 introduced four scripted Aegis references.
[M10](M10.md) later trained an Aegis-only actor on them. The independent
[CPU agility example](AGILITY.md) trains on jump and side recovery variants,
not on the hind-leg hold.

### M8: Choose a training backend

[Setup, commands and paired results](BACKENDS.md). Use `python -m quadmimic.train`
with one of two backends, in the corresponding environment:

- `--backend supermimic`: fit a world model and improve a motion-conditioned
  M3 tracker through imagined trajectories. Aegis, Go2 and L2F each passed
  28/28 flat-ground checks before and after the first short run.
- `--backend ppo`: train a terrain correction with RSL-RL and MuJoCo. Choose
  `--branch shared`, `point`, `wheel` (L2 Ultra) or `wheel_l2` (standard L2).
  Standard L2 is not in the original shared checkpoint.

These are different workloads, not a speed comparison or interchangeable
checkpoints. The default M3 actors are unchanged.

### M7: Separate point-foot and wheel experiments

[Two courses, one PPO training loop](M7.md). Point feet reuse SuperMimic's
network architecture with supervised tracking, not its world-model trainer.
Wheels use a rolling controller. Neither of the first two specialist
residuals beat the shared M6 parent overall. The original defaults remain.

### M6: Shared terrain PPO for feet and wheels

[Train, evaluate and replay all four robots](M6.md). One network corrects
three frozen point-foot trackers and one rolling controller. In matched
MuJoCo trials, the 120-update run lifted 7-degree uphill passes from 0/12
to 12/12 on Aegis and from 2/12 to 10/12 on L2F. Flat L2F lost one pass.
Wheel-legged L2 Ultra remained at 12/12 on that incline, but stopped
successfully in only 3/12 trials on a separate 10-degree incline.
**Stairs are not solved.** M6 uses simulator terrain and state, and is not
enabled in the default controllers.

### Genisom L2F and L2 Ultra

The official point-foot L2F runs a new ONNX tracker. Wheel-legged L2 Ultra
uses a separate rolling controller with 12 leg angles and four wheel rates.
Both support keyboard control and terrain tests in MuJoCo. Neither passed
the stair benchmark. [Train, drive and render both](GENISOM.md#reproduce).

### M5: Terrain and robustness training

The [terrain experiment](TERRAIN.md) adds a small learned correction to
each frozen tracker. Across 12 matched disturbances, the robot-specific
correction improved Aegis on ridges from 2 to 9 passes. A shared correction
helped legacy XG2 on slopes but hurt Aegis on flat ground. None reliably climbed
the test stairs. The original controller remains the default.

[Compare the three research profiles](TERRAIN.md#paired-comparison)

### M4: Drive either robot in MuJoCo

Choose a gait, turn, hold a crouch, request a paw offer or apply a lateral
push while the simulation is running. The planner builds references online
for the M3 policies. The video above is the earlier scripted M3 routine.

After [training M3](MULTI_SKILL.md#reproduce), launch either robot:

```sh
.venv/bin/python -m quadmimic.live --robot ffr_aegis_ultra --visuals
.venv/bin/python -m quadmimic.live --robot go2 --visuals
```

**W/F** walk or accelerate, **A/D** turn, **C** crouch, **P** offer a paw,
**Space** request a stop, **J/K** push, **Q** quit. Commands stay active
after key release. [Controls, setup and benchmark](LIVE.md).

Both robots passed all 24 [command cases](results/live-commands.csv).
Straight-line heading correction reduced mean endpoint drift from 13.83 cm
to 8.66 cm across 32 held-out [push cases](results/live-pushes.csv).
Both versions passed those 32 cases. These are simulation results only.

### M3: One policy through the transitions

The **13.88 s** sequence above was held out of training. Each ONNX policy
follows a changing motion reference in MuJoCo without switching weights or
resetting the robot. The inset compares reference and actual body height.

| Nominal routine | Crouch height | Restored height | Three-foot support | Walk-away displacement |
| --- | ---: | ---: | ---: | ---: |
| FFR-Aegis-Ultra | 14.25 cm | 32.14 cm | 0.88 s | 0.96 m |
| Unitree Go2 | 13.56 cm | 31.71 cm | 0.88 s | 0.95 m |

Both robots passed the original 32 gait checks and 24 additional cases.
Tracking error on the original route increased slightly; see the
[comparison and limits](MULTI_SKILL.md#results). This is a deep crouch and
a free-space paw gesture in flat-ground simulation, not fall recovery or
interaction with a person.

After [environment setup](WALK_TURN.md#setup), run M3 for both robots:

```sh
MUJOCO_GL=egl .venv/bin/python -m quadmimic.walk_turn --skills --trainer ../supermimic-quadruped/.venv/bin/python --fetch --video
```

### M2: Walk and turn

[![Aegis and Go2 tracking a held-out route side by side in MuJoCo](media/quadmimic-walk-turn.gif)](https://github.com/nipan1986-sketch/QuadMimic/raw/refs/heads/main/media/quadmimic-walk-turn.mp4)

[Full video (MP4, 1536 x 864)](https://github.com/nipan1986-sketch/QuadMimic/raw/refs/heads/main/media/quadmimic-walk-turn.mp4) · [Reproduce the run](WALK_TURN.md) · [All 32 results](results/walk-turn.csv)

The gray line shows each robot's reference and orange shows its simulated
path. The video renders the **ONNX-controlled rollout**, not the reference
poses. Both policies run at 50 Hz with 500 Hz physics.

| Robot | Forward in 4 s | Left arc in 3 s | Right arc in 3 s | Route XY RMSE | Route peak yaw error |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFR-Aegis-Ultra | 2.03 m | +129.9° | -126.0° | 1.11 cm | 0.85° |
| Unitree Go2 | 1.98 m | +116.4° | -107.0° | 1.40 cm | 1.13° |

These are four separate held-out clips at nominal reset. The 9.5 s video
shows the combined route. Both robots passed all four clips at nominal reset
and three small initial-state perturbations each. Freezing the reference at
frame zero reduced forward travel to about 1 mm or less in 4 s.

M2 uses supervised imitation of synthetic IK/PD demonstrations with the
SuperMimic policy architecture. We train separate weights from scratch for
each robot. This is flat-ground reference tracking, not a joystick controller,
world-model training or a hardware test.

After [environment setup](WALK_TURN.md#setup), run both robots end to end:

```sh
MUJOCO_GL=egl .venv/bin/python -m quadmimic.walk_turn --trainer ../supermimic-quadruped/.venv/bin/python --fetch --video
```

### Earlier CPU baseline: in-place PD correction

This earlier example fits a linear PD correction for a small in-place motion.
It does not train the walking policies shown above.

From the checkout root, with Python 3.10 on Linux:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m quadmimic.demo --fetch
.venv/bin/python -m unittest discover -s tests -v
```

`--fetch` downloads only missing URDF/collision inputs from pinned revisions of
[zsibot_model](https://github.com/zsibot/zsibot_model/tree/286d4ebc2f7169629b8be3a1a32d094d010b74a7)
and [robot_lab](https://github.com/fan-ziqi/robot_lab/tree/26acb225aad129e222da7a34ba11f39e29b73e39).
See upstream terms for the models. Inputs are checked against `configs/demo.sha256`;
omit the flag for offline runs. No L2 asset is required by this demo.

The reference uses analytic diagonal toe-link offsets in the trunk frame and
damped inverse kinematics. Fit a ridge regression on tracking errors from
two PD rollouts (0.75 Hz / 12 mm and 1.25 Hz / 20 mm). Reload the fitted weights
and run a separate 1 Hz / 16 mm rollout with and without compensation.
The correction uses only the desired joint pose and its first difference,
not feedback from the held-out run. The PD loop still uses measured joints.
Both conditions use the same 80/3 simulation gains, 1 s settling, 2 s tracking,
50 Hz targets and 500 Hz physics. Errors use original IK targets, not corrected
commands. These offsets do not guarantee physical foot clearance.

| Robot | PD joint RMSE (rad) | PD + correction (rad) |
| --- | ---: | ---: |
| FFR-Aegis-Ultra | 0.04993 | 0.02224 |
| Go2 | 0.04980 | 0.01886 |

Reproduced in a fresh local clone (Python 3.10.12, NumPy 2.2.6, PyYAML 6.0.5,
MuJoCo 3.4.0). One interpolated reference and one reset per condition; no
cross-skill or hardware generalization claim. In `outputs/demo/<robot>/`:
`fit.npz` stores the correction, `metrics.json` contains both rollouts,
and `replay.npz` stores named joint trajectories (not a video).

### Optional GPU tracker experiment

See [the experimental training guide](TRAINING.md) for a separate neural
tracker and world-model smoke test using SuperMimic. The table above is
**only** the CPU regression demo. No GPU is required for the quick start.

| Profile | Local reference URDF | URDF mass (kg) | Verified in this package |
| --- | --- | ---: | --- |
| FFR-Aegis-Ultra | Aegis | 15.186162 | Asset checks, CPU demo, M2 and M3 |
| Legacy XG2 | Point-foot, unverified revision | 20.952104 | Historical simulation only, not SDK L2 |
| Genisom L2W / L2W Ultra | Wheel-legged | 27.712 / 28.467 | Standard: rolling PPO smoke test; Ultra: rolling control and terrain pilot |
| Genisom L2F | Point-foot | 22.277 | M3, M4 and terrain pilot |
| Unitree Go2 | go2_description | 16.087000 | Asset checks, CPU demo, M2 and M3 |

### Reproduce the first check

Python 3.10+, CPU only. Robot assets are external inputs. For the Aegis profile:

```sh
python -m pip install -r requirements.txt
git clone https://github.com/zsibot/zsibot_model.git /tmp/quadmimic-zsl-model
git -C /tmp/quadmimic-zsl-model checkout --detach 286d4ebc2f7169629b8be3a1a32d094d010b74a7
mkdir -p assets/source
ln -s /tmp/quadmimic-zsl-model/zsl-1 assets/source/ffr_aegis_ultra
python -m quadmimic.asset_gate --robot ffr_aegis_ultra
```

Use the symlink only in a fresh clone. For legacy XG2 or Go2, supply your own compatible
URDF and collision meshes at the locations in `configs/robots/`. Use
`--robot` to select one installed profile. The JSON includes the
source hash; these are the versions tested:

```text
ffr_aegis_ultra 992c91921be1099794554295f731064d108d096a5bb6068a9cdc35eb903e0c76
xg2             b358f0a2b2e166ef4f8f7f5c5dc5cf2f7e98f06ec952c063866341474ff4b8d0
go2             6a39d3ef547d3165d957e42b6c11d59279814dbb28e7449486213818b6aee7b3
```

The importer adds a free root, preserves source inertias and collision geometry,
and discards visual meshes. It checks mass, all 12 named moving joints, reference
limits, foot quadrants and the joint-to-foot Jacobian over a 101-frame analytic
diagonal-leg reference. Canonical order is FL, FR, RL, RR; map by **name**, not
array index. There is no contact rollout or learning in this command.

### Contact baseline

This diagnostic uses a different, joint-space reference. To reproduce the
collision failure, isolate the geometry change, then change only the PD gains:

```sh
.venv/bin/python -m quadmimic.pd_baseline --robot ffr_aegis_ultra --raw --trace-dir outputs/traces
.venv/bin/python -m quadmimic.pd_baseline --robot ffr_aegis_ultra --trace-dir outputs/traces
.venv/bin/python -m quadmimic.pd_baseline --robot ffr_aegis_ultra --stand-pd --trace-dir outputs/traces
```

At the nominal pose the raw convex thigh meshes intersect the trunk by up to
82.5 mm **before** ground contact. The raw 20/0.7 run stops at 416 ms
(0.802 rad). Replacing only those four collision shapes with capsules
(20 mm radius, 90 mm half-length, center z = -100 mm) removes the initial
contacts, preserving inertias. Tilt is then 0.101 rad at 416 ms, but a rear
lower leg contacts the ground at 538 ms. The gate rejects this even though
the rollout does not tip over. The 80/3 comparator passes. These are simulation
assumptions; proxy geometry is not a validated replacement for CAD.

`python -m quadmimic.pd_baseline` runs a separate single-initial-state experiment
with gravity, a plane, ideal PD torque bounded per joint, 50 Hz reference updates
and 500 Hz physics. Each robot gets one second to stand, followed by two seconds
of in-place motion. Stop below 45% initial trunk height or above 0.8 rad tilt.
Report an early stop even if no tracking window survived; missing metrics are
not zero error. This baseline has neither a learned balance controller nor an
identified actuator/latency model. Its ranking is not a hardware prediction.

### Next acceptance gates

1. Repeat with more initial states and validate proxy geometry before ranking
   policies. Keep nominal simulation gains distinct from measured hardware parameters.
2. Compare against direct IK target replay under disturbances. Test new
   gait frequencies, longer clips and more training seeds before claiming
   generalization beyond these synthetic motions.
3. Publish environment pins, per-source provenance, checkpoint lineage and a
   fresh-clone reproduction. Only claim robot hardware results for the exact
   controller, hardware revision and trials actually evaluated.

Vendor assets, SDKs, hardware logs, teacher-derived weights and private training
outputs are not included. A public release requires review of code ownership,
project naming, asset and motion licenses, and any proposed weights separately.
