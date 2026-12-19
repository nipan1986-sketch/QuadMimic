# M3: From walking to a three-foot stance and back

[Watch the simulation](media/quadmimic-skills.mp4) | [See all 56 cases](results/multi-skill.csv)

Can a walking tracker also learn non-periodic movements and resume walking
without a reset? Here, one policy per robot follows a **13.88 s** reference:
walk and turn, settle, crouch, rise, offer the front left paw, put it down,
then turn and walk away. The combined sequence is held out of training.
No checkpoint change, pose reset, or action override occurs at a transition.

## Reproduce

Use the [M2 environment](WALK_TURN.md#setup). From the QuadMimic root:

```sh
MUJOCO_GL=egl .venv/bin/python -m quadmimic.walk_turn --skills --trainer ../supermimic-quadruped/.venv/bin/python --fetch --video
```

For separate CPU and GPU machines use the [individual commands](WALK_TURN.md#separate-cpu-and-gpu-machines)
with `--skills` appended to **each** stage. Use `outputs/skills/` instead
of `outputs/gait/` for transfer and results. As in M2, this run used separate
training and evaluation machines. Only the generated training clips were
transferred to the training host. Run without `--video` to skip rendering.

## Training and controls

- The same synthetic 16 gait clips as M2 plus three crouch/rise and three
  paw-offer clips give 4,838 training frames per robot. The latter six use
  cosine-interpolated joint poses. The supporting rear-right leg uses a
  robot-specific bend to avoid shin contact. The motion generator maps
  canonical joints back to the model by name.
- Each actor is trained from scratch with the same supervised objective and
  SuperMimic network as [M2](WALK_TURN.md), seed 31, 8,000 updates. No OEM
  demonstrations or weights. The policy sees reference frames and sensor
  history, not the schedule, skill names or contact forces.
- Seven held-out clips per robot: M2's four, a new crouch/rise, a new paw
  offer and the combined routine. Each is evaluated from nominal reset
  and the same three small initial-state perturbations as M2. We compare the
  ONNX rollout with zero action and a frozen reference, for 168 simulations.
  The 56 actor cases are not independent training runs.
- The MuJoCo physics, PD, contact and tilt checks remain as in M2. The
  minimum base height is 19 cm except during scheduled descent, low hold
  and rise, where it is 9 cm. No non-foot ground contact is allowed.
  The two stationary clips require XY RMSE below 5 cm instead of a relative
  XY improvement over a frozen standing actor. They retain joint and foot
  error checks against controls. The moving clips keep the M2 criteria.

## Skill checks

| Phase | Required outcome |
| --- | --- |
| Crouch | Base below 16.5 cm throughout low hold; peak height error below 3.5 cm over the clip |
| Rise | Base above 29 cm for the last 0.30 s of upright hold |
| Offer | Front-left foot link above 10.5 cm with under 1 N of normal load; each supporting foot above 1 N for the same consecutive 0.50 s or longer |
| Return | All four feet above 1 N for the final 0.20 s of ready stance |
| Walk away | Horizontal displacement over 65 cm during the exit |

Loads are sampled at 50 Hz from the last physics substep before each
evaluated pose. Heights refer to simulated body or foot link origins above
the plane, not clearance under the shell or sole. The video shows measured
simulation poses, with the reference and actual height traces inset.

## Results

All 56 paired cases passed. Nominal combined routine:

| Robot | Median low height | Minimum restored height | Median paw height | Tripod duration | Exit displacement | XY RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FFR-Aegis-Ultra | 14.25 cm | 32.14 cm | 19.53 cm | 0.88 s | 0.96 m | 1.19 cm |
| Unitree Go2 | 13.56 cm | 31.71 cm | 14.43 cm | 0.88 s | 0.95 m | 0.78 cm |

Both maintained three-foot support for 0.88 s in all eight combined cases.
On the original M2 route, nominal XY RMSE increased from 1.11 to 1.23 cm
for Aegis and from 1.40 to 1.66 cm for Go2. All 32 gait cases passed, but
these policies did not improve every tracking metric. Across all 56 cases
the worst XY RMSE was 3.84 cm and worst peak heading error was 2.86 degrees.

This tests interpolation and transitions with a supplied reference on flat
ground. It does not test belly contact, recovery from a fall, contact with a
person, arbitrary live skill requests, external pushes or physical deployment.
