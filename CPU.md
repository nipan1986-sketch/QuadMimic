# QuadMimic CPU preview

**Simulation only.** The extracted preview contains two robot-specific ONNX
actors and synthetic motion references. No CUDA, PyTorch, training checkout,
hardware SDK, robot connection or display is required. The Git checkout alone
does **not** contain these weights. This preview is for internal evaluation;
redistribution is subject to separate review.

From the extracted directory, using a fresh Python 3.10 environment:

```sh
python -m pip install -r requirements-cpu.txt
python -m quadmimic.cpu --fetch
```

The first run downloads pinned upstream assets (subject to their own terms)
and checks SHA-256. To work offline, reuse the same `assets/source` cache and
omit `--fetch`. The default runs eight nominal simulations. Each JSON line
contains the measured outcome of an ONNX-controlled MuJoCo rollout. A failed
check returns a nonzero exit code. These are smoke checks, not a success rate.

With a desktop display, replay the measured states after simulation using
MuJoCo's built-in viewer (collision geometry, not the movie's studio meshes):

```sh
python -m quadmimic.cpu --robot ffr_aegis_ultra --skill jump --viewer
python -m quadmimic.cpu --robot ffr_aegis_ultra --skill recover_left --viewer
python -m quadmimic.cpu --robot both --skill routine --viewer
```

Both robots support walk, offer and routine. Aegis also supports walk-jump-walk
and side recovery followed by walking. Each clip starts independently, with
no policy or physics reset inside it. Offer means raising a paw, not contact
with a person. Recovery starts lying on one side.

## Contract

Each `pretrained/<robot>/contract.json` binds the actor, reference files
and URDF to the tracking profile and named joints. History is [1,420],
goals [1,340], output [1,12], all float32. The ONNX graph normalizes its
inputs internally. Supply physical features once, not pre-divided values.
The previous action is the raw output, not a joint position.
The Aegis order maps are index gathers: policy = runner[policy_from_runner]
and runner = policy[runner_from_policy] for a single joint vector.
These permutations do not calibrate signs, offsets, sensors or motors.
The PD gains are simulation settings, not measured hardware parameters.
No output is sent to hardware.

The adjacent `golden.json` contains two offline graph probes from the
walking reference (frames 0 and 80, with previous raw outputs fed back).
They are not robot logs or rollout scores. Compare features, raw outputs
and targets separately. An Aegis runner can also compare the measured joint
order mapping using the example q/dq vectors. The CPU demo verifies these
graph outputs on startup. Do not send the example targets to motors.
