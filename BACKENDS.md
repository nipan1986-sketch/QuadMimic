# M8: Two training backends

Choose a backend by the task, not by the robot name alone. The launcher
imports only the selected backend. Keep the GPU environments separate.

| | SuperMimic | PPO |
| --- | --- | --- |
| Goal | Fine-tune the motion-conditioned tracker | Correct a frozen controller on terrain |
| Simulator | mjlab / MuJoCo Warp | CPU MuJoCo workers |
| Learning | Fit dynamics from replay, differentiate imagined rewards, train a critic | RSL-RL PPO from sampled transitions |
| Profiles | Aegis, Go2, L2F, one policy each | All three plus wheeled L2 Ultra, shared or split |
| Network interface | 420 history + 340 goal to 12 actions at 50 Hz | 85 simulator features to 16 masked corrections at 10 Hz |
| Output | ONNX actor and upstream training checkpoint | NumPy actor and RSL-RL training checkpoint |
| Acceptance | Seven held-out skills and sequences with four resets per robot | Matched terrain, disturbance and stopping checks |

The earlier [in-place tracker](TRAINING.md) was a separate experiment.
M8 uses the full upstream training loop with our own M3 network sizes and
a supervised initialization. It is not training from scratch. The two
backends do not exchange checkpoints automatically. In particular, PPO
still uses the original M3 or rolling controller, not a newly trained ONNX.

## SuperMimic

1. Follow [environment setup](WALK_TURN.md#setup) with
   [supermimic-quadruped at the pinned revision](https://github.com/Houserz/supermimic-quadruped/tree/46a81c248f4eff8eb595e63ac2d3d84d1e30e444).
   Keep CPU MuJoCo 3.4.0, ONNX Runtime and the upstream CUDA stack separate.
2. Generate [M3](MULTI_SKILL.md#reproduce) for Aegis and Go2 or use the
   [L2F recipe](GENISOM.md#reproduce). Keep the matching local
   `warm.pt`, `actor.onnx`, manifest, training and holdout clips.
3. From the repository root, pick one robot. Prepare once, then use
   a fresh run name for each GPU experiment. Use only trusted checkpoints.

```sh
ROBOT=ffr_aegis_ultra
GPU_PY=../supermimic-quadruped/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m quadmimic.train --backend supermimic --robot "$ROBOT" --stage prepare
"$GPU_PY" -m quadmimic.train --backend supermimic --robot "$ROBOT" --stage train --run wm03 --envs 512 --iterations 150 --eager
.venv/bin/python -m quadmimic.train --backend supermimic --robot "$ROBOT" --stage eval --run wm03
```

For other point feet use `go2` or `l2f`. The training stage accepts
`--warm PATH` for a separate copy of the matching M3 checkpoint.
`--eager` disables torch compilation for this short experiment. It does
not turn off the world model. The A6000 run used an existing GPU environment,
not a clean-install test.

For separate machines, transfer the same code, configurations, source assets,
`outputs/skills/<robot>/` and `outputs/world/<robot>/` between stages.
The trainer checks both splits for integrity but loads only the 22 converted
training motions into replay sampling. Holdout targets do not enter gradient
updates or parity samples. Copy back `actor.onnx` and `audit.json` from
`outputs/world/<robot>/runs/<run>/` for CPU evaluation. Keep the original
M3 files in place. A simulation fault or a failed case returns a nonzero exit.

### Verification

- Check source asset, clip hashes, joint order and 50 Hz sampling. The
  exporter preserves per-body mass when serializing MJCF.
- Require CPU ONNX / CPU PyTorch single-frame and CPU / GPU batch agreement
  within 1e-4 on training samples before updates. Reject non-finite or
  missing parameter changes in the world model, actor or critic. Recheck
  exported ONNX on CPU. See `audit.json`, the upstream config and TensorBoard.
- Re-run the [M3 gates](MULTI_SKILL.md) for the frozen actor and candidate
  in separate directories. Inspect `paired.json`, individual `gate*.json`
  and nominal replays. The tests include walk, left, right, a route,
  crouch/rise, paw offer and a continuous routine. No hardware output.

### First paired run

One training seed (31), 512 parallel environments, 150 simulation ticks,
44 joint update cycles after replay warmup. Each uses eight-step dynamics
windows and a 32-step imagination horizon. Actor learning rate 2e-6.
These are short plumbing checks, not an upper bound on tracker quality.

Each entry is **M3 / fine-tuned**, median of per-case RMSEs in millimeters.
XY measures the base trajectory; feet are measured relative to the base.

| Robot | Cases passed | XY RMSE | Foot RMSE | Max ONNX export error |
| --- | ---: | ---: | ---: | ---: |
| FFR-Aegis-Ultra | 28 / 28 | 9.07 / 7.66 | 0.991 / 0.907 | 1.67e-6 |
| Go2 | 28 / 28 | 5.86 / 5.33 | 1.025 / 1.038 | 1.43e-6 |
| L2F | 28 / 28 | 5.06 / 4.55 | 0.981 / 0.979 | 2.15e-6 |

At iteration 150 the logged policy gradient norms were 0.00102, 0.00104
and 0.00136 respectively. The mean model-predicted survival weight at the
end of imagination was only 2.1e-6 to 3.1e-6. This is the product of
predicted per-step survival probabilities, **not** the measured success rate.
Do not infer useful long-horizon prediction, faster convergence or improved
terrain handling from this run. Next, validate predicted terminations against
simulator labels and compare multiple seeds before promoting any actor.

## PPO

Use [M6 setup](M6.md#reproduce) for the separate RSL-RL environment.
The original direct module commands still work. For example, with assets
and M3 policies already in place:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.m6-venv/bin/python -m quadmimic.train --backend ppo --branch shared --run shared01 --updates 48
.venv/bin/python -m quadmimic.m6_eval outputs/m6/shared01/actor_48.npz
```

Use [M7](M7.md) for `--branch point` and `--branch wheel`, with optional
`--init` from a shared NumPy actor. The new entry point also passed a two-update
CPU wheel smoke test. PPO still uses privileged terrain features. The stair
and incline-stop regressions remain open; this backend is not a field controller.
