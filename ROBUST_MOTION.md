# M16 | Does fitting a joint improve walking?

**A better foot trajectory need not give a better route.** We trained three
small ONNX trackers per robot on the same 16 synthetic motions. The fitted
ensemble reduced body-relative foot error on both robots, but the median
base-path error improved on only one of them.

[Watch Aegis](media/m16-aegis.mp4) · [Watch Go2](media/m16-go2.mp4) ·
[Run in Colab](https://colab.research.google.com/github/nipan1986-sketch/QuadMimic/blob/main/robust_motion.ipynb)

This is the CPU **supervised imitation** track, not a new SuperMimic or PPO
training result. The experiment transfers from a suspended simulation to
a floating-base simulation. It uses no hardware data.

## Run on CPU

From a fresh checkout with Python 3.10, run [the notebook](robust_motion.ipynb)
or use the following commands. The notebook defaults to a short smoke test;
select **full** for the protocol below. It does not need a display or a GPU.

```sh
python -m pip install -r requirements-robust.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m quadmimic.identify --fetch
python -m quadmimic.robust_motion
```

Inspect `outputs/ensemble.json` for fit parameters, per-seed scores and
the observed min/max ranges. See `outputs/robust-motion/report.json` for
every trial, clip assignments, actor hashes and aggregate metrics. The
adjacent `trials.csv` contains just the comparison metrics and trial keys.
Use fresh paths for additional runs. For Go2:

```sh
python -m quadmimic.identify --robot go2 --fetch --out outputs/go2.json
python -m quadmimic.robust_motion --robot go2 --ensemble outputs/go2.json --out outputs/go2-motion
```

### What changes between trackers?

1. **Nominal** learns the original command labels and state histories.
2. **Timing** advances the labels by the estimated FIFO plus the known
   low-frequency lag of the smoothing filter, with linear interpolation.
   Previous-action history uses the advanced labels. State history stays nominal.
3. **Ensemble** uses exactly the same labels as timing but replays them in
   fitted plants to collect state histories. Reference goals stay nominal.
   The 16 clips are assigned to whole fitted parameter sets by a balanced
   permutation (seed 201). This preserves dependencies between parameters
   instead of independently sampling arbitrary combinations of extrema.

Every arm uses the same regularized affine fit, motion data budget, 420
history features, 340 goal features and 12 outputs at 50 Hz. The ensembles
come from the [M15 synthetic fixture](SYSID.md): five optimizer seeds
(11, 29, 47, 61, 83), 35 generations, one common training recording per
robot. The fits are neither physical measurements nor confidence intervals.
No results from the held-out command or walking checks select a fit.

### Paired MuJoCo results

For each robot and arm: four held-out motion clips (straight, left, right,
linked route), three command FIFO delays (6, 10, 14 ms) and five matched
initial perturbations (101–105). The hidden M15 plant supplies the other
drive parameters. Filter coefficient 0.22, simulation PD 80/3, 500 Hz.
Trials use the original flat floor and no external pushes. Each table cell
is the median over 60 per-trial metrics. Lower is better.

Download the simulation results: [Aegis CSV](results/m16-aegis.csv) ·
[Go2 CSV](results/m16-go2.csv). Match rows by robot, skill, delay and reset
seed, then compare arms. The reference runs used Python 3.10, MuJoCo 3.4.0,
NumPy 1.26.4 and CMA-ES 0.11.1. Floating-point and contact differences
can change the exact numbers across machines.

| Robot | Training | Foot RMSE (mm) | Joint RMSE (mrad) | XY RMSE (mm) | Peak heading error (deg) | Torque RMS (Nm) |
|---|---|---:|---:|---:|---:|---:|
| Aegis | Nominal | 10.51 | 29.61 | 42.06 | 4.77 | 5.52 |
| Aegis | Timing | 6.27 | 13.47 | 63.46 | 6.77 | 5.51 |
| Aegis | Ensemble | 4.95 | 10.67 | 43.21 | 3.46 | 5.48 |
| Go2 | Nominal | 10.99 | 29.24 | 96.07 | 9.87 | 5.50 |
| Go2 | Timing | 6.35 | 12.61 | 88.63 | 4.28 | 5.53 |
| Go2 | Ensemble | 5.79 | 12.31 | 58.08 | 3.76 | 5.60 |

Compared with nominal, the ensemble reduced foot RMSE in **60/60** paired
cases on each robot. XY RMSE improved in **33/60** Aegis and **60/60**
Go2 pairs. Compared with timing alone, foot RMSE improved in 59/60 and
52/60 pairs respectively. Most of the median foot gain already came from
advancing the labels. Go2 used slightly more RMS torque.

No simulator faults were recorded in 360 trials. This counts completed
simulations, not task success or independent training seeds. The same
motions and perturbations recur across arms. This is not a contact,
terrain, fall recovery or real-world robustness benchmark.

### Optional video

On Linux with FFmpeg, Lato fonts and a MuJoCo rendering backend:

```sh
MUJOCO_GL=egl python -m quadmimic.robust_film outputs/robust-motion
MUJOCO_GL=egl python -m quadmimic.robust_film outputs/go2-motion
```

For Go2, install `trimesh` and `pycollada` before the first render.
Each command creates `route.mp4` in its input folder. The film
uses the first reset and center delay, not a best run. Each camera follows
its robot. Read the running world XY error below the pose to see drift.
The video checks final errors against the report before encoding. The
three views show the reference, nominal tracker and ensemble tracker;
the timing-only ablation stays in the report. [Rendering credits](MEDIA.md).
