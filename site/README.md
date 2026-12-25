# QuadMimic Motion lab

The viewer plays **recorded MuJoCo poses**, not a live policy. No inference,
robot connection or external asset service is required. The schematic Three.js
models are original illustrations of the linkage, not vendor meshes. The
original [film](../media/quadmimic-agility.mp4) is also the fallback for
browsers without WebGL 2. [Simulation credits](../MEDIA.md).

## Explore

- Select walk, jump, recovery, crouch or paw offer. Drag to orbit, or focus the
  canvas and use the arrow keys. The orbit icon returns to the default view.
- Scrub the timeline to pause on a frame. All three profiles use the same
  simulation clock. On narrow screens, select the robot under the viewer.
- The drawing follows each body horizontally. The moving grid uses mean travel,
  not odometry. Base heights are measured values. Joint geometry is approximate.
  Do not infer foot forces or controller stability from the drawing.

## Rebuild

Use Node 22 and npm from the repository root:

```sh
npm --prefix site ci --ignore-scripts
npm --prefix site run build
```

Open `site/dist/index.html` in a browser. The page embeds its scripts, font,
styles and pose data. Distribute the **whole** dist folder for the film,
poster and license notices. No build server or node_modules is needed to view it.

`npm --prefix site run build -- --online` produces the lighter `site/pages/`
version. Only the film and poster point at the original public v0.2.0 media.
Publish the contents of that folder to the root of the `gh-pages` branch.

## Data scope

[Agility protocol](../AGILITY.md) · [Recorded checks](../results/quickstart-agility.csv).
The included replay is from actor
`3f00d8613f29896ec51bf512fc2c7d231990b00a29faf0cc65babcf8b5274a3f`.
A simulated trajectory is a different artifact from the actor or training data.
The five buttons select excerpts of three independent nominal starts, not a
single uninterrupted trajectory. Intervals below are source frames at 50 Hz.

| Button | Recording | Inclusive frames |
| --- | --- | --- |
| Walk | routine | 0-124 |
| Jump | jump | 140-354 |
| Recovery | recover_left | 0-244 |
| Crouch | routine | 125-347 |
| Paw offer | routine | 348-569 |

To regenerate the compact visualizer data in a development checkout, run the
[quickstart](../README.md) with `--agility`, then:

```sh
PYTHONPATH=. python site/pack_replay.py outputs/quickstart
npm --prefix site run build
```

This overwrites `site/poses.json`. The exporter verifies the actor and replay
digests against the local report, validates rig axes and offsets, normalizes
leg order and rounds each measured value to four decimal places. Verify the
actor digest and results separately before changing the published data. The
benchmark table describes the recorded fit, **not** a score for a new run.
