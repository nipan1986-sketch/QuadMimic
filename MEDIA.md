# Simulation films: sources and scope

The [Aegis](media/m16-aegis.mp4) and [Go2](media/m16-go2.mp4) M16 films
each show the reference and two CPU trackers on a single held-out route
(reset 101, 10 ms command delay plus filtering). The running errors refer
to that trial, not the aggregate results. [Protocol and data](ROBUST_MOTION.md).

The [30-second agility film](media/quadmimic-agility.mp4) shows three
independently started trials with the same CPU actor on three point-foot
profiles. The [eight-second preview](media/quadmimic-agility.gif) samples
all three at playback speed. [Frame, model and evaluation details](AGILITY.md).

The [four-panel film](media/quadmimic-four.mp4) and [extended film](media/quadmimic-five.mp4)
show two selected MuJoCo scenarios at one seed, not a hardware test or an
estimate of reliability. The four-panel film uses standard L2W, not L2W Ultra.
[Rendering commands](M6.md#five-profile-film) · [Four-panel data](media/quadmimic-four.json)
· [Five-profile data](media/quadmimic-five.json)

The [CPU tracker film](media/quadmimic-cpu.mp4) is a separate flat-ground
experiment: a single locally fitted ONNX follows body-specific references
for Aegis, Go2 and L2F. [Training and replay](QUICKSTART.md).

| Simulation profile | Model source pinned by the renderer | Upstream repository license |
|---|---|---|
| Aegis | [ZsiBot ZSL-1](https://github.com/zsibot/zsibot_model/tree/286d4ebc2f7169629b8be3a1a32d094d010b74a7/zsl-1) | [BSD-3-Clause](https://github.com/zsibot/zsibot_model/blob/286d4ebc2f7169629b8be3a1a32d094d010b74a7/LICENSE), copyright (c) 2025, ZsiBot |
| Go2 | [Unitree Go2 via robot_lab](https://github.com/fan-ziqi/robot_lab/tree/26acb225aad129e222da7a34ba11f39e29b73e39/source/robot_lab/robot_lab/assets/data/Robots/unitree/go2_description) | [Apache-2.0](https://github.com/fan-ziqi/robot_lab/blob/26acb225aad129e222da7a34ba11f39e29b73e39/LICENSE) at the project root |
| L2F, L2, L2 Ultra | [Genisom L2 point-foot and wheel models](https://github.com/zsibot/genisom_model/tree/4b288f7693e80d78b281001fb5125fb9cbc42106) | [BSD-3-Clause](https://github.com/zsibot/genisom_model/blob/4b288f7693e80d78b281001fb5125fb9cbc42106/LICENSE), copyright (c) 2025, ZsiBot |

The model names identify simulation inputs only. No vendor endorsement
is implied. Rendering uses visual geometry for display and poses from
closed-loop rollouts. The video does not contain downloadable URDFs,
mesh files, controller binaries or weights. Repository-level license
labels do not relicense third-party assets, footage or trademarks.
