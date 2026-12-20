# Genisom L2: asset inspection only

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
No distinct L2F_ULTRA model was identified in the pinned tree. The mass
numbers are URDF sums, not measurements of a delivered unit.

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
