import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from quadmimic.catalog import load
from quadmimic.gait import PROFILES, Plant, SimulationFault
from quadmimic.pd_baseline import build
from quadmimic.terrain import TEST, Residual, Terrain, select, weights_for


class TerrainTests(unittest.TestCase):
    def test_height_matches_mujoco_collision(self):
        for kind, size in TEST:
            terrain = Terrain(kind, size)
            model, _ = build(load("go2"), terrain=terrain)
            d = mj.MjData(model)
            d.qpos[0] = -2.0
            mj.mj_forward(model, d)
            for x in (0.1, 0.39, 0.5, 0.72, 0.95, 1.01, 1.45):
                hit = np.empty(1, dtype=np.int32)
                dist = mj.mj_ray(
                    model,
                    d,
                    np.array([x, 0.0, 1.0]),
                    np.array([0.0, 0.0, -1.0]),
                    None,
                    True,
                    -1,
                    hit,
                )
                self.assertAlmostEqual(1.0 - dist, terrain.height(x), msg=f"{kind} {x}")

    def test_world_obstacle_is_not_a_foot(self):
        terrain = Terrain("stairs", 0.08)
        cfg = load("go2")
        model, _ = build(cfg, terrain=terrain)
        sim = Plant(model, cfg, terrain=terrain)
        # Intersect the lower legs with a step while the trunk is still high.
        sim.data.qpos[0] = 0.32
        with self.assertRaisesRegex(SimulationFault, "nonfoot"):
            sim.step(sim.home, 0)

    def test_residual_and_joint_names(self):
        for name in PROFILES:
            cfg = load(name)
            if name in ("xg2", "l2f") and not cfg.urdf.is_file():
                continue
            model, _ = build(cfg)
            d = mj.MjData(model)
            mj.mj_forward(model, d)
            target = np.tile([0.1, 1.0, -2.1], 4)
            zero = Residual(cfg, model, np.zeros(6))
            np.testing.assert_array_equal(zero(target, d, 1), target)
            correction = Residual(cfg, model, np.full(6, 1.5))
            np.testing.assert_array_equal(correction(target, d, 0), target)
            offsets = abs(correction(target, d, 1) - target).reshape(4, 3)
            self.assertTrue((offsets <= [0.0, 0.21, 0.20]).all())
            self.assertGreater(offsets[:, 2].min(), 0)

    def test_select_rejects_flat_regression(self):
        def mock_map(fn, tasks):
            for _, k, _, seed, w in tasks:
                yield {"passed": (seed != 900101 or w[0] == 0) if k == "flat" else w[0] > 0}

        p = {"history": [{"weights": [1.0] * 6}]}
        select(SimpleNamespace(map=mock_map), "go2", p)
        self.assertEqual(p["selected_epoch"], 0)
        policy = {"robots": ["go2"], "policies": {"go2": p}}
        self.assertEqual(weights_for(policy, "go2"), [0.0] * 6)
        with self.assertRaises(ValueError):
            weights_for(policy, "l2")
