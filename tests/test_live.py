import unittest
from types import SimpleNamespace

import numpy as np

from quadmimic.catalog import load
from quadmimic.gait import Plant
from quadmimic.live import Planner
from quadmimic.live_eval import standing
from quadmimic.pd_baseline import build


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.lib = SimpleNamespace(
            stand=np.zeros(34, dtype=np.float32),
            cycles=np.ones((4, 25, 34), dtype=np.float32),
            clips={"paw": np.ones((30, 34)), "crouch": np.ones((6, 34))},
            windows={
                "paw": {"offer": [0, 15], "ready": [15, 30]},
                "crouch": {"down": [0, 2], "low": [2, 4], "rise": [4, 6]},
            },
        )
        self.plan = Planner(self.lib)

    def test_preview_does_not_advance_real_clock(self):
        self.plan.command("walk")
        ref, label = self.plan.preview(True)
        self.assertEqual(label, "walk")
        self.assertEqual(self.plan.phase, 1)
        np.testing.assert_allclose(ref[::34], np.arange(1, 11) * 0.05, atol=1e-6)
        self.plan.command("stand")
        self.assertEqual(self.plan.preview(False)[1], "stand")

    def test_latest_request_and_tripod(self):
        self.plan.command("paw")
        for _ in range(20):
            self.assertEqual(self.plan.preview(False)[1], "stand")
        for _ in range(15):
            self.plan.preview(True)
        self.assertEqual(self.plan.index, 1)
        self.plan.command("walk")
        self.plan.command("right")
        self.assertEqual(self.plan.preview(False)[1], "offer")
        for _ in range(28):
            self.plan.preview(False)
        self.assertEqual(self.plan.preview(True)[1], "right")

    def test_crouch_waits_for_rise(self):
        self.plan.command("crouch")
        for _ in range(100):
            _, label = self.plan.preview(True)
        self.assertEqual(label, "low")
        self.plan.command("walk")
        self.assertEqual(
            [self.plan.preview(False)[1] for _ in range(4)], ["low", "rise", "rise", "walk"]
        )

    def test_stop_window_uses_time_axis(self):
        path = np.tile([4.0, 1.0, 0.32, 0.0], (21, 1))
        path[0, 1] = 10.0
        self.assertTrue(standing(path))
        path[-1, 1] += 0.02
        self.assertFalse(standing(path))
        path[-1, 1] = 1.0
        path[-2, 2] = 0.1
        self.assertFalse(standing(path))

    def test_target_delay(self):
        cfg = load("go2")
        model, _ = build(cfg)
        with self.assertRaises(ValueError):
            Plant(model, cfg, 1)
        plant = Plant(model, cfg, 20)
        changed = plant.home + 0.01
        plant.step(changed, 0)
        np.testing.assert_allclose(plant.applied, plant.home)
        plant.step(plant.home, 1)
        np.testing.assert_allclose(plant.applied, changed)
