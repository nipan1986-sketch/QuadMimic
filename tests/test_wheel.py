import json
import unittest
from io import StringIO

import numpy as np

from quadmimic.catalog import ROOT
from quadmimic.terrain import Terrain
from quadmimic.wheel import Chassis, Rolling, load_weights


@unittest.skipUnless((ROOT / "assets/source/genisom_l2_w_ultra").is_dir(), "Optional Ultra assets")
class WheelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = Chassis(Terrain("flat", 0))

    def test_axle_order_and_delay(self):
        sim = Rolling(self.lib, delay_ms=20)
        self.assertIsNotNone(sim.park)
        sim.command("walk")
        act = sim.step()
        self.assertEqual(act.shape, (16,))
        self.assertTrue((act[12:] > 0).all())
        self.assertIsNotNone(sim.park)
        sim.command("stand")
        sim.step()
        self.assertIsNone(sim.park)
        sim.step()
        self.assertIsNotNone(sim.park)
        self.assertEqual(len(set(self.lib.vel)), 16)
        self.assertEqual(
            self.lib.names[12:], [f"{p}_FOOT_JOINT" for p in ("FBL", "FAR", "RBL", "RAR")]
        )

    def test_drive(self):
        for command, sign in (("walk", 1), ("reverse", -1)):
            sim = Rolling(self.lib)
            sim.command(command)
            for _ in range(55):
                sim.step()
            self.assertGreater(sign * sim.data.qpos[0], 0.20)
            sim.command("stand")
            for _ in range(70):
                sim.step()
            self.assertLess(abs(sim.data.qvel[0]), 0.05)

    def test_mismatched_profiles(self):
        for w in (np.zeros(12), np.full(6, np.nan)):
            with self.assertRaises(ValueError):
                Rolling(self.lib, w)
        policy = {
            "profile": "l2_ultra",
            "sha256": self.lib.report["sha256"],
            "order": self.lib.names[::-1],
            "weights": [0.0] * 6,
        }
        with self.assertRaises(ValueError):
            load_weights(self.lib, StringIO(json.dumps(policy)))
