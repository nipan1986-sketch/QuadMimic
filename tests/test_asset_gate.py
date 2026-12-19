import unittest
from dataclasses import replace

from quadmimic.asset_gate import check
from quadmimic.catalog import load
from quadmimic.pd_baseline import run


class AegisGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load("ffr_aegis_ultra")

    def test_reference(self):
        report = check(self.cfg)
        self.assertEqual(report["reference_frames"], 101)
        self.assertEqual((report["nq"], report["nv"]), (19, 18))

    def test_swapped_foot_is_rejected(self):
        legs = self.cfg.legs.copy()
        legs["FL"] = (*legs["FL"][:3], legs["FR"][3])
        with self.assertRaisesRegex(ValueError, "foot mapping"):
            check(replace(self.cfg, legs=legs))

    def test_mass_change_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "mass"):
            check(replace(self.cfg, notes={"expected_mass_kg": 14.3}))

    def test_collision_regression(self):
        raw = run(self.cfg, raw=True)
        self.assertEqual(raw["initial_self_contacts"], 4)
        self.assertIsNotNone(raw["failure"])
        corrected = run(self.cfg)
        self.assertEqual(corrected["initial_self_contacts"], 0)
        self.assertIsNone(corrected["failure"])
        self.assertIsNotNone(corrected["first_nonfoot_tick"])
        self.assertFalse(corrected["contact_gate_pass"])

    def test_stand_pd(self):
        for name in ("ffr_aegis_ultra", "go2"):
            cfg = load(name)
            if not cfg.urdf.exists():
                continue
            with self.subTest(name=name):
                report = run(replace(cfg, kp=80., kd=3.))
                self.assertTrue(report["contact_gate_pass"])
                self.assertEqual(report["evaluated_tracking_ticks"], 1000)
