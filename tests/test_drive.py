import unittest

import numpy as np

from quadmimic.agility import generate
from quadmimic.catalog import load
from quadmimic.drive import Drive
from quadmimic.drive_eval import benchmark
from quadmimic.gait import Plant
from quadmimic.pd_baseline import build


def drive(**opts):
    defaults = {"kp": 20.0, "kd": 0.7, "lower": -np.ones(12), "upper": np.ones(12)}
    return Drive(**(defaults | opts))


class DriveTests(unittest.TestCase):
    def test_reference_sweep(self):
        cfg = load("ffr_aegis_ultra")
        model, _ = build(cfg)
        for invalid in ([], [0], [8, 8]):
            with self.assertRaises(ValueError):
                benchmark(cfg, model, invalid, 1.0)
        result = benchmark(cfg, model, [24, 8], 1.0)
        self.assertFalse(result["hardware_deployment_authorized"])
        rows = {(r["delay_ms"], r["skill"]): r for r in result["rows"]}
        self.assertEqual(result["skills"], ["jump", "recover_left", "recover_right"])
        self.assertEqual(len(rows), 9)
        for skill in result["skills"]:
            original, _ = generate(model, cfg, skill)
            zero = rows[0, skill]
            self.assertEqual({k: zero[k] for k in original}, original)
            self.assertEqual(zero["physics_ticks"], 10 * zero["policy_frames"])
            self.assertGreater(rows[24, skill]["physics_ticks"], 0)

    def test_delay_then_clip_then_filter(self):
        sim = drive(delay_ms=4, alpha=0.5)
        z = np.zeros(12)
        sim.command(np.full(12, 1.5))
        for expected in [0, 0, 0.5, 0.75]:
            target, torque = sim.tick(z, z, np.full(12, 8.0))
            np.testing.assert_allclose(target, expected)
            np.testing.assert_allclose(torque, min(8.0, expected * 20))
        self.assertEqual(sim.metrics()["outside_frames"], 1)
        self.assertEqual(sim.metrics()["saturation_fraction"], 0.5)

    def test_slew_once_per_control_tick(self):
        sim = drive(step_limit=0.2)
        z = np.zeros(12)
        for expected in [0.2, 0.4]:
            sim.command(np.ones(12))
            for _ in range(10):
                target, _ = sim.tick(z, z, np.ones(12))
                np.testing.assert_allclose(target, expected)
        self.assertEqual(sim.metrics()["slew_frames"], 2)

    def test_invalid_drive(self):
        for invalid in (
            {"delay_ms": 1},
            {"kd": -1},
            {"step_limit": 0},
            {"kp": np.nan},
            {"upper": np.zeros(11)},
            {"alpha": 1.1},
        ):
            with self.assertRaises(ValueError):
                drive(**invalid)
        with self.assertRaises(ValueError):
            Plant(None, None, delay_ms=4, drive=drive())
        with self.assertRaises(ValueError):
            drive().command(np.full(12, np.inf))
