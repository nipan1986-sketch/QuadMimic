import unittest

import numpy as np

from quadmimic.catalog import load
from quadmimic.gait import motions, simulate
from quadmimic.gait_eval import skill_metrics
from quadmimic.pd_baseline import build
from quadmimic.skills import clips, sequence


class SkillTests(unittest.TestCase):
    def test_split_and_m2(self):
        self.assertEqual(list(clips(False)), list(motions()))
        train = [spec for split, _, spec in clips(True) if split == "train"]
        held = {key: spec for split, key, spec in clips(True) if split == "holdout"}
        self.assertEqual((len(train), len(held)), (22, 7))
        for spec in held.values():
            self.assertNotIn(spec, train)
        self.assertFalse(any("reach" in s and "depth" in s for s in train))

    def test_crouch_window(self):
        cfg = load("ffr_aegis_ultra")
        model, _ = build(cfg)
        q, windows = sequence(model, cfg, {"depth": 2.53, "speed": 1.06})

        def target(i, data):
            return q[i]

        with self.assertRaisesRegex(ValueError, "fall"):
            simulate(model, cfg, len(q), target)
        states, _ = simulate(model, cfg, len(q), target, low_window=windows["crouch"])
        poses = np.stack([p for p, _ in states])
        self.assertTrue(skill_metrics(model, cfg, poses, poses, windows, None)[1])
        poses[-1, 2] = 0.23
        self.assertFalse(skill_metrics(model, cfg, poses, poses, windows, None)[1])

    def test_tripod_requires_force(self):
        cfg = load("go2")
        model, _ = build(cfg)
        q, windows = sequence(model, cfg, {"reach": 0.09, "speed": 0.93})
        loads = []
        states, _ = simulate(model, cfg, len(q), lambda i, d: q[i], contacts=loads)
        poses = np.stack([p for p, _ in states])
        forces = np.asarray(loads)

        def passes():
            return skill_metrics(model, cfg, poses, poses, windows, forces)[1]

        self.assertTrue(passes())
        start, stop = windows["offer"]
        forces[(start + stop) // 2 - 1, 2] = 0
        self.assertFalse(passes())
