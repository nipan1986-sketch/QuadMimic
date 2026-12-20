import unittest
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from quadmimic import imitate
from quadmimic.catalog import load
from quadmimic.m6 import ACT, Adapter
from quadmimic.m6_train import stair_height
from quadmimic.pd_baseline import build


class M10Tests(unittest.TestCase):
    def test_agility_cli_isolated(self):
        with patch.object(imitate, "train") as train:
            imitate.main(
                [
                    "--skills",
                    "--robot",
                    "ffr_aegis_ultra",
                    "--agility-run",
                    "joint01",
                    "--steps",
                    "14000",
                ]
            )
            train.assert_called_once_with("ffr_aegis_ultra", "cuda:0", 14000, True, "joint01")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            imitate.main(["--skills", "--agility-run", "../bad"])

    def test_stairs_holdout(self):
        rng = np.random.default_rng(44)
        early = {stair_height(0, rng) for _ in range(100)}
        late = {stair_height(1, rng) for _ in range(100)}
        self.assertLess(max(early), min(late))
        for p in np.linspace(0, 1, 1000):
            self.assertNotIn(stair_height(p, rng), [0.045, 0.065])

    def test_single_foot_riser(self):
        cfg = load("ffr_aegis_ultra")
        m, _ = build(cfg)
        a = Adapter(cfg.name, SimpleNamespace(model=m, cfg=cfg))
        a.set(np.zeros(ACT))
        target = np.zeros(12)
        a.riser(1)
        self.assertEqual(a.impacts, 0)
        a.riser(a.feet[2])
        a.riser(a.feet[2])
        self.assertEqual(a.impacts, 1)
        pulse = np.array([a(target, None, 1) for _ in range(7)])
        knee = m.joint(cfg.legs["RL"][2]).qposadr[0] - 7
        self.assertAlmostEqual(pulse[:, knee].min(), -0.4)
        self.assertEqual(np.count_nonzero(pulse[1]), 2)
        np.testing.assert_array_equal(pulse[-1], target)

    @unittest.skipUnless(find_spec("torch"), "Optional training environment")
    def test_replay_bias(self):
        import torch

        from quadmimic.prediction import with_failure_replay

        collect = with_failure_replay(lambda _: torch.zeros(12, 12), 31)
        first = collect(None)
        self.assertEqual(first.any(1).nonzero().flatten().tolist(), [0, 4, 8])
        for _ in range(14):
            self.assertTrue(torch.equal(first, collect(None)))
        self.assertFalse(torch.equal(first, collect(None)))
