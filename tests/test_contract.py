import unittest
from unittest.mock import patch

import numpy as np

from quadmimic.catalog import load
from quadmimic.contract import PROFILE, manifest, mapping, policy_names
from quadmimic.pd_baseline import build


class TrackingContract(unittest.TestCase):
    def test_aegis_round_trip(self):
        cfg = load("ffr_aegis_ultra")
        model, _ = build(cfg)
        with patch("quadmimic.contract.sha", return_value="mock"):
            data = manifest(cfg, model, None)
        self.assertFalse(data["hardware_deployment_authorized"])
        self.assertEqual(data["normalization"], "inside_onnx")
        runner = np.arange(12)
        policy = runner[data["policy_from_runner"]]
        np.testing.assert_array_equal(policy, [3, 4, 5, 0, 1, 2, 6, 7, 8, 9, 10, 11])
        np.testing.assert_array_equal(policy[data["runner_from_policy"]], runner)

    def test_reject_wrong_order_and_rate(self):
        cfg = load("go2")
        model, _ = build(cfg)
        self.assertEqual(policy_names(cfg, model)[6], cfg.legs["RL"][0])
        with patch.dict(PROFILE["joint_order"], go2=["FL", "FR", "RR", "RL"]):
            with self.assertRaisesRegex(ValueError, "joint order"):
                policy_names(cfg, model)
        model.opt.timestep = 0.004
        with self.assertRaisesRegex(ValueError, "timestep"):
            policy_names(cfg, model)

    def test_reject_duplicate_and_unknown(self):
        names = list(range(12))
        for wrong in (names[:-1] + [0], names[:-1] + [20]):
            with self.assertRaises(ValueError):
                mapping(names, wrong)
