import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from quadmimic import fusion
from quadmimic.agility import SKILLS, generate
from quadmimic.catalog import load
from quadmimic.leaderboard import ARMS, score
from quadmimic.pd_baseline import build
from quadmimic.skills import clips
from quadmimic.world import digest


class ParallelTrainingTests(unittest.TestCase):
    def test_reference_events(self):
        cfg = load("ffr_aegis_ultra")
        model, _ = build(cfg)
        for skill in SKILLS:
            with self.subTest(skill=skill):
                report, frames = generate(model, cfg, skill)
                self.assertTrue(report["passed"], report)
                self.assertEqual(frames["qpos"].shape[1], 19)
                self.assertTrue(np.isfinite(frames["qvel"]).all())
                if skill.startswith("recover"):
                    self.assertGreater(abs(frames["qpos"][0, 4]), 0.6)
                    self.assertGreater(report["stable_end_s"], 0.3)
                elif skill == "jump":
                    self.assertGreater(report["air_s"], 0.06)
                else:
                    self.assertGreater(report["hind_s"], 0.8)

    def test_matched_ranking(self):
        rows = [
            {
                "robot": "go2",
                "terrain": "flat",
                "size": 0,
                "seed": 950001,
                "arm": arm,
                "passed": arm != "parent",
                "friction": 0.8,
                "delay_ms": 2,
                "push_n": 22,
                "onset": 57,
            }
            for arm in ARMS
        ]
        self.assertEqual([r["rank"] for r in score(rows)], [3, 1, 1])
        with self.assertRaises(ValueError):
            score(rows + rows)
        rows[-1]["delay_ms"] = 4
        with self.assertRaises(ValueError):
            score(rows)

    def test_require_all_resets_and_exact_actor(self):
        with (
            TemporaryDirectory() as root,
            patch.object(fusion, "WORLD", Path(root)),
            patch.object(fusion, "verify"),
        ):
            robot = "go2"
            folder = Path(root) / robot
            run = folder / "runs" / "test"
            run.mkdir(parents=True)
            manifest = folder / "manifest.json"
            manifest.write_text(json.dumps({"urdf_sha256": "test"}))
            actor = run / "actor.onnx"
            actor.write_bytes(b"example")
            audit = {"robot": robot, "actor_sha256": digest(actor), "manifest": digest(manifest)}
            (run / "audit.json").write_text(json.dumps(audit))
            for seed in [None, 1, 2, 3]:
                report = {
                    "actor_sha256": digest(actor),
                    "urdf_sha256": "test",
                    "seed": seed,
                    "clips": {
                        k: {"passed": True} for split, k, _ in clips(True) if split == "holdout"
                    },
                }
                path = run / ("gate.json" if seed is None else f"gate_{seed}.json")
                path.write_text(json.dumps(report))
            self.assertEqual(fusion.checked_tracker(robot, "test", digest(actor)), actor)
            with self.assertRaises(ValueError):
                fusion.checked_tracker(robot, "test", "different")
            next(iter(report["clips"].values()))["passed"] = False
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                fusion.checked_tracker(robot, "test")
