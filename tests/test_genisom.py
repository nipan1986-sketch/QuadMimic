import unittest

import numpy as np

from quadmimic.catalog import ROOT, load
from quadmimic.gait import PROFILES
from quadmimic.genisom import MODELS, build, stance
from quadmimic.pd_baseline import build as build_tracker


class GenisomTests(unittest.TestCase):
    def test_no_legacy_alias(self):
        self.assertEqual(set(PROFILES).intersection(MODELS), {"l2f"})
        self.assertNotEqual(load("l2f").urdf, load("xg2").urdf)
        self.assertEqual(MODELS["l2"][0], "genisom_l2_w")
        self.assertEqual(MODELS["l2_ultra"][0], "genisom_l2_w_ultra")
        self.assertEqual(MODELS["l2f"][0], "genisom_l2")

    def test_official_geometry(self):
        seen = 0
        for robot, (folder, _, wheels) in MODELS.items():
            if not (ROOT / "assets/source" / folder).exists():
                continue
            with self.subTest(robot=robot):
                model, report = build(robot)
                visual, _ = build(robot, visuals=True)
                self.assertEqual(model.ngeom, report["collisions"] + 1)
                self.assertEqual(visual.ngeom, model.ngeom + report["visuals"])
                self.assertEqual(model.nv, 18 + wheels)
                np.testing.assert_array_equal(model.body_mass, visual.body_mass)
                np.testing.assert_allclose(stance(model).qpos, stance(visual).qpos)
                if robot == "l2f":
                    tracker, digest = build_tracker(load(robot))
                    self.assertEqual(digest, report["sha256"])
                    for field in ("body_mass", "body_ipos", "body_inertia", "jnt_axis", "geom_pos"):
                        np.testing.assert_allclose(getattr(tracker, field), getattr(model, field))
                    self.assertEqual(
                        [tracker.joint(i).name for i in range(1, 13)], report["joints"]
                    )
                seen += 1
        if not seen:
            self.skipTest("Optional Genisom assets not present")
