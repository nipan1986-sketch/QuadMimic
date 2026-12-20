import unittest

import numpy as np

from quadmimic.catalog import ROOT
from quadmimic.gait import PROFILES
from quadmimic.genisom import MODELS, build, stance


class GenisomTests(unittest.TestCase):
    def test_no_legacy_alias(self):
        self.assertFalse(set(PROFILES).intersection(MODELS))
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
                seen += 1
        if not seen:
            self.skipTest("Optional Genisom assets not present")
