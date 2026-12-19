import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from quadmimic.catalog import ROOT, load
from quadmimic.prepare import prepare
from quadmimic.tracker import validate_inputs


class TrainingInputs(unittest.TestCase):
    def test_named_clips_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
            for robot in ("ffr_aegis_ultra", "go2"):
                with self.subTest(robot=robot), patch("quadmimic.prepare.ROOT", dest):
                    prepare(robot)
                    folder = dest / "outputs" / "tracker" / robot
                    validate_inputs(folder, robot)
                    spec = mj.MjSpec.from_file(str(folder / "model.xml"))
                    spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[1, 1, .1])
                    model = spec.compile()
                    data = mj.MjData(model)
                    mj.mj_forward(model, data)
                    self.assertEqual(data.ncon, 0)
                    native = [model.joint(i).name for i in range(1, model.njnt)]
                    self.assertCountEqual(native, load(robot).vendor_joint_names)
                    for split, count in (("train", 2), ("holdout", 1)):
                        clips = list((folder / split).glob("*.npz"))
                        self.assertEqual(len(clips), count)
                        for path in clips:
                            with np.load(path, allow_pickle=False) as clip:
                                self.assertEqual(list(clip["joint_names"]), native)
                                self.assertEqual(clip["joint_pos"].shape, (100, 12))
                                self.assertEqual(clip["fps"], 50)
                                np.testing.assert_allclose(
                                    np.linalg.norm(clip["body_quat_w"], axis=-1), 1., atol=1e-6)
                    training = next((folder / "train").glob("*.npz"))
                    training.write_bytes(next((folder / "holdout").glob("*.npz")).read_bytes())
                    with self.assertRaisesRegex(ValueError, "Modified or duplicate"):
                        validate_inputs(folder, robot)
